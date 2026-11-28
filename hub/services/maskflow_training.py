"""Run MaskFlow annotation and training as a resumable Hub job."""

import hashlib
import io
import json
import logging
import os
import re
import shutil
import statistics
import threading
import time
import uuid
import zipfile
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlsplit

import cv2
import numpy as np
import requests

from core import pack_manager as pm
from core.runtime.onnx_runner import inspect_onnx_bytes
from core.runtime.quality_gate import IMAGE_EXTS, VIDEO_EXTS
from core.scenes import get_scene
from core.scenes.terminal_wiring import _load_single_frame
from hub import db


_LOG = logging.getLogger(__name__)
_JOB_LOCKS = {}
_ACTIVE_TASK = {"queued", "running"}
_FINISHED = {"completed", "failed", "cancelled"}
_ADD_SAMPLE_PHASES = {"needs_weights", "pilot_ready", "needs_review", "needs_samples", "failed"}
_PROTOCOLS = {"detection": "yolo_det", "segmentation": "yolo_seg"}
_BASE_WEIGHTS = {"detection": "yolo11n.pt", "segmentation": "yolo11n-seg.pt"}
_SPLIT = {"train": 70, "val": 20, "test": 10}
_MAX_PILOT_RETRIES = 2
_SELECT = """SELECT j.id, j.model_code, j.status, j.updated_at, j.proposal_id, s.job_json
             FROM training_jobs j JOIN maskflow_training_state s ON s.job_id=j.id"""

_DEFECT_KEYWORDS = (
    "划痕", "刮伤", "污渍", "脏污", "破损", "裂纹", "异物", "毛刺", "气泡",
    "缺损", "偏色", "虚焊", "连锡", "漏印", "发黄", "瑕疵", "不良",
    "scratch", "stain", "defect", "crack", "burr", "dirt", "damage", "ng",
)
_COLOR_MAP = {
    "白": "white", "黑": "black", "红": "red", "黄": "yellow", "蓝": "blue",
    "绿": "green", "橙": "orange", "灰": "gray", "银": "silver", "金": "gold", "棕": "brown",
}
_PART_MAP = {
    "接插件": "connector",
    "连接器": "connector",
    "插槽": "connector socket",
    "插头": "plug connector",
    "端子": "terminal block",
    "排针": "pin header",
    "蜂鸣器": "buzzer",
    "电容": "capacitor",
    "电阻": "resistor",
    "芯片": "chip",
    "屏蔽罩": "metal shield",
    "硅胶垫": "silicone pad",
    "导热垫": "thermal pad",
    "贴纸": "sticker",
    "线束": "wire harness",
    "导线": "wire",
    "螺丝": "screw",
    "焊点": "solder joint",
    "灯珠": "LED",
    "划痕": "scratch",
    "污渍": "stain",
    "脏污": "dirt spot",
    "缺件": "missing component",
    "异物": "foreign object",
}


def auto_translate_label_to_prompt(name: str) -> str:
    """Translate a Chinese industrial target name into a concise 2-3 word SAM3 visual English phrase."""
    txt = (name or "").strip()
    if not txt:
        return "component"
    if all(ord(ch) < 128 for ch in txt):
        return txt[:100]
    colors = [en for zh, en in _COLOR_MAP.items() if zh in txt]
    parts = [en for zh, en in _PART_MAP.items() if zh in txt]
    if parts:
        # Concise 2-3 word concepts outperform long sentences on SAM3 dramatically
        phrase = " ".join(dict.fromkeys(colors[:1] + parts[:1]))
        return phrase[:100]
    if colors:
        return f"{colors[0]} component"
    return "electronic component"


def infer_judgement_mode(labels: list[str]) -> str:
    """Component/connector labels default to 'counting'; defect/scratch labels default to 'defect'."""
    if not labels:
        return "defect"
    if all(any(k in lbl.lower() for k in _DEFECT_KEYWORDS) for lbl in labels):
        return "defect"
    if any(any(k in lbl.lower() for k in _DEFECT_KEYWORDS) for lbl in labels):
        return "defect"
    return "counting"


def _business_stage(status: str) -> tuple[int, str, str]:
    if status in ("pilot_annotating", "pilot_ready"):
        return (1, "pilot", "1. 试标校准")
    if status in ("queued", "uploading", "annotating", "needs_weights", "needs_review", "needs_samples"):
        return (2, "review", "2. 复核与补样")
    if status in ("preparing", "training", "packaging"):
        return (3, "training", "3. 后台训练中")
    if status == "completed":
        return (4, "ready", "4. 已成包 · 待审批")
    return (0, "error", "异常 / 已取消")


class MaskFlowError(Exception):
    def __init__(self, detail, status=502):
        super().__init__(detail)
        self.status = status


def _base_url(value):
    url = value.strip().rstrip("/") if isinstance(value, str) else ""
    try:
        parts = urlsplit(url)
        if parts.scheme in ("http", "https") and parts.hostname and not (
            parts.username or parts.password or parts.query or parts.fragment
        ):
            return url
    except ValueError:
        pass
    return ""


def _settings():
    # Keep the endpoint and credential from the same source.
    if "MASKFLOW_URL" in os.environ or "MASKFLOW_API_TOKEN" in os.environ:
        source = os.environ
    else:
        file = Path(db.BASE_DIR) / ".maskflow-local" / "hub.json"
        try:
            source = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            source = {}
        if not isinstance(source, dict):
            source = {}
    url = _base_url(source.get("MASKFLOW_URL"))
    token = source.get("MASKFLOW_API_TOKEN")
    web = _base_url(os.environ.get("MASKFLOW_WEB_URL") or source.get("MASKFLOW_WEB_URL")) or url
    return url, token.strip() if isinstance(token, str) else "", web


def config():
    url, token, web = _settings()
    return {
        "configured": bool(url and token),
        "web_url": web,
    }


class MaskFlowClient:
    def __init__(self, url, token):
        self.url = url
        self._headers = {"Authorization": f"Bearer {token}"}

    def request(self, method, route, **kwargs):
        try:
            response = requests.request(
                method, f"{self.url}{route}", headers=self._headers, timeout=(5, 60),
                allow_redirects=False, **kwargs,
            )
        except requests.RequestException as exc:
            raise MaskFlowError("连接 MaskFlow 失败或超时") from exc
        if 200 <= response.status_code < 300:
            return response
        status = response.status_code
        with response:
            if status == 401:
                raise MaskFlowError("MaskFlow 拒绝了当前 API Token", status)
            try:
                detail = response.json().get("detail")
            except (ValueError, AttributeError):
                detail = None
        raise MaskFlowError(str(detail or f"MaskFlow 请求失败（HTTP {status}）")[:500], max(status, 400))

    def json(self, method, route, **kwargs):
        with self.request(method, route, **kwargs) as response:
            try:
                data = response.json()
            except ValueError as exc:
                raise MaskFlowError("MaskFlow 返回了无效的接口响应") from exc
        if not isinstance(data, dict):
            raise MaskFlowError("MaskFlow 返回了无效的接口响应")
        return data


def _client(state=None):
    url, token, _ = _settings()
    if not url or not token:
        raise MaskFlowError("请在 Hub 配置 MASKFLOW_URL 与 MASKFLOW_API_TOKEN", 503)
    if state and state["url"] != url:
        raise MaskFlowError("这个任务对应另一套 MaskFlow，请恢复创建任务时的服务地址", 409)
    return MaskFlowClient(url, token)


def _db_jobs(where="", params=()):
    with closing(db.get_conn()) as conn:
        return [
            (dict(row), json.loads(row["job_json"]))
            for row in conn.execute(_SELECT + where, params).fetchall()
        ]


def _get_job(job_id):
    rows = _db_jobs(" WHERE j.id=?", (job_id,))
    if not rows:
        raise MaskFlowError("训练任务不存在", 404)
    return rows[0]


def _save(job, state, status, detail):
    state["detail"] = detail
    encoded = json.dumps(state, ensure_ascii=False)
    if job["status"] == status and job["job_json"] == encoded:
        return
    now = db.now_str()
    with closing(db.get_conn()) as conn, conn:
        conn.execute("UPDATE training_jobs SET status=?, updated_at=? WHERE id=?", (status, now, job["id"]))
        conn.execute("UPDATE maskflow_training_state SET job_json=? WHERE job_id=?", (encoded, job["id"]))
    job.update(status=status, updated_at=now, job_json=encoded)


def _sample_folder(state):
    return Path(db.STORAGE_DIR) / "maskflow_samples" / state["key"]


def _samples(state):
    return sorted(_sample_folder(state).glob("*.png"))


def _public(job, state):
    current_url, _, web_url = _settings()
    can_add = not (state.get("run_id") or state.get("starting"))
    wurl = web_url if state["url"] == current_url else state["url"]
    pid_remote = state.get("project_id", "")
    review_url = f"{wurl}/annotate.html?projectId={quote(pid_remote, safe='')}" if (wurl and pid_remote) else (f"{wurl}/annotate.html" if wurl else "")
    stage_idx, stage_key, stage_label = _business_stage(job["status"])
    ann_prog = state.get("annotation_progress") or {}
    tot_ann = int(ann_prog.get("total") or 0)
    no_tgt = int(ann_prog.get("noTargets") or 0)
    no_targets_alert = (
        job["status"] not in ("pilot_annotating", "pilot_ready")
        and tot_ann > 0
        and (no_tgt / float(tot_ann)) > 0.30
    )
    pilot_retries = int(state.get("pilot_retry_count") or 0)
    return {
        "id": job["id"],
        "model_code": job["model_code"],
        "proposal_id": state.get("proposal_id") or job.get("proposal_id"),
        "status": job["status"],
        "stage_index": stage_idx,
        "stage_key": stage_key,
        "stage_label": stage_label,
        "updated_at": job["updated_at"],
        "detail": state.get("detail", ""),
        "labels": list(state["labels"]),
        "prompts": dict(state["labels"]),
        "mode": state["mode"],
        "annotation_engine": state.get("annotation_engine", "sam3_pilot"),
        "board_crop_mode": state.get("board_crop_mode", "none"),
        "inspection_spec": state.get("inspection_spec") or {},
        "ecc_stats": state.get("ecc_stats") or {},
        "sample_count": len(_samples(state)),
        "project_id": pid_remote,
        "project_name": state["project_name"],
        "web_url": wurl,
        "review_url": review_url,
        "pilot_first": bool(state.get("pilot_first", False)),
        "pilot_confirmed": bool(state.get("pilot_confirmed", False)),
        "pilot_retry_count": pilot_retries,
        "pilot_max_retries": _MAX_PILOT_RETRIES,
        "pilot_stop_loss": pilot_retries >= _MAX_PILOT_RETRIES,
        "pilot_preview_url": f"/api/files/{state['pilot_preview_rel']}" if state.get("pilot_preview_rel") else "",
        "pilot_preview_local": os.path.join(db.STORAGE_DIR, state["pilot_preview_rel"]) if state.get("pilot_preview_rel") else "",
        "pilot_box_count": state.get("pilot_box_count"),
        "no_targets_alert": no_targets_alert,
        "annotation_progress": state.get("annotation_progress"),
        "review_count": state.get("review_count", 0),
        "unannotated_count": state.get("unannotated_count", 0),
        "readiness": state.get("readiness"),
        "epoch": state.get("epoch", 0),
        "epochs": state.get("epochs", 0),
        "metrics": state.get("metrics", {}),
        "auto_pack": state.get("auto_pack"),
        "downloads": list(_artifacts(state, job["status"])),
        "can_add_samples": can_add and job["status"] in _ADD_SAMPLE_PHASES,
    }


def list_jobs(proposal_id=None, model_code=""):
    if proposal_id:
        rows = _db_jobs(" WHERE j.proposal_id=? ORDER BY j.id DESC LIMIT 10", (int(proposal_id),))
    elif model_code:
        rows = _db_jobs(" WHERE j.model_code=? ORDER BY j.id DESC LIMIT 15", (model_code.strip().upper(),))
    else:
        rows = _db_jobs(" ORDER BY j.id DESC LIMIT 30")
    return [_public(job, state) for job, state in rows]


def get_job_for_proposal(proposal_id: int) -> dict | None:
    rows = _db_jobs(" WHERE j.proposal_id=? ORDER BY j.id DESC LIMIT 1", (int(proposal_id),))
    return _public(*rows[0]) if rows else None


def _parse_labels(lines):
    """Accept either '中文 = English prompt' per line OR plain Chinese names (newline/comma/顿号 separated)."""
    labels = {}
    chunks = []
    for raw_line in (lines or "").splitlines():
        s = raw_line.strip()
        if not s:
            continue
        if "=" in s:
            chunks.append(s)
        else:
            for part in re.split(r"[,，、;；]+", s):
                if part.strip():
                    chunks.append(part.strip())
    for item in chunks:
        if "=" in item:
            name, _, prompt = (part.strip() for part in item.partition("="))
            if not name or not prompt or len(name) > 80 or len(prompt) > 100:
                raise ValueError("请按每行“类别 = 英文提示”填写，英文提示最多 100 字符")
        else:
            name = item.strip()
            if not name or len(name) > 80:
                raise ValueError("目标名称长度需在 1–80 字符内")
            prompt = auto_translate_label_to_prompt(name)
        if name.casefold() in {existing.casefold() for existing in labels}:
            raise ValueError(f"类别重复：{name}")
        labels[name] = prompt
    if not 1 <= len(labels) <= 50:
        raise ValueError("请填写 1 到 50 个标注目标")
    return labels


def _stage_samples(state, uploads, proposal_media=None):
    from hub.services import inspection_spec as ispec

    folder = _sample_folder(state)
    folder.parent.mkdir(parents=True, exist_ok=True)
    ann_engine = state.get("annotation_engine", "sam3_pilot")
    crop_mode = state.get("board_crop_mode", "none")

    with TemporaryDirectory(prefix="intake-", dir=folder.parent) as temp:
        staging = Path(temp)
        seq = [len(list(folder.glob("*.png"))) if folder.exists() else 0]

        def save_bgr(img_bgr, tag_prefix=""):
            ok, encoded = cv2.imencode(".png", img_bgr)
            if not ok:
                raise ValueError("无法编码样图")
            digest = hashlib.sha256(encoded).hexdigest()
            seq[0] += 1
            # Prefix template frame with 000_ so samples[0] is deterministically the canonical Board #1 template!
            fname = f"{tag_prefix}{digest[:24]}.png" if tag_prefix else f"{digest}.png"
            (staging / fname).write_bytes(encoded.tobytes())

        def stage(path, is_template_media=False):
            if path.suffix.lower() not in IMAGE_EXTS | VIDEO_EXTS:
                raise ValueError("请选择支持的照片或视频格式")
            is_vid = path.suffix.lower() in VIDEO_EXTS
            # For ECC rigid transfer on a video, automatically sample well-spaced frames & split 3-board shots!
            if ann_engine == "ecc_transfer" and is_vid and is_template_media and not uploads:
                cap = cv2.VideoCapture(str(path))
                total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if total_f >= 20:
                    n_pick = 11 if crop_mode == "auto_split_3" else 22
                    # Keep the last 10% frames untouched so engineers have unseen holdout frames if needed
                    usable = max(1, int(total_f * 0.88))
                    step = max(1, usable // n_pick)
                    picked = 0
                    for fidx in range(0, usable, step):
                        if picked >= n_pick:
                            break
                        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                        ok_r, frm = cap.read()
                        if not ok_r or frm is None:
                            continue
                        boards = ispec.detect_and_crop_boards(frm, crop_mode=crop_mode)
                        for bi, b in enumerate(boards):
                            # Prefix very first Board #1 as 0000_tmpl_ so template mapping is 100% deterministic
                            pref = "0000_tmpl_" if (picked == 0 and bi == 0) else f"{picked:03d}_b{bi+1}_"
                            save_bgr(b["bgr"], tag_prefix=pref)
                        picked += 1
                    cap.release()
                    if picked > 0:
                        return
                cap.release()

            # Standard single-frame intake (or split 3-board single photo for ECC transfer)
            frame = _load_single_frame(str(path), max_w=16384)
            if ann_engine == "ecc_transfer" and crop_mode == "auto_split_3":
                boards = ispec.detect_and_crop_boards(frame, crop_mode="auto_split_3")
                for bi, b in enumerate(boards):
                    pref = "0000_tmpl_" if (is_template_media and bi == 0) else f"{seq[0]:03d}_b{bi+1}_"
                    save_bgr(b["bgr"], tag_prefix=pref)
            else:
                save_bgr(frame, tag_prefix="0000_tmpl_" if (ann_engine == "ecc_transfer" and is_template_media) else "")

        if proposal_media:
            stage(Path(proposal_media), is_template_media=True)
        for filename, stream in uploads:
            suffix = Path(filename).suffix.lower()
            if suffix not in IMAGE_EXTS | VIDEO_EXTS:
                raise ValueError(f"不支持的样本格式：{filename}")
            upload_dir = staging / "source"
            upload_dir.mkdir(exist_ok=True)
            local = upload_dir / f"sample{suffix}"
            with local.open("wb") as handle:
                shutil.copyfileobj(stream, handle)
            stage(local, is_template_media=False)

        fresh = [path for path in staging.glob("*.png") if not (folder / path.name).exists()]
        if not fresh:
            raise ValueError("请选择至少一张新样图或一段新视频")
        folder.mkdir(exist_ok=True)
        for path in fresh:
            path.replace(folder / path.name)


def _normalize_template_boxes_for_ecc(proposal_media: str, raw_boxes: list[dict], crop_mode: str) -> list[dict]:
    """
    Convert Canvas annotations (in 720px preview space) into normalized [0..1] boxes relative to
    Template Sample #1 (accounting for auto_split_3 Board #1 crop if enabled).
    """
    from hub.services import inspection_spec as ispec

    if not raw_boxes:
        return []
    full_bgr = _load_single_frame(proposal_media, max_w=16384) if (proposal_media and os.path.isfile(proposal_media)) else None
    if full_bgr is None:
        return []
    fH, fW = full_bgr.shape[:2]
    # Canvas coordinates live in max_w=720 frame
    cW = min(720, fW)
    cH = max(1, int(round(fH * cW / float(fW))))

    if crop_mode == "auto_split_3":
        boards = ispec.detect_and_crop_boards(full_bgr, crop_mode="auto_split_3")
        bx1, by1, bx2, by2 = boards[0]["bbox"]
        tW, tH = max(1, bx2 - bx1), max(1, by2 - by1)
    else:
        bx1, by1, tW, tH = 0, 0, fW, fH

    out = []
    for idx, b in enumerate(raw_boxes, start=1):
        bb = b.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in bb]
        # Map from Canvas (cW x cH) -> Full frame (fW x fH) -> Template crop (tW x tH)
        if max(x1, y1, x2, y2) <= 1.05:
            fx1, fy1, fx2, fy2 = x1 * fW, y1 * fH, x2 * fW, y2 * fH
        else:
            fx1, fy1, fx2, fy2 = x1 * fW / cW, y1 * fH / cH, x2 * fW / cW, y2 * fH / cH
        # If board_crop_mode='auto_split_3', keep boxes that fall inside Board #1 (or map all if full board)
        cx_f = (fx1 + fx2) / 2.0
        if crop_mode == "auto_split_3" and not (bx1 - 15 <= cx_f <= bx1 + tW + 15):
            continue
        nx1 = max(0.0, min(1.0, (fx1 - bx1) / float(tW)))
        ny1 = max(0.0, min(1.0, (fy1 - by1) / float(tH)))
        nx2 = max(0.0, min(1.0, (fx2 - bx1) / float(tW)))
        ny2 = max(0.0, min(1.0, (fy2 - by1) / float(tH)))
        if (nx2 - nx1) < 0.005 or (ny2 - ny1) < 0.005:
            continue
        out.append({
            "id": str(b.get("id") or f"slot_{idx}"),
            "label": str(b.get("label") or f"目标_{idx}").strip(),
            "bbox_norm": [round(nx1, 5), round(ny1, 5), round(nx2, 5), round(ny2, 5)],
        })
    return out


def create_job(
    model_code,
    mode,
    label_lines,
    uploads,
    proposal_media=None,
    *,
    epochs=50,
    image_size=640,
    proposal_id=None,
    pilot_first=False,
    annotation_engine="sam3_pilot",
    inspection_spec=None,
    template_annotations=None,
    board_crop_mode="none",
    auto_epochs=False,
):
    client = _client()
    code = model_code.strip().upper()
    if not code or len(code) > 100 or mode not in _PROTOCOLS:
        raise ValueError("请填写料号并选择检测或分割")
    if not (1 <= epochs <= 1000 and 32 <= image_size <= 4096):
        raise ValueError("训练轮数需为 1–1000，图片尺寸需为 32–4096")

    ann_eng = annotation_engine if annotation_engine in ("sam3_pilot", "ecc_transfer") else "sam3_pilot"
    crop_m = board_crop_mode if board_crop_mode in ("none", "auto_split_3") else "none"
    tmpl_norm = []
    if ann_eng == "ecc_transfer":
        if not template_annotations:
            raise ValueError("刚体 ECC 迁移模式需要先在画布精标第 1 张样图（至少 1 个框）")
        # If template_annotations already carry bbox_norm, keep directly; else map from Canvas coordinates
        if all(isinstance(b.get("bbox_norm"), list) and len(b["bbox_norm"]) == 4 for b in template_annotations):
            tmpl_norm = list(template_annotations)
        else:
            tmpl_norm = _normalize_template_boxes_for_ecc(proposal_media or "", template_annotations, crop_m)
        if not tmpl_norm:
            raise ValueError("画布中未找到可落在第 1 块板件内的有效标注框，请检查画布标注")
        if not (label_lines or "").strip():
            label_lines = "\n".join(dict.fromkeys(b["label"] for b in tmpl_norm))

    key = uuid.uuid4().hex
    state = {
        "key": key,
        "url": client.url,
        "mode": mode,
        "labels": _parse_labels(label_lines),
        "train_epochs": epochs,
        "train_epochs_auto": bool(auto_epochs),
        "image_size": image_size,
        "proposal_id": int(proposal_id) if proposal_id else None,
        "annotation_engine": ann_eng,
        "board_crop_mode": crop_m,
        "inspection_spec": dict(inspection_spec or {}),
        "template_annotations": tmpl_norm,
        "pilot_first": bool(pilot_first) and ann_eng == "sam3_pilot",
        "pilot_confirmed": (not bool(pilot_first)) or ann_eng == "ecc_transfer",
        "pilot_retry_count": 0,
        "project_name": f"{code} · Vision Hub {key[:8]}",
        "detail": (
            "准备执行 SIFT/RANSAC/ECC 刚体对齐迁移标注"
            if ann_eng == "ecc_transfer"
            else ("等待上传样图并执行 1 张试标校准" if pilot_first else "等待上传样图")
        ),
    }
    _stage_samples(state, uploads, proposal_media)
    now = db.now_str()
    try:
        with closing(db.get_conn()) as conn, conn:
            cursor = conn.execute(
                """INSERT INTO training_jobs
                   (model_code, target_protocol, status, required_good, required_ng, notes, proposal_id, created_at, updated_at)
                   VALUES (?, ?, 'queued', 0, 0, ?, ?, ?, ?)""",
                (code, _PROTOCOLS[mode], "MaskFlow 样图训练", state["proposal_id"], now, now),
            )
            job_id = cursor.lastrowid
            conn.execute("INSERT INTO maskflow_training_state VALUES (?, ?)", (job_id, json.dumps(state, ensure_ascii=False)))
            if state["proposal_id"]:
                conn.execute(
                    "UPDATE ai_proposals SET status='training_active', scene_type='surface_defect', updated_at=? WHERE id=?",
                    (now, state["proposal_id"]),
                )
    except Exception:
        shutil.rmtree(_sample_folder(state), ignore_errors=True)
        raise
    return _public(*_get_job(job_id))


def confirm_pilot_and_batch(job_id: int) -> dict:
    """Human (or Agent on human's confirmation) approves the 1-sample SAM3 pilot -> unlock full batch annotation."""
    with _job_lock(job_id):
        job, state = _get_job(job_id)
        if state.get("run_id") or job["status"] in _FINISHED:
            raise MaskFlowError("当前任务已进入训练或已结束", 409)
        state["pilot_confirmed"] = True
        _save(job, state, "queued", "试标已确认，正在批量标注全部样图")
        return _public(job, state)


def refine_pilot_prompts(job_id: int, updated_prompts: dict) -> dict:
    """Agent refines SAM3 English prompts after inspecting the pilot preview (bounded to MAX_PILOT_RETRIES=2)."""
    with _job_lock(job_id):
        job, state = _get_job(job_id)
        if state.get("run_id") or job["status"] in _FINISHED:
            raise MaskFlowError("训练已启动或结束，无法改写试标词", 409)
        retries = int(state.get("pilot_retry_count") or 0)
        if retries >= _MAX_PILOT_RETRIES:
            raise MaskFlowError(
                f"已达到试标改词上限（{_MAX_PILOT_RETRIES} 轮），纯文本提示已达精度上限，请直接打开 MaskFlow 使用左/右键点选精标。",
                409,
            )
        if not isinstance(updated_prompts, dict) or not updated_prompts:
            raise ValueError("updated_prompts 需为非空字典，例如 {'白色接插件': 'small white PCB socket'}")
        new_labels = dict(state["labels"])
        for k, v in updated_prompts.items():
            nk, nv = str(k).strip(), str(v).strip()
            if nk and nv:
                new_labels[nk] = nv[:100]
        state["labels"] = new_labels
        state["labels_set"] = False
        state["pilot_retry_count"] = retries + 1
        state["pilot_confirmed"] = False
        pilot_fid = state.get("pilot_file_id")
        if pilot_fid is not None:
            state["attempted"] = [fid for fid in state.get("attempted", []) if fid != pilot_fid]
            if state.get("project_id"):
                try:
                    _client(state).json("POST", "/api/annotations/clear", json={
                        "projectId": state["project_id"],
                        "fileIds": [pilot_fid],
                        "mode": "all",
                    })
                except Exception:
                    pass
        state.pop("batch", None)
        _save(job, state, "queued", f"第 {retries + 1} 轮改写提示词，正在重跑单张试标")
        return _public(job, state)


@contextmanager
def _job_lock(job_id):
    lock = _JOB_LOCKS.setdefault(job_id, threading.Lock())
    if not lock.acquire(blocking=False):
        raise MaskFlowError("任务正在同步，请稍后重试", 409)
    try:
        yield
    finally:
        lock.release()


def add_samples(job_id, uploads):
    with _job_lock(job_id):
        job, state = _get_job(job_id)
        if state.get("run_id") or state.get("starting") or job["status"] not in _ADD_SAMPLE_PHASES:
            raise MaskFlowError("此阶段无法补传样图", 409)
        _stage_samples(state, uploads)
        state.pop("readiness", None)
        _save(job, state, "queued", "等待上传补充样图")
        return _public(job, state)


def retry_job(job_id):
    with _job_lock(job_id):
        job, state = _get_job(job_id)
        if job["status"] not in ("failed", "cancelled"):
            raise MaskFlowError("当前任务无需重试", 409)
        # Advance to a new run name only after the remote run has actually ended.
        if state.get("run_id"):
            client = _client(state)
            run = client.json("GET", f"/api/trainings/{quote(state['run_id'], safe='')}")["training"]
            if run["status"] in ("failed", "cancelled"):
                state["attempt"] = state.get("attempt", 1) + 1
                for key in ("run_id", "starting", "artifact_names", "epoch", "epochs", "metrics"):
                    state.pop(key, None)
        _save(job, state, "queued", "等待重新同步")
        return _public(job, state)


def _project(client, job, state):
    if not state.get("project_id"):
        projects = client.json("GET", "/api/projects")["projects"]
        project = next((item for item in projects if item["name"] == state["project_name"]), None)
        if not project:
            project = client.json("POST", "/api/projects", json={
                "name": state["project_name"], "dataType": state["mode"], "split": _SPLIT,
            })["project"]
        state["project_id"] = project["id"]
        _save(job, state, "uploading", "准备项目标签")
    route = f"/api/projects/{quote(state['project_id'], safe='')}"
    if not state.get("labels_set"):
        client.json("PUT", f"{route}/labels", json={"labels": list(state["labels"])})
        client.json("PUT", f"{route}/label-prompts", json={"prompts": state["labels"]})
        state["labels_set"] = True
        _save(job, state, "uploading", "项目标签已设置")
    return route


def _sync_samples(client, job, state):
    project_id = state["project_id"]
    files = client.json("GET", "/api/files", params={"projectId": project_id})["files"]
    existing = {item["name"] for item in files}
    missing = [path for path in _samples(state) if path.name not in existing]
    if missing:
        _save(job, state, "uploading", f"还有 {len(missing)} 张样图待上传")
        for path in missing[:8]:
            with path.open("rb") as handle:
                result = client.json(
                    "POST", "/api/files/upload", data={"projectId": project_id},
                    files={"files": (path.name, handle, "image/png")},
                )
            files.extend(result["files"])
        if len(missing) > 8:
            return None
    return files


def _batch_tasks(client, project_id):
    return [
        item for item in client.json("GET", "/api/tasks")["tasks"]
        if item.get("projectId") == project_id and item.get("type") == "batch_auto_annotation"
    ]


def _render_pilot_preview(client, job, state, pilot_file: dict) -> tuple[str, int | None]:
    """Fetch pilot annotations from MaskFlow (/api/annotations/file/{id}) and render overlay JPG for Hub + Agent Read."""
    samples = _samples(state)
    local_img = next((p for p in samples if p.name == pilot_file.get("name")), samples[0] if samples else None)
    if not local_img or not local_img.is_file():
        return "", None
    bgr = cv2.imread(str(local_img))
    if bgr is None:
        return "", None
    H, W = bgr.shape[:2]
    scale = min(1.0, 1080.0 / max(1, W))
    vis = cv2.resize(bgr, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr.copy()
    vH, vW = vis.shape[:2]
    box_count = None
    palette = [
        (73, 190, 97),   # green
        (245, 158, 11),  # amber-blue BGR
        (56, 189, 248),  # sky/gold
        (168, 85, 247),  # violet
        (96, 165, 250),  # coral
    ]
    try:
        fid = quote(str(pilot_file["id"]), safe="")
        ann_resp = None
        for route in (f"/api/annotations/file/{fid}", f"/api/files/{fid}/annotations"):
            try:
                ann_resp = client.json("GET", route)
                break
            except Exception:
                continue
        anns = []
        if isinstance(ann_resp, dict):
            nested = ann_resp.get("annotation")
            if isinstance(nested, dict) and isinstance(nested.get("annotations"), list):
                anns = nested["annotations"]
            elif isinstance(ann_resp.get("annotations"), list):
                anns = ann_resp["annotations"]
            elif isinstance(ann_resp.get("items"), list):
                anns = ann_resp["items"]
        box_count = len(anns)
        overlay = vis.copy()
        cls_counts: Counter[str] = Counter()
        for a in anns:
            cid = int(a.get("classId") or 0)
            color = palette[cid % len(palette)]
            lbl = str(a.get("label") or a.get("category") or f"class_{cid}")
            cls_counts[lbl] += 1
            conf = a.get("confidence", a.get("score"))
            seg = a.get("segment")
            if isinstance(seg, list) and len(seg) >= 6:
                pts = []
                for idx in range(0, len(seg) - 1, 2):
                    px, py = float(seg[idx]), float(seg[idx + 1])
                    if px <= 1.05 and py <= 1.05:
                        px, py = px * vW, py * vH
                    else:
                        px, py = px * scale, py * scale
                    pts.append([int(round(px)), int(round(py))])
                if len(pts) >= 3:
                    poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.fillPoly(overlay, [poly], color)
            bb = a.get("bbox") or a.get("box")
            x1 = y1 = x2 = y2 = None
            if isinstance(bb, dict) and all(k in bb for k in ("cx", "cy", "width", "height")):
                cx, cy = float(bb["cx"]) * vW, float(bb["cy"]) * vH
                bw, bh = float(bb["width"]) * vW, float(bb["height"]) * vH
                x1, y1, x2, y2 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0
            elif isinstance(bb, list) and len(bb) == 4:
                bx1, by1, bw_or_x2, bh_or_y2 = [float(v) for v in bb]
                if max(bx1, by1, bw_or_x2, bh_or_y2) <= 1.05:
                    bx1, by1, bw_or_x2, bh_or_y2 = bx1 * vW, by1 * vH, bw_or_x2 * vW, bh_or_y2 * vH
                else:
                    bx1, by1, bw_or_x2, bh_or_y2 = bx1 * scale, by1 * scale, bw_or_x2 * scale, bh_or_y2 * scale
                x1, y1 = bx1, by1
                x2 = bw_or_x2 if bw_or_x2 > x1 else x1 + bw_or_x2
                y2 = bh_or_y2 if bh_or_y2 > y1 else y1 + bh_or_y2
            if x1 is not None:
                ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(vW - 1, int(x2)), min(vH - 1, int(y2))
                cv2.rectangle(vis, (ix1, iy1), (ix2, iy2), color, 2)
                tag = f"C{cid}" + (f" {float(conf):.2f}" if isinstance(conf, (int, float)) else "")
                cv2.putText(vis, tag, (ix1, max(14, iy1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.25, vis, 0.75, 0, vis)
        summary_bar = f"SAM3 Pilot: {box_count} targets"
        cv2.rectangle(vis, (8, 8), (240, 34), (15, 23, 42), -1)
        cv2.putText(vis, summary_bar, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (134, 239, 172), 1, cv2.LINE_AA)
    except Exception:
        pass
    rel = f"previews/PILOT_j{job['id']}_r{state.get('pilot_retry_count', 0)}.jpg"
    out_p = Path(db.STORAGE_DIR) / rel
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return rel, box_count


def _sync_annotations_ecc(client, job, state, files):
    """
    Rigid PCBA Auto-Transfer Engine:
      Uses the Canvas-confirmed golden boxes on Template Sample #1, projects them via
      SIFT+RANSAC+Edge-ECC onto every unannotated sample (auto-skipping missing parts!),
      writes directly to MaskFlow /api/annotations/file/{id}, and approves them!
    """
    from hub.services import inspection_spec as ispec

    tmpl_norm = state.get("template_annotations") or []
    if not tmpl_norm:
        _save(job, state, "failed", "ECC 迁移缺少模板框，请先在画布精标第 1 张")
        return False

    samples = _samples(state)
    if not samples:
        return True
    sample_by_name = {p.name: p for p in samples}
    tmpl_path = samples[0]
    tmpl_bgr = cv2.imread(str(tmpl_path))
    if tmpl_bgr is None:
        _save(job, state, "failed", "无法读取第 1 张模板样图")
        return False
    tH, tW = tmpl_bgr.shape[:2]
    golden_px = [
        {
            "id": b["id"],
            "label": b["label"],
            "bbox": [b["bbox_norm"][0] * tW, b["bbox_norm"][1] * tH, b["bbox_norm"][2] * tW, b["bbox_norm"][3] * tH],
        }
        for b in tmpl_norm
    ]
    label_names = list(state["labels"].keys())
    label_to_id = {lbl: i for i, lbl in enumerate(label_names)}

    attempted = set(state.get("attempted", []))
    todo = [f for f in files if f["id"] not in attempted and f.get("status", "unannotated") == "unannotated"]
    if not todo:
        return True

    _save(job, state, "annotating", f"正在用 SIFT+RANSAC+ECC 将画布精标框迁移至 {len(todo)} 张样图...")
    transferred = 0
    skipped_missing_total = 0
    preview_tgt = None
    preview_boxes = None

    for item in todo:
        fid = item["id"]
        local_p = sample_by_name.get(item.get("name"))
        if not local_p or not local_p.is_file():
            continue
        tgt_bgr = cv2.imread(str(local_p))
        if tgt_bgr is None:
            continue
        H, W = tgt_bgr.shape[:2]
        if local_p.name == tmpl_path.name:
            kept = [{**b, "bbox": [int(round(v)) for v in b["bbox"]], "presence_sim": 1.0} for b in golden_px]
            skipped = []
        else:
            M, _st = ispec.align_rigid_board(tmpl_bgr, tgt_bgr)
            kept, skipped = ispec.project_boxes_with_presence_check(tmpl_bgr, tgt_bgr, golden_px, M)
            if preview_tgt is None and kept:
                preview_tgt = tgt_bgr
                preview_boxes = kept
        skipped_missing_total += len(skipped)
        anns = []
        for k, b in enumerate(kept):
            x1, y1, x2, y2 = b["bbox"]
            cid = label_to_id.get(b["label"], 0)
            anns.append({
                "id": f"ecc_{fid}_{k}",
                "classId": cid,
                "label": b["label"],
                "bbox": {
                    "cx": round(((x1 + x2) / 2.0) / float(W), 6),
                    "cy": round(((y1 + y2) / 2.0) / float(H), 6),
                    "width": round((x2 - x1) / float(W), 6),
                    "height": round((y2 - y1) / float(H), 6),
                },
                "segment": None,
                "confidence": 1.0,
                "confirmed": True,
            })
        client.json("PUT", f"/api/annotations/file/{fid}", json={"fileId": fid, "width": W, "height": H, "annotations": anns})
        try:
            client.json("POST", f"/api/annotations/file/{fid}/approve", json={"comment": "Vision Hub ECC 刚体对齐迁移"})
        except Exception:
            pass
        item["status"] = "confirmed"
        attempted.add(fid)
        transferred += 1

    # Render side-by-side ECC transfer preview (Template #1 vs Projected Sample #2)
    try:
        vis_l = tmpl_bgr.copy()
        for b in golden_px:
            x1, y1, x2, y2 = [int(round(v)) for v in b["bbox"]]
            cv2.rectangle(vis_l, (x1, y1), (x2, y2), (73, 210, 97), 3)
        if preview_tgt is not None and preview_boxes is not None:
            vis_r = preview_tgt.copy()
            for b in preview_boxes:
                x1, y1, x2, y2 = b["bbox"]
                cv2.rectangle(vis_r, (x1, y1), (x2, y2), (56, 189, 248), 3)
            vis_r = cv2.resize(vis_r, (vis_l.shape[1], vis_l.shape[0]))
            combo = np.hstack([vis_l, vis_r])
        else:
            combo = vis_l
        sc = min(1.0, 1080.0 / float(max(1, combo.shape[1])))
        if sc < 1.0:
            combo = cv2.resize(combo, (int(combo.shape[1] * sc), int(combo.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        rel = f"previews/PILOT_j{job['id']}_ecc.jpg"
        out_p = Path(db.STORAGE_DIR) / rel
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), combo, [cv2.IMWRITE_JPEG_QUALITY, 86])
        state["pilot_preview_rel"] = rel
        state["pilot_box_count"] = len(golden_px)
    except Exception:
        pass

    state["attempted"] = sorted(attempted)
    # Anti-shortcut: synthesize ~20% missing-part negative training boards (2-5 images) so YOLO learns actual component pixels!
    synth_neg_count = 0
    if not state.get("ecc_neg_injected") and transferred >= 4 and len(golden_px) >= 2:
        n_neg = max(2, min(5, round(transferred * 0.20)))
        for ni in range(n_neg):
            src_p = samples[min(ni, len(samples) - 1)]
            src_bgr = cv2.imread(str(src_p))
            if src_bgr is None:
                continue
            sH, sW = src_bgr.shape[:2]
            if src_p.name == tmpl_path.name:
                src_kept = [{**b, "bbox": [int(round(v)) for v in b["bbox"]]} for b in golden_px]
            else:
                M_n, _ = ispec.align_rigid_board(tmpl_bgr, src_bgr)
                src_kept, _ = ispec.project_boxes_with_presence_check(tmpl_bgr, src_bgr, golden_px, M_n)
            aug_bgr, rem_boxes = ispec.synthesize_missing_part_sample(src_bgr, src_kept, seed=job["id"] * 100 + ni)
            ok_e, png_e = cv2.imencode(".png", aug_bgr)
            if not ok_e:
                continue
            try:
                up = client.json(
                    "POST", "/api/files/upload",
                    data={"projectId": state["project_id"]},
                    files={"files": (f"neg_miss_{ni+1}_{src_p.name}", io.BytesIO(png_e.tobytes()), "image/png")},
                )
                nfid = up["files"][0]["id"]
                n_anns = [{
                    "id": f"ecc_neg_{nfid}_{k}",
                    "classId": label_to_id.get(b["label"], 0),
                    "label": b["label"],
                    "bbox": {
                        "cx": round(((b["bbox"][0] + b["bbox"][2]) / 2.0) / float(sW), 6),
                        "cy": round(((b["bbox"][1] + b["bbox"][3]) / 2.0) / float(sH), 6),
                        "width": round((b["bbox"][2] - b["bbox"][0]) / float(sW), 6),
                        "height": round((b["bbox"][3] - b["bbox"][1]) / float(sH), 6),
                    },
                    "segment": None, "confidence": 1.0, "confirmed": True,
                } for k, b in enumerate(rem_boxes)]
                client.json("PUT", f"/api/annotations/file/{nfid}", json={"fileId": nfid, "width": sW, "height": sH, "annotations": n_anns})
                try:
                    client.json("POST", f"/api/annotations/file/{nfid}/approve", json={"comment": "合成缺件反捷径负样本"})
                except Exception:
                    pass
                state["attempted"].append(nfid)
                synth_neg_count += 1
            except Exception:
                continue
        state["ecc_neg_injected"] = True
        state["attempted"] = sorted(set(state["attempted"]))

    state["ecc_stats"] = {
        "transferred_images": transferred,
        "skipped_missing_boxes": skipped_missing_total,
        "synthetic_missing_negatives": synth_neg_count,
        "template_boxes": len(golden_px),
    }
    _save(job, state, "preparing", f"ECC 刚体迁移完成（{transferred} 张已标定 + {synth_neg_count} 张防捷径缺件负样本，跳过 {skipped_missing_total} 空位），正在校验训练数据")
    return True


def _sync_annotations(client, job, state, files):
    if state.get("annotation_engine") == "ecc_transfer":
        return _sync_annotations_ecc(client, job, state, files)
    batch = state.get("batch")
    is_pilot_mode = bool(state.get("pilot_first")) and not bool(state.get("pilot_confirmed"))
    if not batch:
        attempted = set(state.get("attempted", []))
        if is_pilot_mode:
            pilot_fid = state.get("pilot_file_id")
            pilot_file = next((f for f in files if f["id"] == pilot_fid), files[0] if files else None)
            if not pilot_file:
                return True
            state["pilot_file_id"] = pilot_file["id"]
            if pilot_file["id"] in attempted and job["status"] == "pilot_ready":
                return False
            if pilot_file["id"] in attempted and pilot_file.get("status") != "unannotated":
                # Already ran pilot; pause here until human confirms or refines
                _save(job, state, "pilot_ready", "第 1 张试标就绪，请核对右侧效果后确认批量标注，或对话让 AI 调整提示词")
                return False
            ids = [pilot_file["id"]]
        else:
            ids = [item["id"] for item in files if item["id"] not in attempted and item.get("status", "unannotated") == "unannotated"]
            if not ids:
                return True
        if client.json("GET", "/api/segment/status").get("modelExists") is False:
            _save(job, state, "needs_weights", "等待 SAM 3 权重 sam3.pt，也可打开 MaskFlow 手工标注")
            return False
        past = _batch_tasks(client, state["project_id"])
        if any(item["status"] in _ACTIVE_TASK for item in past):
            _save(job, state, "pilot_annotating" if is_pilot_mode else "annotating", "等待 MaskFlow 中已有的标注任务")
            return False
        batch = {"files": ids, "prior_tasks": [item["id"] for item in past], "is_pilot": is_pilot_mode}
        state["batch"] = batch
        state.pop("readiness", None)
        _save(job, state, "pilot_annotating" if is_pilot_mode else "annotating", "正在用第 1 张代表图执行 SAM 3 试标" if is_pilot_mode else "正在提交 SAM 3 批量标注")

    if batch.get("id"):
        task = client.json("GET", f"/api/tasks/{quote(batch['id'], safe='')}")["task"]
    else:
        # A request may have reached MaskFlow before Hub received the response.
        past = _batch_tasks(client, state["project_id"])
        task = next((item for item in past if item["id"] not in batch["prior_tasks"]), None)
        if not task:
            task = client.json("POST", "/api/annotations/batch", json={
                "projectId": state["project_id"], "mode": "concepts", "fileIds": batch["files"],
            })["task"]
        batch["id"] = task["id"]
    result = task.get("result") or {}
    state["annotation_progress"] = {key: result.get(key, 0) for key in ("processed", "total", "noTargets")}
    if task["status"] in _ACTIVE_TASK:
        _save(job, state, "pilot_annotating" if batch.get("is_pilot") else "annotating", "SAM 3 试标中..." if batch.get("is_pilot") else "SAM 3 正在批量标注")
        return False

    state.pop("batch")
    if task["status"] != "completed" and (result.get("failed") or not result.get("noTargets")):
        _save(job, state, "failed", task.get("errorMessage") or "批量标注任务未完成")
        return False
    state["attempted"] = sorted(set(state.get("attempted", [])) | set(batch["files"]))
    if batch.get("is_pilot"):
        pilot_file = next((f for f in files if f["id"] == batch["files"][0]), {"id": batch["files"][0]})
        prev_rel, bcnt = _render_pilot_preview(client, job, state, pilot_file)
        if prev_rel:
            state["pilot_preview_rel"] = prev_rel
        state["pilot_box_count"] = bcnt
        no_t = int(result.get("noTargets") or 0)
        msg = (
            "第 1 张试标未检出目标，建议在左侧告诉 AI 调整描述词或直接进 MaskFlow 点选"
            if no_t > 0
            else f"第 1 张试标完成{f'（检出 {bcnt} 框）' if bcnt is not None else ''}，请确认后批量应用或让 AI 调词"
        )
        _save(job, state, "pilot_ready", msg)
        return False
    _save(job, state, "needs_review", "批量标注完成，请复核")
    return False


def _training_request(job, state):
    epochs = int(state.get("train_epochs", 50))
    if state.get("train_epochs_auto") and len(_samples(state)) < 50:
        epochs = max(epochs, 80)
    return {
        "baseWeight": _BASE_WEIGHTS[state["mode"]],
        "epochs": epochs,
        "imageSize": state.get("image_size", 640),
        "confirmedOnly": True,
        "split": _SPLIT,
        "name": f"Vision Hub #{job['id']} · {state.get('attempt', 1)}",
    }


def _weight_available(client, job, state, name):
    weights = client.json("GET", "/api/training/weights")
    if not weights["available"]:
        _save(job, state, "preparing", weights.get("error") or "等待 MaskFlow 训练服务")
        return False
    if any(weight["name"] == name for weight in weights["weights"]):
        return True
    official = next((entry for entry in weights.get("catalog", []) if entry["name"] == name), None)
    if not official or not weights.get("canManage") or not weights.get("writable"):
        _save(job, state, "preparing", f"请在 MaskFlow 安装基础权重 {name}")
        return False
    download = official.get("download")
    if download and download.get("error"):
        _save(job, state, "failed", f"基础权重下载失败：{download['error']}")
        return False
    if not download:
        client.json("POST", f"/api/training/weights/{quote(name, safe='')}/download")
    _save(job, state, "preparing", f"正在下载基础权重 {name}")
    return False


def _infer_expected_counts_from_dataset_zip(dataset_bytes: bytes, label_names: list[str]) -> dict[str, int] | None:
    """Compute per-class median instance count across confirmed YOLO label files in dataset.zip."""
    if not dataset_bytes or not label_names:
        return None
    try:
        per_class_counts: dict[str, list[int]] = {lbl: [] for lbl in label_names}
        with zipfile.ZipFile(io.BytesIO(dataset_bytes), "r") as zf:
            txt_names = [
                n for n in zf.namelist()
                if n.endswith(".txt") and "/labels/" in f"/{n}" and not n.endswith("classes.txt")
            ]
            if not txt_names:
                return None
            for fn in txt_names:
                c = Counter()
                for line in zf.read(fn).decode("utf-8", errors="ignore").splitlines():
                    parts = line.strip().split()
                    if not parts:
                        continue
                    try:
                        cid = int(parts[0])
                        if 0 <= cid < len(label_names):
                            c[label_names[cid]] += 1
                    except ValueError:
                        continue
                for lbl in label_names:
                    per_class_counts[lbl].append(c[lbl])
        out = {}
        for lbl, vals in per_class_counts.items():
            med = int(round(statistics.median(vals))) if vals else 0
            out[lbl] = max(0, med)
        return out if any(v > 0 for v in out.values()) else None
    except Exception:
        return None


def _auto_package_completed_job(client, job, state):
    """
    Close the last mile automatically when MaskFlow finishes training:
      1. Pull best.onnx (and dataset.zip to infer expected_counts for component labels)
      2. Inspect ONNX tensors + build v2 draft .zip pack + Dry-Run verify
      3. Run ONNX 3-way Guard Matrix (good ref + dark -14% + synthetic missing-part redline)
      4. Link/update Proposal to status='pending' so Inbox lights up for 1-click Canary approval!
    """
    if state.get("auto_pack"):
        return
    arts = _artifacts(state, "completed")
    if "onnx" not in arts:
        return
    try:
        with client.request("GET", f"/api/trainings/{quote(state['run_id'], safe='')}/{arts['onnx']}") as resp:
            onnx_bytes = resp.content
    except Exception as exc:
        _LOG.info("Auto-pack skipped for job %s (cannot fetch onnx): %s", job["id"], exc)
        return
    if not onnx_bytes or len(onnx_bytes) < 32:
        return

    meta = inspect_onnx_bytes(onnx_bytes)
    if not meta.get("ok"):
        state["auto_pack"] = {"ok": False, "error": meta.get("error", "ONNX 干跑失败")}
        return

    label_names = list(state["labels"].keys())
    spec = state.get("inspection_spec") or {}
    judgement_mode = spec.get("judgement_mode") or infer_judgement_mode(label_names)
    board_crop_mode = state.get("board_crop_mode") or spec.get("board_crop_mode") or "none"
    tmpl_norm = state.get("template_annotations") or []
    canonical_slots = [
        {
            "id": b.get("id") or f"slot_{idx + 1}",
            "expected_class": b["label"],
            "bbox_norm": b["bbox_norm"],
        }
        for idx, b in enumerate(tmpl_norm)
        if isinstance(b.get("bbox_norm"), list) and len(b["bbox_norm"]) == 4
    ]
    if judgement_mode == "slot_check" and not canonical_slots:
        judgement_mode = "counting"

    expected_counts = None
    if judgement_mode in ("counting", "state_check") and "dataset" in arts:
        try:
            with client.request("GET", f"/api/trainings/{quote(state['run_id'], safe='')}/{arts['dataset']}") as dr:
                expected_counts = _infer_expected_counts_from_dataset_zip(dr.content, label_names)
        except Exception:
            expected_counts = None
    if expected_counts is None and tmpl_norm and judgement_mode in ("counting", "slot_check", "state_check"):
        c_tmpl = Counter(b["label"] for b in tmpl_norm)
        expected_counts = {lbl: int(c_tmpl[lbl]) for lbl in label_names if c_tmpl[lbl] > 0}

    samples = _samples(state)
    ref_path = str(samples[0]) if samples else ""
    ref_bgr = cv2.imread(ref_path) if ref_path else None
    if ref_bgr is None:
        ref_bgr = np.full((420, 640, 3), 24, dtype=np.uint8)
    else:
        h, w = ref_bgr.shape[:2]
        if w > 720:
            ref_bgr = cv2.resize(ref_bgr, (720, max(1, int(h * 720 / w))), interpolation=cv2.INTER_AREA)

    protocol = _PROTOCOLS.get(state["mode"], meta.get("protocol", "yolo_det"))
    onnx_spec = {
        "protocol": protocol,
        "input_name": meta["input_name"],
        "input_shape": meta["input_shape"],
        "input_h": meta["input_hw"][0],
        "input_w": meta["input_hw"][1],
        "layout": meta["layout"],
        "channels": meta["channels"],
        "outputs": meta["outputs"],
        "dry_run_ms": meta["dry_run_ms"],
        "class_names": label_names,
        "letterbox": protocol in ("yolo_det", "yolo_seg"),
    }
    params = {
        "scene_type": "surface_defect",
        "mode": "onnx",
        "onnx_protocol": protocol,
        "anomaly_score_thresh": 0.40,
        "conf_thresh": 0.40,
        "diff_thresh": 34,
        "min_defect_area": 65,
        "labels": label_names,
        "judgement_mode": judgement_mode,
        "board_crop_mode": board_crop_mode,
    }
    if expected_counts is not None and judgement_mode != "defect":
        params["expected_counts"] = expected_counts
    if canonical_slots and judgement_mode == "slot_check":
        params["canonical_slots"] = canonical_slots

    model_code = job["model_code"]
    draft_zip_path = os.path.join(db.STORAGE_DIR, "packs", f"DRAFT_{model_code}_mf{job['id']}_{int(time.time())}.zip")
    tmpl_data = {
        "scene_type": "surface_defect",
        "input_mode": "single_frame",
        "params": params,
        "ref_bgr": ref_bgr,
        "roi_zones": [],
        "onnx_bytes": onnx_bytes,
        "onnx_spec": onnx_spec,
        "preview_bgr": ref_bgr,
    }
    pm.build_algorithm_pack_zip(model_code, "DRAFT", tmpl_data, draft_zip_path, notes=f"MaskFlow 自动训练成包 (#{job['id']})")
    loaded = pm.load_algorithm_pack_zip(draft_zip_path, verify_dry_run=True)

    # If counting mode had no dataset.zip counts yet, bootstrap expected_counts from baseline ONNX inference on good ref!
    if judgement_mode == "counting" and expected_counts is None and loaded.get("onnx_runner") is not None:
        base_out = loaded["onnx_runner"].infer(ref_bgr, params)
        det_c = Counter(item["region"] for item in (base_out.get("defects") or []))
        if det_c:
            expected_counts = {lbl: int(det_c.get(lbl, 0)) for lbl in label_names}
            params["expected_counts"] = expected_counts
            tmpl_data["params"] = params
            pm.build_algorithm_pack_zip(model_code, "DRAFT", tmpl_data, draft_zip_path, notes=f"MaskFlow 自动训练成包 (#{job['id']})")
            loaded = pm.load_algorithm_pack_zip(draft_zip_path, verify_dry_run=True)

    ts = int(time.time() * 1000)

    def _save_ov(tag, bgr):
        rel = f"results/GUARD_{model_code}_mf{job['id']}_{tag}_{ts}.jpg"
        cv2.imwrite(os.path.join(db.STORAGE_DIR, rel), bgr, [cv2.IMWRITE_JPEG_QUALITY, 84])
        return rel

    matrix = get_scene("surface_defect").run_guard_scenarios(loaded, loaded, ref_path, save_ov_fn=_save_ov)
    # mAP50 Convergence Gate: block unconverged models from showing green guard_passed!
    metrics_dict = state.get("metrics") or {}
    map50 = metrics_dict.get("mAP50")
    convergence_warning = ""
    if isinstance(map50, (int, float)) and float(map50) < 0.55:
        convergence_warning = f"验证集 mAP50={float(map50):.3f} 低于 0.55 门禁，模型尚未收敛，建议补充不同板件样图或提高训练轮数。"
        matrix.append({
            "key": "map50_gate", "group": "收敛门禁", "label": "验证集 mAP50 >= 0.55",
            "expected": ">= 0.55", "before": "-", "actual": f"{float(map50):.3f}",
            "ng_count": 1, "checked_steps": 1, "angle_deg": 0.0, "ecc": 1.0, "total_ms": 0.0,
            "passed": False, "critical": True, "overview_rel": "",
        })
    guard_ok = all(c["passed"] for c in matrix if c.get("critical", True))
    ov_rel = matrix[0]["overview_rel"] if matrix else ""
    now = db.now_str()

    # Upsert linked Proposal -> status='pending' (ready for 1-click Canary approval!)
    pid = state.get("proposal_id") or job.get("proposal_id")
    mode_desc = {
        "slot_check": f"槽位防错插+漏装 ({len(canonical_slots)} 槽位)",
        "counting": f"部件计数 {json.dumps(expected_counts, ensure_ascii=False)}",
        "state_check": "状态分类防反插/浮高",
        "defect": "瑕疵检出即 NG",
    }.get(judgement_mode, judgement_mode)
    diag = (
        f"MaskFlow 深度学习模型训练完成（{protocol} · 干跑 {meta['dry_run_ms']}ms），"
        f"已按检验规程绑定「{mode_desc}」，守护验证 {'全部通过' if guard_ok else '存在告警请核对'}。"
        + (f" {convergence_warning}" if convergence_warning else "")
    )
    after_clean = {
        "anomaly_score_thresh": params["anomaly_score_thresh"],
        "judgement_mode": judgement_mode,
        "expected_counts": expected_counts,
        "canonical_slots": canonical_slots,
        "board_crop_mode": board_crop_mode,
        "labels": label_names,
        "onnx_protocol": protocol,
    }
    session_id = ""
    with closing(db.get_conn()) as conn, conn:
        if pid:
            row = conn.execute("SELECT session_id, timeline_json FROM ai_proposals WHERE id=?", (int(pid),)).fetchone()
            if row:
                session_id = row["session_id"] or ""
                tl = json.loads(row["timeline_json"] or "[]")
                tl.append({"key": f"mf_pack_{job['id']}", "label": "ONNX 自动回流成包与守护验收", "status": "done" if guard_ok else "error", "detail": diag[:90]})
                conn.execute(
                    """UPDATE ai_proposals
                       SET scene_type='surface_defect', proposal_kind='new_scene', draft_zip_path=?,
                           diagnosis=?, after_params_json=?, matrix_json=?, timeline_json=?,
                           guard_passed=?, overview_rel=?, status='pending', updated_at=?
                       WHERE id=?""",
                    (
                        draft_zip_path, diag, json.dumps(after_clean, ensure_ascii=False),
                        json.dumps(matrix, ensure_ascii=False), json.dumps(tl, ensure_ascii=False),
                        1 if guard_ok else 0, ov_rel, now, int(pid),
                    ),
                )
        if not pid:
            from hub import quality_agent
            sess = quality_agent.create_session(title=f"[ONNX] {model_code} 自动训练成包", kernel="claude_code")
            session_id = sess["id"]
            tl = [{"key": f"mf_pack_{job['id']}", "label": "MaskFlow 自动训练与成包", "status": "done" if guard_ok else "error", "detail": diag[:90]}]
            cur = conn.execute(
                """INSERT INTO ai_proposals
                   (model_code, base_pack_id, base_version, scene_type, proposal_kind, trigger_source,
                    title, diagnosis, input_intent, media_path, draft_zip_path, plugin_code,
                    after_params_json, matrix_json, timeline_json, guard_passed, overview_rel,
                    session_id, status, created_at, updated_at)
                   VALUES (?,0,'NEW','surface_defect','new_scene','maskflow_auto',?,?,?,?,?,'',?,?,?,?,?,?,?,'pending',?,?)""",
                (
                    model_code, f"{model_code} ONNX 深度学习方案 (#{job['id']})", diag,
                    "、".join(label_names), ref_path, draft_zip_path,
                    json.dumps(after_clean, ensure_ascii=False), json.dumps(matrix, ensure_ascii=False),
                    json.dumps(tl, ensure_ascii=False), 1 if guard_ok else 0, ov_rel,
                    session_id, now, now,
                ),
            )
            pid = cur.lastrowid
            state["proposal_id"] = pid
            conn.execute("UPDATE training_jobs SET proposal_id=?, onnx_path=? WHERE id=?", (pid, draft_zip_path, job["id"]))
        else:
            conn.execute("UPDATE training_jobs SET onnx_path=? WHERE id=?", (draft_zip_path, job["id"]))

    if session_id:
        try:
            from hub import quality_agent
            ok_cnt = sum(1 for c in matrix if c["passed"])
            quality_agent._save_message(
                session_id=session_id,
                role="assistant",
                content=(
                    f"### ONNX 模型已自动打包就绪（提案 #{pid} · {model_code}）\n\n"
                    f"- **模型协议**：`{protocol}`（干跑耗时 `{meta['dry_run_ms']}ms`，类别：`{'、'.join(label_names)}`）\n"
                    f"- **判定模式**：{f'部件计数 `{json.dumps(expected_counts, ensure_ascii=False)}`' if expected_counts else '瑕疵检出即 NG'}\n"
                    f"- **守护验收**：**{ok_cnt}/{len(matrix)} 项通过**，请在右侧核对实测框图与计数后点击「批准生成 V1.0」灰度上线。"
                ),
                actions=[{"label": f"审阅 ONNX 提案 #{pid}", "kind": "open_proposal", "proposal_id": pid}],
                meta={"kernel_label": "MaskFlow Auto-Pack", "proposal_id": pid},
            )
        except Exception:
            pass

    state["auto_pack"] = {
        "ok": True,
        "proposal_id": pid,
        "draft_zip_path": draft_zip_path,
        "protocol": protocol,
        "judgement_mode": judgement_mode,
        "expected_counts": expected_counts,
        "guard_passed": guard_ok,
        "dry_run_ms": meta["dry_run_ms"],
    }


def _sync_run(client, job, state, run):
    state.update(
        run_id=run["id"], epoch=run.get("epoch", 0), epochs=run.get("epochs", 0),
        artifact_names=[item["name"] for item in run.get("artifacts", [])],
        metrics=run.get("headline") or {},
    )
    status = run["status"]
    phases = {"queued": "等待训练资源", "preparing": "生成并冻结训练数据集", "training": "YOLO 正在训练",
              "evaluating": "正在评估验证集和测试集", "exporting": "正在导出 ONNX",
              "completed": "训练完成", "cancelled": "训练已取消", "failed": "训练失败"}
    if status == "completed" and not state.get("auto_pack"):
        _save(job, state, "packaging", "训练完成，正在自动拉取 ONNX 成包并跑守护验证...")
        _auto_package_completed_job(client, job, state)
        ap = state.get("auto_pack") or {}
        done_msg = f"已自动成包并推送提案 #{ap['proposal_id']} 待审批" if ap.get("ok") else (ap.get("error") or "训练完成")
        _save(job, state, "completed", done_msg)
        return
    _save(job, state, status if status in _FINISHED else "training", run.get("error") or phases.get(status, status))


def _advance(client, job, state):
    if state.get("run_id"):
        _sync_run(client, job, state, client.json("GET", f"/api/trainings/{quote(state['run_id'], safe='')}")["training"])
        return
    route = _project(client, job, state)
    request = _training_request(job, state)
    if state.get("starting"):
        existing = client.json("GET", f"{route}/trainings")["trainings"]
        found = next((run for run in existing if run.get("name") == request["name"]), None)
        if found:
            _sync_run(client, job, state, found)
            return
    files = _sync_samples(client, job, state)
    if files is None or not _sync_annotations(client, job, state, files):
        return
    state["review_count"] = sum(item.get("status") == "pending" or item.get("reviewStatus") == "rejected" for item in files)
    state["unannotated_count"] = sum(item.get("status") == "unannotated" for item in files)
    if state["review_count"]:
        state.pop("readiness", None)
        _save(job, state, "needs_review", f"请在 MaskFlow 复核 {state['review_count']} 张样图")
        return
    readiness = client.json("POST", f"{route}/trainings/check", json=request)["readiness"]
    state["readiness"] = readiness
    if not readiness["ok"] or readiness.get("test") == 0:
        detail = "独立测试集为空，请补充不同板件或批次的样图。" if readiness["ok"] else "请按数据检查结果补采样图或完善标注。"
        state.pop("starting", None)
        _save(job, state, "needs_samples", detail)
        return
    if not _weight_available(client, job, state, request["baseWeight"]):
        return
    state["starting"] = True
    _save(job, state, "preparing", "数据检查通过，正在提交训练")
    _sync_run(client, job, state, client.json("POST", f"{route}/trainings", json=request)["training"])


def advance_jobs():
    for row, _ in _db_jobs(" WHERE j.status NOT IN ('completed', 'failed', 'cancelled') ORDER BY j.id"):
        try:
            with _job_lock(row["id"]):
                job, state = _get_job(row["id"])
                if job["status"] in _FINISHED:
                    continue
                try:
                    _advance(_client(state), job, state)
                except MaskFlowError as exc:
                    status = job["status"] if exc.status == 429 or exc.status >= 500 else "failed"
                    _save(job, state, status, str(exc))
                except (KeyError, TypeError, ValueError, OSError):
                    _LOG.exception("MaskFlow job %s could not be advanced", job["id"])
                    _save(job, state, "failed", "训练任务同步失败，请检查 MaskFlow 接口与素材")
        except MaskFlowError:
            continue


def _artifacts(state, status):
    paths = {}
    names = state.get("artifact_names") or []
    if "dataset.zip" in names:
        paths["dataset"] = "artifacts/dataset.zip"
    for name in ("train/weights/best.onnx", "best.onnx"):
        if name in names:
            paths["onnx"] = f"artifacts/{name}"
            break
    if status == "completed" and names:
        paths["bundle"] = "bundle"
    return paths


def download_artifact(job_id, kind):
    job, state = _get_job(job_id)
    path = _artifacts(state, job["status"]).get(kind)
    if not path:
        raise MaskFlowError("这个训练文件尚未生成", 404)
    return _client(state).request("GET", f"/api/trainings/{quote(state['run_id'], safe='')}/{path}", stream=True)
