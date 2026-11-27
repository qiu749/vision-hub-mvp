"""
VLM Pre-Annotation & Dataset Export Service (YOLO / COCO).
Default kernel: Anthropic Claude Code SDK (Read image -> structured normalized 0-1000 JSON boxes)
with strict coordinate clamping [0, W/H], OpenCV edge refinement, and deterministic OpenCV fallback
when offline or on VLM timeout/error.
"""
import os
import re
import json
import asyncio
import cv2
import numpy as np

from hub import db
from hub import agent_runner
from core.scenes.terminal_wiring import auto_propose_terminal_slots, _classify_wire_color_bgr, _load_single_frame

try:
    from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions, AssistantMessage, TextBlock, ResultMessage
    HAS_CLAUDE_SDK = True
except Exception:
    HAS_CLAUDE_SDK = False


def _fallback_surface_zones(bgr: np.ndarray) -> list[dict]:
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((7, 7), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_a = 0
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        a = bw * bh
        if a > best_a and a > H * W * 0.08 and a < H * W * 0.96:
            best_a = a
            best = [x, y, x + bw, y + bh]
    if not best:
        best = [int(W * 0.08), int(H * 0.08), int(W * 0.92), int(H * 0.92)]
    return [{"id": "zone_1", "label": "主检外观区", "bbox": best, "expected_color": "", "check_color": False}]


def _clamp_boxes(raw_boxes: list[dict], W: int, H: int, bgr: np.ndarray, scene_type: str) -> list[dict]:
    """Strict schema & [0, W/H] pixel boundary clamping so VLM hallucinations can never crash downstream."""
    out = []
    for idx, b in enumerate(raw_boxes or [], start=1):
        bb = b.get("bbox_norm") or b.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        vals = [float(v) for v in bb]
        # Auto-detect normalized 0..1000 vs pixel coordinates
        if max(vals) <= 1.05:
            x1, y1, x2, y2 = vals[0] * W, vals[1] * H, vals[2] * W, vals[3] * H
        elif b.get("bbox_norm") is not None or (max(vals) <= 1000 and (W > 1000 or H > 1000)):
            x1, y1, x2, y2 = vals[0] * W / 1000.0, vals[1] * H / 1000.0, vals[2] * W / 1000.0, vals[3] * H / 1000.0
        else:
            x1, y1, x2, y2 = vals
        x1, x2 = sorted([int(round(x1)), int(round(x2))])
        y1, y2 = sorted([int(round(y1)), int(round(y2))])
        x1, y1 = max(0, min(W - 4, x1)), max(0, min(H - 4, y1))
        x2, y2 = max(x1 + 8, min(W, x2)), max(y1 + 8, min(H, y2))
        if (x2 - x1) * (y2 - y1) < 80:
            continue

        exp_color = str(b.get("expected_color") or b.get("color") or "").strip()
        if scene_type == "terminal_wiring" and not exp_color:
            exp_color, _ = _classify_wire_color_bgr(bgr[y1:y2, x1:x2])

        lbl = str(b.get("label") or "").strip()
        if not lbl:
            lbl = f"Slot {idx} ({exp_color}线)" if scene_type == "terminal_wiring" else f"检测区 {idx}"
        out.append({
            "id": str(b.get("id") or f"{'slot' if scene_type == 'terminal_wiring' else 'zone'}_{idx}"),
            "label": lbl[:28],
            "bbox": [x1, y1, x2, y2],
            "expected_color": exp_color[:12],
            "check_color": bool(b.get("check_color", scene_type == "terminal_wiring")),
        })
    return out


async def _claude_vlm_boxes(image_path: str, scene_type: str, intent: str) -> list[dict]:
    caps = agent_runner.get_runtime_capabilities()
    if not HAS_CLAUDE_SDK or not caps.get("claude_installed"):
        raise RuntimeError("Claude Code 未就绪")

    target = (intent or "").strip()
    if not target or target == scene_type:
        target = (
            "逐个框出可见的端子槽位或导线插针区域，从左到右编号并标明线色。"
            if scene_type == "terminal_wiring"
            else "框出需要检查划痕、脏污、缺件或丝印的主要外观区域。"
        )
    prompt = (
        f"请先用 Read 工具查看图片：{image_path}\n"
        f"本次标注目标：{target}\n"
        "按照目标限定的对象、范围和粒度画框。只标图中可辨认的目标，找不到时返回 []。\n"
        "只返回 JSON 数组。每项包含中文 label、bbox_norm=[x1,y1,x2,y2]（0 到 1000 的整数）、"
        "expected_color 和 check_color。需要查色时填写颜色并将 check_color 设为 true，其他情况填空字符串和 false。"
    )
    opts = ClaudeAgentOptions(
        cli_path=caps["claude_path"] or None,
        cwd=db.STORAGE_DIR,
        setting_sources=[],
        strict_mcp_config=True,
        system_prompt="你是工业视觉预标注助手。严格调用 Read 查看图片后仅输出合法 JSON 数组。",
        tools=["Read"],
        allowed_tools=["Read"],
        disallowed_tools=["Bash", "Glob", "Grep", "Write", "Edit", "NotebookEdit", "WebFetch", "WebSearch", "Agent", "Skill"],
        permission_mode="bypassPermissions",
        max_turns=3,
        **agent_runner.get_claude_provider_options(),
    )
    saved_guard = os.environ.pop("CLAUDECODE", None)
    text_parts = []
    try:
        async with ClaudeSDKClient(options=opts) as client:
            await client.query(prompt)
            async for msg in client.receive_response():
                if isinstance(msg, AssistantMessage):
                    if getattr(msg, "error", None):
                        raise RuntimeError(str(msg.error))
                    for b in msg.content:
                        if isinstance(b, TextBlock) and b.text:
                            text_parts.append(b.text)
                elif isinstance(msg, ResultMessage):
                    if msg.is_error:
                        raise RuntimeError(msg.result or msg.subtype)
                    if msg.result and not text_parts:
                        text_parts.append(msg.result)
    finally:
        if saved_guard is not None:
            os.environ["CLAUDECODE"] = saved_guard

    raw = "\n".join(text_parts)
    m = re.search(r"\[[\s\S]*\]", raw)
    if not m:
        raise ValueError("VLM 未返回可解析的 JSON 框数组")
    return json.loads(m.group(0))


def pre_annotate_image(media_path: str, scene_type: str = "terminal_wiring", intent: str = "", use_vlm: bool = True, timeout_s: float = 120.0) -> dict:
    """
    Hybrid VLM + OpenCV pre-annotation with strict clamping and guaranteed non-failing fallback.
    """
    bgr = _load_single_frame(media_path, max_w=720)
    H, W = bgr.shape[:2]
    # Save normalized preview image so Canvas coordinates match 1:1 with engine resolution
    norm_fn = f"ANN_{int(os.path.getmtime(media_path) if os.path.isfile(media_path) else 0)}_{abs(hash(media_path)) % 100000}.jpg"
    norm_rel = f"previews/{norm_fn}"
    norm_full = os.path.join(db.STORAGE_DIR, norm_rel)
    cv2.imwrite(norm_full, bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])

    source = "opencv_fallback"
    boxes = []
    vlm_error = ""

    if use_vlm:
        try:
            raw_boxes = asyncio.run(asyncio.wait_for(_claude_vlm_boxes(norm_full, scene_type, intent), timeout=timeout_s))
            boxes = _clamp_boxes(raw_boxes, W, H, bgr, scene_type)
            if boxes:
                source = "claude_vlm"
            else:
                vlm_error = "VLM 未返回符合目标的有效框"
        except asyncio.TimeoutError:
            vlm_error = f"VLM 预标等待超过 {timeout_s:g} 秒"
        except Exception as e:
            vlm_error = f"VLM 预标失败（{str(e)[:60] or type(e).__name__}）"

    if boxes:
        note = f"Claude VLM 自动预标 {len(boxes)} 个目标区域"
    else:
        if scene_type == "terminal_wiring":
            boxes = auto_propose_terminal_slots(bgr)
        else:
            boxes = _fallback_surface_zones(bgr)
        note = f"OpenCV 自动提议 {len(boxes)} 个初始区域"
        if vlm_error:
            note = f"{vlm_error}。{note}"

    return {
        "ok": True,
        "source": source,
        "note": note,
        "vlm_error": vlm_error,
        "width": W,
        "height": H,
        "image_rel": norm_rel,
        "image_url": f"/api/files/{norm_rel}",
        "boxes": boxes,
    }


def save_annotation_record(model_code: str, scene_type: str, media_path: str, width: int, height: int, boxes: list[dict], source: str = "human") -> dict:
    now = db.now_str()
    conn = db.get_conn()
    existing = conn.execute(
        "SELECT id FROM annotations WHERE model_code=? AND media_path=?",
        (model_code.strip().upper(), media_path),
    ).fetchone()
    if existing:
        conn.execute(
            "UPDATE annotations SET scene_type=?, width=?, height=?, boxes_json=?, source=?, updated_at=? WHERE id=?",
            (scene_type, width, height, json.dumps(boxes, ensure_ascii=False), source, now, existing["id"]),
        )
        aid = existing["id"]
    else:
        cur = conn.execute(
            "INSERT INTO annotations (model_code, scene_type, media_path, width, height, boxes_json, source, updated_at) VALUES (?,?,?,?,?,?,?,?)",
            (model_code.strip().upper(), scene_type, media_path, width, height, json.dumps(boxes, ensure_ascii=False), source, now),
        )
        aid = cur.lastrowid
    conn.commit()
    conn.close()
    return {"id": aid, "model_code": model_code.strip().upper(), "box_count": len(boxes)}


def export_model_annotations(model_code: str, fmt: str = "yolo") -> dict:
    """Export saved annotations for a model in standard YOLO TXT or COCO JSON format."""
    conn = db.get_conn()
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM annotations WHERE model_code=? ORDER BY id ASC",
        (model_code.strip().upper(),),
    ).fetchall()]
    conn.close()

    # Build unified class map
    classes = []
    for r in rows:
        for b in json.loads(r.get("boxes_json") or "[]"):
            cls = b.get("expected_color") or b.get("label") or "roi"
            if cls not in classes:
                classes.append(cls)

    if fmt == "coco":
        coco = {
            "images": [],
            "annotations": [],
            "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)],
        }
        ann_id = 1
        for img_id, r in enumerate(rows, start=1):
            W, H = max(1, int(r["width"] or 720)), max(1, int(r["height"] or 480))
            coco["images"].append({"id": img_id, "file_name": os.path.basename(r["media_path"]), "width": W, "height": H})
            for b in json.loads(r.get("boxes_json") or "[]"):
                x1, y1, x2, y2 = b["bbox"]
                cls = b.get("expected_color") or b.get("label") or "roi"
                coco["annotations"].append({
                    "id": ann_id, "image_id": img_id, "category_id": classes.index(cls) + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
                })
                ann_id += 1
        return {"format": "coco", "model_code": model_code, "count": len(rows), "data": coco}

    # Default YOLO normalized format
    yolo_files = {}
    for r in rows:
        W, H = max(1, int(r["width"] or 720)), max(1, int(r["height"] or 480))
        lines = []
        for b in json.loads(r.get("boxes_json") or "[]"):
            x1, y1, x2, y2 = b["bbox"]
            cls = b.get("expected_color") or b.get("label") or "roi"
            cid = classes.index(cls)
            cx = ((x1 + x2) / 2.0) / W
            cy = ((y1 + y2) / 2.0) / H
            bw = (x2 - x1) / W
            bh = (y2 - y1) / H
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        stem = os.path.splitext(os.path.basename(r["media_path"]))[0]
        yolo_files[f"{stem}.txt"] = "\n".join(lines)
    return {"format": "yolo", "model_code": model_code, "classes": classes, "files": yolo_files}
