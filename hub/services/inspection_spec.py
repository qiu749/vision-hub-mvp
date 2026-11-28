"""
Task-First Inspection Specification Compiler & Rigid PCBA ECC Auto-Transfer Engine.
Closes the semantic gap between:
  1. Natural language inspection intent -> structured InspectionSpec (judgement_mode, target_labels, annotation_engine, board_crop_mode)
  2. Single-board foreground crop (so VLM & YOLO see 3-4x larger industrial targets)
  3. 1-Template Golden Boxes -> SIFT + RANSAC + Glare-Masked Sobel Edge-ECC cross-board projection
  4. Missing-part presence guard (never falsely label an empty solder pad when transferring boxes onto a defective board!)
"""
from __future__ import annotations

import re
import time
from typing import Any

import cv2
import numpy as np


_SLOT_KEYWORDS = ("错插", "插反槽", "槽位", "线序", "插序", "位置对应", "互换", "错位", "错色", "防错")
_STATE_KEYWORDS = ("反插", "插反", "浮高", "歪斜", "未插到位", "极性", "卡扣", "虚焊", "连锡", "立碑")
_DEFECT_KEYWORDS = (
    "划痕", "刮伤", "污渍", "脏污", "破损", "裂纹", "异物", "毛刺", "气泡",
    "缺损", "偏色", "发黄", "瑕疵", "不良", "scratch", "stain", "defect", "crack",
)
_COUNTING_KEYWORDS = ("漏装", "缺件", "漏焊", "少件", "多装", "计数", "数量", "有没有", "接插件", "端子", "蜂鸣器", "电容", "电阻")
_RIGID_BOARD_KEYWORDS = ("pcba", "pcb", "板", "接插件", "端子", "蜂鸣器", "排座", "插座", "焊盘", "工装", "槽位", "芯片")


def detect_and_crop_boards(bgr: np.ndarray, crop_mode: str = "auto") -> list[dict]:
    """
    Detect foreground PCBA board(s).
    - crop_mode='auto_split_3': split a wide 3-board PCBA shot into 3 single boards.
    - crop_mode='auto': auto-detect if a wide shot contains 3 side-by-side boards (aspect > 1.35 of foreground block).
    - crop_mode='none': return full frame untouched.
    """
    H, W = bgr.shape[:2]
    if crop_mode == "none":
        return [{"index": 1, "bbox": [0, 0, W, H], "bgr": bgr.copy()}]

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    fg = (((hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 105) & (hsv[:, :, 1] >= 40)) | (hsv[:, :, 2] < 55)).astype(np.uint8) * 255
    bdr = max(8, min(H, W) // 50)
    fg[:bdr, :] = 0; fg[-bdr:, :] = 0; fg[:, :bdr] = 0; fg[:, -bdr:] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((35, 35), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return [{"index": 1, "bbox": [0, 0, W, H], "bgr": bgr.copy()}]
    x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    if w < W * 0.45 or h < H * 0.30:
        return [{"index": 1, "bbox": [0, 0, W, H], "bgr": bgr.copy()}]

    # Decide 3-board split vs single foreground crop
    should_split_3 = (crop_mode == "auto_split_3") or (crop_mode == "auto" and (w / float(max(1, h))) >= 1.45 and W > H * 1.08)
    if should_split_3 and W > H * 1.08:
        bw = w // 3
        pad = max(16, int(bw * 0.05))
        boards = []
        for i in range(3):
            x1, x2 = max(0, x + i * bw - pad), min(W, x + (i + 1) * bw + pad)
            y1, y2 = max(0, y - pad), min(H, y + h + pad)
            boards.append({"index": i + 1, "bbox": [x1, y1, x2, y2], "bgr": bgr[y1:y2, x1:x2].copy()})
        return boards

    pad = max(16, int(min(w, h) * 0.04))
    x1, y1, x2, y2 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    return [{"index": 1, "bbox": [x1, y1, x2, y2], "bgr": bgr[y1:y2, x1:x2].copy()}]


def infer_board_crop_mode(bgr: np.ndarray | None) -> str:
    """Detect if a sample image is a 3-board PCBA layout that benefits from auto_split_3."""
    if bgr is None or bgr.size == 0:
        return "none"
    boards = detect_and_crop_boards(bgr, crop_mode="auto")
    return "auto_split_3" if len(boards) == 3 else "none"


def _extract_labels_from_intent(intent: str, existing_annotations: list[dict] | None = None) -> list[str]:
    if existing_annotations:
        seen = []
        for b in existing_annotations:
            lbl = str(b.get("label") or "").strip()
            # Strip trailing slot numbers like "Slot 1 (白线)" -> keep concise label
            if lbl and lbl not in seen:
                seen.append(lbl)
        if seen:
            return seen[:12]

    txt = (intent or "").strip()
    if not txt:
        return ["白色接插件", "黑色接插件"]

    found = []
    patterns = [
        "红色接插件", "白色接插件", "黄色接插件", "黑色接插件", "黑色长排座", "黑色蜂鸣器",
        "蓝色接插件", "绿色接插件", "导热垫", "硅胶垫", "屏蔽罩", "贴纸",
        "划痕", "污渍", "脏污", "异物", "锡珠", "虚焊", "破损",
        "接插件", "端子", "蜂鸣器", "电容", "电阻", "芯片",
    ]
    for p in patterns:
        if p in txt and not any(p in f and p != f for f in found):
            found.append(p)
    if found:
        return found[:10]

    # Try comma/顿号 split of short noun list
    cleaned = re.sub(r"^(请|帮我|检测|识别|检查|查找|数一下|统计|框出|只框|标注)", "", txt).strip()
    parts = [s.strip() for s in re.split(r"[,，、;；\s和与及]+", cleaned) if 1 <= len(s.strip()) <= 16]
    return parts[:8] if parts else ["白色接插件"]


def compile_inspection_spec(
    intent: str,
    scene_type: str = "surface_defect",
    *,
    labels: list[str] | None = None,
    existing_annotations: list[dict] | None = None,
    sample_bgr: np.ndarray | None = None,
    judgement_mode_override: str = "",
    annotation_engine_override: str = "",
    board_crop_override: str = "",
) -> dict[str, Any]:
    """
    Task-First Compiler: translates a natural-language quality requirement into an executable
    InspectionSpec + Annotation Task Contract BEFORE any annotation or training starts.
    """
    low = (intent or "").lower()
    raw_labels = [str(x).strip() for x in (labels or []) if str(x).strip()] or _extract_labels_from_intent(intent, existing_annotations)

    # 1. Determine Judgement Mode
    if judgement_mode_override in ("slot_check", "counting", "state_check", "defect"):
        jmode = judgement_mode_override
    elif any(k in low for k in _STATE_KEYWORDS):
        jmode = "state_check"
    elif any(k in low for k in _SLOT_KEYWORDS) or scene_type == "terminal_wiring":
        jmode = "slot_check"
    elif any(k in low for k in _DEFECT_KEYWORDS) and not any(k in low for k in _COUNTING_KEYWORDS):
        jmode = "defect"
    elif any(k in low for k in _COUNTING_KEYWORDS) or not any(any(dk in l.lower() for dk in _DEFECT_KEYWORDS) for l in raw_labels):
        jmode = "counting"
    else:
        jmode = "defect"

    # 2. Expand target labels if state_check (ensure *_OK and *_NG split so engineer doesn't waste annotation!)
    target_labels = list(raw_labels)
    if jmode == "state_check":
        expanded = []
        for lbl in raw_labels:
            if lbl.endswith("_OK") or lbl.endswith("_NG") or "不良" in lbl or "反插" in lbl:
                expanded.append(lbl)
            else:
                expanded.append(f"{lbl}_OK")
                expanded.append(f"{lbl}_NG")
        target_labels = list(dict.fromkeys(expanded))

    # 3. Recommend Annotation Engine: rigid board presence/slot -> ecc_transfer; random/defect -> sam3_pilot
    is_rigid = (
        jmode in ("slot_check", "counting")
        or bool(existing_annotations)
        or any(k in low for k in _RIGID_BOARD_KEYWORDS)
    )
    if annotation_engine_override in ("ecc_transfer", "sam3_pilot"):
        ann_engine = annotation_engine_override
    elif jmode == "defect" and not existing_annotations:
        ann_engine = "sam3_pilot"
    elif is_rigid:
        ann_engine = "ecc_transfer"
    else:
        ann_engine = "sam3_pilot"

    # 4. Detect board crop mode
    crop_mode = board_crop_override if board_crop_override in ("none", "auto_split_3") else infer_board_crop_mode(sample_bgr)

    # 5. Concrete sample & annotation guidance
    if jmode == "state_check":
        sample_req = "需 15+ 张良品图 + 10+ 张真实反插/浮高不良图（已自动拆出 _OK / _NG 类别）"
    elif jmode == "defect":
        sample_req = "需 20+ 张含真实瑕疵的样图（正常良品图不标框，作为纯负样本）"
    elif jmode == "slot_check":
        sample_req = "在画布精标第 1 块板即可，ECC 自动迁移全部 20+ 块样图并锁定每个槽位防错插坐标"
    else:
        sample_req = "在画布精标第 1 块板（或 SAM3 试标），准备 20+ 块不同板件/光照样图即可训练"

    mode_titles = {
        "slot_check": "槽位防漏装 + 防错插",
        "counting": "部件计数防漏装",
        "state_check": "状态分类防反插 / 浮高",
        "defect": "表面瑕疵零容忍检出",
    }
    eng_titles = {
        "ecc_transfer": "1 张精标 + ECC 刚体迁移（零 SAM3 猜词）",
        "sam3_pilot": "SAM3 1 张试标校准 + 批量标注",
    }
    return {
        "judgement_mode": jmode,
        "judgement_label": mode_titles.get(jmode, jmode),
        "annotation_engine": ann_engine,
        "annotation_engine_label": eng_titles.get(ann_engine, ann_engine),
        "target_labels": target_labels,
        "board_crop_mode": crop_mode,
        "sample_requirement": sample_req,
        "summary": f"{mode_titles.get(jmode, jmode)} · {eng_titles.get(ann_engine, ann_engine)} · 目标 {len(target_labels)} 类",
    }


def align_rigid_board(tmpl_bgr: np.ndarray, tgt_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Industrial Rigid PCBA Alignment:
      Stage 1: SIFT (Lowe ratio 0.72) + RANSAC Partial Affine (immune to hand-glued stickers & missing parts)
      Stage 2: Glare-Masked Sobel Edge-ECC sub-pixel refiner with strict +/-4px, +/-0.5deg guard
    Returns (M_2x3 mapping template -> target, stats_dict).
    """
    t0 = time.time()
    g1 = cv2.cvtColor(tmpl_bgr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(tgt_bgr, cv2.COLOR_BGR2GRAY)
    h1, w1 = g1.shape[:2]

    sift = cv2.SIFT_create(nfeatures=2500)
    kp1, des1 = sift.detectAndCompute(g1, None)
    kp2, des2 = sift.detectAndCompute(g2, None)
    M_final = np.eye(2, 3, dtype=np.float32)
    inliers = 0
    if des1 is not None and des2 is not None and len(kp1) >= 10 and len(kp2) >= 10:
        knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2)
        good = [m for m, n in knn if m.distance < 0.72 * n.distance]
        if len(good) >= 8:
            pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
            pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
            M_r, mask = cv2.estimateAffinePartial2D(
                pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=3000, confidence=0.995
            )
            if M_r is not None:
                M_final = M_r.astype(np.float32)
                inliers = int(mask.sum()) if mask is not None else 0

    # Glare-masked Sobel Edge-ECC sub-pixel refinement
    ecc_score = 0.0
    try:
        def _edge_map(gray: np.ndarray) -> np.ndarray:
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = cv2.magnitude(gx, gy)
            return np.clip(mag / (float(np.percentile(mag, 98)) + 1e-5), 0.0, 1.0).astype(np.float32)

        s = 0.5
        e1 = cv2.resize(_edge_map(g1), (max(16, int(w1 * s)), max(16, int(h1 * s))), interpolation=cv2.INTER_AREA)
        e2 = cv2.resize(_edge_map(g2), (max(16, int(g2.shape[1] * s)), max(16, int(g2.shape[0] * s))), interpolation=cv2.INTER_AREA)
        m1 = (cv2.resize(g1, (e1.shape[1], e1.shape[0])) < 155).astype(np.uint8) * 255
        m1 = cv2.erode(m1, np.ones((7, 7), np.uint8))

        M_inv = np.linalg.inv(np.vstack([M_final, [0, 0, 1]]))[:2, :].astype(np.float32)
        M_inv_s = M_inv.copy()
        M_inv_s[0, 2] *= s
        M_inv_s[1, 2] *= s
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 1e-5)
        ecc_score, M_ecc_s = cv2.findTransformECC(e1, e2, M_inv_s, cv2.MOTION_EUCLIDEAN, criteria, inputMask=m1, gaussFiltSize=3)
        M_ecc_inv = M_ecc_s.copy()
        M_ecc_inv[0, 2] /= s
        M_ecc_inv[1, 2] /= s
        M_cand = np.linalg.inv(np.vstack([M_ecc_inv, [0, 0, 1]]))[:2, :].astype(np.float32)
        d_tx = abs(float(M_cand[0, 2] - M_final[0, 2]))
        d_ty = abs(float(M_cand[1, 2] - M_final[1, 2]))
        a_r = float(np.degrees(np.arctan2(M_final[1, 0], M_final[0, 0])))
        a_c = float(np.degrees(np.arctan2(M_cand[1, 0], M_cand[0, 0])))
        if d_tx <= 4.0 and d_ty <= 4.0 and abs(a_c - a_r) <= 0.5:
            M_final = M_cand
    except cv2.error:
        pass

    angle_deg = round(float(np.degrees(np.arctan2(M_final[1, 0], M_final[0, 0]))), 2)
    return M_final, {
        "inliers": inliers,
        "ecc_score": round(float(ecc_score), 4),
        "angle_deg": angle_deg,
        "ms": round((time.time() - t0) * 1000.0, 1),
    }


def patch_presence_similarity(tmpl_patch: np.ndarray, tgt_patch: np.ndarray) -> tuple[float, float]:
    """
    Illumination-invariant structural + color presence score.
    Returns (combined_score, lab_chroma_diff).
    Calibrated on real PCBA boards:
      - Present components (even at -20% dark drift): score >= 0.31, chroma_diff <= 4.3
      - Missing component (empty green PCB silkscreen pad): score <= 0.23, chroma_diff >= 7.5
    """
    if tmpl_patch.size == 0 or tgt_patch.size == 0:
        return 0.0, 99.0
    p1 = cv2.resize(tmpl_patch, (48, 48), interpolation=cv2.INTER_AREA)
    p2 = cv2.resize(tgt_patch, (48, 48), interpolation=cv2.INTER_AREA)
    g1 = cv2.cvtColor(p1, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(p2, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if float(g1.std()) < 1.5 and float(g2.std()) < 1.5:
        m1, m2 = float(g1.mean()), float(g2.mean())
        ncc = 1.0 if abs(m1 - m2) <= max(25.0, 0.25 * max(m1, m2)) else 0.0
        encc = ncc
    else:
        ncc = float(np.mean(((g1 - g1.mean()) / (g1.std() + 1e-5)) * ((g2 - g2.mean()) / (g2.std() + 1e-5))))
        e1 = cv2.magnitude(cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3))
        e2 = cv2.magnitude(cv2.Sobel(g2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g2, cv2.CV_32F, 0, 1, ksize=3))
        encc = float(np.mean(((e1 - e1.mean()) / (e1.std() + 1e-5)) * ((e2 - e2.mean()) / (e2.std() + 1e-5))))

    lab1 = cv2.cvtColor(p1, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab2 = cv2.cvtColor(p2, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma_diff = float(np.linalg.norm(lab1[:, :, 1:].mean(axis=(0, 1)) - lab2[:, :, 1:].mean(axis=(0, 1))))
    chroma_sim = max(0.0, 1.0 - chroma_diff / 10.0)
    score = 0.55 * max(-1.0, min(1.0, ncc)) + 0.25 * max(-1.0, min(1.0, encc)) + 0.20 * chroma_sim
    return round(score, 3), round(chroma_diff, 2)


def _patch_presence_similarity(tmpl_patch: np.ndarray, tgt_patch: np.ndarray) -> float:
    score, _ = patch_presence_similarity(tmpl_patch, tgt_patch)
    return score


def synthesize_missing_part_sample(bgr: np.ndarray, boxes: list[dict], seed: int = 0) -> tuple[np.ndarray, list[dict]]:
    """
    Anti-shortcut negative augmentation for rigid PCBs:
    Erases 1-2 randomly selected components with surrounding PCB color + subtle texture and removes
    their boxes from labels, forcing YOLO to inspect actual component pixels instead of memorizing position!
    """
    if len(boxes) < 2:
        return bgr.copy(), list(boxes)
    rng = np.random.default_rng(seed)
    H, W = bgr.shape[:2]
    aug = bgr.copy()
    k_drop = 1 if len(boxes) <= 4 else int(rng.integers(1, 3))
    drop_indices = set(int(i) for i in rng.choice(len(boxes), size=k_drop, replace=False))
    kept = []
    for idx, b in enumerate(boxes):
        if idx not in drop_indices:
            kept.append(b)
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in b["bbox"]]
        pad = 4
        px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
        px2, py2 = min(W - 1, x2 + pad), min(H - 1, y2 + pad)
        ring = []
        if py1 >= 6:
            ring.append(bgr[max(0, py1 - 6):py1, px1:px2].reshape(-1, 3))
        if py2 + 6 < H:
            ring.append(bgr[py2:min(H, py2 + 6), px1:px2].reshape(-1, 3))
        if ring:
            med_col = np.median(np.vstack(ring), axis=0).astype(np.uint8)
        else:
            med_col = np.array([38, 66, 38], dtype=np.uint8)
        patch_h, patch_w = max(1, py2 - py1), max(1, px2 - px1)
        noise = rng.integers(-6, 7, size=(patch_h, patch_w, 3), dtype=np.int16)
        fill = np.clip(med_col.astype(np.int16)[None, None, :] + noise, 0, 255).astype(np.uint8)
        aug[py1:py2, px1:px2] = fill
    return aug, kept


def project_boxes_with_presence_check(
    tmpl_bgr: np.ndarray,
    tgt_bgr: np.ndarray,
    golden_boxes: list[dict],
    M: np.ndarray,
    presence_thresh: float = 0.28,
) -> tuple[list[dict], list[dict]]:
    """
    Project golden template boxes onto target board using rigid matrix M, and filter out
    any box whose target patch clearly looks like an empty/missing component (prevents dataset pollution!).
    Returns (kept_boxes, skipped_missing_boxes).
    """
    tH, tW = tmpl_bgr.shape[:2]
    H, W = tgt_bgr.shape[:2]
    kept, skipped = [], []
    for idx, b in enumerate(golden_boxes):
        bb = b.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in bb]
        pts = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], dtype=np.float32) @ M.T
        nx1 = max(0, int(round(pts[:, 0].min())))
        ny1 = max(0, int(round(pts[:, 1].min())))
        nx2 = min(W - 1, int(round(pts[:, 0].max())))
        ny2 = min(H - 1, int(round(pts[:, 1].max())))
        if (nx2 - nx1) < 8 or (ny2 - ny1) < 8:
            continue
        tx1, ty1 = max(0, int(round(x1))), max(0, int(round(y1)))
        tx2, ty2 = min(tW - 1, int(round(x2))), min(tH - 1, int(round(y2)))
        sim = _patch_presence_similarity(tmpl_bgr[ty1:ty2, tx1:tx2], tgt_bgr[ny1:ny2, nx1:nx2])
        item = {
            **b,
            "id": str(b.get("id") or f"slot_{idx + 1}"),
            "label": str(b.get("label") or f"目标_{idx + 1}"),
            "bbox": [nx1, ny1, nx2, ny2],
            "presence_sim": sim,
        }
        if sim >= presence_thresh:
            kept.append(item)
        else:
            skipped.append(item)
    return kept, skipped
