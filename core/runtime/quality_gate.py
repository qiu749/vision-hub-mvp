"""
Deterministic Frame & Media Quality Gate (S0 Pre-Check & Edge Online Guard).
Zero LLM cost, <1s execution:
  - Separates hardware/environment faults (black screen, overexposure, severe blur, jitter)
    from product NG defects (PASS / NG / ENV_WARN 3-state separation).
  - Extracts visual dynamics (video vs static, dark-box vs glossy non-dark, transition count)
    and 4-6 representative keyframes for the multimodal Solution Router.
"""
import os
import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}


def detect_media_kind(filepath: str) -> str:
    ext = os.path.splitext(filepath or "")[1].lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    img = cv2.imread(filepath)
    return "image" if img is not None else "video"


def compute_frame_motion(prev_bgr: np.ndarray | None, cur_bgr: np.ndarray) -> float:
    """Return normalized frame-to-frame motion ratio (0.0 = static, >0.08 = hand/board moving)."""
    if prev_bgr is None or cur_bgr is None:
        return 0.0
    a = cv2.resize(prev_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cur_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean(axis=2)
    return round(float((diff > 18.0).mean()), 4)


def check_frame_quality(bgr: np.ndarray, allow_dark_box: bool = False) -> dict:
    """
    Millisecond-level online frame quality gate for Edge 8089 & intake S0.
    Returns: {"ok": bool, "status": "OK"|"ENV_WARN", "issues": list[str], "metrics": dict}
    """
    if bgr is None or bgr.size == 0:
        return {"ok": False, "status": "ENV_WARN", "issues": ["相机返回空帧"], "metrics": {}}

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(gray.mean())
    max_luma = float(gray.max())
    p98 = float(np.percentile(gray, 98))
    std_luma = float(gray.std())
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    issues = []
    if max_luma < 14.0 or (not allow_dark_box and mean_luma < 5.0 and p98 < 22.0):
        issues.append("画面全黑或光源未开启")
    if mean_luma > 246.0 and std_luma < 12.0:
        issues.append("画面严重过曝/全白，请降低曝光或调整光源")
    if not allow_dark_box and blur_var < 12.0 and std_luma < 18.0:
        issues.append("画面严重失焦或镜头被遮挡")

    return {
        "ok": len(issues) == 0,
        "status": "OK" if not issues else "ENV_WARN",
        "issues": issues,
        "metrics": {
            "width": int(bgr.shape[1]),
            "height": int(bgr.shape[0]),
            "mean_luma": round(mean_luma, 1),
            "p98_luma": round(p98, 1),
            "std_luma": round(std_luma, 1),
            "blur_var": round(blur_var, 1),
        },
    }


def check_media_intake(filepath: str, keyframe_dir: str = "", prefix: str = "kf") -> dict:
    """
    S0 Deterministic Media Pre-Check (<1s) for both videos and static images.
    Extracts hard visual metrics + 1-5 representative keyframes without calling any LLM.
    """
    if not filepath or not os.path.isfile(filepath):
        return {"ok": False, "media_kind": "unknown", "reject_reason": "素材文件不存在", "stats": {}, "keyframes": []}

    kind = detect_media_kind(filepath)
    if keyframe_dir:
        os.makedirs(keyframe_dir, exist_ok=True)

    if kind == "image":
        bgr = cv2.imread(filepath)
        if bgr is None:
            return {"ok": False, "media_kind": "image", "reject_reason": "无法解码图像文件", "stats": {}, "keyframes": []}
        q = check_frame_quality(bgr, allow_dark_box=False)
        kfs = []
        if keyframe_dir:
            out_name = f"{prefix}_static.jpg"
            out_path = os.path.join(keyframe_dir, out_name)
            h, w = bgr.shape[:2]
            scale = min(1.0, 960.0 / max(1, max(w, h)))
            vis = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else bgr
            cv2.imwrite(out_path, vis, [cv2.IMWRITE_JPEG_QUALITY, 86])
            kfs.append({"label": "标准样本图", "local_path": out_path, "filename": out_name})
        return {
            "ok": q["ok"],
            "media_kind": "image",
            "reject_reason": "；".join(q["issues"]) if not q["ok"] else "",
            "stats": {
                **q["metrics"],
                "is_dynamic_video": False,
                "bg_mode": "nondark_glare" if q["metrics"].get("mean_luma", 0) > 28 else "dark_box",
                "estimated_transitions": 0,
                "duration_s": 0.0,
            },
            "keyframes": kfs,
        }

    # Video intake analysis
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        return {"ok": False, "media_kind": "video", "reject_reason": "无法打开视频流文件", "stats": {}, "keyframes": []}

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    # Uniformly sample up to 72 frames across the video for fast <0.8s inspection
    stride = max(1, total_frames // 72) if total_frames > 0 else 2
    sampled = []
    idx = 0
    while len(sampled) < 80:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % stride == 0:
            tw = min(480, frame.shape[1])
            th = max(1, int(frame.shape[0] * tw / max(1, frame.shape[1])))
            small = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
            sampled.append((idx, small))
        idx += 1
    cap.release()

    if len(sampled) < 3:
        return {"ok": False, "media_kind": "video", "reject_reason": "视频有效帧数过少（不足 3 帧），请重新录制", "stats": {}, "keyframes": []}

    duration_s = round((total_frames or idx) / max(1.0, fps), 2)
    imgs = np.stack([s[1] for s in sampled], axis=0)
    bg_min = np.min(imgs, axis=0)
    bg_mean = float(cv2.cvtColor(bg_min, cv2.COLOR_BGR2GRAY).mean())
    vfull = np.max(np.clip(imgs.astype(np.int16) - bg_min.astype(np.int16), 0, 255).astype(np.uint8), axis=0)
    vfull_max = float(vfull.max())
    vfull_active_px = int((vfull.max(axis=2) > 35).sum())

    # Estimate temporal state transitions & camera jitter
    diffs = []
    jitters = []
    lit_series = []
    for i in range(1, len(sampled)):
        a = sampled[i - 1][1]
        b = sampled[i][1]
        d = np.abs(b.astype(np.int16) - a.astype(np.int16)).max(axis=2)
        change_ratio = float((d > 30).mean())
        diffs.append(change_ratio)
        # Background edge jitter check (border 12% margin)
        bh = max(4, a.shape[0] // 8)
        border_diff = float(np.abs(b[:bh].astype(np.int16) - a[:bh].astype(np.int16)).mean())
        jitters.append(border_diff)
        lit_series.append(int((np.clip(b.astype(np.int16) - bg_min.astype(np.int16), 0, 255).max(axis=2) > 35).sum()))

    transitions = int(sum(1 for r in diffs if r > 0.0018))
    avg_jitter = float(np.mean(jitters)) if jitters else 0.0
    max_frame_luma = float(np.max([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).max() for _, f in sampled]))
    mean_frame_luma = float(np.mean([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean() for _, f in sampled]))
    mid_blur = float(cv2.Laplacian(cv2.cvtColor(sampled[len(sampled) // 2][1], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())

    issues = []
    if max_frame_luma < 16.0:
        issues.append("整段视频全黑，请确认产品已通电且相机镜头未被遮挡")
    if mean_frame_luma > 246.0 and vfull_active_px < 50:
        issues.append("视频严重过曝全白，请降低曝光或调整补光灯")
    if avg_jitter > 26.0:
        issues.append(f"机位剧烈晃动（边缘抖动均值 {avg_jitter:.1f}），请固定三脚架或工装支架后重采")

    # Extract 3-panel contact sheet (1 Read call for VLM!) + representative keyframes
    kfs = []
    sheet_path = ""
    if keyframe_dir:
        f0 = sampled[0][1]
        fmid = sampled[len(sampled) // 2][1]
        fdiff = cv2.addWeighted(bg_min, 0.5, vfull, 1.2, 0) if bg_mean > 25 else vfull
        pick_specs = [
            ("首帧/基准帧", f0),
            ("全亮合成预览 (vfull)", fdiff),
            ("中段典型帧", fmid),
        ]
        # Build single compact horizontal contact sheet so multimodal VLM only needs 1 Read (<8s)
        panels = []
        th_p = 280
        for lbl, kimg in pick_specs:
            tw_p = max(1, int(kimg.shape[1] * th_p / max(1, kimg.shape[0])))
            p = cv2.resize(kimg, (tw_p, th_p), interpolation=cv2.INTER_AREA)
            cv2.rectangle(p, (0, 0), (tw_p, 24), (15, 20, 32), -1)
            cv2.putText(p, lbl.encode("ascii", "ignore").decode() or "FRAME", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 240, 255), 1, cv2.LINE_AA)
            panels.append(p)
        sheet = np.hstack(panels)
        sheet_fn = f"{prefix}_sheet.jpg"
        sheet_path = os.path.join(keyframe_dir, sheet_fn)
        cv2.imwrite(sheet_path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 84])
        kfs.append({"label": "三联关键帧总览 (首帧|差分|中帧)", "local_path": sheet_path, "filename": sheet_fn})
        for k_i, (lbl, kimg) in enumerate(pick_specs):
            fn = f"{prefix}_kf{k_i}.jpg"
            fp = os.path.join(keyframe_dir, fn)
            cv2.imwrite(fp, kimg, [cv2.IMWRITE_JPEG_QUALITY, 85])
            kfs.append({"label": lbl, "local_path": fp, "filename": fn})

    # Distinguish true stationary LED marquee blinking from global board/hand motion or exposure flicker
    frame_area = max(1, imgs.shape[1] * imgs.shape[2])
    vfull_active_ratio = round(vfull_active_px / float(frame_area), 4)
    vmax = np.max(imgs, axis=0)
    bright_led_px = int(((vfull.max(axis=2) > 75) & (vmax.max(axis=2) > 195)).sum())
    is_led_like = (
        transitions >= 4
        and avg_jitter < 3.0
        and (0.0004 <= vfull_active_ratio <= 0.30)
        and bright_led_px >= 60
    )

    return {
        "ok": len(issues) == 0,
        "media_kind": "video",
        "reject_reason": "；".join(issues) if issues else "",
        "stats": {
            "width": w,
            "height": h,
            "fps": round(fps, 1),
            "total_frames": total_frames or idx,
            "duration_s": duration_s,
            "mean_luma": round(mean_frame_luma, 1),
            "max_luma": round(max_frame_luma, 1),
            "bg_mean_luma": round(bg_mean, 1),
            "bg_mode": "nondark_glare" if bg_mean > 25.0 else "dark_box",
            "blur_var": round(mid_blur, 1),
            "avg_jitter": round(avg_jitter, 1),
            "vfull_active_px": vfull_active_px,
            "vfull_active_ratio": vfull_active_ratio,
            "bright_led_px": bright_led_px,
            "vfull_max_diff": round(vfull_max, 1),
            "estimated_transitions": transitions,
            "is_dynamic_video": is_led_like,
            "has_board_motion": avg_jitter >= 2.5 or vfull_active_ratio > 0.30,
        },
        "keyframes": kfs,
    }
