"""
Scene Plugin #2: Terminal Presence & Wire-Color Order Inspection (terminal_wiring).
Zero-training, millisecond-level industrial inspection for wire harnesses & connectors:
  - Feature/Homography alignment to golden connector image (tolerant to small fixture shifts)
  - Per-slot Presence Detection (anti-missing-terminal via edge/gradient + color-energy delta)
  - Per-slot Wire Color Order Verification (CIELAB Delta-E + named wire color classification)
  - Online Frame Quality Gate (ENV_WARN on black screen / overexposure / blur)
  - Built-in Anti-Leakage Guard Redlines (synthetic missing slot + synthetic swapped wire colors)
"""
import os
import time
import cv2
import numpy as np

from core.runtime.quality_gate import check_frame_quality, detect_media_kind
from core.scenes.base import SceneEngine, BaseInspectionSession, register_scene


def _load_single_frame(media_path: str, max_w: int = 800) -> np.ndarray:
    kind = detect_media_kind(media_path)
    if kind == "image":
        bgr = cv2.imread(media_path)
    else:
        cap = cv2.VideoCapture(media_path)
        cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if cnt > 2:
            cap.set(cv2.CAP_PROP_POS_FRAMES, cnt // 2)
        ret, bgr = cap.read()
        cap.release()
        if not ret:
            bgr = None
    if bgr is None:
        raise ValueError(f"无法读取端子样本图像: {media_path}")
    h, w = bgr.shape[:2]
    if w > max_w:
        nh = max(1, int(h * max_w / w))
        bgr = cv2.resize(bgr, (max_w, nh), interpolation=cv2.INTER_AREA)
    return bgr


def _classify_wire_color_bgr(roi_bgr: np.ndarray) -> tuple[str, list[float]]:
    """Return human Chinese wire color name & mean CIELAB [L, a, b] for a wire ROI."""
    if roi_bgr is None or roi_bgr.size == 0:
        return "未知", [0.0, 128.0, 128.0]
    # Center crop 60% to avoid connector housing edges
    h, w = roi_bgr.shape[:2]
    cy1, cy2 = max(0, int(h * 0.2)), min(h, int(h * 0.8)) or h
    cx1, cx2 = max(0, int(w * 0.2)), min(w, int(w * 0.8)) or w
    core = roi_bgr[cy1:cy2, cx1:cx2]
    if core.size == 0:
        core = roi_bgr
    lab = cv2.cvtColor(core, cv2.COLOR_BGR2LAB).astype(np.float32)
    mean_lab = [round(float(lab[:, :, i].mean()), 2) for i in range(3)]

    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV).astype(np.float32)
    hue = float(np.median(hsv[:, :, 0]))
    sat = float(np.median(hsv[:, :, 1]))
    val = float(np.median(hsv[:, :, 2]))

    if val < 58:
        name = "黑"
    elif sat < 42 and val > 175:
        name = "白"
    elif sat < 42:
        name = "灰"
    elif hue < 12 or hue >= 165:
        name = "红"
    elif hue < 24:
        name = "橙"
    elif hue < 38:
        name = "黄"
    elif hue < 85:
        name = "绿"
    elif hue < 130:
        name = "蓝"
    else:
        name = "紫"
    return name, mean_lab


def _slot_features(roi_bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_energy = float(np.sqrt(gx * gx + gy * gy).mean())
    std_val = float(gray.std())
    color_name, mean_lab = _classify_wire_color_bgr(roi_bgr)
    return {
        "edge_energy": round(edge_energy, 2),
        "std_val": round(std_val, 2),
        "color_name": color_name,
        "mean_lab": mean_lab,
    }


def _align_to_reference(ref_bgr: np.ndarray, cur_bgr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Align cur_bgr onto ref_bgr coordinate frame using ORB + Affine/Homography with safety guards."""
    H, W = ref_bgr.shape[:2]
    if cur_bgr.shape[:2] != (H, W):
        cur_bgr = cv2.resize(cur_bgr, (W, H), interpolation=cv2.INTER_AREA)

    g1 = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
    # Fast path: if already well aligned (high correlation), skip warping distortion
    corr_raw = float(cv2.matchTemplate(g2, g1, cv2.TM_CCOEFF_NORMED)[0][0])
    if corr_raw >= 0.90:
        return cur_bgr, 0.0, round(corr_raw, 4)

    orb = cv2.ORB_create(nfeatures=600)
    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)
    if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
        return cur_bgr, 0.0, round(max(0.0, corr_raw), 4)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des2, des1), key=lambda m: m.distance)[:80]
    if len(matches) < 10:
        return cur_bgr, 0.0, round(max(0.0, corr_raw), 4)

    src = np.float32([kp2[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp1[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None or inliers is None or int(inliers.sum()) < 8:
        return cur_bgr, 0.0, round(max(0.0, corr_raw), 4)

    scale = float(np.hypot(M[0, 0], M[0, 1]))
    if not (0.78 <= scale <= 1.25):
        return cur_bgr, 0.0, round(max(0.0, corr_raw), 4)

    angle_deg = round(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), 2)
    warped = cv2.warpAffine(cur_bgr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gw = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    corr_w = float(cv2.matchTemplate(gw, g1, cv2.TM_CCOEFF_NORMED)[0][0])
    if corr_w >= corr_raw - 0.02:
        return warped, angle_deg, round(max(0.0, corr_w), 4)
    return cur_bgr, 0.0, round(max(0.0, corr_raw), 4)


def auto_propose_terminal_slots(bgr: np.ndarray, max_slots: int = 12) -> list[dict]:
    """
    OpenCV fallback connector/wire slot detector when VLM is offline:
    - Excludes dark green PCB solder-mask so we never box the entire circuit board!
    - Detects colorful wire harnesses / red / yellow / orange / blue / white PCB terminal headers.
    """
    H, W = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Exclude dark green PCB solder-mask (H in [36..95] and V < 155)
    is_green_pcb = (h_ch >= 36) & (h_ch <= 95) & (v_ch < 155)
    # 1) Vibrant non-PCB-green connectors/wires (red, orange, yellow, blue, bright green wire)
    color_mask = ((s_ch > 68) & (v_ch > 75) & (~is_green_pcb)).astype(np.uint8) * 255
    # 2) Bright white/cream plastic headers sitting on a dark PCB (high local contrast)
    pcb_region = cv2.dilate(is_green_pcb.astype(np.uint8) * 255, np.ones((25, 25), np.uint8))
    white_hdr = ((s_ch < 48) & (v_ch > 175) & (pcb_region > 0)).astype(np.uint8) * 255

    k_small = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, k_small)
    white_hdr = cv2.morphologyEx(white_hdr, cv2.MORPH_OPEN, k_small)
    comb = cv2.bitwise_or(color_mask, white_hdr)

    cnts, _ = cv2.findContours(comb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(90, int(H * W * 0.0005))
    max_box_area = int(H * W * 0.12)
    cands = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw * bh > max_box_area or bw > W * 0.45 or bh > H * 0.45:
            continue
        if max(bw, bh) / max(1.0, min(bw, bh)) > 7.5:
            continue
        cands.append((x, y, x + bw, y + bh, area))

    cands.sort(key=lambda b: (b[1] // max(1, H // 4), b[0]))  # Top-to-bottom row, then left-to-right
    slots = []
    for idx, (x1, y1, x2, y2, _) in enumerate(cands[:max_slots], start=1):
        cname, _ = _classify_wire_color_bgr(bgr[y1:y2, x1:x2])
        slots.append({
            "id": f"slot_{idx}",
            "label": f"Slot {idx} ({cname}线)",
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "expected_color": cname,
            "check_color": True,
        })

    # If no colored wires detected, create 4 evenly spaced central default slots for user adjustment
    if not slots:
        y1, y2 = int(H * 0.30), int(H * 0.72)
        margin = int(W * 0.14)
        span = max(40, (W - 2 * margin) // 4)
        for i in range(4):
            x1 = margin + i * span + 6
            x2 = min(W - 6, margin + (i + 1) * span - 6)
            cname, _ = _classify_wire_color_bgr(bgr[y1:y2, x1:x2])
            slots.append({
                "id": f"slot_{i + 1}",
                "label": f"Slot {i + 1} ({cname})",
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "expected_color": cname,
                "check_color": True,
            })
    return slots


def _draw_terminal_overlay(bgr: np.ndarray, slots: list[dict], results: list[dict] | None = None) -> np.ndarray:
    vis = bgr.copy()
    res_map = {r["slot_id"]: r for r in (results or [])}
    for i, s in enumerate(slots):
        x1, y1, x2, y2 = [int(v) for v in s["bbox"]]
        r = res_map.get(s.get("id"))
        if r is None:
            clr = (246, 130, 59)  # Blue template preview
            txt = f"S{i + 1}:{s.get('expected_color', '')}"
        elif r["ok"]:
            clr = (129, 185, 16)  # Green PASS
            txt = f"S{i + 1}:OK"
        else:
            clr = (68, 68, 239)  # Red NG
            txt = f"S{i + 1}:NG"
        cv2.rectangle(vis, (x1, y1), (x2, y2), clr, 2)
        cv2.putText(vis, txt, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, clr, 2, cv2.LINE_AA)
    return vis


class _TerminalWiringSession(BaseInspectionSession):
    def __init__(self, pack_data: dict):
        self.pack = pack_data
        self.ref_bgr = pack_data["ref_bgr"]
        self.slots = pack_data["slots"]
        self.params = pack_data["params"]
        self.last_res = None

    def process_frame(self, bgr: np.ndarray) -> dict:
        t0 = time.time()
        q = check_frame_quality(bgr, allow_dark_box=False)
        if not q["ok"]:
            vis = bgr.copy()
            cv2.putText(vis, "ENV_WARN: " + "; ".join(q["issues"]), (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 255), 2)
            self.last_res = {
                "overall": "ENV_WARN", "ng_count": 0, "checked_steps": len(self.slots),
                "defects": [{"step": 0, "reason": "环境/相机异常: " + "；".join(q["issues"])}],
                "ng_cards": [], "overview_bgr": vis, "angle_deg": 0.0, "ecc": 0.0,
                "total_ms": round((time.time() - t0) * 1000, 1),
                "metrics": {"quality_issues": q["issues"]},
            }
            return {
                "vis_bgr": vis, "step": 0, "total_steps": len(self.slots),
                "ng_count": 0, "angle_deg": 0.0, "ecc": 0.0, "status": "ENV_WARN", "events": [],
            }

        aligned, angle_deg, ecc = _align_to_reference(self.ref_bgr, bgr)
        H, W = aligned.shape[:2]

        # Global illumination gain normalization so +/-14% lighting drift never causes false alarms
        g_ref = cv2.cvtColor(self.ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g_cur = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gain = float(np.clip(g_ref.mean() / max(1.0, g_cur.mean()), 0.72, 1.38))
        aligned_norm = np.clip(aligned.astype(np.float32) * gain, 0, 255).astype(np.uint8)

        presence_ratio_th = float(self.params.get("presence_ratio_thresh", 0.42))
        presence_diff_th = float(self.params.get("presence_diff_thresh", 32.0))
        color_de_th = float(self.params.get("color_delta_thresh", 26.0))
        check_color_global = not bool(self.params.get("disable_color_check", False))

        slot_results = []
        defects = []
        ng_cards = []

        for idx, s in enumerate(self.slots, start=1):
            x1, y1, x2, y2 = [int(v) for v in s["bbox"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            roi = aligned_norm[y1:y2, x1:x2]
            ref_roi = self.ref_bgr[y1:y2, x1:x2]
            if roi.size == 0 or ref_roi.size == 0:
                continue

            feat = _slot_features(roi)
            base_edge = max(4.0, float(s.get("base_edge_energy", 12.0)))
            base_lab = np.array(s.get("base_lab", [128.0, 128.0, 128.0]), dtype=np.float32)
            cur_lab = np.array(feat["mean_lab"], dtype=np.float32)

            # Brightness-invariant chroma delta (a, b) + full Lab Delta-E
            de_ab = float(np.linalg.norm(cur_lab[1:] - base_lab[1:]))
            de_full = float(np.linalg.norm(cur_lab - base_lab))
            # Structural pixel difference vs golden slot
            mean_abs_diff = float(np.abs(roi.astype(np.float32) - ref_roi.astype(np.float32)).mean())
            edge_ratio = feat["edge_energy"] / base_edge

            reason = ""
            # 1. Presence check (missing terminal leaves flat uniform empty socket or huge structural drop)
            if (edge_ratio < presence_ratio_th and mean_abs_diff > presence_diff_th * 0.65) or (
                feat["std_val"] < 8.5 and mean_abs_diff > presence_diff_th * 0.75
            ):
                reason = f"{s.get('label', f'Slot {idx}')} 漏插/空槽 (特征比={edge_ratio:.2f})"
            # 2. Wire Color Order check (Lab chroma delta + color shift)
            elif check_color_global and s.get("check_color", True):
                exp_clr = s.get("expected_color", "")
                if de_ab > color_de_th or (de_full > color_de_th * 1.45 and exp_clr and feat["color_name"] != exp_clr):
                    reason = f"{s.get('label', f'Slot {idx}')} 线序/错色 (应为{exp_clr}，实测{feat['color_name']}，ΔE={de_ab:.1f})"

            ok = (reason == "")
            slot_results.append({"slot_id": s.get("id"), "ok": ok, "reason": reason, "de_ab": round(de_ab, 1), "edge_ratio": round(edge_ratio, 2)})
            if not ok:
                defects.append({
                    "step": idx, "region": s.get("label", f"Slot {idx}"),
                    "reason": reason, "bbox": [x1, y1, x2, y2],
                })
                # Side-by-side golden vs actual crop card
                pad = 12
                cy1, cy2 = max(0, y1 - pad), min(H, y2 + pad)
                cx1, cx2 = max(0, x1 - pad), min(W, x2 + pad)
                card = np.hstack([self.ref_bgr[cy1:cy2, cx1:cx2], aligned[cy1:cy2, cx1:cx2]])
                card = cv2.resize(card, (min(480, max(240, card.shape[1] * 2)), min(240, max(120, card.shape[0] * 2))))
                ng_cards.append({"step": idx, "reason": reason, "img_bgr": card})

        vis = _draw_terminal_overlay(aligned, self.slots, slot_results)
        # Side-by-side overview: golden template left, annotated actual right
        ref_vis = _draw_terminal_overlay(self.ref_bgr, self.slots, None)
        overview = np.hstack([ref_vis, vis])
        total_ms = round((time.time() - t0) * 1000.0, 1)

        plugin_ns = self.pack.get("plugin_ns", {})
        if "post_filter_defects" in plugin_ns:
            try:
                defects = plugin_ns["post_filter_defects"](defects, {"manifest": self.pack.get("manifest", {})})
            except Exception:
                pass

        self.last_res = {
            "overall": "PASS" if not defects else "NG",
            "ng_count": len(defects),
            "checked_steps": len(self.slots),
            "defects": defects,
            "ng_cards": ng_cards[:4],
            "overview_bgr": overview,
            "angle_deg": angle_deg,
            "ecc": ecc,
            "total_ms": total_ms,
            "metrics": {"slot_count": len(self.slots), "slot_results": slot_results},
        }
        return {
            "vis_bgr": vis, "step": len(self.slots), "total_steps": len(self.slots),
            "ng_count": len(defects), "angle_deg": angle_deg, "ecc": ecc,
            "status": "OK", "events": defects,
        }

    def finalize(self) -> dict:
        if self.last_res is not None:
            return self.last_res
        return {
            "overall": "ENV_WARN", "ng_count": 0, "checked_steps": 0,
            "defects": [{"step": 0, "reason": "未接收到有效图像帧"}],
            "ng_cards": [], "overview_bgr": self.ref_bgr.copy(),
            "angle_deg": 0.0, "ecc": 0.0, "total_ms": 0.0, "metrics": {},
        }


class TerminalWiringScene(SceneEngine):
    scene_type = "terminal_wiring"
    display_name = "端子防漏插与线序检测"
    input_mode = "single_frame"
    description = "适用于线束连接器/端子排，免训练检测端子漏插、空槽与导线颜色插序错误。"

    def get_param_schema(self) -> list[dict]:
        return [
            {"key": "presence_ratio_thresh", "label": "槽位存在特征比阈值", "type": "float", "min": 0.15, "max": 0.85, "step": 0.03, "default": 0.42, "desc": "实测槽位边缘能量低于标准该比例时报漏插"},
            {"key": "presence_diff_thresh", "label": "空槽差分阈值", "type": "int", "min": 12, "max": 90, "step": 2, "default": 32, "desc": "槽位与标准图平均像素差超过该值触发存在性告警"},
            {"key": "color_delta_thresh", "label": "线色 Lab 容差 (ΔE)", "type": "int", "min": 10, "max": 60, "step": 2, "default": 26, "desc": "导线颜色与标准槽位色差超过该值报线序错色"},
            {"key": "disable_color_check", "label": "仅查漏插(免色序)", "type": "bool", "default": False, "desc": "同色线束只查是否插到位、关闭颜色顺序判定"},
        ]

    def build_template(self, media_path: str, config: dict | None = None) -> dict:
        cfg = config or {}
        ref_bgr = _load_single_frame(media_path, max_w=int(cfg.get("target_w", 720)))
        H, W = ref_bgr.shape[:2]
        raw_slots = cfg.get("slots") or cfg.get("annotations") or auto_propose_terminal_slots(ref_bgr)

        enriched_slots = []
        for idx, s in enumerate(raw_slots, start=1):
            x1, y1, x2, y2 = [int(v) for v in s["bbox"]]
            x1, y1 = max(0, min(W - 2, x1)), max(0, min(H - 2, y1))
            x2, y2 = max(x1 + 2, min(W, x2)), max(y1 + 2, min(H, y2))
            feat = _slot_features(ref_bgr[y1:y2, x1:x2])
            enriched_slots.append({
                "id": s.get("id") or f"slot_{idx}",
                "label": s.get("label") or f"Slot {idx} ({feat['color_name']}线)",
                "bbox": [x1, y1, x2, y2],
                "expected_color": s.get("expected_color") or feat["color_name"],
                "check_color": bool(s.get("check_color", True)),
                "base_edge_energy": feat["edge_energy"],
                "base_std_val": feat["std_val"],
                "base_lab": feat["mean_lab"],
            })

        params = {
            "presence_ratio_thresh": 0.42,
            "presence_diff_thresh": 32,
            "color_delta_thresh": 26,
            "disable_color_check": False,
            "target_w": W,
            "fps": 1.0,
            "lit_thresh": 0,
            "is_nondark": True,
        }
        for k, v in (cfg.get("param_overrides") or {}).items():
            if v is not None:
                params[k] = v

        preview_bgr = _draw_terminal_overlay(ref_bgr, enriched_slots, None)
        return {
            "scene_type": self.scene_type,
            "input_mode": self.input_mode,
            "params": params,
            "ref_bgr": ref_bgr,
            "slots": enriched_slots,
            "steps": [],
            "preview_bgr": preview_bgr,
        }

    def create_session(self, pack_data: dict, fps: float = 1.0) -> BaseInspectionSession:
        return _TerminalWiringSession(pack_data)

    def run_guard_scenarios(self, base_pack: dict, cand_pack: dict, media_path: str, fp_media_path: str | None = None, save_ov_fn=None) -> list[dict]:
        ref_bgr = cand_pack["ref_bgr"]
        H, W = ref_bgr.shape[:2]
        slots = cand_pack["slots"]

        def _run_one(img):
            s = self.create_session(cand_pack)
            s.process_frame(img)
            return s.finalize()

        def _sv(tag, bgr):
            return save_ov_fn(tag, bgr) if save_ov_fn else ""

        matrix = []
        # 1. FP elimination (if provided)
        if fp_media_path and os.path.isfile(fp_media_path):
            fp_img = _load_single_frame(fp_media_path, max_w=W)
            sb = self.create_session(base_pack); sb.process_frame(fp_img); rb = sb.finalize()
            ra = _run_one(fp_img)
            matrix.append({
                "key": "fp_eliminate", "group": "误判消除",
                "label": f"现场反推样本 ({os.path.basename(fp_media_path)[:18]})",
                "expected": "PASS", "before": rb["overall"], "actual": ra["overall"],
                "ng_count": ra["ng_count"], "checked_steps": ra["checked_steps"],
                "angle_deg": ra["angle_deg"], "ecc": ra["ecc"], "total_ms": ra["total_ms"],
                "passed": ra["overall"] == "PASS", "critical": False, "overview_rel": _sv("fp", ra["overview_bgr"]),
            })

        # 2. Slight rotation (+4.5 deg) robustness
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), 4.5, 1.0)
        rot_img = cv2.warpAffine(ref_bgr, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
        rt = _run_one(rot_img)
        matrix.append({
            "key": "tilt", "group": "良品稳健", "label": "良品微倾斜 +4.5°",
            "expected": "PASS", "before": "PASS", "actual": rt["overall"],
            "ng_count": rt["ng_count"], "checked_steps": rt["checked_steps"],
            "angle_deg": rt["angle_deg"], "ecc": rt["ecc"], "total_ms": rt["total_ms"],
            "passed": rt["overall"] == "PASS", "critical": True, "overview_rel": _sv("tilt", rt["overview_bgr"]),
        })

        # 3. Brightness drop (-14%) robustness
        dark_img = np.clip(ref_bgr.astype(np.float32) * 0.86, 0, 255).astype(np.uint8)
        rd = _run_one(dark_img)
        matrix.append({
            "key": "brightness", "group": "良品稳健", "label": "暗光波动 -14%",
            "expected": "PASS", "before": "PASS", "actual": rd["overall"],
            "ng_count": rd["ng_count"], "checked_steps": rd["checked_steps"],
            "angle_deg": rd["angle_deg"], "ecc": rd["ecc"], "total_ms": rd["total_ms"],
            "passed": rd["overall"] == "PASS", "critical": True, "overview_rel": _sv("dark", rd["overview_bgr"]),
        })

        # 4. Anti-Leakage Redline 1: Missing Terminal (erase mid slot to uniform housing gray)
        if slots:
            miss_img = ref_bgr.copy()
            st = slots[len(slots) // 2]
            x1, y1, x2, y2 = [int(v) for v in st["bbox"]]
            # Fill with flat dark/gray empty socket color
            miss_img[y1:y2, x1:x2] = (34, 34, 34)
            rm = _run_one(miss_img)
            matrix.append({
                "key": "missing_terminal", "group": "防漏检红线",
                "label": f"模拟漏插 ({st.get('label', 'Slot')})",
                "expected": "NG", "before": "拦截",
                "actual": "拦截" if rm["overall"] == "NG" else "漏检(PASS)",
                "ng_count": rm["ng_count"], "checked_steps": rm["checked_steps"],
                "angle_deg": rm["angle_deg"], "ecc": rm["ecc"], "total_ms": rm["total_ms"],
                "passed": rm["overall"] == "NG", "critical": True, "overview_rel": _sv("miss", rm["overview_bgr"]),
            })

        # 5. Anti-Leakage Redline 2: Swapped Wire Order (if color check enabled and >=2 distinct-color slots)
        if not cand_pack["params"].get("disable_color_check") and len(slots) >= 2:
            sa, sb = slots[0], slots[-1]
            for j in range(1, len(slots)):
                if slots[j].get("expected_color") != sa.get("expected_color"):
                    sb = slots[j]
                    break
            swap_img = ref_bgr.copy()
            ax1, ay1, ax2, ay2 = [int(v) for v in sa["bbox"]]
            bx1, by1, bx2, by2 = [int(v) for v in sb["bbox"]]
            patch_a = ref_bgr[ay1:ay2, ax1:ax2].copy()
            patch_b = ref_bgr[by1:by2, bx1:bx2].copy()
            swap_img[ay1:ay2, ax1:ax2] = cv2.resize(patch_b, (ax2 - ax1, ay2 - ay1))
            swap_img[by1:by2, bx1:bx2] = cv2.resize(patch_a, (bx2 - bx1, by2 - by1))
            rs = _run_one(swap_img)
            matrix.append({
                "key": "swap_wire", "group": "防漏检红线",
                "label": f"模拟线序错插 ({sa.get('expected_color')}↔{sb.get('expected_color')})",
                "expected": "NG", "before": "拦截",
                "actual": "拦截" if rs["overall"] == "NG" else "漏检(PASS)",
                "ng_count": rs["ng_count"], "checked_steps": rs["checked_steps"],
                "angle_deg": rs["angle_deg"], "ecc": rs["ecc"], "total_ms": rs["total_ms"],
                "passed": rs["overall"] == "NG", "critical": True, "overview_rel": _sv("swap", rs["overview_bgr"]),
            })
        return matrix


register_scene(TerminalWiringScene())
