"""
Scene Plugin #3: Surface & Appearance Defect Inspection (surface_defect).
Supports TWO seamless modes inside the same standard .zip pack:
  1. template_diff : Zero-training alignment + illumination-normalized diff + ROI zone check
  2. onnx          : Universal ONNX Runtime (YOLO detection / Anomalib PatchCore heatmap / OK-NG classifier)
Includes Online Frame Quality Gate (ENV_WARN) and Synthetic Scratch + Stain Anti-Leakage Redlines.
"""
import os
import time
from collections import Counter
import cv2
import numpy as np

from core.runtime.quality_gate import check_frame_quality
from core.runtime.onnx_runner import OnnxModelRunner
from core.scenes.terminal_wiring import _load_single_frame, _align_to_reference
from core.scenes.base import SceneEngine, BaseInspectionSession, register_scene


def _draw_surface_overlay(
    bgr: np.ndarray, zones: list[dict], defects: list[dict], heatmap: np.ndarray | None = None,
    box_color: tuple[int, int, int] = (68, 68, 239), seg_masks: list[np.ndarray] | None = None,
) -> np.ndarray:
    vis = bgr.copy()
    if heatmap is not None and heatmap.shape[:2] == vis.shape[:2]:
        h_norm = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
        cm = cv2.applyColorMap(h_norm, cv2.COLORMAP_JET)
        mask = (h_norm > 60)[:, :, None]
        vis = np.where(mask, cv2.addWeighted(vis, 0.58, cm, 0.42, 0), vis)

    if seg_masks:
        tint = np.zeros_like(vis)
        tint[:, :] = box_color
        for sm in seg_masks:
            if sm is not None and sm.shape[:2] == vis.shape[:2]:
                m_bool = sm > 0
                vis = np.where(m_bool[:, :, None], cv2.addWeighted(vis, 0.65, tint, 0.35, 0), vis)
                cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cnts, -1, box_color, 2)

    for z in zones:
        x1, y1, x2, y2 = [int(v) for v in z["bbox"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (246, 130, 59), 1)
    for d in defects:
        x1, y1, x2, y2 = [int(v) for v in d.get("bbox", [0, 0, 10, 10])]
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(vis, d.get("region", "NG"), (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, box_color, 2, cv2.LINE_AA)
    return vis


_STATE_NG_KEYWORDS = ("_ng", "ng", "反插", "浮高", "歪斜", "不良", "异常", "破损", "漏焊", "虚焊")


def _align_rigid_ref_to_cur(ref_bgr: np.ndarray | None, cur_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Fast SIFT+RANSAC rigid affine transform mapping ref_bgr coordinates -> cur_bgr coordinates."""
    if ref_bgr is None or ref_bgr.size == 0 or cur_bgr.size == 0:
        return np.eye(2, 3, dtype=np.float32), 0.0
    try:
        rH, rW = ref_bgr.shape[:2]
        cH, cW = cur_bgr.shape[:2]
        scale = min(1.0, 720.0 / float(max(rH, rW, cH, cW)))
        g1 = cv2.cvtColor(cv2.resize(ref_bgr, (int(rW * scale), int(rH * scale))), cv2.COLOR_BGR2GRAY) if scale < 1.0 else cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(cv2.resize(cur_bgr, (int(cW * scale), int(cH * scale))), cv2.COLOR_BGR2GRAY) if scale < 1.0 else cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create(nfeatures=1200)
        kp1, des1 = sift.detectAndCompute(g1, None)
        kp2, des2 = sift.detectAndCompute(g2, None)
        if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
            return np.eye(2, 3, dtype=np.float32), 0.0
        knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2)
        good = [m for m, n in knn if m.distance < 0.72 * n.distance]
        if len(good) < 8:
            return np.eye(2, 3, dtype=np.float32), 0.0
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good]) / scale
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good]) / scale
        M, mask = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        if M is None or (mask is not None and int(mask.sum()) < 8):
            return np.eye(2, 3, dtype=np.float32), 0.0
        ang = round(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), 2)
        return M.astype(np.float32), ang
    except Exception:
        return np.eye(2, 3, dtype=np.float32), 0.0


def _split_boards_if_needed(bgr: np.ndarray, crop_mode: str) -> list[np.ndarray]:
    """Keep Edge inference identical to single-board training when board_crop_mode='auto_split_3'."""
    if crop_mode != "auto_split_3":
        return [bgr]
    H, W = bgr.shape[:2]
    # Only split when incoming frame is a wide multi-board shot; single portrait board passes straight through
    if W <= H * 1.08:
        return [bgr]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    fg = (((hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 105) & (hsv[:, :, 1] >= 40)) | (hsv[:, :, 2] < 55)).astype(np.uint8) * 255
    bdr = max(8, min(H, W) // 50)
    fg[:bdr, :] = 0; fg[-bdr:, :] = 0; fg[:, :bdr] = 0; fg[:, -bdr:] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((35, 35), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return [bgr]
    x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    if w < W * 0.45 or h < H * 0.30:
        return [bgr]
    bw = w // 3
    pad = max(12, int(bw * 0.05))
    return [
        bgr[max(0, y - pad):min(H, y + h + pad), max(0, x + i * bw - pad):min(W, x + (i + 1) * bw + pad)].copy()
        for i in range(3)
    ]


def _is_state_ng_label(label: str) -> bool:
    low = (label or "").strip().lower()
    return any(low.endswith(k) or k in low for k in _STATE_NG_KEYWORDS)


class _SurfaceDefectSession(BaseInspectionSession):
    def __init__(self, pack_data: dict):
        self.pack = pack_data
        self.ref_bgr = pack_data.get("ref_bgr")
        self.zones = pack_data.get("roi_zones") or []
        self.params = pack_data["params"]
        self.onnx_runner = pack_data.get("onnx_runner")
        self.last_res = None

    def _eval_onnx_board(self, bgr: np.ndarray, board_tag: str = "") -> tuple[str, list[dict], np.ndarray, dict, float]:
        out = self.onnx_runner.infer(bgr, self.params)
        detections = out["defects"]
        defects = list(detections)
        overall = out["overall"]
        box_color = (68, 68, 239)
        jmode = (self.params.get("judgement_mode") or "").strip().lower()
        expected_counts = self.params.get("expected_counts")
        canonical_slots = self.params.get("canonical_slots") or []
        if not jmode:
            if canonical_slots:
                jmode = "slot_check"
            elif expected_counts is not None:
                jmode = "counting"
            else:
                jmode = "defect"

        metrics = {
            "mode": "onnx",
            "judgement_mode": jmode,
            "protocol": self.onnx_runner.protocol,
            "score": out["score"],
            "infer_ms": out["infer_ms"],
            "detections": detections,
        }
        angle_deg = 0.0
        ng_slot_boxes: list[dict] = []

        if jmode == "slot_check" and canonical_slots:
            H, W = bgr.shape[:2]
            ref_h, ref_w = (self.ref_bgr.shape[:2] if self.ref_bgr is not None else (H, W))
            M, angle_deg = _align_rigid_ref_to_cur(self.ref_bgr, bgr)
            defects = []
            slot_results = []
            for idx, sl in enumerate(canonical_slots, start=1):
                exp_cls = str(sl.get("expected_class") or sl.get("label") or "").strip()
                slot_name = str(sl.get("id") or sl.get("slot") or f"Slot {idx}")
                bb = sl.get("bbox_norm")
                if isinstance(bb, (list, tuple)) and len(bb) == 4:
                    rx1, ry1, rx2, ry2 = bb[0] * ref_w, bb[1] * ref_h, bb[2] * ref_w, bb[3] * ref_h
                else:
                    rx1, ry1, rx2, ry2 = [float(v) for v in (sl.get("bbox") or [0, 0, 10, 10])]
                pts = np.array([[rx1, ry1, 1], [rx2, ry1, 1], [rx2, ry2, 1], [rx1, ry2, 1]], dtype=np.float32) @ M.T
                sx1, sy1 = max(0.0, float(pts[:, 0].min())), max(0.0, float(pts[:, 1].min()))
                sx2, sy2 = min(float(W - 1), float(pts[:, 0].max())), min(float(H - 1), float(pts[:, 1].max()))
                best_det, best_iou = None, 0.0
                for d in detections:
                    dx1, dy1, dx2, dy2 = [float(v) for v in d["bbox"]]
                    ix1, iy1, ix2, iy2 = max(sx1, dx1), max(sy1, dy1), min(sx2, dx2), min(sy2, dy2)
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    union = max(1.0, (sx2 - sx1) * (sy2 - sy1) + (dx2 - dx1) * (dy2 - dy1) - inter)
                    iou = inter / union
                    if iou > best_iou:
                        best_iou, best_det = iou, d
                if best_det is None or best_iou < 0.18:
                    d_item = {
                        "step": idx, "region": f"{board_tag}{slot_name}",
                        "bbox": [int(sx1), int(sy1), int(sx2), int(sy2)],
                        "reason": f"{board_tag}槽位 {slot_name} 漏装 {exp_cls}",
                    }
                    defects.append(d_item)
                    ng_slot_boxes.append(d_item)
                    slot_results.append({"slot": slot_name, "expected": exp_cls, "actual": "missing", "ok": False})
                elif best_det["region"] != exp_cls:
                    d_item = {
                        "step": idx, "region": f"{board_tag}{slot_name}",
                        "bbox": [int(sx1), int(sy1), int(sx2), int(sy2)],
                        "reason": f"{board_tag}槽位 {slot_name} 错装：应 {exp_cls}，实检 {best_det['region']}",
                    }
                    defects.append(d_item)
                    ng_slot_boxes.append(d_item)
                    slot_results.append({"slot": slot_name, "expected": exp_cls, "actual": best_det["region"], "ok": False})
                else:
                    # Anti-shortcut presence cross-check against template patch (catches missing parts even if YOLO overfit context!)
                    is_empty_shortcut = False
                    if self.ref_bgr is not None:
                        try:
                            from hub.services.inspection_spec import patch_presence_similarity
                            p_ref = self.ref_bgr[max(0, int(ry1)):min(ref_h, int(ry2)), max(0, int(rx1)):min(ref_w, int(rx2))]
                            p_cur = bgr[max(0, int(sy1)):min(H, int(sy2)), max(0, int(sx1)):min(W, int(sx2))]
                            psim, cdiff = patch_presence_similarity(p_ref, p_cur)
                            if (psim < 0.27 and cdiff >= 5.5) or psim < 0.16:
                                is_empty_shortcut = True
                        except Exception:
                            pass
                    if is_empty_shortcut:
                        d_item = {
                            "step": idx, "region": f"{board_tag}{slot_name}",
                            "bbox": [int(sx1), int(sy1), int(sx2), int(sy2)],
                            "reason": f"{board_tag}槽位 {slot_name} 疑似空位缺件 ({exp_cls})",
                        }
                        defects.append(d_item)
                        ng_slot_boxes.append(d_item)
                        slot_results.append({"slot": slot_name, "expected": exp_cls, "actual": "empty_pad", "ok": False})
                    else:
                        slot_results.append({"slot": slot_name, "expected": exp_cls, "actual": best_det["region"], "ok": True})
            overall = "NG" if defects else "PASS"
            box_color = (73, 190, 97)
            metrics["slot_results"] = slot_results
        elif jmode == "state_check":
            ng_dets = [d for d in detections if _is_state_ng_label(d.get("region", ""))]
            defects = [
                {**d, "region": f"{board_tag}{d['region']}", "reason": f"{board_tag}检出不良状态 {d['region']} (conf={d.get('score', 0):.2f})"}
                for d in ng_dets
            ]
            if expected_counts:
                counts = Counter(item["region"] for item in detections)
                for label, exp in expected_counts.items():
                    if _is_state_ng_label(label):
                        continue
                    act = counts[label]
                    if act != int(exp):
                        defects.append({
                            "step": 1, "region": f"{board_tag}{label}",
                            "expected_count": int(exp), "detected_count": act,
                            "reason": f"{board_tag}{label} 应有 {exp} 个，实检 {act} 个",
                        })
            overall = "NG" if defects else "PASS"
            box_color = (73, 190, 97)
        elif jmode == "counting" and expected_counts is not None:
            counts = Counter(item["region"] for item in detections)
            labels = dict.fromkeys((*expected_counts, *counts))
            defects = []
            for label in labels:
                expected, actual = expected_counts.get(label, 0), counts[label]
                if actual != expected:
                    defects.append({
                        "step": 1, "region": f"{board_tag}{label}", "expected_count": expected, "detected_count": actual,
                        "reason": f"{board_tag}{label} 应有 {expected} 个，检出 {actual} 个",
                    })
            overall = "NG" if defects else "PASS"
            box_color = (73, 190, 97)
            metrics.update(expected_counts=expected_counts, detected_counts={label: counts[label] for label in labels})
        else:
            if board_tag:
                defects = [{**d, "region": f"{board_tag}{d['region']}", "reason": f"{board_tag}{d['reason']}"} for d in defects]

        vis = _draw_surface_overlay(
            bgr, self.zones if jmode == "defect" else [], detections, heatmap=out.get("heatmap"),
            box_color=box_color, seg_masks=out.get("seg_masks"),
        )
        for nb in ng_slot_boxes:
            x1, y1, x2, y2 = nb["bbox"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (68, 68, 239), 3)
            cv2.putText(vis, "NG", (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (68, 68, 239), 2, cv2.LINE_AA)
        return overall, defects, vis, metrics, angle_deg

    def process_frame(self, bgr: np.ndarray) -> dict:
        t0 = time.time()
        q = check_frame_quality(bgr, allow_dark_box=False)
        if not q["ok"]:
            vis = bgr.copy()
            cv2.putText(vis, "ENV_WARN: " + "; ".join(q["issues"]), (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 255), 2)
            self.last_res = {
                "overall": "ENV_WARN", "ng_count": 0, "checked_steps": max(1, len(self.zones)),
                "defects": [{"step": 0, "reason": "环境/相机异常: " + "；".join(q["issues"])}],
                "ng_cards": [], "overview_bgr": vis, "angle_deg": 0.0, "ecc": 0.0,
                "total_ms": round((time.time() - t0) * 1000, 1),
                "metrics": {"quality_issues": q["issues"]},
            }
            return {
                "vis_bgr": vis, "step": 0, "total_steps": 1,
                "ng_count": 0, "angle_deg": 0.0, "ecc": 0.0, "status": "ENV_WARN", "events": [],
            }

        # Mode A: ONNX Deep Learning Runtime (supports single-board & auto_split_3 multi-board!)
        if self.onnx_runner is not None:
            crop_mode = str(self.params.get("board_crop_mode") or "none")
            boards = _split_boards_if_needed(bgr, crop_mode)
            if len(boards) == 1:
                overall, defects, vis, metrics, angle_deg = self._eval_onnx_board(boards[0])
            else:
                all_defects, vis_list, sub_metrics = [], [], []
                angle_deg = 0.0
                for b_idx, b_img in enumerate(boards, start=1):
                    ov_i, def_i, vis_i, met_i, ang_i = self._eval_onnx_board(b_img, board_tag=f"[板#{b_idx}] ")
                    all_defects.extend(def_i)
                    vis_list.append(vis_i)
                    sub_metrics.append({"board": b_idx, "overall": ov_i, "ng_count": len(def_i)})
                    angle_deg = ang_i
                defects = all_defects
                overall = "NG" if defects else "PASS"
                th = min(v.shape[0] for v in vis_list)
                vis = np.hstack([cv2.resize(v, (int(v.shape[1] * th / v.shape[0]), th)) for v in vis_list])
                metrics = {"mode": "onnx", "board_crop_mode": crop_mode, "boards": sub_metrics, "judgement_mode": self.params.get("judgement_mode", "counting")}

            overview = np.hstack([self.ref_bgr, cv2.resize(vis, (self.ref_bgr.shape[1], self.ref_bgr.shape[0]))]) if (self.ref_bgr is not None and len(boards) == 1) else vis
            total_ms = round((time.time() - t0) * 1000.0, 1)
            self.last_res = {
                "overall": overall, "ng_count": len(defects), "checked_steps": len(boards),
                "defects": defects, "ng_cards": [], "overview_bgr": overview,
                "angle_deg": angle_deg, "ecc": 1.0, "total_ms": total_ms,
                "metrics": metrics,
            }
            return {
                "vis_bgr": vis, "step": 1, "total_steps": len(boards),
                "ng_count": len(defects), "angle_deg": angle_deg, "ecc": 1.0, "status": "OK", "events": defects,
            }

        # Mode B: Illumination-Normalized Template Alignment Diff
        aligned, angle_deg, ecc = _align_to_reference(self.ref_bgr, bgr)
        H, W = aligned.shape[:2]

        # Global brightness gain compensation so +/-14% lighting drift doesn't cause false alarms
        g_ref = cv2.cvtColor(self.ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g_cur = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gain = float(np.clip(g_ref.mean() / max(1.0, g_cur.mean()), 0.72, 1.38))
        cur_norm = np.clip(aligned.astype(np.float32) * gain, 0, 255).astype(np.uint8)

        diff = cv2.absdiff(cv2.GaussianBlur(self.ref_bgr, (3, 3), 0), cv2.GaussianBlur(cur_norm, (3, 3), 0)).max(axis=2)
        diff_th = int(self.params.get("diff_thresh", 34))
        min_area = int(self.params.get("min_defect_area", 65))

        # Apply ROI zone mask (exclude outer 3% border to avoid warp edge artifacts)
        roi_mask = np.zeros((H, W), dtype=np.uint8)
        if self.zones:
            for z in self.zones:
                x1, y1, x2, y2 = [int(v) for v in z["bbox"]]
                roi_mask[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = 255
        else:
            pad_y, pad_x = max(6, H // 25), max(6, W // 25)
            roi_mask[pad_y:H - pad_y, pad_x:W - pad_x] = 255

        bin_mask = ((diff >= diff_th) & (roi_mask > 0)).astype(np.uint8) * 255
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        defects = []
        ng_cards = []
        for idx, c in enumerate(cnts, start=1):
            area = int(cv2.contourArea(c))
            if area < min_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            peak = int(diff[by:by + bh, bx:bx + bw].max())
            aspect = max(bw, bh) / max(1.0, min(bw, bh))
            kind_lbl = "表面划痕/线状异物" if aspect >= 3.2 else "表面脏污/缺损异物"
            reason = f"{kind_lbl} (面积={area}px, 对比差={peak})"
            defects.append({
                "step": idx, "region": f"瑕疵 #{idx}",
                "reason": reason, "area": area, "bbox": [bx, by, bx + bw, by + bh],
            })
            pad = 18
            cy1, cy2 = max(0, by - pad), min(H, by + bh + pad)
            cx1, cx2 = max(0, bx - pad), min(W, bx + bw + pad)
            card = np.hstack([self.ref_bgr[cy1:cy2, cx1:cx2], aligned[cy1:cy2, cx1:cx2]])
            ng_cards.append({"step": idx, "reason": reason, "img_bgr": card})

        plugin_ns = self.pack.get("plugin_ns", {})
        if "post_filter_defects" in plugin_ns:
            try:
                defects = plugin_ns["post_filter_defects"](defects, {"manifest": self.pack.get("manifest", {})})
            except Exception:
                pass

        vis = _draw_surface_overlay(aligned, self.zones, defects)
        overview = np.hstack([self.ref_bgr, vis])
        total_ms = round((time.time() - t0) * 1000.0, 1)

        self.last_res = {
            "overall": "PASS" if not defects else "NG",
            "ng_count": len(defects),
            "checked_steps": max(1, len(self.zones)),
            "defects": defects,
            "ng_cards": ng_cards[:4],
            "overview_bgr": overview,
            "angle_deg": angle_deg,
            "ecc": ecc,
            "total_ms": total_ms,
            "metrics": {"mode": "template_diff", "gain": round(gain, 3), "defect_count": len(defects)},
        }
        return {
            "vis_bgr": vis, "step": 1, "total_steps": 1,
            "ng_count": len(defects), "angle_deg": angle_deg, "ecc": ecc,
            "status": "OK", "events": defects,
        }

    def finalize(self) -> dict:
        if self.last_res is not None:
            return self.last_res
        fallback = self.ref_bgr.copy() if self.ref_bgr is not None else np.zeros((240, 320, 3), dtype=np.uint8)
        return {
            "overall": "ENV_WARN", "ng_count": 0, "checked_steps": 0,
            "defects": [{"step": 0, "reason": "未接收到有效图像帧"}],
            "ng_cards": [], "overview_bgr": fallback, "angle_deg": 0.0, "ecc": 0.0, "total_ms": 0.0, "metrics": {},
        }


class SurfaceDefectScene(SceneEngine):
    scene_type = "surface_defect"
    display_name = "外观瑕疵检测 (差分 / ONNX)"
    input_mode = "single_frame"
    description = "适用于外壳划痕、脏污、缺件、丝印异常，支持免训练模板差分或导入 YOLO/PatchCore ONNX 模型。"

    def get_param_schema(self) -> list[dict]:
        return [
            {"key": "conf_thresh", "label": "ONNX 置信度阈值", "type": "float", "min": 0.10, "max": 0.95, "step": 0.05, "default": 0.35, "desc": "YOLO/ONNX 目标检测置信度门限"},
            {"key": "diff_thresh", "label": "差分灰度阈值", "type": "int", "min": 12, "max": 120, "step": 2, "default": 34, "desc": "模板差分模式：像素变化超过该值判定为异常"},
            {"key": "min_defect_area", "label": "最小瑕疵面积(px)", "type": "int", "min": 16, "max": 800, "step": 10, "default": 65, "desc": "过滤微小噪点，大于该面积判定为不良"},
            {"key": "anomaly_score_thresh", "label": "ONNX 异常分阈值", "type": "float", "min": 0.10, "max": 0.95, "step": 0.05, "default": 0.50, "desc": "ONNX 异常热力图判定门限"},
        ]

    def build_template(self, media_path: str, config: dict | None = None) -> dict:
        cfg = config or {}
        ref_bgr = _load_single_frame(media_path, max_w=int(cfg.get("target_w", 720)))
        H, W = ref_bgr.shape[:2]
        zones = []
        for idx, z in enumerate(cfg.get("roi_zones") or cfg.get("annotations") or [], start=1):
            x1, y1, x2, y2 = [int(v) for v in z["bbox"]]
            zones.append({
                "id": z.get("id") or f"zone_{idx}",
                "label": z.get("label") or f"检测区 {idx}",
                "bbox": [max(0, x1), max(0, y1), min(W, x2), min(H, y2)],
            })

        params = {
            "diff_thresh": 34,
            "min_defect_area": 65,
            "anomaly_score_thresh": 0.50,
            "target_w": W,
            "fps": 1.0,
            "lit_thresh": 0,
            "is_nondark": True,
        }
        for k, v in (cfg.get("param_overrides") or {}).items():
            if v is not None:
                params[k] = v

        preview_bgr = _draw_surface_overlay(ref_bgr, zones, [])
        return {
            "scene_type": self.scene_type,
            "input_mode": self.input_mode,
            "params": params,
            "ref_bgr": ref_bgr,
            "roi_zones": zones,
            "onnx_bytes": cfg.get("onnx_bytes"),
            "onnx_spec": cfg.get("onnx_spec") or {},
            "steps": [],
            "preview_bgr": preview_bgr,
        }

    def create_session(self, pack_data: dict, fps: float = 1.0) -> BaseInspectionSession:
        return _SurfaceDefectSession(pack_data)

    def run_guard_scenarios(self, base_pack: dict, cand_pack: dict, media_path: str, fp_media_path: str | None = None, save_ov_fn=None) -> list[dict]:
        ref_bgr = cand_pack.get("ref_bgr")
        if ref_bgr is None:
            ref_bgr = _load_single_frame(media_path, max_w=720)
        H, W = ref_bgr.shape[:2]
        zones = cand_pack.get("roi_zones") or []

        def _run_one(img):
            s = self.create_session(cand_pack)
            s.process_frame(img)
            return s.finalize()

        def _sv(tag, bgr):
            return save_ov_fn(tag, bgr) if save_ov_fn else ""

        # Pick target center inside first ROI zone (or image center) for synthetic scratch/stain
        if zones:
            x1, y1, x2, y2 = [int(v) for v in zones[0]["bbox"]]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            span = max(24, min(x2 - x1, y2 - y1) // 3)
        else:
            cx, cy = W // 2, H // 2
            span = max(30, min(W, H) // 5)

        matrix = []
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

        # ONNX Mode Guard Matrix (Baseline Good + Brightness Drift + Synthetic Missing-Part / Defect Redline)
        if cand_pack.get("onnx_runner") is not None:
            r_ref = _run_one(ref_bgr)
            matrix.append({
                "key": "onnx_ref", "group": "良品稳健", "label": "基准样图 ONNX 实测",
                "expected": "PASS", "before": "PASS", "actual": r_ref["overall"],
                "ng_count": r_ref["ng_count"], "checked_steps": 1,
                "angle_deg": 0.0, "ecc": 1.0, "total_ms": r_ref["total_ms"],
                "passed": r_ref["overall"] == "PASS", "critical": True, "overview_rel": _sv("onnx_ref", r_ref["overview_bgr"]),
            })
            dark_img = np.clip(ref_bgr.astype(np.float32) * 0.86, 0, 255).astype(np.uint8)
            r_dk = _run_one(dark_img)
            matrix.append({
                "key": "brightness", "group": "良品稳健", "label": "暗光波动 -14%",
                "expected": "PASS", "before": "PASS", "actual": r_dk["overall"],
                "ng_count": r_dk["ng_count"], "checked_steps": 1,
                "angle_deg": 0.0, "ecc": 1.0, "total_ms": r_dk["total_ms"],
                "passed": r_dk["overall"] == "PASS", "critical": True, "overview_rel": _sv("onnx_dark", r_dk["overview_bgr"]),
            })
            exp_counts = cand_pack.get("params", {}).get("expected_counts")
            jmode = (cand_pack.get("params", {}).get("judgement_mode") or "").strip().lower()
            dets = (r_ref.get("metrics") or {}).get("detections") or []
            if (exp_counts is not None or jmode in ("slot_check", "state_check")) and dets:
                miss_img = ref_bgr.copy()
                bx1, by1, bx2, by2 = [int(v) for v in dets[0]["bbox"]]
                pad = 6
                py1, py2 = max(0, by1 - pad), min(H, by2 + pad)
                px1, px2 = max(0, bx1 - pad), min(W, bx2 + pad)
                border_color = tuple(int(c) for c in np.median(ref_bgr[max(0, py1 - 8):min(H, py1 + 2), px1:px2].reshape(-1, 3), axis=0)) if py1 > 4 else (45, 75, 45)
                cv2.rectangle(miss_img, (px1, py1), (px2, py2), border_color, -1)
                r_miss = _run_one(miss_img)
                matrix.append({
                    "key": "onnx_missing", "group": "防漏检红线",
                    "label": f"模拟缺件抹除 ({dets[0].get('region', '目标')})",
                    "expected": "NG", "before": "拦截",
                    "actual": "拦截" if r_miss["overall"] == "NG" else "漏检(PASS)",
                    "ng_count": r_miss["ng_count"], "checked_steps": 1,
                    "angle_deg": 0.0, "ecc": 1.0, "total_ms": r_miss["total_ms"],
                    "passed": r_miss["overall"] == "NG", "critical": True, "overview_rel": _sv("onnx_miss", r_miss["overview_bgr"]),
                })
            # Slot-Check Anti-Swap Redline: swap 2 detections of different classes -> MUST trigger NG!
            if jmode == "slot_check" and len(dets) >= 2:
                d_a = dets[0]
                d_b = next((d for d in dets[1:] if d.get("region") != d_a.get("region")), None)
                if d_b is not None:
                    swap_img = ref_bgr.copy()
                    ax1, ay1, ax2, ay2 = [max(0, int(v)) for v in d_a["bbox"]]
                    bx1, by1, bx2, by2 = [max(0, int(v)) for v in d_b["bbox"]]
                    if (ax2 - ax1) > 8 and (ay2 - ay1) > 8 and (bx2 - bx1) > 8 and (by2 - by1) > 8:
                        pa = ref_bgr[ay1:ay2, ax1:ax2].copy()
                        pb = ref_bgr[by1:by2, bx1:bx2].copy()
                        swap_img[ay1:ay2, ax1:ax2] = cv2.resize(pb, (ax2 - ax1, ay2 - ay1))
                        swap_img[by1:by2, bx1:bx2] = cv2.resize(pa, (bx2 - bx1, by2 - by1))
                        r_sw = _run_one(swap_img)
                        matrix.append({
                            "key": "onnx_swap", "group": "防错插红线",
                            "label": f"模拟错插互换 ({d_a.get('region')} <-> {d_b.get('region')})",
                            "expected": "NG", "before": "拦截",
                            "actual": "拦截" if r_sw["overall"] == "NG" else "漏检(PASS)",
                            "ng_count": r_sw["ng_count"], "checked_steps": 1,
                            "angle_deg": 0.0, "ecc": 1.0, "total_ms": r_sw["total_ms"],
                            "passed": r_sw["overall"] == "NG", "critical": True, "overview_rel": _sv("onnx_swap", r_sw["overview_bgr"]),
                        })
            return matrix

        # 1. Brightness drop -14%
        dark_img = np.clip(ref_bgr.astype(np.float32) * 0.86, 0, 255).astype(np.uint8)
        rd = _run_one(dark_img)
        matrix.append({
            "key": "brightness", "group": "良品稳健", "label": "暗光波动 -14%",
            "expected": "PASS", "before": "PASS", "actual": rd["overall"],
            "ng_count": rd["ng_count"], "checked_steps": rd["checked_steps"],
            "angle_deg": rd["angle_deg"], "ecc": rd["ecc"], "total_ms": rd["total_ms"],
            "passed": rd["overall"] == "PASS", "critical": True, "overview_rel": _sv("dark", rd["overview_bgr"]),
        })

        # 2. Anti-Leakage Redline 1: Synthetic Scratch
        scr_img = ref_bgr.copy()
        local_luma = float(cv2.cvtColor(ref_bgr[max(0, cy - 10):min(H, cy + 10), max(0, cx - 10):min(W, cx + 10)], cv2.COLOR_BGR2GRAY).mean())
        ink = (25, 25, 25) if local_luma > 100 else (235, 235, 235)
        cv2.line(scr_img, (max(4, cx - span), max(4, cy - span // 2)), (min(W - 4, cx + span), min(H - 4, cy + span // 2)), ink, 5)
        rs = _run_one(scr_img)
        matrix.append({
            "key": "scratch", "group": "防漏检红线", "label": "模拟表面划痕注入",
            "expected": "NG", "before": "拦截",
            "actual": "拦截" if rs["overall"] == "NG" else "漏检(PASS)",
            "ng_count": rs["ng_count"], "checked_steps": rs["checked_steps"],
            "angle_deg": rs["angle_deg"], "ecc": rs["ecc"], "total_ms": rs["total_ms"],
            "passed": rs["overall"] == "NG", "critical": True, "overview_rel": _sv("scratch", rs["overview_bgr"]),
        })

        # 3. Anti-Leakage Redline 2: Synthetic Stain / Foreign Spot
        st_img = ref_bgr.copy()
        cv2.circle(st_img, (cx, cy), max(10, span // 3), ink, -1)
        rst = _run_one(st_img)
        matrix.append({
            "key": "stain", "group": "防漏检红线", "label": "模拟污渍/异物斑点注入",
            "expected": "NG", "before": "拦截",
            "actual": "拦截" if rst["overall"] == "NG" else "漏检(PASS)",
            "ng_count": rst["ng_count"], "checked_steps": rst["checked_steps"],
            "angle_deg": rst["angle_deg"], "ecc": rst["ecc"], "total_ms": rst["total_ms"],
            "passed": rst["overall"] == "NG", "critical": True, "overview_rel": _sv("stain", rst["overview_bgr"]),
        })
        return matrix


register_scene(SurfaceDefectScene())
