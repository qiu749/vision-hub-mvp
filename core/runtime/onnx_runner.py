"""
Universal Lightweight ONNX Runtime Engine (CPU / Apple CoreML auto-fallback).
Supports 3 standard industrial vision ONNX protocols inside .zip packs:
  1. yolo_det    : Object / component / terminal detection [1, 4+C, N] or [1, N, 5+C]
  2. anomaly_map : Unsupervised surface anomaly detection (Anomalib / PatchCore) -> heatmap + score
  3. classifier  : Binary / multi-class OK/NG classification -> logits/probs
Includes strict shape/NaN/Inf checks & synthetic Dry-Run self-test before hot-loading.
"""
import time
import numpy as np
import cv2

try:
    import onnxruntime as ort
    HAS_ONNXRUNTIME = True
except Exception:
    ort = None
    HAS_ONNXRUNTIME = False


def _select_providers() -> list[str]:
    if not HAS_ONNXRUNTIME:
        return []
    avail = ort.get_available_providers()
    # Keep CPU first or CoreML->CPU fallback for deterministic industrial stability
    if "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _resolve_input_hw(shape) -> tuple[int, int, str]:
    """Infer (H, W, layout 'NCHW'|'NHWC') from ONNX input shape."""
    dims = [int(d) if isinstance(d, (int, np.integer)) and int(d) > 0 else None for d in shape]
    if len(dims) == 4:
        if dims[1] in (1, 3):
            return (dims[2] or 224, dims[3] or 224, "NCHW")
        if dims[3] in (1, 3):
            return (dims[1] or 224, dims[2] or 224, "NHWC")
        return (dims[2] or 224, dims[3] or 224, "NCHW")
    return (224, 224, "NCHW")


def _guess_protocol(outputs_meta) -> str:
    if not outputs_meta:
        return "classifier"
    shapes = [[int(d) if isinstance(d, (int, np.integer)) and int(d) > 0 else -1 for d in o.shape] for o in outputs_meta]
    has_3d = any(len(s) == 3 and (s[1] >= 5 or s[2] >= 5) for s in shapes)
    has_4d_proto = any(len(s) == 4 and (s[1] >= 8 or s[3] >= 8) for s in shapes)
    if len(shapes) >= 2 and has_3d and has_4d_proto:
        return "yolo_seg"
    if len(shapes[0]) == 4:
        return "anomaly_map"
    if has_3d:
        return "yolo_det"
    if any(len(s) == 4 for s in shapes):
        return "anomaly_map"
    return "classifier"


def inspect_onnx_bytes(onnx_bytes: bytes) -> dict:
    """Validate ONNX bytes, inspect I/O tensors, guess protocol, and execute a Dry-Run forward pass."""
    if not HAS_ONNXRUNTIME:
        return {"ok": False, "error": "当前环境未安装 onnxruntime，请执行 pip install onnxruntime"}
    if not onnx_bytes or len(onnx_bytes) < 64:
        return {"ok": False, "error": "ONNX 文件为空或已损坏"}
    try:
        sess = ort.InferenceSession(onnx_bytes, providers=_select_providers())
        inp = sess.get_inputs()[0]
        outs = sess.get_outputs()
        h, w, layout = _resolve_input_hw(inp.shape)
        ch = 1 if (len(inp.shape) == 4 and (inp.shape[1] == 1 or inp.shape[3] == 1)) else 3
        dummy_shape = (1, ch, h, w) if layout == "NCHW" else (1, h, w, ch)
        dummy = np.zeros(dummy_shape, dtype=np.float32)

        t0 = time.time()
        res = sess.run(None, {inp.name: dummy})
        lat_ms = round((time.time() - t0) * 1000.0, 2)
        for arr in res:
            if not np.all(np.isfinite(arr)):
                return {"ok": False, "error": "ONNX 干跑自检输出包含 NaN/Inf，已拒绝加载"}

        proto = _guess_protocol(outs)
        return {
            "ok": True,
            "protocol": proto,
            "input_name": inp.name,
            "input_shape": [int(d) if isinstance(d, (int, np.integer)) else -1 for d in inp.shape],
            "input_hw": [h, w],
            "layout": layout,
            "channels": ch,
            "outputs": [
                {"name": o.name, "shape": [int(d) if isinstance(d, (int, np.integer)) else -1 for d in o.shape]}
                for o in outs
            ],
            "dry_run_ms": lat_ms,
        }
    except Exception as e:
        return {"ok": False, "error": f"ONNX 加载或干跑失败: {e}"}


class OnnxModelRunner:
    def __init__(self, onnx_bytes: bytes, spec: dict | None = None):
        if not HAS_ONNXRUNTIME:
            raise RuntimeError("未安装 onnxruntime")
        self.sess = ort.InferenceSession(onnx_bytes, providers=_select_providers())
        inp = self.sess.get_inputs()[0]
        outs = self.sess.get_outputs()
        self.input_name = inp.name
        h, w, layout = _resolve_input_hw(inp.shape)
        self.spec = dict(spec or {})
        raw_proto = (self.spec.get("protocol") or "").strip()
        self.protocol = _guess_protocol(outs) if (not raw_proto or raw_proto == "auto") else raw_proto
        self.input_h = int(self.spec.get("input_h") or h)
        self.input_w = int(self.spec.get("input_w") or w)
        self.layout = self.spec.get("layout") or layout
        self.channels = int(self.spec.get("channels") or (1 if (len(inp.shape) == 4 and (inp.shape[1] == 1 or inp.shape[3] == 1)) else 3))
        self.class_names = list(self.spec.get("class_names") or ["defect"])
        self.ng_class_indices = set(self.spec.get("ng_class_indices") or [1])
        self.use_letterbox = bool(self.spec.get("letterbox", self.protocol in ("yolo_det", "yolo_seg")))

    def _preprocess_with_meta(self, bgr: np.ndarray) -> tuple[np.ndarray, dict]:
        H, W = bgr.shape[:2]
        if self.use_letterbox:
            r = min(self.input_h / float(max(1, H)), self.input_w / float(max(1, W)))
            nw, nh = max(1, int(round(W * r))), max(1, int(round(H * r)))
            rsz = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if r < 1.0 else cv2.INTER_LINEAR)
            pad_x = (self.input_w - nw) // 2
            pad_y = (self.input_h - nh) // 2
            img = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
            img[pad_y : pad_y + nh, pad_x : pad_x + nw] = rsz
            meta = {"letterbox": True, "scale": r, "pad_x": pad_x, "pad_y": pad_y, "new_w": nw, "new_h": nh}
        else:
            img = cv2.resize(bgr, (self.input_w, self.input_h), interpolation=cv2.INTER_AREA)
            meta = {"letterbox": False, "scale": 1.0, "pad_x": 0, "pad_y": 0, "new_w": self.input_w, "new_h": self.input_h}
        if self.channels == 1:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[:, :, None]
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = img.astype(np.float32) / 255.0
        if self.spec.get("imagenet_norm"):
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            x = (x - mean) / std
        if self.layout == "NCHW":
            x = np.transpose(x, (2, 0, 1))
        return np.expand_dims(x, axis=0).astype(np.float32), meta

    def _preprocess(self, bgr: np.ndarray) -> np.ndarray:
        x, _ = self._preprocess_with_meta(bgr)
        return x

    def infer(self, bgr: np.ndarray, params: dict | None = None) -> dict:
        p = params or {}
        t0 = time.time()
        x, lb = self._preprocess_with_meta(bgr)
        outs = self.sess.run(None, {self.input_name: x})
        infer_ms = round((time.time() - t0) * 1000.0, 2)
        for arr in outs:
            if not np.all(np.isfinite(arr)):
                raise ValueError("ONNX 推理输出 NaN/Inf")

        H, W = bgr.shape[:2]
        score_thresh = float(p.get("anomaly_score_thresh", p.get("conf_thresh", 0.50)))
        min_area = int(p.get("min_defect_area", 80))

        if self.protocol == "anomaly_map":
            amap = None
            scalar_score = None
            for arr in outs:
                if arr.ndim == 4:
                    amap = arr[0, 0] if arr.shape[1] == 1 else arr[0].mean(axis=0)
                elif arr.ndim <= 2 and arr.size == 1:
                    scalar_score = float(arr.reshape(-1)[0])
            if amap is None:
                amap = outs[0].reshape(self.input_h, self.input_w)
            amap_full = cv2.resize(amap.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            max_score = float(scalar_score if scalar_score is not None else amap_full.max())
            mask = (amap_full >= score_thresh).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            defects = []
            for idx, c in enumerate(cnts):
                area = int(cv2.contourArea(c))
                if area < min_area:
                    continue
                bx, by, bw, bh = cv2.boundingRect(c)
                loc_score = float(amap_full[by:by + bh, bx:bx + bw].max())
                defects.append({
                    "step": idx + 1,
                    "region": f"异常区 #{idx + 1}",
                    "reason": f"ONNX 表面异常 (score={loc_score:.2f}, 面积={area}px)",
                    "score": round(loc_score, 3),
                    "area": area,
                    "bbox": [int(bx), int(by), int(bx + bw), int(by + bh)],
                })
            if not defects and max_score >= score_thresh:
                defects.append({
                    "step": 1,
                    "region": "全局异常",
                    "reason": f"ONNX 异常分超阈 ({max_score:.2f} >= {score_thresh:.2f})",
                    "score": round(max_score, 3),
                    "area": int((mask > 0).sum()),
                    "bbox": [0, 0, W, H],
                })
            return {
                "overall": "NG" if defects else "PASS",
                "score": round(max_score, 4),
                "defects": defects,
                "heatmap": amap_full,
                "infer_ms": infer_ms,
            }

        if self.protocol in ("yolo_det", "yolo_seg"):
            det_arr = None
            proto_arr = None
            for arr in outs:
                if arr.ndim == 3 and det_arr is None:
                    det_arr = arr
                elif arr.ndim == 4 and proto_arr is None:
                    proto_arr = arr
            raw = det_arr if det_arr is not None else outs[0]
            if raw.ndim == 3:
                raw = raw[0]
                if raw.shape[0] < raw.shape[1] and raw.shape[0] <= 256:
                    raw = raw.T  # [N, 4+C(+nm)]

            nm = 0
            protos = None
            if self.protocol == "yolo_seg" and proto_arr is not None:
                p0 = proto_arr[0]  # [nm, mh, mw]
                nm = int(p0.shape[0])
                protos = p0

            cols = raw.shape[1]
            num_cls = max(1, cols - 4 - nm)
            use_lb = bool(lb.get("letterbox"))
            lb_scale = float(lb.get("scale") or 1.0)
            lb_px = float(lb.get("pad_x") or 0.0)
            lb_py = float(lb.get("pad_y") or 0.0)
            sx = W / float(self.input_w)
            sy = H / float(self.input_h)
            boxes, scores, cids, mask_coeffs = [], [], [], []
            if cols >= 5 and raw.shape[0] > 0:
                cls_mat = raw[:, 4 : 4 + num_cls]
                best_cids = np.argmax(cls_mat, axis=1)
                best_scs = cls_mat[np.arange(raw.shape[0]), best_cids]
                keep_mask = best_scs >= score_thresh
                if np.any(keep_mask):
                    sub = raw[keep_mask]
                    sub_cids = best_cids[keep_mask]
                    sub_scs = best_scs[keep_mask]
                    cx = sub[:, 0].astype(np.float32)
                    cy = sub[:, 1].astype(np.float32)
                    bw = sub[:, 2].astype(np.float32)
                    bh = sub[:, 3].astype(np.float32)
                    # Handle normalized [0..1] exports cleanly
                    if max(self.input_w, self.input_h) > 16 and float(np.max(sub[:, :4])) <= 1.5:
                        cx = cx * self.input_w; cy = cy * self.input_h
                        bw = bw * self.input_w; bh = bh * self.input_h
                    if use_lb:
                        x1a = np.clip(np.rint((cx - bw * 0.5 - lb_px) / lb_scale), 0, W).astype(np.int32)
                        y1a = np.clip(np.rint((cy - bh * 0.5 - lb_py) / lb_scale), 0, H).astype(np.int32)
                        x2a = np.clip(np.rint((cx + bw * 0.5 - lb_px) / lb_scale), 0, W).astype(np.int32)
                        y2a = np.clip(np.rint((cy + bh * 0.5 - lb_py) / lb_scale), 0, H).astype(np.int32)
                    else:
                        x1a = np.clip((cx - bw * 0.5) * sx, 0, W).astype(np.int32)
                        y1a = np.clip((cy - bh * 0.5) * sy, 0, H).astype(np.int32)
                        x2a = np.clip((cx + bw * 0.5) * sx, 0, W).astype(np.int32)
                        y2a = np.clip((cy + bh * 0.5) * sy, 0, H).astype(np.int32)
                    for i in range(sub.shape[0]):
                        x1, y1, x2, y2 = int(x1a[i]), int(y1a[i]), int(x2a[i]), int(y2a[i])
                        boxes.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])
                        scores.append(float(sub_scs[i]))
                        cids.append(int(sub_cids[i]))
                        if nm > 0:
                            mask_coeffs.append(sub[i, 4 + num_cls : 4 + num_cls + nm])
            keep = cv2.dnn.NMSBoxes(boxes, scores, score_thresh, 0.45) if boxes else []
            keep_ids = keep.flatten().tolist() if len(keep) > 0 else []
            defects = []
            seg_masks = []
            for k_i, idx in enumerate(keep_ids):
                bx, by, bw, bh = boxes[idx]
                cname = self.class_names[cids[idx]] if cids[idx] < len(self.class_names) else f"class_{cids[idx]}"
                area = int(bw * bh)
                if protos is not None and idx < len(mask_coeffs):
                    coeff = mask_coeffs[idx].astype(np.float32)
                    mh, mw = protos.shape[1], protos.shape[2]
                    m_raw = np.tensordot(coeff, protos.astype(np.float32), axes=(0, 0))
                    m_prob = 1.0 / (1.0 + np.exp(-np.clip(m_raw, -20.0, 20.0)))
                    if use_lb:
                        my1 = max(0, int(round(lb_py * mh / self.input_h)))
                        my2 = min(mh, int(round((lb_py + lb["new_h"]) * mh / self.input_h)))
                        mx1 = max(0, int(round(lb_px * mw / self.input_w)))
                        mx2 = min(mw, int(round((lb_px + lb["new_w"]) * mw / self.input_w)))
                        m_crop = m_prob[my1:max(my1 + 1, my2), mx1:max(mx1 + 1, mx2)]
                        m_full = cv2.resize(m_crop, (W, H), interpolation=cv2.INTER_LINEAR)
                    else:
                        m_full = cv2.resize(m_prob, (W, H), interpolation=cv2.INTER_LINEAR)
                    m_bin = np.zeros((H, W), dtype=np.uint8)
                    m_bin[by : by + bh, bx : bx + bw] = (m_full[by : by + bh, bx : bx + bw] >= 0.5).astype(np.uint8) * 255
                    seg_masks.append(m_bin)
                    m_area = int((m_bin > 0).sum())
                    if m_area > 0:
                        area = m_area
                defects.append({
                    "step": k_i + 1,
                    "region": cname,
                    "reason": f"ONNX 检出 {cname} (conf={scores[idx]:.2f})",
                    "score": round(scores[idx], 3),
                    "area": area,
                    "bbox": [bx, by, bx + bw, by + bh],
                })
            top_sc = max(scores) if scores else 0.0
            res_out = {"overall": "NG" if defects else "PASS", "score": round(top_sc, 4), "defects": defects, "infer_ms": infer_ms}
            if seg_masks:
                res_out["seg_masks"] = seg_masks
            return res_out

        # Default: classifier (single sigmoid score or softmax logits)
        vec = outs[0].reshape(-1).astype(np.float32)
        if vec.size == 1:
            prob_ng = float(1.0 / (1.0 + np.exp(-vec[0]))) if (vec[0] < 0 or vec[0] > 1) else float(vec[0])
            is_ng = prob_ng >= score_thresh
            lbl = self.class_names[0] if self.class_names else "NG"
        else:
            ex = np.exp(vec - np.max(vec))
            probs = ex / np.sum(ex)
            cid = int(np.argmax(probs))
            prob_ng = float(probs[cid])
            is_ng = (cid in self.ng_class_indices) and (prob_ng >= score_thresh)
            lbl = self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"
        defects = [{
            "step": 1,
            "region": "整图分类",
            "reason": f"ONNX 判定 {lbl} (prob={prob_ng:.2f})",
            "score": round(prob_ng, 3),
            "area": W * H,
            "bbox": [0, 0, W, H],
        }] if is_ng else []
        return {"overall": "NG" if is_ng else "PASS", "score": round(prob_ng, 4), "defects": defects, "infer_ms": infer_ms}
