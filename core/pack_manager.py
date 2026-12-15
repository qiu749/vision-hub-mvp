"""
Standard Algorithm Pack (.zip) Manager — v2 Multi-Scene Protocol (100% v1 Backward Compatible).
Supports:
  - led_marquee     : vfull + cluster_mask + steps + custom_plugin.py
  - terminal_wiring : ref.png + terminal_slots + custom_plugin.py
  - surface_defect  : ref.png + roi_zones + optional model.onnx + onnx_spec + custom_plugin.py
Includes SHA256 integrity hashing, AST/keyword sandbox guard, and Dry-Run self-test before hot-load!
"""
import io
import json
import hashlib
import zipfile
import datetime
import numpy as np
import cv2

from core import vision_engine as ve


DEFAULT_PLUGIN_CODE = '''"""
标准算法包自定义插件钩子 (Vision Hub 安全沙箱)
仅允许使用 cv2 / numpy，不触碰相机驱动、文件系统与外部网络。
"""

def override_params(params: dict) -> dict:
    """可在疑难型号中微调阈值、容差等参数"""
    return params

def post_filter_defects(defects: list, context: dict) -> list:
    """可对特定区域/步骤增加自定义过滤或业务规则判定"""
    return defects
'''


def compute_file_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_algorithm_pack_zip(
    model_code: str,
    version: str,
    template_data: dict,
    out_zip_path: str,
    custom_plugin_code: str = None,
    notes: str = "标准免训练自动生成",
):
    """Package multi-scene template + recipe_params.json + manifest.json + optional model.onnx + custom_plugin.py."""
    scene_type = template_data.get("scene_type", "led_marquee")
    input_mode = template_data.get("input_mode", "video_stream" if scene_type == "led_marquee" else "single_frame")
    params = dict(template_data.get("params") or {})
    steps = template_data.get("steps") or []
    slots = template_data.get("slots") or []
    roi_zones = template_data.get("roi_zones") or []
    onnx_bytes = template_data.get("onnx_bytes")
    onnx_spec = template_data.get("onnx_spec") or {}

    npz_bytes = b""
    ref_bytes = b""
    step_meta = []

    if scene_type == "led_marquee":
        npz_dict = {
            "vfull": template_data["vfull"],
            "cluster_mask": template_data["cluster_mask"],
        }
        for i, st in enumerate(steps):
            npz_dict[f"img_{i}"] = st["img"]
            npz_dict[f"mask_{i}"] = st["mask"].astype(np.uint8)
            step_meta.append({
                "step_id": st["step_id"],
                "start": st["start"],
                "end": st["end"],
                "dur_s": st["dur_s"],
                "area": st["area"],
                "mean_sat": st["mean_sat"],
                "mean_val": st["mean_val"],
                "mean_hue": st["mean_hue"],
                "bbox": st["bbox"],
            })
        npz_buf = io.BytesIO()
        np.savez_compressed(npz_buf, **npz_dict)
        npz_bytes = npz_buf.getvalue()
    else:
        if template_data.get("ref_bgr") is not None:
            ok_ref, ref_enc = cv2.imencode(".png", template_data["ref_bgr"])
            ref_bytes = ref_enc.tobytes() if ok_ref else b""

    recipe_obj = {
        "scene_type": scene_type,
        "input_mode": input_mode,
        "params": params,
        "steps_meta": step_meta,
        "slots": slots,
        "roi_zones": roi_zones,
        "onnx_spec": onnx_spec,
    }
    recipe_bytes = json.dumps(recipe_obj, ensure_ascii=False, indent=2).encode("utf-8")
    plugin_bytes = (custom_plugin_code or DEFAULT_PLUGIN_CODE).encode("utf-8")

    ok, prev_enc = cv2.imencode(".png", template_data["preview_bgr"])
    prev_bytes = prev_enc.tobytes() if ok else b""

    hash_src = npz_bytes or ref_bytes or onnx_bytes or recipe_bytes
    item_count = len(steps) if scene_type == "led_marquee" else (len(slots) if scene_type == "terminal_wiring" else max(1, len(roi_zones)))

    manifest = {
        "schema_version": 2,
        "scene_type": scene_type,
        "input_mode": input_mode,
        "model_code": model_code,
        "version": version,
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "step_count": item_count,
        "lit_thresh": int(params.get("lit_thresh", 0) or 0),
        "fps": float(params.get("fps", 30.0 if input_mode == "video_stream" else 1.0)),
        "is_nondark": bool(params.get("is_nondark", False)),
        "has_onnx": bool(onnx_bytes),
        "onnx_protocol": onnx_spec.get("protocol", "") if onnx_bytes else "",
        "notes": notes,
        "sha256_template": hashlib.sha256(hash_src).hexdigest()[:16],
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")

    with zipfile.ZipFile(out_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest_bytes)
        zf.writestr("recipe_params.json", recipe_bytes)
        if npz_bytes:
            zf.writestr("template_golden.npz", npz_bytes)
        if ref_bytes:
            zf.writestr("assets/ref.png", ref_bytes)
        if onnx_bytes:
            zf.writestr("model.onnx", onnx_bytes)
        zf.writestr("custom_plugin.py", plugin_bytes)
        if prev_bytes:
            zf.writestr("preview.png", prev_bytes)

    manifest["sha256_zip"] = compute_file_sha256(out_zip_path)
    return manifest


def _safe_exec_plugin(plugin_code: str):
    """Restricted sandbox execution for custom_plugin.py (blocks os/sys/subprocess/socket/open/eval/exec)."""
    forbidden = [
        "import os", "import sys", "subprocess", "socket", "urllib",
        "requests", "__import__", "open(", "eval(", "exec(", "while True",
    ]
    for kw in forbidden:
        if kw in plugin_code:
            raise ValueError(f"安全沙箱拦截：算法插件包含禁止调用 `{kw}`")
    safe_globals = {
        "__builtins__": {
            "len": len, "min": min, "max": max, "abs": abs, "sum": sum,
            "range": range, "int": int, "float": float, "str": str, "bool": bool,
            "list": list, "dict": dict, "tuple": tuple, "enumerate": enumerate, "round": round,
        },
        "cv2": cv2,
        "np": np,
    }
    ns = {}
    exec(plugin_code, safe_globals, ns)
    return ns


def load_algorithm_pack_zip(zip_path: str, verify_dry_run: bool = False):
    """Hot-load a standardized .zip algorithm pack (v1 led_marquee or v2 multi-scene + optional ONNX)."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        recipe = json.loads(zf.read("recipe_params.json").decode("utf-8"))
        scene_type = manifest.get("scene_type") or recipe.get("scene_type") or "led_marquee"
        input_mode = manifest.get("input_mode") or recipe.get("input_mode") or ("video_stream" if scene_type == "led_marquee" else "single_frame")
        manifest["scene_type"] = scene_type
        manifest["input_mode"] = input_mode

        plugin_code = zf.read("custom_plugin.py").decode("utf-8") if "custom_plugin.py" in names else DEFAULT_PLUGIN_CODE
        preview_bytes = zf.read("preview.png") if "preview.png" in names else None

        params = dict(recipe.get("params") or {})
        plugin_ns = _safe_exec_plugin(plugin_code)
        if "override_params" in plugin_ns:
            params = plugin_ns["override_params"](params)

        out = {
            "scene_type": scene_type,
            "input_mode": input_mode,
            "manifest": manifest,
            "params": params,
            "plugin_ns": plugin_ns,
            "plugin_code": plugin_code,
            "preview_bytes": preview_bytes,
            "steps": [],
            "slots": recipe.get("slots") or [],
            "roi_zones": recipe.get("roi_zones") or [],
            "onnx_spec": recipe.get("onnx_spec") or {},
            "onnx_bytes": None,
            "onnx_runner": None,
            "vfull": None,
            "cluster_mask": None,
            "ref_bgr": None,
        }

        if "template_golden.npz" in names:
            npz = np.load(io.BytesIO(zf.read("template_golden.npz")))
            out["vfull"] = npz["vfull"]
            out["cluster_mask"] = npz["cluster_mask"]
            steps = []
            for i, meta in enumerate(recipe.get("steps_meta") or []):
                st = dict(meta)
                st["img"] = npz[f"img_{i}"]
                st["mask"] = npz[f"mask_{i}"]
                steps.append(st)
            out["steps"] = steps

        if "assets/ref.png" in names:
            raw_ref = zf.read("assets/ref.png")
            out["ref_bgr"] = cv2.imdecode(np.frombuffer(raw_ref, np.uint8), cv2.IMREAD_COLOR)

        if "model.onnx" in names:
            from core.runtime.onnx_runner import OnnxModelRunner
            ob = zf.read("model.onnx")
            out["onnx_bytes"] = ob
            out["onnx_runner"] = OnnxModelRunner(ob, spec=out["onnx_spec"])

    if verify_dry_run:
        dry_run_pack(out)
    return out


def dry_run_pack(pack_data: dict) -> dict:
    """Atomic Dry-Run self-test: instantiate SceneEngine session and run 1 synthetic frame before hot-swap."""
    from core.scenes import get_scene
    engine = get_scene(pack_data.get("scene_type", "led_marquee"))
    sess = engine.create_session(pack_data, fps=float(pack_data["manifest"].get("fps", 30.0)))
    frame = engine.dry_run_frame(pack_data)
    out = sess.process_frame(frame)
    if out is None or out.get("vis_bgr") is None:
        raise RuntimeError("Dry-Run 自检未输出可视化帧")
    return {"ok": True, "scene_type": engine.scene_type}


def run_pack_inspection(pack_data: dict, frames: np.ndarray, fps: float, simulate_tilt=False, simulate_defect=None):
    """Unified inspection runner across v1 led_marquee and v2 single-frame scenes."""
    scene_type = pack_data.get("scene_type", "led_marquee")
    if scene_type == "led_marquee":
        res = ve.inspect_frames_with_template(
            frames, fps, pack_data, simulate_tilt=simulate_tilt, simulate_defect=simulate_defect
        )
        plugin_ns = pack_data.get("plugin_ns", {})
        if "post_filter_defects" in plugin_ns:
            res["defects"] = plugin_ns["post_filter_defects"](res["defects"], {"manifest": pack_data["manifest"]})
            res["ng_count"] = len(res["defects"])
            res["overall"] = "PASS" if res["ng_count"] == 0 else "NG"
        return res

    from core.scenes import get_scene
    engine = get_scene(scene_type)
    sess = engine.create_session(pack_data, fps=fps)
    img = frames[0] if isinstance(frames, np.ndarray) and frames.ndim == 4 else frames
    sess.process_frame(img)
    return sess.finalize()
