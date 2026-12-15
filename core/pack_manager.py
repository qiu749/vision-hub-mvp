import io
from copy import deepcopy
import json
import hashlib
import zipfile
import datetime
import numpy as np
import cv2
from core import vision_engine as ve


DEFAULT_PLUGIN_CODE = '''"""
标准算法包自定义插件钩子 (由反重力 Antigravity 生成或定制)
安全沙箱仅允许使用 cv2 / numpy，不触碰相机驱动、UI与MOM接口。
"""

def override_params(params: dict) -> dict:
    """可在疑难型号中微调阈值、容差等参数"""
    return params

def post_filter_defects(defects: list, context: dict) -> list:
    """可对特定步骤增加自定义过滤或业务规则判定"""
    return defects
'''


def build_algorithm_pack_zip(
    model_code: str,
    version: str,
    template_data: dict,
    out_zip_path: str,
    custom_plugin_code: str = None,
    notes: str = "标准免训练自动生成",
):
    """Package golden template + recipe_params.json + manifest.json + custom_plugin.py into a hot-loadable .zip."""
    params = template_data["params"]
    steps = template_data["steps"]

    # Pack arrays cleanly into an in-memory .npz buffer
    npz_dict = {
        "vfull": template_data["vfull"],
        "cluster_mask": template_data["cluster_mask"],
    }
    step_meta = []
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

    recipe_obj = {
        "params": params,
        "steps_meta": step_meta,
    }
    recipe_bytes = json.dumps(recipe_obj, ensure_ascii=False, indent=2).encode("utf-8")
    plugin_bytes = (custom_plugin_code or DEFAULT_PLUGIN_CODE).encode("utf-8")

    # Encode preview PNG
    ok, prev_enc = cv2.imencode(".png", template_data["preview_bgr"])
    prev_bytes = prev_enc.tobytes() if ok else b""

    manifest = {
        "model_code": model_code,
        "version": version,
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "step_count": len(steps),
        "lit_thresh": params["lit_thresh"],
        "fps": params["fps"],
        "is_nondark": params["is_nondark"],
        "notes": notes,
        "sha256_template": hashlib.sha256(npz_bytes).hexdigest()[:16],
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")

    with zipfile.ZipFile(out_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest_bytes)
        zf.writestr("recipe_params.json", recipe_bytes)
        zf.writestr("template_golden.npz", npz_bytes)
        zf.writestr("custom_plugin.py", plugin_bytes)
        if prev_bytes:
            zf.writestr("preview.png", prev_bytes)

    return manifest


def _safe_exec_plugin(plugin_code: str):
    """Restricted sandbox execution for custom_plugin.py (blocks os/sys/subprocess/socket/open)."""
    forbidden = ["import os", "import sys", "subprocess", "socket", "urllib", "requests", "__import__", "open(", "eval(", "exec("]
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


def load_algorithm_pack_zip(zip_path: str):
    """Hot-load a standardized .zip algorithm pack into memory (with sandboxed plugin)."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        recipe = json.loads(zf.read("recipe_params.json").decode("utf-8"))
        npz_raw = io.BytesIO(zf.read("template_golden.npz"))
        npz = np.load(npz_raw)
        plugin_code = zf.read("custom_plugin.py").decode("utf-8") if "custom_plugin.py" in zf.namelist() else DEFAULT_PLUGIN_CODE
        preview_bytes = zf.read("preview.png") if "preview.png" in zf.namelist() else None

        params = dict(recipe["params"])
        plugin_ns = _safe_exec_plugin(plugin_code)
        if "override_params" in plugin_ns:
            params = plugin_ns["override_params"](params)

        steps = []
        for i, meta in enumerate(recipe["steps_meta"]):
            st = dict(meta)
            st["img"] = npz[f"img_{i}"]
            st["mask"] = npz[f"mask_{i}"]
            steps.append(st)

        return {
            "manifest": manifest,
            "params": params,
            "vfull": npz["vfull"],
            "cluster_mask": npz["cluster_mask"],
            "steps": steps,
            "plugin_ns": plugin_ns,
            "plugin_code": plugin_code,
            "preview_bytes": preview_bytes,
        }


def run_pack_inspection(pack_data: dict, frames: np.ndarray, fps: float, simulate_tilt=False, simulate_defect=None):
    res = ve.inspect_frames_with_template(
        frames, fps, pack_data, simulate_tilt=simulate_tilt, simulate_defect=simulate_defect
    )
    return apply_defect_hook(pack_data, res)


def apply_defect_hook(pack_data, res):
    """A plugin may add evidence, but never turn a blocked result into PASS."""
    hook = pack_data.get("plugin_ns", {}).get("post_filter_defects")
    if not hook or res["overall"] == "INCOMPLETE":
        return res
    filtered = hook(deepcopy(res["defects"]), {"manifest": dict(pack_data["manifest"])})
    for item in filtered or []:
        if isinstance(item, dict) and item.get("reason") and item not in res["defects"]:
            # A plugin cannot attest that the engine recognized an injected fault.
            res["defects"].append({"step": item.get("step"), "reason": str(item["reason"])})
    if res["defects"]:
        res.update(ng_count=len(res["defects"]), overall="NG")
    return res
