"""
Scene Plugin #1: LED Marquee Temporal Inspection (led_marquee).
Wraps existing proven vision_engine.py & realtime_inspector.py into the unified SceneEngine interface,
maintaining 100% backward compatibility with all v1 algorithm packs.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

from core import vision_engine as ve
from core.realtime_inspector import RealtimeInspectionSession
from core.scenes.base import SceneEngine, BaseInspectionSession, register_scene


class _LedMarqueeSession(BaseInspectionSession):
    def __init__(self, pack_data: dict, fps: float = 30.0, initial_bg: np.ndarray | None = None):
        self._inner = RealtimeInspectionSession(pack_data, fps=fps, initial_bg=initial_bg)
        self._pack = pack_data

    def process_frame(self, bgr: np.ndarray) -> dict:
        out = self._inner.process_frame(bgr)
        out.setdefault("status", "OK")
        return out

    def finalize(self) -> dict:
        res = self._inner.finalize()
        plugin_ns = self._pack.get("plugin_ns", {})
        if "post_filter_defects" in plugin_ns:
            try:
                res["defects"] = plugin_ns["post_filter_defects"](res["defects"], {"manifest": self._pack["manifest"]})
                res["ng_count"] = len(res["defects"])
                res["overall"] = "PASS" if res["ng_count"] == 0 else "NG"
            except Exception:
                pass
        res["metrics"] = {
            "checked_steps": res.get("checked_steps", 0),
            "angle_deg": res.get("angle_deg", 0.0),
            "ecc": res.get("ecc", 0.0),
        }
        return res


class LedMarqueeScene(SceneEngine):
    scene_type = "led_marquee"
    display_name = "跑马灯时序检测"
    input_mode = "video_stream"
    description = "适用于 LED 数码管/指示灯按序亮灭的显示板，自动检测死灯、IC 串亮、色偏与灯序错乱。"

    def get_param_schema(self) -> list[dict]:
        return [
            {"key": "lit_thresh", "label": "亮区阈值", "type": "int", "min": 15, "max": 180, "step": 2, "default": 42, "desc": "像素与背景差分超过该值判定为点亮"},
            {"key": "edge_dilate_px", "label": "边缘膨胀容差(px)", "type": "int", "min": 2, "max": 16, "step": 1, "default": 7, "desc": "无夹具微偏移时的轮廓容差半径"},
            {"key": "miss_px_thresh", "label": "缺亮最小像素(px)", "type": "int", "min": 8, "max": 120, "step": 2, "default": 22, "desc": "单步缺亮像素超过该值报缺灯/死灯"},
            {"key": "miss_ratio_thresh", "label": "缺亮比例阈值", "type": "float", "min": 0.05, "max": 0.40, "step": 0.01, "default": 0.12, "desc": "单步缺亮面积占比超过该值报缺灯"},
            {"key": "extra_px_thresh", "label": "串亮最小像素(px)", "type": "int", "min": 10, "max": 150, "step": 2, "default": 30, "desc": "模板外额外亮起像素超过该值报串亮/漏光"},
            {"key": "hue_diff_thresh", "label": "色相容差(°)", "type": "int", "min": 10, "max": 60, "step": 2, "default": 24, "desc": "RGB 彩色灯珠色相允许偏差角度"},
            {"key": "disable_color_check", "label": "单色免色检", "type": "bool", "default": False, "desc": "纯白/单色板开启可彻底避免色偏误报"},
        ]

    def build_template(self, media_path: str, config: dict | None = None) -> dict:
        cfg = config or {}
        tw = int(cfg.get("target_w", 560))
        tmpl = ve.learn_template_from_video(media_path, target_w=tw)
        overrides = cfg.get("param_overrides") or {}
        for k, v in overrides.items():
            if v is not None:
                tmpl["params"][k] = v
        tmpl["scene_type"] = self.scene_type
        tmpl["input_mode"] = self.input_mode
        return tmpl

    def create_session(self, pack_data: dict, fps: float = 30.0, initial_bg: np.ndarray | None = None) -> BaseInspectionSession:
        return _LedMarqueeSession(pack_data, fps=fps, initial_bg=initial_bg)

    def run_guard_scenarios(self, base_pack: dict, cand_pack: dict, media_path: str, fp_media_path: str | None = None, save_ov_fn=None) -> list[dict]:
        from core import pack_manager as pm

        tw = int(cand_pack["params"].get("target_w", 560))
        frames, fps = ve.load_video_frames(media_path, target_w=tw)
        th, tw_ref = base_pack["vfull"].shape[:2]
        if frames.shape[1] != th or frames.shape[2] != tw_ref:
            frames = np.stack([cv2.resize(f, (tw_ref, th), interpolation=cv2.INTER_AREA) for f in frames], axis=0)

        bg_ref = np.min(frames[: min(25, len(frames))], axis=0)
        lit_th = int(base_pack["params"]["lit_thresh"])
        vfull_a = max(1, int((base_pack["vfull"].max(axis=2) > lit_th).sum()))
        pack_steps = base_pack["steps"]
        mid_idxs = [i for i, s in enumerate(pack_steps) if 2 <= i <= len(pack_steps) - 2 and s["area"] < vfull_a * 0.35]
        if not mid_idxs and len(pack_steps) >= 4:
            mid_idxs = list(range(1, len(pack_steps) - 1))

        def _sv(tag, bgr):
            return save_ov_fn(tag, bgr) if save_ov_fn else ""

        def _case_fp():
            fp_frames, fp_fps = ve.load_video_frames(fp_media_path, target_w=tw)
            rb = pm.run_pack_inspection(base_pack, fp_frames, fp_fps, simulate_tilt=False)
            ra = pm.run_pack_inspection(cand_pack, fp_frames, fp_fps, simulate_tilt=False)
            return {
                "key": "fp_eliminate", "group": "误判消除",
                "label": f"产线反推视频 ({os.path.basename(fp_media_path)[:18]})",
                "expected": "PASS",
                "before": f"{rb['overall']} ({rb['ng_count']}处)" if rb["ng_count"] else rb["overall"],
                "actual": ra["overall"], "ng_count": ra["ng_count"], "checked_steps": ra["checked_steps"],
                "angle_deg": ra["angle_deg"], "ecc": ra["ecc"], "total_ms": ra["total_ms"],
                "passed": ra["overall"] == "PASS", "critical": False, "overview_rel": _sv("fp", ra["overview_bgr"]),
            }

        def _case_tilt():
            r = pm.run_pack_inspection(cand_pack, frames, fps, simulate_tilt=True)
            return {
                "key": "tilt", "group": "良品稳健", "label": "标准样板 · 倾斜 +12.5°",
                "expected": "PASS", "before": "PASS", "actual": r["overall"],
                "ng_count": r["ng_count"], "checked_steps": r["checked_steps"],
                "angle_deg": r["angle_deg"], "ecc": r["ecc"], "total_ms": r["total_ms"],
                "passed": r["overall"] == "PASS", "critical": True, "overview_rel": _sv("tilt", r["overview_bgr"]),
            }

        def _case_dark():
            df = np.clip(frames.astype(np.float32) * 0.86, 0, 255).astype(np.uint8)
            r = pm.run_pack_inspection(cand_pack, df, fps, simulate_tilt=False)
            return {
                "key": "brightness", "group": "良品稳健", "label": "标准样板 · 暗光波动 -14%",
                "expected": "PASS", "before": "PASS", "actual": r["overall"],
                "ng_count": r["ng_count"], "checked_steps": r["checked_steps"],
                "angle_deg": r["angle_deg"], "ecc": r["ecc"], "total_ms": r["total_ms"],
                "passed": r["overall"] == "PASS", "critical": True, "overview_rel": _sv("dark", r["overview_bgr"]),
            }

        def _case_dead():
            dead_f = frames.copy()
            sd = pack_steps[mid_idxs[len(mid_idxs) // 2]]
            x1, y1, x2, y2 = sd["bbox"]
            ya, yb = max(0, y1 - 4), min(th, y2 + 5)
            xa, xb = max(0, x1 - 4), min(tw_ref, x2 + 5)
            s0, s1 = max(0, int(sd["start"])), min(len(dead_f), int(sd["end"]))
            dead_f[s0:s1, ya:yb, xa:xb] = bg_ref[ya:yb, xa:xb]
            r = pm.run_pack_inspection(cand_pack, dead_f, fps, simulate_tilt=False)
            return {
                "key": "dead_led", "group": "防漏检红线", "label": f"死灯注入 (Step {sd['step_id']})",
                "expected": "NG", "before": "拦截",
                "actual": "拦截" if r["overall"] == "NG" else "漏检(PASS)",
                "ng_count": r["ng_count"], "checked_steps": r["checked_steps"],
                "angle_deg": r["angle_deg"], "ecc": r["ecc"], "total_ms": r["total_ms"],
                "passed": r["overall"] == "NG", "critical": True, "overview_rel": _sv("dead", r["overview_bgr"]),
            }

        def _case_extra():
            ext_f = frames.copy()
            sa = pack_steps[mid_idxs[len(mid_idxs) // 3]]
            non_ov = [pack_steps[ci] for ci in mid_idxs if np.logical_and(sa["mask"] > 0, pack_steps[ci]["mask"] > 0).sum() == 0]
            sb = max(non_ov, key=lambda s: s["area"]) if non_ov else pack_steps[mid_idxs[-1]]
            inj = (np.maximum(sb["img"], 210) * (sb["mask"][:, :, None] > 0)).astype(np.int16)
            s0, s1 = max(0, int(sa["start"])), min(len(ext_f), int(sa["end"]))
            ext_f[s0:s1] = np.clip(ext_f[s0:s1].astype(np.int16) + inj, 0, 255).astype(np.uint8)
            r = pm.run_pack_inspection(cand_pack, ext_f, fps, simulate_tilt=False)
            return {
                "key": "extra_led", "group": "防漏检红线", "label": f"IC 串亮注入 (Step {sa['step_id']}+{sb['step_id']})",
                "expected": "NG", "before": "拦截",
                "actual": "拦截" if r["overall"] == "NG" else "漏检(PASS)",
                "ng_count": r["ng_count"], "checked_steps": r["checked_steps"],
                "angle_deg": r["angle_deg"], "ecc": r["ecc"], "total_ms": r["total_ms"],
                "passed": r["overall"] == "NG", "critical": True, "overview_rel": _sv("extra", r["overview_bgr"]),
            }

        jobs = []
        if fp_media_path and os.path.isfile(fp_media_path):
            jobs.append(_case_fp)
        jobs.extend([_case_tilt, _case_dark])
        if mid_idxs:
            jobs.append(_case_dead)
        if len(mid_idxs) >= 2:
            jobs.append(_case_extra)

        with ThreadPoolExecutor(max_workers=min(5, len(jobs))) as pool:
            futs = [pool.submit(fn) for fn in jobs]
            return [f.result() for f in futs]


register_scene(LedMarqueeScene())
