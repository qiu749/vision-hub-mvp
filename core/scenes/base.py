"""
Unified SceneEngine Plugin Interface & Registry.
Every industrial vision scenario (led_marquee, terminal_wiring, surface_defect, ...)
implements this contract so Hub, Edge, Guard Matrix, Artifact UI, and Claude Code Agent
work uniformly across all scenes without scene-specific if/else sprawl.
"""
from abc import ABC, abstractmethod
import numpy as np


class BaseInspectionSession(ABC):
    """Unified stateful inspection session for both video-stream and single-frame scenes."""

    @abstractmethod
    def process_frame(self, bgr: np.ndarray) -> dict:
        """
        Process one frame and return:
        {
          "vis_bgr": np.ndarray,
          "step": int,
          "total_steps": int,
          "ng_count": int,
          "angle_deg": float,
          "ecc": float,
          "status": "OK"|"ENV_WARN"|"IDLE",
          "events": list[dict],
        }
        """

    @abstractmethod
    def finalize(self) -> dict:
        """
        Finalize and return unified InspectionResult:
        {
          "overall": "PASS"|"NG"|"ENV_WARN",
          "ng_count": int,
          "checked_steps": int,
          "defects": list[dict],
          "ng_cards": list[dict],
          "overview_bgr": np.ndarray,
          "angle_deg": float,
          "ecc": float,
          "total_ms": float,
          "metrics": dict,
        }
        """


class SceneEngine(ABC):
    scene_type: str = ""
    display_name: str = ""
    input_mode: str = "single_frame"  # "video_stream" | "single_frame"
    description: str = ""

    @abstractmethod
    def get_param_schema(self) -> list[dict]:
        """Return tunable parameter metadata for dynamic Artifact UI & Claude Code MCP."""

    @abstractmethod
    def build_template(self, media_path: str, config: dict | None = None) -> dict:
        """Build scene template dict ready for pack_manager.build_algorithm_pack_zip()."""

    @abstractmethod
    def create_session(self, pack_data: dict, fps: float = 30.0) -> BaseInspectionSession:
        """Create a real-time or single-frame inspection session."""

    @abstractmethod
    def run_guard_scenarios(self, base_pack: dict, cand_pack: dict, media_path: str, fp_media_path: str | None = None) -> list[dict]:
        """Execute scene-specific 3-way anti-regression guard scenarios (robustness + anti-leakage redlines)."""

    def dry_run_frame(self, pack_data: dict) -> np.ndarray:
        """Return a synthetic frame matching the scene for atomic hot-load Dry-Run verification."""
        if "vfull" in pack_data and pack_data["vfull"] is not None:
            return np.zeros_like(pack_data["vfull"])
        if "ref_bgr" in pack_data and pack_data["ref_bgr"] is not None:
            return pack_data["ref_bgr"].copy()
        return np.zeros((320, 480, 3), dtype=np.uint8)


SCENE_REGISTRY: dict[str, SceneEngine] = {}


def register_scene(engine: SceneEngine):
    SCENE_REGISTRY[engine.scene_type] = engine
    return engine


def get_scene(scene_type: str) -> SceneEngine:
    st = (scene_type or "led_marquee").strip()
    if st not in SCENE_REGISTRY:
        raise KeyError(f"未知场景插件: {st}（可用: {list(SCENE_REGISTRY.keys())}）")
    return SCENE_REGISTRY[st]


def list_scenes() -> list[dict]:
    return [
        {
            "scene_type": e.scene_type,
            "display_name": e.display_name,
            "input_mode": e.input_mode,
            "description": e.description,
            "param_schema": e.get_param_schema(),
        }
        for e in SCENE_REGISTRY.values()
    ]
