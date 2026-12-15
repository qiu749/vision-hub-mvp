from core.scenes.base import SceneEngine, BaseInspectionSession, SCENE_REGISTRY, register_scene, get_scene, list_scenes
# Importing scene modules auto-registers them into SCENE_REGISTRY
from core.scenes import led_marquee, terminal_wiring, surface_defect  # noqa: F401
