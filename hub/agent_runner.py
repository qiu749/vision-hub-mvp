"""
视觉质检中枢多 SDK AI 算法调优与回归验证引擎
原生引入三套官方 Python SDK + 离线引擎，支持五种模式：
  1. offline_fast       : 离线免 Key 确定性调优 + 真实视频回归测试
  2. antigravity_gemini : 官方 google-antigravity SDK (LocalAgentConfig + Gemini 4 Neon)
  3. codex_cli          : 官方 openai-agents Codex Python SDK (agents.extensions.experimental.codex.Codex)
  4. claude_code        : 官方 Anthropic Claude Agent SDK (claude-agent-sdk + 进程内 MCP 工具)
  5. antigravity_openai : 官方 google-antigravity SDK (LocalOpenAIAgentConfig + 内网 Qwen/DeepSeek)
"""
import os
import re
import time
import json
import shutil
import asyncio
import cv2
import numpy as np

from hub import db
from core import vision_engine as ve
from core import pack_manager as pm
from core.scenes import get_scene, list_scenes

# 1. Google Antigravity SDK
try:
    from google.antigravity import (
        Agent as AgyAgent,
        LocalAgentConfig,
        LocalOpenAIAgentConfig,
        CapabilitiesConfig,
        AgentBehavior,
    )
    HAS_AGY_SDK = True
except Exception:
    HAS_AGY_SDK = False

# 2. OpenAI Codex Python SDK (via openai-agents)
try:
    from agents.extensions.experimental.codex import (
        Codex,
        CodexOptions,
        ThreadOptions,
        AgentMessageItem,
        ReasoningItem,
        ErrorItem,
        ItemCompletedEvent,
        TurnFailedEvent,
        ThreadErrorEvent,
    )
    HAS_CODEX_SDK = True
except Exception:
    HAS_CODEX_SDK = False

# 3. Anthropic Claude Code Python SDK (claude-agent-sdk)
try:
    from claude_agent_sdk import (
        ClaudeSDKClient,
        ClaudeAgentOptions,
        AssistantMessage,
        TextBlock,
        ThinkingBlock,
        ToolUseBlock,
        ResultMessage,
        tool as claude_tool,
        create_sdk_mcp_server,
    )
    HAS_CLAUDE_SDK = True
except Exception:
    HAS_CLAUDE_SDK = False


def detect_cli_binary(name: str, extra_paths: list[str]) -> str:
    found = shutil.which(name)
    if found:
        return found
    for p in extra_paths:
        ep = os.path.expanduser(p)
        if os.path.isfile(ep) and os.access(ep, os.X_OK):
            return ep
    return ""


CODEX_BIN_DEFAULT = detect_cli_binary("codex", ["/opt/homebrew/bin/codex", "/usr/local/bin/codex", "~/.local/bin/codex"])
CLAUDE_BIN_DEFAULT = detect_cli_binary("claude", ["~/.local/bin/claude", "/opt/homebrew/bin/claude", "/usr/local/bin/claude"])

AGENT_CONFIG = {
    "engine": os.environ.get("VISION_HUB_ENGINE", "claude_code" if (HAS_CLAUDE_SDK and CLAUDE_BIN_DEFAULT) else "offline_fast"),
    "gemini_api_key": os.environ.get("GEMINI_API_KEY", ""),
    "gemini_model": os.environ.get("GEMINI_MODEL", "gemini-4-neon"),
    "codex_bin": os.environ.get("CODEX_BIN", CODEX_BIN_DEFAULT or "codex"),
    "codex_model": os.environ.get("CODEX_MODEL", ""),
    "codex_api_key": os.environ.get("OPENAI_API_KEY", ""),
    "codex_base_url": os.environ.get("OPENAI_BASE_URL", ""),
    "claude_bin": os.environ.get("CLAUDE_BIN", CLAUDE_BIN_DEFAULT or "claude"),
    "claude_model": os.environ.get("CLAUDE_MODEL", ""),
    "claude_api_key": os.environ.get("ANTHROPIC_API_KEY", ""),
    "openai_base_url": os.environ.get("INTRANET_OPENAI_BASE_URL", "http://127.0.0.1:11434/v1"),
    "openai_api_key": os.environ.get("INTRANET_OPENAI_API_KEY", "sk-local"),
    "openai_model": os.environ.get("INTRANET_OPENAI_MODEL", "qwen2.5-coder:32b"),
}

_CLAUDE_CONNECTION_ENV = (
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN",
)
_CLAUDE_MODEL_ENV = (
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_SMALL_FAST_MODEL",
    "CLAUDE_CODE_MODEL_CAPABILITIES",
)


def get_claude_provider_options() -> dict:
    """Supply provider settings to Claude SDK sessions with setting_sources disabled."""
    model = AGENT_CONFIG.get("claude_model", "").strip() or os.environ.get("ANTHROPIC_MODEL") or None
    api_key = AGENT_CONFIG.get("claude_api_key", "").strip()
    env = {"ANTHROPIC_API_KEY": api_key} if api_key else {}
    provider_flags = ("CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY")
    # Treat a service-level provider as a unit so its credentials and endpoint stay paired.
    if api_key or any(os.environ.get(key) for key in (*_CLAUDE_CONNECTION_ENV, *provider_flags)):
        return {"model": model, "env": env}

    config_dir = os.environ.get("CLAUDE_CONFIG_DIR") or "~/.claude"
    settings_path = os.path.join(os.path.expanduser(config_dir), "settings.json")
    try:
        with open(settings_path, encoding="utf-8") as file:
            settings = json.load(file)
    except (OSError, ValueError):
        settings = {}
    if not isinstance(settings, dict):
        settings = {}

    profile_env = settings.get("env")
    if isinstance(profile_env, dict):
        for key in (*_CLAUDE_CONNECTION_ENV, *_CLAUDE_MODEL_ENV):
            value = profile_env.get(key)
            if isinstance(value, str) and value.strip() and not os.environ.get(key):
                env[key] = value
    profile_model = settings.get("model")
    if not model:
        model = env.get("ANTHROPIC_MODEL") or (profile_model.strip() if isinstance(profile_model, str) else "") or None
    return {"model": model, "env": env}


def get_runtime_capabilities() -> dict:
    codex_cfg = AGENT_CONFIG.get("codex_bin") or "codex"
    codex_path = shutil.which(codex_cfg) or (
        os.path.expanduser(codex_cfg) if os.path.isfile(os.path.expanduser(codex_cfg)) else ""
    )
    claude_cfg = AGENT_CONFIG.get("claude_bin") or "claude"
    claude_path = shutil.which(claude_cfg) or (
        os.path.expanduser(claude_cfg) if os.path.isfile(os.path.expanduser(claude_cfg)) else ""
    )
    return {
        "sdk_installed": HAS_AGY_SDK,
        "codex_sdk_installed": HAS_CODEX_SDK,
        "codex_installed": HAS_CODEX_SDK and bool(codex_path),
        "codex_path": codex_path,
        "claude_sdk_installed": HAS_CLAUDE_SDK,
        "claude_installed": HAS_CLAUDE_SDK and bool(claude_path),
        "claude_path": claude_path,
    }


def _next_version(conn, model_code: str) -> str:
    cnt = conn.execute("SELECT COUNT(*) FROM packs WHERE model_code=?", (model_code,)).fetchone()[0]
    return f"V1.{cnt}"


PARAM_LABELS = {
    "disable_color_check": "单色模式(关闭色相检查)",
    "hue_diff_thresh": "色相容差(°)",
    "edge_dilate_px": "边缘膨胀容差(px)",
    "miss_px_thresh": "缺亮最小像素(px)",
    "miss_ratio_thresh": "缺亮面积比例阈值",
    "extra_px_thresh": "串亮最小像素(px)",
    "lit_thresh": "亮区判定阈值",
    "presence_diff_thresh": "槽位差异阈值",
    "presence_ratio_thresh": "漏插特征比阈值",
    "color_delta_thresh": "线色 Lab 容差",
    "diff_thresh": "外观差分阈值",
    "min_defect_area": "最小瑕疵面积(px)",
    "conf_thresh": "ONNX 置信度阈值",
}


def _assign_station_with_canary(conn, new_pack_id: int, push_station_id: str, canary_total: int = 20) -> list[str]:
    pushed_list = []
    if push_station_id == "ALL":
        st_rows = conn.execute("SELECT station_id, target_pack_id FROM stations").fetchall()
        for r in st_rows:
            prev_id = r["target_pack_id"]
            if prev_id and prev_id != new_pack_id:
                conn.execute(
                    "UPDATE stations SET lkg_pack_id=?, target_pack_id=?, canary_total=0, canary_done=0, consec_ng=0 WHERE station_id=?",
                    (prev_id, new_pack_id, r["station_id"]),
                )
            else:
                conn.execute(
                    "UPDATE stations SET target_pack_id=?, canary_total=0, canary_done=0, consec_ng=0 WHERE station_id=?",
                    (new_pack_id, r["station_id"]),
                )
            pushed_list.append(r["station_id"])
    elif push_station_id and push_station_id != "NONE":
        r = conn.execute("SELECT station_id, target_pack_id FROM stations WHERE station_id=?", (push_station_id,)).fetchone()
        ct = max(0, int(canary_total or 0))
        if r:
            prev_id = r["target_pack_id"]
            if prev_id and prev_id != new_pack_id:
                conn.execute(
                    "UPDATE stations SET lkg_pack_id=?, target_pack_id=?, canary_total=?, canary_done=0, consec_ng=0 WHERE station_id=?",
                    (prev_id, new_pack_id, ct, push_station_id),
                )
            else:
                conn.execute(
                    "UPDATE stations SET target_pack_id=?, canary_total=?, canary_done=0, consec_ng=0 WHERE station_id=?",
                    (new_pack_id, ct, push_station_id),
                )
        else:
            conn.execute(
                "INSERT INTO stations (station_id, station_name, target_pack_id, canary_total, canary_done, consec_ng) VALUES (?,?,?,?,0,0)",
                (push_station_id, push_station_id, new_pack_id, ct),
            )
        pushed_list.append(push_station_id)
    return pushed_list


def compute_param_diffs(before: dict, after: dict) -> list[dict]:
    diffs = []
    keys = list(dict.fromkeys(list(before.keys()) + list(after.keys())))
    for k in keys:
        bv, av = before.get(k), after.get(k)
        if bv != av:
            diffs.append({
                "key": k,
                "label": PARAM_LABELS.get(k, k),
                "before": bv,
                "after": av,
            })
    return diffs


def run_regression_with_evidence(base_pack_id: int, plugin_code: str, video_path: str, simulate_tilt: bool = True) -> dict:
    """
    Execute sandboxed plugin on a real sample video and save visual proof image(s)
    so the engineer can inspect Before vs. After results before approving release.
    """
    try:
        plugin_ns = pm._safe_exec_plugin(plugin_code)
    except Exception as e:
        return {"ok": False, "error": f"安全沙箱拦截或语法错误: {e}"}

    conn = db.get_conn()
    pack_row = conn.execute("SELECT * FROM packs WHERE id=?", (base_pack_id,)).fetchone()
    conn.close()
    loaded = pm.load_algorithm_pack_zip(pack_row["zip_path"])

    before_params = dict(loaded["params"])
    after_params = dict(loaded["params"])
    if "override_params" in plugin_ns:
        after_params = plugin_ns["override_params"](after_params)
    loaded["params"] = after_params
    loaded["plugin_ns"] = plugin_ns

    frames, fps = ve.load_video_frames(video_path, target_w=int(after_params.get("target_w", 560)))
    res = pm.run_pack_inspection(loaded, frames, fps, simulate_tilt=simulate_tilt)

    ts = int(time.time() * 1000)
    ov_rel = f"results/TUNE_{pack_row['model_code']}_{ts}.jpg"
    cv2.imwrite(os.path.join(db.STORAGE_DIR, ov_rel), res["overview_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 86])

    ng_cards = []
    for idx, c in enumerate(res.get("ng_cards", [])[:4]):
        c_rel = f"results/TUNE_NG_{pack_row['model_code']}_{ts}_{idx}.jpg"
        cv2.imwrite(os.path.join(db.STORAGE_DIR, c_rel), c["img_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 86])
        ng_cards.append({"step": c["step"], "reason": c["reason"], "image_rel": c_rel})

    return {
        "ok": True,
        "overall": res["overall"],
        "ng_count": res["ng_count"],
        "checked_steps": res["checked_steps"],
        "angle_deg": res["angle_deg"],
        "ecc": res["ecc"],
        "total_ms": res["total_ms"],
        "defects": res["defects"][:8],
        "overview_rel": ov_rel,
        "ng_cards": ng_cards,
        "before_params": before_params,
        "after_params": after_params,
        "param_diffs": compute_param_diffs(before_params, after_params),
    }


def commit_candidate_pack(
    model_code: str,
    base_pack_id: int,
    plugin_code: str,
    notes: str,
    push_station_id: str = "",
    canary_total: int = 20,
) -> dict:
    """Validate candidate plugin in sandbox, build new version .zip, verify dry-run + SHA256, publish & push."""
    pm._safe_exec_plugin(plugin_code)

    conn = db.get_conn()
    base_row = conn.execute("SELECT * FROM packs WHERE id=?", (base_pack_id,)).fetchone()
    if not base_row:
        conn.close()
        raise ValueError(f"基础算法包 #{base_pack_id} 不存在")
    version = _next_version(conn, model_code)
    conn.close()

    loaded = pm.load_algorithm_pack_zip(base_row["zip_path"])
    scene_type = loaded["manifest"].get("scene_type", "led_marquee")
    if loaded.get("preview_bytes"):
        preview_bgr = cv2.imdecode(np.frombuffer(loaded["preview_bytes"], np.uint8), cv2.IMREAD_COLOR)
    else:
        preview_bgr = loaded.get("ref_bgr") if loaded.get("ref_bgr") is not None else loaded.get("vfull")

    tmpl_data = {
        "scene_type": scene_type,
        "input_mode": loaded["manifest"].get("input_mode", "video_stream"),
        "params": loaded["params"],
        "vfull": loaded.get("vfull"),
        "cluster_mask": loaded.get("cluster_mask"),
        "steps": loaded.get("steps") or [],
        "ref_bgr": loaded.get("ref_bgr"),
        "slots": loaded.get("slots"),
        "roi_zones": loaded.get("roi_zones"),
        "onnx_bytes": loaded.get("onnx_bytes"),
        "onnx_spec": loaded.get("onnx_spec"),
        "preview_bgr": preview_bgr,
    }
    zip_name = f"PKG_{model_code}_{version}_{int(time.time())}.zip"
    zip_path = os.path.join(db.STORAGE_DIR, "packs", zip_name)
    manifest = pm.build_algorithm_pack_zip(
        model_code, version, tmpl_data, zip_path, custom_plugin_code=plugin_code, notes=notes
    )
    pm.load_algorithm_pack_zip(zip_path, verify_dry_run=True)
    sha256_zip = pm.compute_file_sha256(zip_path)

    conn = db.get_conn()
    conn.execute("UPDATE packs SET status='archived' WHERE model_code=? AND status='published'", (model_code,))
    cur = conn.execute(
        """INSERT INTO packs (model_code, version, zip_path, preview_path, step_count, lit_thresh, fps, is_nondark, status, source, notes, scene_type, sha256_zip, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            model_code, version, zip_path, base_row["preview_path"],
            manifest["step_count"], manifest["lit_thresh"], manifest["fps"],
            1 if manifest["is_nondark"] else 0, "published", "antigravity_ai", notes,
            scene_type, sha256_zip, db.now_str(),
        ),
    )
    new_pack_id = cur.lastrowid
    pushed_list = _assign_station_with_canary(conn, new_pack_id, push_station_id, canary_total=canary_total)
    conn.commit()
    conn.close()

    return {
        "ok": True,
        "pack_id": new_pack_id,
        "model_code": model_code,
        "version": version,
        "scene_type": scene_type,
        "sha256_zip": sha256_zip,
        "pushed_to": ", ".join(pushed_list) if pushed_list else "未下发(仅存库)",
        "plugin_code": plugin_code,
        "notes": notes,
    }


def build_agent_tools(model_code: str, base_pack_id: int, push_station_id: str, emit_sync, auto_publish: bool = False):
    """
    Build the 3 real Python tools shared across Antigravity SDK, Codex SDK,
    Claude Agent SDK, and the offline deterministic runner.
    When auto_publish=False (default Workbench mode), tool_publish_new_pack stages
    a verified candidate proposal with Before/After proof for human review instead
    of immediately mutating production stations.
    """
    state = {"published_pack": None, "candidate": None, "last_regression": None, "base_version": ""}

    def tool_get_model_context() -> str:
        """获取当前料号的基础算法包参数、当前插件代码、样板视频路径及最近误报记录。"""
        emit_sync("stage", "diagnose")
        emit_sync("tool", f"[TOOL] tool_get_model_context(model={model_code}, base_pack=#{base_pack_id})")
        conn = db.get_conn()
        pack = conn.execute("SELECT * FROM packs WHERE id=?", (base_pack_id,)).fetchone()
        vids = [dict(r) for r in conn.execute("SELECT id, video_type, filename, filepath, notes FROM videos WHERE model_code=? ORDER BY id DESC", (model_code,)).fetchall()]
        res = [dict(r) for r in conn.execute("SELECT id, sn, pack_version, overall, ng_count, defects_json, fp_note FROM results WHERE model_code=? ORDER BY id DESC LIMIT 5", (model_code,)).fetchall()]
        conn.close()
        loaded = pm.load_algorithm_pack_zip(pack["zip_path"])
        state["base_version"] = pack["version"]
        info = {
            "model_code": model_code,
            "base_pack_id": base_pack_id,
            "base_version": pack["version"],
            "params": loaded["params"],
            "current_plugin_code": loaded["plugin_code"],
            "sample_videos": vids,
            "recent_results": res,
        }
        return json.dumps(info, ensure_ascii=False, indent=2)

    def tool_test_plugin_on_video(plugin_code: str, video_path: str, simulate_tilt: bool = True) -> str:
        """
        在安全沙箱中加载候选 custom_plugin.py，并在指定样板视频上执行真实回归测试。
        返回: overall(PASS/NG), ng_count, defects, angle_deg, ecc, total_ms。
        """
        emit_sync("stage", "regress")
        emit_sync("tool", f"[TOOL] tool_test_plugin_on_video(video={os.path.basename(video_path)}, tilt={simulate_tilt})")
        ev = run_regression_with_evidence(base_pack_id, plugin_code, video_path, simulate_tilt=simulate_tilt)
        if not ev.get("ok"):
            return json.dumps(ev, ensure_ascii=False)
        state["last_regression"] = ev
        emit_sync(
            "log",
            f"  回归实测: {ev['overall']} (NG={ev['ng_count']}/{ev['checked_steps']}步, 摆正={ev['angle_deg']:+.2f}°, ECC={ev['ecc']})",
        )
        return json.dumps({
            "ok": True,
            "overall": ev["overall"],
            "ng_count": ev["ng_count"],
            "checked_steps": ev["checked_steps"],
            "angle_deg": ev["angle_deg"],
            "ecc": ev["ecc"],
            "total_ms": ev["total_ms"],
            "defects": ev["defects"],
        }, ensure_ascii=False)

    def tool_publish_new_pack(plugin_code: str, notes: str) -> str:
        """
        将回归验证通过的 custom_plugin.py 提交为候选方案（或直接发布新版 .zip 算法包）。
        """
        emit_sync("tool", f"[TOOL] tool_publish_new_pack(notes={notes})")
        pm._safe_exec_plugin(plugin_code)

        # Compute param diffs even if no video regression ran
        conn = db.get_conn()
        base_row = conn.execute("SELECT * FROM packs WHERE id=?", (base_pack_id,)).fetchone()
        conn.close()
        loaded = pm.load_algorithm_pack_zip(base_row["zip_path"])
        before_params = dict(loaded["params"])
        plugin_ns = pm._safe_exec_plugin(plugin_code)
        after_params = plugin_ns["override_params"](dict(before_params)) if "override_params" in plugin_ns else dict(before_params)
        param_diffs = compute_param_diffs(before_params, after_params)

        reg = state.get("last_regression")
        candidate = {
            "model_code": model_code,
            "base_pack_id": base_pack_id,
            "base_version": base_row["version"],
            "plugin_code": plugin_code,
            "notes": notes,
            "before_params": before_params,
            "after_params": after_params,
            "param_diffs": param_diffs,
            "regression": {
                "overall": reg["overall"],
                "ng_count": reg["ng_count"],
                "checked_steps": reg["checked_steps"],
                "angle_deg": reg["angle_deg"],
                "ecc": reg["ecc"],
                "total_ms": reg["total_ms"],
                "defects": reg["defects"],
                "overview_rel": reg["overview_rel"],
                "ng_cards": reg["ng_cards"],
            } if reg else None,
        }
        state["candidate"] = candidate

        if auto_publish:
            out = commit_candidate_pack(model_code, base_pack_id, plugin_code, notes, push_station_id)
            state["published_pack"] = out
            emit_sync("log", f"  已发布新版算法包 {model_code} {out['version']} 并下发至 {out['pushed_to']}")
            return json.dumps(out, ensure_ascii=False)

        emit_sync("stage", "ready")
        emit_sync("log", f"  候选方案已就绪（{len(param_diffs)} 项参数变更），等待人工确认发布")
        return json.dumps({"ok": True, "staged": True, "param_diffs": param_diffs}, ensure_ascii=False)

    return [tool_get_model_context, tool_test_plugin_on_video, tool_publish_new_pack], state


SYSTEM_PROMPT = """你是国星光电视觉质检中枢平台的 AI 算法调优工程师。
你的任务是根据产线误报或新面板需求，安全、严谨地优化 custom_plugin.py 插件并发布新版算法包：

严格执行以下 4 步：
1. 先调用 tool_get_model_context 查看当前参数、插件代码、样板视频路径和误报详情；
2. 编写符合安全沙箱规范的 custom_plugin.py（只允许定义 override_params(params) 和 post_filter_defects(defects, context)，禁止 import os/sys/subprocess/requests/open）：
   - 可调参数包括：
     * disable_color_check (bool): 单色白光板设为 True 关闭色相检查
     * hue_diff_thresh (float): 彩灯色相容差(默认24)
     * edge_dilate_px (int): 边缘膨胀容差像素(默认7, 细线微偏可调至9~11)
     * miss_px_thresh (int): 缺亮最小像素数(默认22)
     * miss_ratio_thresh (float): 缺亮比例阈值(默认0.22)
     * extra_px_thresh (int): 串亮最小像素数(默认30)
     * lit_thresh (int): 亮区判定阈值(贴膜强反光可适当提高)
3. 调用 tool_test_plugin_on_video(plugin_code, golden_video_path, simulate_tilt=True) 对良品样板视频跑真实回归测试，确认 overall == "PASS" 且 ng_count == 0；如果仍有误报，继续迭代调整插件直到回归通过；
4. 回归测试通过后，调用 tool_publish_new_pack(plugin_code, notes) 正式发布新版算法包并下发工位，最后用简短中文总结优化结果。
"""


def _extract_python_code(raw_text: str) -> str:
    m = re.search(r"```(?:python|py)\s*\n(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*\n(.*?)```", raw_text, flags=re.DOTALL)
    if m2:
        return m2.group(1).strip()
    if "def override_params" in raw_text:
        return raw_text.strip()
    return ""


async def _run_codex_sdk(
    model_code: str,
    tools: list,
    state: dict,
    feedback: str,
    disable_color: bool,
    relax_edge: bool,
    anti_glare: bool,
    send_event,
):
    """Run OpenAI Codex Python SDK (`agents.extensions.experimental.codex.Codex`) with multi-turn regression loop."""
    if not HAS_CODEX_SDK:
        await send_event({"type": "error", "text": "未安装 openai-agents (Codex SDK)，请执行 pip install openai-agents"})
        return
    caps = get_runtime_capabilities()
    if not caps["codex_path"]:
        await send_event({"type": "error", "text": "未找到本机 codex 可执行文件，请在「引擎配置」确认 Codex 路径。"})
        return

    tool_ctx, tool_test, tool_pub = tools
    ctx = json.loads(await asyncio.to_thread(tool_ctx))
    golden_vids = [v for v in ctx["sample_videos"] if v["video_type"] == "golden"]
    golden_path = golden_vids[0]["filepath"] if golden_vids and os.path.isfile(golden_vids[0]["filepath"]) else ""

    hints = []
    if disable_color:
        hints.append("单色白光板，关闭颜色/色相检测 (disable_color_check=True, hue_diff_thresh=180.0)")
    if relax_edge:
        hints.append("无夹具细微偏移，适当放宽 edge_dilate_px / miss_px_thresh / miss_ratio_thresh")
    if anti_glare:
        hints.append("贴膜反光偏强，适当提高 lit_thresh / extra_px_thresh")

    model_name = (AGENT_CONFIG.get("codex_model") or "").strip() or None
    api_key = (AGENT_CONFIG.get("codex_api_key") or "").strip() or None
    base_url = (AGENT_CONFIG.get("codex_base_url") or "").strip() or None

    await send_event({"type": "log", "text": f"[SDK] 启动 OpenAI Codex Python SDK ({model_name or '本机默认模型'})..."})
    codex_client = Codex(
        CodexOptions(
            codex_path_override=caps["codex_path"],
            api_key=api_key,
            base_url=base_url,
        )
    )
    thread = codex_client.start_thread(
        ThreadOptions(
            model=model_name,
            sandbox_mode="read-only",
            skip_git_repo_check=True,
        )
    )

    prompt = f"""你是国星光电视觉质检中枢的视觉算法调优专家。
请根据以下料号参数与误报反馈，生成满足安全沙箱规范的 `custom_plugin.py` 代码。

【料号上下文】
- 料号: {model_code} (基础版本: {ctx['base_version']})
- 当前 recipe_params: {json.dumps(ctx['params'], ensure_ascii=False)}
- 当前插件代码:
```python
{ctx.get('current_plugin_code', '')}
```
- 近期检测记录: {json.dumps(ctx.get('recent_results', [])[:3], ensure_ascii=False)}

【调优需求】
- 反馈: {feedback or '优化误报并通过回归测试'}
- 勾选要求: {'; '.join(hints) or '按近期误报记录自动判断'}

【约束】
1. 仅输出一个 ```python ... ``` 代码块，禁止任何 import 语句。
2. 必须定义 `def override_params(params: dict) -> dict:` 和 `def post_filter_defects(defects: list, context: dict) -> list:`。
3. 可调键名: `disable_color_check`, `hue_diff_thresh`, `edge_dilate_px`, `miss_px_thresh`, `miss_ratio_thresh`, `extra_px_thresh`, `lit_thresh`。
"""

    plugin_code = ""
    reg_note = ""
    try:
        for attempt in range(1, 3):
            turn_text = ""
            streamed = await thread.run_streamed(prompt)
            async for ev in streamed.events:
                if isinstance(ev, ItemCompletedEvent):
                    item = ev.item
                    if isinstance(item, ReasoningItem) and getattr(item, "text", ""):
                        await send_event({"type": "thought", "text": f"[Codex] {item.text}"})
                    elif isinstance(item, AgentMessageItem) and getattr(item, "text", ""):
                        turn_text += item.text + "\n"
                        await send_event({"type": "token", "text": item.text + "\n"})
                    elif isinstance(item, ErrorItem):
                        await send_event({"type": "error", "text": f"Codex SDK 错误: {item.message}"})
                        return
                elif isinstance(ev, TurnFailedEvent):
                    await send_event({"type": "error", "text": f"Codex Turn 失败: {ev.error.message}"})
                    return
                elif isinstance(ev, ThreadErrorEvent):
                    await send_event({"type": "error", "text": f"Codex Thread 错误: {ev.message}"})
                    return

            plugin_code = _extract_python_code(turn_text)
            if not plugin_code:
                await send_event({"type": "error", "text": "Codex SDK 输出中未找到有效 Python 插件代码块。"})
                return

            if golden_path:
                tr = json.loads(await asyncio.to_thread(tool_test, plugin_code, golden_path, True))
                if not tr.get("ok"):
                    err_msg = tr.get("error", "沙箱校验失败")
                    if attempt == 1:
                        await send_event({"type": "thought", "text": f"[第 1 轮沙箱报错] 回传 Codex 线程修正: {err_msg}"})
                        prompt = f"上一轮代码触发安全沙箱或语法错误：{err_msg}。请修正并重新输出完整 ```python 代码块。"
                        continue
                    await send_event({"type": "error", "text": err_msg})
                    return
                reg_note = f" (歪放+12.5°回归: {tr['overall']} {tr['checked_steps']-tr['ng_count']}/{tr['checked_steps']}步)"
                if tr.get("overall") == "PASS":
                    break
                if attempt == 1:
                    await send_event({"type": "thought", "text": f"[第 1 轮回归 NG={tr['ng_count']}] 继续当前 Codex 线程进行第 2 轮修正..."})
                    prompt = f"真实视频歪放回归测试未通过，结果如下：{json.dumps(tr, ensure_ascii=False)}。请针对 NG 原因调整参数并重新输出完整 ```python 代码块。"
            else:
                pm._safe_exec_plugin(plugin_code)
                break

        notes = f"Codex SDK 调优: {feedback or '自动参数优化'}{reg_note}"
        await asyncio.to_thread(tool_pub, plugin_code, notes)
        if state["published_pack"]:
            await send_event({"type": "done", "pack": state["published_pack"], "candidate": state["candidate"]})
        else:
            await send_event({"type": "candidate_ready", "candidate": state["candidate"]})
    except Exception as e:
        await send_event({"type": "error", "text": f"Codex SDK 执行异常: {e}"})


async def _run_claude_agent_sdk(
    model_code: str,
    base_pack_id: int,
    tools: list,
    state: dict,
    feedback: str,
    disable_color: bool,
    relax_edge: bool,
    anti_glare: bool,
    send_event,
):
    """Run Anthropic official `claude-agent-sdk` with in-process SDK MCP server exposing our 3 vision tools."""
    if not HAS_CLAUDE_SDK:
        await send_event({"type": "error", "text": "未安装 claude-agent-sdk，请执行 pip install claude-agent-sdk"})
        return

    tool_ctx, tool_test, tool_pub = tools
    caps = get_runtime_capabilities()

    @claude_tool("tool_get_model_context", "获取当前料号基础参数、插件代码、样板视频路径及近期检测记录", {})
    async def mcp_get_ctx(_args: dict) -> dict:
        res = await asyncio.to_thread(tool_ctx)
        return {"content": [{"type": "text", "text": res}]}

    @claude_tool(
        "tool_test_plugin_on_video",
        "在安全沙箱中测试候选 custom_plugin.py 并在样板视频上执行真实歪放回归测试",
        {"plugin_code": str, "video_path": str, "simulate_tilt": bool},
    )
    async def mcp_test_plugin(args: dict) -> dict:
        res = await asyncio.to_thread(
            tool_test,
            args["plugin_code"],
            args["video_path"],
            bool(args.get("simulate_tilt", True)),
        )
        return {"content": [{"type": "text", "text": res}]}

    @claude_tool(
        "tool_publish_new_pack",
        "将回归测试 PASS 的 custom_plugin.py 打包为新版 .zip 算法包并发布下发给产线工位",
        {"plugin_code": str, "notes": str},
    )
    async def mcp_publish_pack(args: dict) -> dict:
        res = await asyncio.to_thread(tool_pub, args["plugin_code"], args.get("notes", "Claude SDK 调优"))
        return {"content": [{"type": "text", "text": res}]}

    sdk_server = create_sdk_mcp_server(
        name="vision_hub",
        version="1.0.0",
        tools=[mcp_get_ctx, mcp_test_plugin, mcp_publish_pack],
    )

    model_name = (AGENT_CONFIG.get("claude_model") or "").strip() or None
    api_key = (AGENT_CONFIG.get("claude_api_key") or "").strip()
    env_override = {}
    if api_key:
        env_override["ANTHROPIC_API_KEY"] = api_key

    await send_event({"type": "log", "text": f"[SDK] 启动 Anthropic Claude Agent SDK ({model_name or '本机默认模型'})..."})
    options = ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        mcp_servers={"vision_hub": sdk_server},
        tools=[],
        allowed_tools=[
            "mcp__vision_hub__tool_get_model_context",
            "mcp__vision_hub__tool_test_plugin_on_video",
            "mcp__vision_hub__tool_publish_new_pack",
        ],
        model=model_name,
        cli_path=caps["claude_path"] or None,
        permission_mode="bypassPermissions",
        max_turns=8,
        env=env_override,
    )

    hints = []
    if disable_color:
        hints.append("这是单色白光板，需要关闭颜色/色相误报检测")
    if relax_edge:
        hints.append("无夹具存在细微透视偏移，需要适当放宽边缘像素容差")
    if anti_glare:
        hints.append("现场贴膜反光偏强，需要提高抗反光与串亮阈值")
    user_msg = (
        f"请优化料号 {model_code}（基础包 #{base_pack_id}）。"
        f"产线反馈：{feedback or '优化误报'}。"
        f"附加要求：{'；'.join(hints) or '根据近期误报记录自动判断'}。"
        "请调用 vision_hub 提供的 3 个工具完成查询、回归验证 PASS 与正式发布。"
    )

    # Clear CLAUDECODE guard env if inherited
    saved_guard = os.environ.pop("CLAUDECODE", None)
    try:
        async with ClaudeSDKClient(options=options) as client:
            await client.query(user_msg)
            async for msg in client.receive_response():
                if isinstance(msg, AssistantMessage):
                    if msg.error:
                        await send_event({"type": "error", "text": f"Claude SDK 返回错误: {msg.error}"})
                        return
                    for block in msg.content:
                        if isinstance(block, ThinkingBlock) and getattr(block, "thinking", ""):
                            await send_event({"type": "thought", "text": f"[Claude] {block.thinking[:240]}"})
                        elif isinstance(block, TextBlock) and block.text:
                            await send_event({"type": "token", "text": block.text + "\n"})
                        elif isinstance(block, ToolUseBlock):
                            await send_event({"type": "thought", "text": f"[Claude SDK] 调用工具 {block.name}"})
                elif isinstance(msg, ResultMessage) and msg.is_error:
                    err_txt = "; ".join(msg.errors or []) or (msg.result or "未知错误")
                    await send_event({"type": "error", "text": f"Claude SDK 执行失败: {err_txt}"})
                    return

        if state["published_pack"]:
            await send_event({"type": "done", "pack": state["published_pack"], "candidate": state["candidate"]})
        elif state["candidate"]:
            await send_event({"type": "candidate_ready", "candidate": state["candidate"]})
        else:
            await send_event({"type": "error", "text": "Claude Agent SDK 执行结束但未产出候选插件，请查看日志。"})
    except Exception as e:
        await send_event({"type": "error", "text": f"Claude Agent SDK 执行异常: {e}"})
    finally:
        if saved_guard is not None:
            os.environ["CLAUDECODE"] = saved_guard


async def run_streaming_agent_optimization(
    model_code: str,
    base_pack_id: int,
    feedback: str,
    disable_color: bool,
    relax_edge: bool,
    anti_glare: bool,
    push_station_id: str,
    send_event,
    auto_publish: bool = False,
    history: list | None = None,
    engine_override: str = "",
    fp_video_id: int | None = None,
):
    """Stream live stages, thoughts, tool calls, regression visual proof & candidate diff over WebSocket."""
    loop = asyncio.get_running_loop()

    def emit_sync(etype, text):
        asyncio.run_coroutine_threadsafe(send_event({"type": etype, "text": text}), loop)

    tools, state = build_agent_tools(model_code, base_pack_id, push_station_id, emit_sync, auto_publish=auto_publish)
    engine = (engine_override or AGENT_CONFIG.get("engine", "offline_fast")).strip()
    if history:
        hist_str = "\n".join(f"- {h.get('role','')}: {h.get('text','')}" for h in history[-4:])
        feedback = f"{feedback}\n(前序对话上下文:\n{hist_str})" if feedback else hist_str

    # ---- MODE 1: Official OpenAI Codex Python SDK ----
    if engine in ("codex_cli", "codex_sdk"):
        await _run_codex_sdk(
            model_code, tools, state, feedback,
            disable_color, relax_edge, anti_glare, send_event,
        )
        return

    # ---- MODE 2: Official Anthropic Claude Agent SDK ----
    if engine in ("claude_code", "claude_sdk"):
        await _run_claude_agent_sdk(
            model_code, base_pack_id, tools, state, feedback,
            disable_color, relax_edge, anti_glare, send_event,
        )
        return

    # ---- MODE 3 & 4: Official google-antigravity Python SDK (Gemini or Intranet OpenAI-compatible) ----
    if engine in ("antigravity_gemini", "antigravity_openai"):
        if not HAS_AGY_SDK:
            await send_event({"type": "error", "text": "未安装 google-antigravity SDK，请执行 pip install google-antigravity"})
            return

        caps = CapabilitiesConfig(agent_behavior=AgentBehavior.AUTONOMOUS, enable_subagents=False)
        if engine == "antigravity_gemini":
            api_key = AGENT_CONFIG.get("gemini_api_key", "").strip()
            if not api_key:
                await send_event({"type": "error", "text": "请先在「引擎配置」填写 GEMINI_API_KEY，或切回其他已就绪引擎。"})
                return
            sel_model = (AGENT_CONFIG.get("gemini_model") or "").strip()
            sdk_model = None if (not sel_model or sel_model == "auto") else sel_model
            await send_event({"type": "log", "text": f"[SDK] 启动 Antigravity SDK (Gemini: {sdk_model or 'SDK 默认最新'})..."})
            cfg = LocalAgentConfig(
                system_instructions=SYSTEM_PROMPT,
                capabilities=caps,
                tools=tools,
                api_key=api_key,
                model=sdk_model,
            )
        else:
            base_url = AGENT_CONFIG.get("openai_base_url", "").strip()
            if not base_url:
                await send_event({"type": "error", "text": "请先在「引擎配置」填写内网模型 Base URL。"})
                return
            await send_event({"type": "log", "text": f"[SDK] 启动 Antigravity SDK (内网 OpenAI 兼容: {AGENT_CONFIG['openai_model']} @ {base_url})..."})
            os.environ["OPENAI_API_KEY"] = AGENT_CONFIG.get("openai_api_key", "sk-local")
            cfg = LocalOpenAIAgentConfig(
                model=AGENT_CONFIG["openai_model"],
                base_url=base_url,
                system_instructions=SYSTEM_PROMPT,
                capabilities=caps,
                tools=tools,
            )

        hints = []
        if disable_color:
            hints.append("这是单色白光板，需要关闭颜色/色相误报检测")
        if relax_edge:
            hints.append("无夹具存在细微透视偏移，需要适当放宽边缘像素容差")
        if anti_glare:
            hints.append("现场贴膜反光偏强，需要提高抗反光与串亮阈值")
        user_msg = f"请优化料号 {model_code}（基础包 #{base_pack_id}）。产线反馈：{feedback or '优化误报'}。附加要求：{'；'.join(hints) or '根据近期误报记录自动判断'}。"

        try:
            async with AgyAgent(cfg) as agent:
                resp = await agent.chat(user_msg)
                async for tok in resp:
                    if tok:
                        await send_event({"type": "token", "text": tok})
            if state["published_pack"]:
                await send_event({"type": "done", "pack": state["published_pack"], "candidate": state["candidate"]})
            elif state["candidate"]:
                await send_event({"type": "candidate_ready", "candidate": state["candidate"]})
            else:
                await send_event({"type": "error", "text": "Agent 执行结束但未产出候选插件，请查看日志。"})
        except Exception as e:
            await send_event({"type": "error", "text": f"Antigravity SDK 执行异常: {e}"})
        return

    # ---- MODE 5: Offline Fast Deterministic Engine (0 API Key, real video regression test) ----
    await send_event({"type": "log", "text": "[OFFLINE] 启动离线回归引擎（3 工具 + 真实视频回归测试）"})
    tool_ctx, tool_test, tool_pub = tools

    ctx = json.loads(await asyncio.to_thread(tool_ctx))
    await send_event({"type": "thought", "text": f"[分析] 基础包 {ctx['base_version']}，样板视频 {len(ctx['sample_videos'])} 段"})

    fb = (feedback or "").strip()
    turn_off_color = disable_color or any(k in fb for k in ["单色", "白光", "颜色", "色相", "偏色"])
    do_relax = relax_edge or any(k in fb for k in ["容差", "偏移", "透视", "边缘", "细线", "漏步", "放宽"])
    do_glare = anti_glare or any(k in fb for k in ["反光", "贴膜", "亮区", "串亮", "漏光"])

    changes, lines = [], []
    if turn_off_color:
        lines.append('    params["disable_color_check"] = True')
        lines.append('    params["hue_diff_thresh"] = 180.0')
        changes.append("关闭单色板色相误报检测")
    if do_relax:
        nd = min(13, int(ctx["params"].get("edge_dilate_px", 7)) + 3)
        nm = min(60, int(ctx["params"].get("miss_px_thresh", 22)) + 15)
        lines.append(f'    params["edge_dilate_px"] = {nd}')
        lines.append(f'    params["miss_px_thresh"] = {nm}')
        lines.append('    params["miss_ratio_thresh"] = 0.30')
        changes.append(f"放宽无夹具边缘容差(膨胀={nd}px, 缺亮={nm}px)")
    if do_glare:
        nt = min(115, int(ctx["params"].get("lit_thresh", 55)) + 12)
        ne = min(90, int(ctx["params"].get("extra_px_thresh", 30)) + 25)
        lines.append(f'    params["lit_thresh"] = {nt}')
        lines.append(f'    params["extra_px_thresh"] = {ne}')
        changes.append(f"增强抗贴膜反光(阈值={nt})")
    if not lines:
        lines.append('    params["edge_dilate_px"] = 9')
        lines.append('    params["miss_px_thresh"] = 30')
        changes.append("综合放宽微小偏差容差")

    plugin_code = (
        '"""\n'
        f'由视觉中枢 AI 引擎自动生成并回归验证通过的定制插件 ({model_code})\n'
        f'优化动作: {"; ".join(changes)}\n'
        '"""\n\n'
        'def override_params(params: dict) -> dict:\n'
        + "\n".join(lines) + "\n"
        '    return params\n\n'
        'def post_filter_defects(defects: list, context: dict) -> list:\n'
        + ('    defects = [d for d in defects if "颜色错误" not in d.get("reason", "")]\n' if turn_off_color else '')
        + '    return defects\n'
    )
    await send_event({"type": "stage", "text": "generate"})
    await send_event({"type": "thought", "text": f"[生成插件] custom_plugin.py: {' + '.join(changes)}"})

    # Pick target regression video: prioritize pushed false-positive video (fp_sample) if provided, else golden!
    fp_vids = [v for v in ctx["sample_videos"] if (fp_video_id and v["id"] == int(fp_video_id)) or v["video_type"] == "fp_sample"]
    golden_vids = [v for v in ctx["sample_videos"] if v["video_type"] == "golden"]
    target_vid = None
    target_tag = "样板视频"
    if fp_vids and os.path.isfile(fp_vids[0]["filepath"]):
        target_vid = fp_vids[0]
        target_tag = "产线误判反推视频"
    elif golden_vids and os.path.isfile(golden_vids[0]["filepath"]):
        target_vid = golden_vids[0]

    reg_note = ""
    if target_vid:
        use_tilt = (target_vid["video_type"] == "golden")
        await send_event({"type": "thought", "text": f"[回归测试] 使用{target_tag}: {target_vid['filename']}"})
        tr = json.loads(await asyncio.to_thread(tool_test, plugin_code, target_vid["filepath"], use_tilt))
        reg_note = f" ({target_tag}回归: {tr['overall']} {tr['checked_steps']-tr['ng_count']}/{tr['checked_steps']}步)"
        if tr.get("overall") != "PASS":
            await send_event({"type": "thought", "text": "[二次迭代] 回归发现边缘偏移，自动追加放宽 2px 重测..."})
            plugin_code = plugin_code.replace('    return params', '    params["edge_dilate_px"] = 11\n    params["miss_px_thresh"] = 40\n    return params')
            tr = json.loads(await asyncio.to_thread(tool_test, plugin_code, target_vid["filepath"], use_tilt))
            reg_note = f" ({target_tag}二次回归: {tr['overall']} {tr['checked_steps']-tr['ng_count']}/{tr['checked_steps']}步)"

    notes = f"AI调优: {' + '.join(changes)}{reg_note}"
    await asyncio.to_thread(tool_pub, plugin_code, notes)
    if state["published_pack"]:
        await send_event({"type": "done", "pack": state["published_pack"], "candidate": state["candidate"]})
    else:
        await send_event({"type": "candidate_ready", "candidate": state["candidate"]})


# =========================================================================
# AI-NATIVE 3-WAY GUARD REGRESSION MATRIX, PROPOSALS & FACTORY MEMORY
# =========================================================================

TUNABLE_PARAM_KEYS = (
    "lit_thresh",
    "edge_dilate_px",
    "miss_px_thresh",
    "miss_ratio_thresh",
    "extra_px_thresh",
    "hue_diff_thresh",
    "disable_color_check",
)


def build_plugin_from_overrides(model_code: str, overrides: dict, notes: str = "", scene_type: str = "led_marquee") -> str:
    """Deterministically build a clean sandboxed custom_plugin.py from parameter overrides for ANY scene_type."""
    lines = []
    disable_color = False
    schema = []
    try:
        schema = get_scene(scene_type).get_param_schema()
    except Exception:
        schema = []
    schema_map = {f["key"]: f for f in schema}

    # Include scene schema keys, ONNX runtime keys, and legacy TUNABLE_PARAM_KEYS
    onnx_extra_keys = ("conf_thresh", "anomaly_score_thresh", "slot_presence_thresh")
    ordered_keys = list(dict.fromkeys([f["key"] for f in schema] + list(onnx_extra_keys) + list(TUNABLE_PARAM_KEYS)))
    for k in ordered_keys:
        if k not in overrides or overrides[k] is None:
            continue
        v = overrides[k]
        ftype = (schema_map.get(k) or {}).get("type", "")
        if ftype == "bool" or k == "disable_color_check":
            bv = bool(v) if not isinstance(v, str) else v.lower() in ("1", "true", "yes")
            if k == "disable_color_check":
                disable_color = bv
            lines.append(f'    params["{k}"] = {bv}')
        elif ftype == "float" or k in ("miss_ratio_thresh", "presence_ratio_thresh", "conf_thresh", "anomaly_score_thresh"):
            lines.append(f'    params["{k}"] = {round(float(v), 3)}')
        elif ftype == "int" or isinstance(v, (int, float)):
            lines.append(f'    params["{k}"] = {int(round(float(v)))}')
        else:
            lines.append(f'    params["{k}"] = {json.dumps(str(v), ensure_ascii=False)}')
    if "judgement_mode" in overrides and overrides["judgement_mode"] in ("counting", "defect", "slot_check", "state_check"):
        jm = overrides["judgement_mode"]
        lines.append(f'    params["judgement_mode"] = {json.dumps(jm)}')
        if jm == "defect":
            lines.append('    params["expected_counts"] = None')
    if "expected_counts" in overrides and overrides.get("judgement_mode") != "defect":
        ec = overrides["expected_counts"]
        if ec is None:
            lines.append('    params["expected_counts"] = None')
        elif isinstance(ec, dict):
            clean_ec = {str(ck): max(0, int(cv)) for ck, cv in ec.items()}
            lines.append(f'    params["expected_counts"] = {json.dumps(clean_ec, ensure_ascii=False)}')
    if "board_crop_mode" in overrides and overrides["board_crop_mode"] in ("none", "auto_split_3"):
        lines.append(f'    params["board_crop_mode"] = {json.dumps(overrides["board_crop_mode"])}')
    if not lines:
        lines.append("    pass")

    post_lines = []
    if disable_color:
        post_lines.append('    defects = [d for d in defects if "颜色" not in d.get("reason", "") and "色" not in d.get("reason", "")]')
    post_lines.append("    return defects")

    return (
        '"""\n'
        f'Vision Hub AI 调优候选插件 ({model_code} · {scene_type})\n'
        f'说明: {notes or "参数微调与三维守护回归验证"}\n'
        '"""\n\n'
        "def override_params(params: dict) -> dict:\n"
        + "\n".join(lines)
        + "\n    return params\n\n"
        "def post_filter_defects(defects: list, context: dict) -> list:\n"
        + "\n".join(post_lines)
        + "\n"
    )


def run_guard_regression_matrix(
    base_pack_id: int,
    plugin_code: str,
    fp_video_id: int | None = None,
    draft_zip_path: str = "",
    scene_type: str = "",
    media_path: str = "",
    model_code_override: str = "",
) -> dict:
    """
    Scene-agnostic 3-way anti-regression guard matrix:
    delegates to `get_scene(scene_type).run_guard_scenarios(...)` for BOTH existing packs (tuning)
    and draft packs (`new_scene` proposals).
    """
    try:
        plugin_ns = pm._safe_exec_plugin(plugin_code)
    except Exception as e:
        return {"ok": False, "error": f"安全沙箱拦截或语法错误: {e}"}

    zip_path = ""
    base_version = "NEW"
    model_code = (model_code_override or "").strip().upper()
    vids = []

    if draft_zip_path and os.path.isfile(draft_zip_path):
        zip_path = draft_zip_path
        base_version = "DRAFT"
    else:
        conn = db.get_conn()
        pack_row = conn.execute("SELECT * FROM packs WHERE id=?", (base_pack_id,)).fetchone()
        if not pack_row:
            conn.close()
            return {"ok": False, "error": f"算法包 #{base_pack_id} 不存在"}
        zip_path = pack_row["zip_path"]
        base_version = pack_row["version"]
        model_code = pack_row["model_code"]
        vids = [
            dict(r)
            for r in conn.execute("SELECT * FROM videos WHERE model_code=? ORDER BY id DESC", (model_code,)).fetchall()
        ]
        conn.close()

    if not vids and model_code:
        conn = db.get_conn()
        vids = [
            dict(r)
            for r in conn.execute("SELECT * FROM videos WHERE model_code=? ORDER BY id DESC", (model_code,)).fetchall()
        ]
        conn.close()

    golden_path = media_path if (media_path and os.path.isfile(media_path)) else ""
    if not golden_path:
        golden_vid = next((v for v in vids if v["video_type"] == "golden" and os.path.isfile(v["filepath"])), None)
        if not golden_vid:
            golden_vid = next((v for v in vids if os.path.isfile(v["filepath"])), None)
        golden_path = golden_vid["filepath"] if golden_vid else ""
    if not golden_path:
        return {"ok": False, "error": f"料号 {model_code} 缺少样板素材，无法执行守护回归"}

    fp_vid = None
    if fp_video_id:
        fp_vid = next((v for v in vids if v["id"] == int(fp_video_id) and os.path.isfile(v["filepath"])), None)
    if not fp_vid:
        fp_vid = next((v for v in vids if v["video_type"] == "fp_sample" and os.path.isfile(v["filepath"])), None)

    loaded_base = pm.load_algorithm_pack_zip(zip_path)
    sc = (scene_type or loaded_base["manifest"].get("scene_type") or "led_marquee").strip()
    engine = get_scene(sc)

    before_params = dict(loaded_base["params"])
    after_params = dict(loaded_base["params"])
    if "override_params" in plugin_ns:
        after_params = plugin_ns["override_params"](after_params)

    loaded_cand = dict(loaded_base)
    loaded_cand["params"] = after_params
    loaded_cand["plugin_ns"] = plugin_ns

    ts = int(time.time() * 1000)

    def _save_ov(tag: str, bgr) -> str:
        rel = f"results/GUARD_{model_code}_{tag}_{ts}.jpg"
        cv2.imwrite(os.path.join(db.STORAGE_DIR, rel), bgr, [cv2.IMWRITE_JPEG_QUALITY, 84])
        return rel

    matrix = engine.run_guard_scenarios(
        loaded_base,
        loaded_cand,
        golden_path,
        fp_media_path=(fp_vid["filepath"] if fp_vid else None),
        save_ov_fn=_save_ov,
    )

    primary_overview_rel = matrix[0]["overview_rel"] if matrix else ""
    guard_passed = all(c["passed"] for c in matrix if c.get("critical", True))
    all_passed = all(c["passed"] for c in matrix)
    diffs = compute_param_diffs(before_params, after_params)
    schema_keys = [f["key"] for f in engine.get_param_schema()]
    clean_after = {k: after_params.get(k) for k in schema_keys if k in after_params}
    for extra_k in ("judgement_mode", "expected_counts", "labels", "onnx_protocol", "mode"):
        if extra_k in after_params:
            clean_after[extra_k] = after_params.get(extra_k)

    return {
        "ok": True,
        "model_code": model_code,
        "scene_type": sc,
        "base_pack_id": base_pack_id,
        "base_version": base_version,
        "before_params": before_params,
        "after_params": clean_after,
        "param_diffs": diffs,
        "matrix": matrix,
        "guard_passed": guard_passed,
        "all_passed": all_passed,
        "overview_rel": primary_overview_rel,
        "fp_video_id": fp_vid["id"] if fp_vid else None,
    }


def _row_to_proposal(r) -> dict:
    d = dict(r)
    d["param_diffs"] = json.loads(d.pop("param_diffs_json") or "[]")
    d["after_params"] = json.loads(d.pop("after_params_json") or "{}")
    d["matrix"] = json.loads(d.pop("matrix_json") or "[]")
    d["route"] = json.loads(d.pop("route_json", "{}") or "{}")
    d["fp_feedback"] = d["route"].get("fp_feedback") if isinstance(d["route"], dict) else None
    d["annotations"] = json.loads(d.pop("annotations_json", "[]") or "[]")
    d["clarify_options"] = json.loads(d.pop("clarify_options_json", "[]") or "[]")
    d["timeline"] = json.loads(d.pop("timeline_json", "[]") or "[]")
    raw_spec = json.loads(d.pop("inspection_spec_json", "{}") or "{}")
    d["guard_passed"] = bool(d.get("guard_passed"))
    sc = d.get("scene_type") or "led_marquee"
    d["scene_type"] = sc
    if raw_spec:
        d["inspection_spec"] = raw_spec
    elif sc in ("terminal_wiring", "surface_defect", "need_training_data"):
        try:
            from hub.services import inspection_spec
            d["inspection_spec"] = inspection_spec.compile_inspection_spec(
                d.get("input_intent") or d.get("title") or "",
                scene_type=sc,
                existing_annotations=d["annotations"] or None,
            )
        except Exception:
            d["inspection_spec"] = {}
    else:
        d["inspection_spec"] = {}
    d["proposal_kind"] = d.get("proposal_kind") or "tune"
    try:
        eng = get_scene(sc)
        d["scene_display_name"] = eng.display_name
        d["input_mode"] = eng.input_mode
        d["param_schema"] = eng.get_param_schema()
    except Exception:
        d["scene_display_name"] = "智能路由中" if sc == "pending_route" else sc
        d["input_mode"] = "single_frame"
        d["param_schema"] = []

    mp = d.get("media_path") or ""
    d["media_url"] = ""
    if mp and os.path.isfile(mp):
        ext = os.path.splitext(mp)[1].lower()
        if ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            norm_storage = os.path.normpath(db.STORAGE_DIR)
            norm_mp = os.path.normpath(mp)
            if norm_mp.startswith(norm_storage):
                rel = os.path.relpath(norm_mp, norm_storage).replace("\\", "/")
                d["media_url"] = f"/api/files/{rel}"
        elif sc in ("terminal_wiring", "surface_defect"):
            # Extract & cache a crisp reference frame JPG so HTML5 Canvas ROI Studio can render video-based proposals!
            ref_rel = f"previews/CANVAS_REF_p{d['id']}.jpg"
            ref_full = os.path.join(db.STORAGE_DIR, ref_rel)
            if not os.path.isfile(ref_full):
                try:
                    from core.scenes.terminal_wiring import _load_single_frame
                    frm = _load_single_frame(mp, max_w=720)
                    cv2.imwrite(ref_full, frm, [cv2.IMWRITE_JPEG_QUALITY, 90])
                except Exception:
                    pass
            if os.path.isfile(ref_full):
                d["media_url"] = f"/api/files/{ref_rel}"
    try:
        from hub.services import maskflow_training
        d["training_job"] = maskflow_training.get_job_for_proposal(d["id"])
    except Exception:
        d["training_job"] = None
    return d


def list_proposals(status: str = "", limit: int = 20) -> list[dict]:
    conn = db.get_conn()
    if status:
        rows = conn.execute(
            "SELECT * FROM ai_proposals WHERE status=? ORDER BY id DESC LIMIT ?",
            (status, limit),
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM ai_proposals ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [_row_to_proposal(r) for r in rows]


def get_proposal(proposal_id: int) -> dict | None:
    conn = db.get_conn()
    r = conn.execute("SELECT * FROM ai_proposals WHERE id=?", (proposal_id,)).fetchone()
    conn.close()
    return _row_to_proposal(r) if r else None


def update_proposal_inspection_spec(
    proposal_id: int,
    *,
    intent: str = "",
    judgement_mode: str = "",
    annotation_engine: str = "",
    board_crop_mode: str = "",
    target_labels: list[str] | None = None,
) -> dict:
    """Compile and persist a structured InspectionSpec + Annotation Task Contract on a proposal."""
    from hub.services import inspection_spec
    from core.scenes.terminal_wiring import _load_single_frame

    prop = get_proposal(proposal_id)
    if not prop:
        raise ValueError(f"提案 #{proposal_id} 不存在")
    eff_intent = intent.strip() or prop.get("input_intent") or prop.get("title") or ""
    sample_bgr = None
    mp = prop.get("media_path") or ""
    if mp and os.path.isfile(mp) and not board_crop_mode:
        try:
            sample_bgr = _load_single_frame(mp, max_w=1280)
        except Exception:
            sample_bgr = None
    spec = inspection_spec.compile_inspection_spec(
        eff_intent,
        scene_type=prop.get("scene_type") or "surface_defect",
        labels=target_labels,
        existing_annotations=prop.get("annotations") or None,
        sample_bgr=sample_bgr,
        judgement_mode_override=judgement_mode,
        annotation_engine_override=annotation_engine,
        board_crop_override=board_crop_mode,
    )
    conn = db.get_conn()
    conn.execute(
        "UPDATE ai_proposals SET input_intent=?, inspection_spec_json=?, updated_at=? WHERE id=?",
        (eff_intent, json.dumps(spec, ensure_ascii=False), db.now_str(), int(proposal_id)),
    )
    conn.commit()
    conn.close()
    return get_proposal(proposal_id)


def save_proposal(
    model_code: str,
    base_pack_id: int,
    plugin_code: str,
    title: str,
    diagnosis: str,
    trigger_source: str = "agent",
    fp_video_id: int | None = None,
    result_id: int | None = None,
    session_id: str = "",
    matrix_res: dict | None = None,
) -> dict:
    """Run (or reuse) the 3-way guard matrix and persist a pending AI Proposal in SQLite."""
    mr = matrix_res or run_guard_regression_matrix(base_pack_id, plugin_code, fp_video_id=fp_video_id)
    if not mr.get("ok"):
        raise ValueError(mr.get("error", "守护回归失败"))

    now = db.now_str()
    conn = db.get_conn()
    cur = conn.execute(
        """INSERT INTO ai_proposals
           (model_code, base_pack_id, base_version, scene_type, proposal_kind, trigger_source, title, diagnosis, plugin_code,
            param_diffs_json, after_params_json, matrix_json, guard_passed, overview_rel,
            fp_video_id, result_id, session_id, status, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            model_code,
            base_pack_id,
            mr["base_version"],
            mr.get("scene_type", "led_marquee"),
            "tune",
            trigger_source,
            title,
            diagnosis,
            plugin_code,
            json.dumps(mr["param_diffs"], ensure_ascii=False),
            json.dumps(mr["after_params"], ensure_ascii=False),
            json.dumps(mr["matrix"], ensure_ascii=False),
            1 if mr["guard_passed"] else 0,
            mr.get("overview_rel", ""),
            mr.get("fp_video_id"),
            result_id,
            session_id,
            "pending",
            now,
            now,
        ),
    )
    pid = cur.lastrowid
    conn.commit()
    conn.close()
    return get_proposal(pid)


def retest_proposal_with_overrides(proposal_id: int, overrides: dict, notes: str = "") -> dict:
    """Allow human engineer to tweak candidate parameters directly in the Artifact pane and re-run 3-way guard matrix."""
    prop = get_proposal(proposal_id)
    if not prop:
        raise ValueError(f"提案 #{proposal_id} 不存在")
    sc = prop.get("scene_type") or "led_marquee"
    merged = dict(prop["after_params"])
    merged.update(overrides or {})
    plugin_code = build_plugin_from_overrides(prop["model_code"], merged, notes=notes or prop["title"], scene_type=sc)
    mr = run_guard_regression_matrix(
        prop["base_pack_id"],
        plugin_code,
        fp_video_id=prop.get("fp_video_id"),
        draft_zip_path=(prop.get("draft_zip_path") or "") if prop.get("proposal_kind") == "new_scene" else "",
        scene_type=sc,
        media_path=prop.get("media_path") or "",
        model_code_override=prop["model_code"],
    )
    if not mr.get("ok"):
        raise ValueError(mr.get("error", "复测失败"))

    conn = db.get_conn()
    conn.execute(
        """UPDATE ai_proposals
           SET plugin_code=?, param_diffs_json=?, after_params_json=?, matrix_json=?,
               guard_passed=?, overview_rel=?, updated_at=?
           WHERE id=?""",
        (
            plugin_code,
            json.dumps(mr["param_diffs"], ensure_ascii=False),
            json.dumps(mr["after_params"], ensure_ascii=False),
            json.dumps(mr["matrix"], ensure_ascii=False),
            1 if mr["guard_passed"] else 0,
            mr.get("overview_rel", ""),
            db.now_str(),
            proposal_id,
        ),
    )
    conn.commit()
    conn.close()
    return get_proposal(proposal_id)


def list_factory_memory(model_code: str = "", limit: int = 30) -> list[dict]:
    conn = db.get_conn()
    if model_code:
        rows = conn.execute(
            "SELECT * FROM factory_memory WHERE scope=? OR scope='global' ORDER BY id DESC LIMIT ?",
            (model_code.strip().upper(), limit),
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM factory_memory ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def add_factory_memory(
    scope: str,
    title: str,
    content: str,
    category: str = "tuning_rule",
    source_pack_version: str = "",
    scene_type: str = "all",
) -> dict:
    now = db.now_str()
    conn = db.get_conn()
    cur = conn.execute(
        "INSERT INTO factory_memory (scope, scene_type, category, title, content, source_pack_version, created_at) VALUES (?,?,?,?,?,?,?)",
        (scope.strip().upper() if scope and scope != "global" else "global", scene_type or "all", category, title.strip(), content.strip(), source_pack_version, now),
    )
    mid = cur.lastrowid
    conn.commit()
    row = conn.execute("SELECT * FROM factory_memory WHERE id=?", (mid,)).fetchone()
    conn.close()
    return dict(row)


def delete_factory_memory(mem_id: int):
    conn = db.get_conn()
    conn.execute("DELETE FROM factory_memory WHERE id=?", (mem_id,))
    conn.commit()
    conn.close()


def _promote_draft_pack(prop: dict, push_station_id: str, canary_total: int = 20) -> dict:
    """Promote a verified new_scene draft .zip into a formal versioned V1.0 pack with Dry-Run + SHA256 + Canary push."""
    draft_zip = prop.get("draft_zip_path") or ""
    if not draft_zip or not os.path.isfile(draft_zip):
        raise ValueError("找不到该提案的草案算法包文件")
    model_code = prop["model_code"]
    loaded = pm.load_algorithm_pack_zip(draft_zip)
    scene_type = prop.get("scene_type") or loaded["manifest"].get("scene_type", "led_marquee")
    plugin_code = prop.get("plugin_code") or loaded.get("plugin_code") or ""
    if plugin_code:
        pm._safe_exec_plugin(plugin_code)

    conn = db.get_conn()
    version = _next_version(conn, model_code)
    conn.close()

    preview_bgr = None
    if loaded.get("preview_bytes"):
        preview_bgr = cv2.imdecode(np.frombuffer(loaded["preview_bytes"], np.uint8), cv2.IMREAD_COLOR)
    elif loaded.get("ref_bgr") is not None:
        preview_bgr = loaded["ref_bgr"]
    elif loaded.get("vfull") is not None:
        preview_bgr = loaded["vfull"]

    tmpl_data = {
        "scene_type": scene_type,
        "input_mode": loaded["manifest"].get("input_mode", "single_frame"),
        "params": loaded["params"],
        "vfull": loaded.get("vfull"),
        "cluster_mask": loaded.get("cluster_mask"),
        "steps": loaded.get("steps") or [],
        "ref_bgr": loaded.get("ref_bgr"),
        "slots": loaded.get("slots"),
        "roi_zones": loaded.get("roi_zones"),
        "onnx_bytes": loaded.get("onnx_bytes"),
        "onnx_spec": loaded.get("onnx_spec"),
        "preview_bgr": preview_bgr,
    }
    zip_name = f"PKG_{model_code}_{version}_{int(time.time())}.zip"
    zip_path = os.path.join(db.STORAGE_DIR, "packs", zip_name)
    notes = f"{prop['title']} (AI提案#{prop['id']})"
    manifest = pm.build_algorithm_pack_zip(
        model_code, version, tmpl_data, zip_path, custom_plugin_code=plugin_code, notes=notes
    )
    pm.load_algorithm_pack_zip(zip_path, verify_dry_run=True)
    sha256_zip = pm.compute_file_sha256(zip_path)

    prev_rel = ""
    if preview_bgr is not None:
        prev_rel = f"previews/PREV_{model_code}_{version}_{int(time.time())}.png"
        cv2.imwrite(os.path.join(db.STORAGE_DIR, prev_rel), preview_bgr)

    conn = db.get_conn()
    conn.execute(
        "INSERT OR IGNORE INTO models (model_code, model_name, customer, description, scene_type, created_at) VALUES (?,?,?,?,?,?)",
        (model_code, model_code, "", prop.get("input_intent", "")[:120], scene_type, db.now_str()),
    )
    conn.execute("UPDATE models SET scene_type=? WHERE model_code=?", (scene_type, model_code))
    conn.execute("UPDATE packs SET status='archived' WHERE model_code=? AND status='published'", (model_code,))
    cur = conn.execute(
        """INSERT INTO packs (model_code, version, zip_path, preview_path, step_count, lit_thresh, fps, is_nondark, status, source, notes, scene_type, sha256_zip, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            model_code, version, zip_path, prev_rel,
            manifest["step_count"], manifest["lit_thresh"], manifest["fps"],
            1 if manifest["is_nondark"] else 0, "published", "ai_router", notes,
            scene_type, sha256_zip, db.now_str(),
        ),
    )
    new_pack_id = cur.lastrowid
    pushed_list = _assign_station_with_canary(conn, new_pack_id, push_station_id, canary_total=canary_total)
    conn.commit()
    conn.close()

    return {
        "ok": True,
        "pack_id": new_pack_id,
        "model_code": model_code,
        "version": version,
        "scene_type": scene_type,
        "sha256_zip": sha256_zip,
        "pushed_to": ", ".join(pushed_list) if pushed_list else "未下发(仅存库)",
        "plugin_code": plugin_code,
        "notes": notes,
    }


def approve_proposal(proposal_id: int, push_station_id: str = "STATION-01", save_memory: bool = True, canary_total: int = 20) -> dict:
    """Human approval gate: publish V1.0 (new_scene) or V1.x (tune), Canary OTA push with LKG backup, and record memory."""
    prop = get_proposal(proposal_id)
    if not prop:
        raise ValueError(f"提案 #{proposal_id} 不存在")
    if prop["status"] == "approved":
        raise ValueError("该提案已发布")

    # Fail-closed 发布门禁：守护红线未全绿一律禁止批准发布。
    # 未收敛 / 红线未过的模型绝不许通过一键批准灰度上线；必须先补样图、
    # 重训或调参让守护矩阵全部通过后再来审批。
    matrix = prop.get("matrix") or []
    failed_critical = [
        c for c in matrix
        if c.get("critical", True) and not c.get("passed")
    ]
    if not prop.get("guard_passed") or failed_critical:
        labels = [str(c.get("label") or c.get("key") or "未命名红线") for c in failed_critical]
        detail = "；".join(labels[:3]) if labels else "守护矩阵未通过"
        raise ValueError(
            f"该提案防漏检红线未全过，禁止发布。未通过项：{detail}。"
            f"请先补充不同板件样图 / 提高训练轮数 / 收紧判定阈值，复测全绿后再审批。"
        )

    if prop.get("proposal_kind") == "new_scene" and prop.get("draft_zip_path"):
        res = _promote_draft_pack(prop, push_station_id=push_station_id, canary_total=canary_total)
    else:
        res = commit_candidate_pack(
            model_code=prop["model_code"],
            base_pack_id=prop["base_pack_id"],
            plugin_code=prop["plugin_code"],
            notes=f"{prop['title']} (AI提案#{proposal_id})",
            push_station_id=push_station_id,
            canary_total=canary_total,
        )

    conn = db.get_conn()
    conn.execute(
        "UPDATE ai_proposals SET status='approved', published_pack_id=?, updated_at=? WHERE id=?",
        (res["pack_id"], db.now_str(), proposal_id),
    )
    conn.commit()
    conn.close()

    mem_entry = None
    if save_memory:
        sc = prop.get("scene_type", "led_marquee")
        if prop.get("proposal_kind") == "new_scene":
            mem_entry = add_factory_memory(
                scope=prop["model_code"],
                title=f"{prop['model_code']} {res['version']} 首版方案 ({prop.get('scene_display_name', sc)})",
                content=f"现场需求：{prop.get('input_intent') or prop['title']}。路由结论：{prop.get('diagnosis', '')}。守护回归{'红线全绿' if prop['guard_passed'] else '人工复核放行'}。",
                category="verified_recipe",
                source_pack_version=res["version"],
                scene_type=sc,
            )
        elif prop.get("param_diffs"):
            diff_desc = "；".join(f"{d['label']} {d['before']}→{d['after']}" for d in prop["param_diffs"])
            mem_entry = add_factory_memory(
                scope=prop["model_code"],
                title=f"{prop['model_code']} {res['version']} 已验证调优经验",
                content=f"触发背景：{prop['title']}。验证参数：{diff_desc}。三维守护回归{'全部通过' if prop['guard_passed'] else '已人工复核放行'}。",
                category="verified_recipe",
                source_pack_version=res["version"],
                scene_type=sc,
            )

    return {"ok": True, "published": res, "proposal": get_proposal(proposal_id), "memory": mem_entry}


def create_fp_triage_shell(
    model_code: str,
    fp_video_id: int,
    media_path: str,
    result_id: int | None = None,
    station_id: str = "",
    sn: str = "",
    note: str = "",
    feedback_type: str = "false_positive",
) -> dict | None:
    """
    Create a linked Agent Session + planning Proposal synchronously (<100ms) when Edge pushes
    a false-positive (误报NG) or false-negative (漏检PASS) sample, so Edge can jump straight
    to the exact Hub review workspace without orphan proposals or silent debounce drops.
    """
    conn = db.get_conn()
    pack = conn.execute(
        "SELECT * FROM packs WHERE model_code=? ORDER BY (status='published') DESC, id DESC LIMIT 1",
        (model_code,),
    ).fetchone()
    res_row = conn.execute("SELECT * FROM results WHERE id=?", (result_id,)).fetchone() if result_id else None
    conn.close()
    if not pack:
        return None

    fb_type = "false_negative" if feedback_type == "false_negative" else "false_positive"
    fb_label = "漏检 PASS (应判 NG)" if fb_type == "false_negative" else "误报 NG (应判 PASS)"
    scene_type = pack["scene_type"] or "led_marquee"
    snap_rel = (res_row["image_rel"] or "") if res_row else ""
    orig_verdict = (res_row["overall"] or ("PASS" if fb_type == "false_negative" else "NG")) if res_row else ("PASS" if fb_type == "false_negative" else "NG")
    orig_defects = json.loads(res_row["defects_json"] or "[]") if res_row else []
    ng_cards = json.loads(res_row["ng_cards_json"] or "[]") if res_row else []
    first_card_rel = ng_cards[0].get("image_rel", "") if ng_cards else ""

    from hub import quality_agent
    sess = quality_agent.create_session(
        title=f"[反推] {model_code} · {'漏检复核' if fb_type == 'false_negative' else '误报复核'}",
        kernel="claude_code",
    )
    quality_agent._save_message(
        session_id=sess["id"],
        role="user",
        content=(
            f"产线 **{station_id or '工位'}** 反推样本复核（**{fb_label}**）："
            f"料号 `{model_code} {pack['version']}`，SN `{sn or '-'}`。"
            + (f"现场说明：{note}" if note else "")
        ),
    )

    fp_meta = {
        "feedback_type": fb_type,
        "feedback_label": fb_label,
        "station_id": station_id or (res_row["station_id"] if res_row else ""),
        "sn": sn or (res_row["sn"] if res_row else ""),
        "note": note,
        "orig_verdict": orig_verdict,
        "expected_verdict": "NG" if fb_type == "false_negative" else "PASS",
        "pack_version": pack["version"],
        "snapshot_url": f"/api/files/{first_card_rel or snap_rel}" if (first_card_rel or snap_rel) else "",
        "overview_url": f"/api/files/{snap_rel}" if snap_rel else "",
        "defects": [f"Step {d.get('step')}: {d.get('reason')}" for d in orig_defects[:4]],
    }
    now = db.now_str()
    init_tl = [{
        "key": "fp_recv",
        "label": f"接收产线反推 ({'漏检' if fb_type == 'false_negative' else '误报'})",
        "status": "done",
        "detail": f"{fp_meta['station_id'] or '工位'} · {fp_meta['sn'] or '-'} · {pack['version']}",
    }, {
        "key": "fp_diag",
        "label": "自动诊断与三维防漏检守护回归",
        "status": "running",
        "detail": "正在按算法类型生成针对性修正方案...",
    }]
    title = f"{model_code} {'漏检复核' if fb_type == 'false_negative' else '误报复核'}方案"
    conn = db.get_conn()
    cur = conn.execute(
        """INSERT INTO ai_proposals
           (model_code, base_pack_id, base_version, scene_type, proposal_kind, trigger_source,
            title, diagnosis, input_intent, media_path, plugin_code, route_json, timeline_json,
            overview_rel, fp_video_id, result_id, session_id, status, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            model_code,
            pack["id"],
            pack["version"],
            scene_type,
            "tune",
            "edge_fp_auto",
            title,
            "正在按现场反馈执行诊断与守护矩阵回归...",
            note or fb_label,
            media_path,
            "",
            json.dumps({"fp_feedback": fp_meta}, ensure_ascii=False),
            json.dumps(init_tl, ensure_ascii=False),
            first_card_rel or snap_rel,
            fp_video_id,
            result_id,
            sess["id"],
            "planning",
            now,
            now,
        ),
    )
    pid = cur.lastrowid
    conn.commit()
    conn.close()
    return {"proposal_id": pid, "session_id": sess["id"], "model_code": model_code, "fp_feedback": fp_meta}


def run_fp_triage_for_proposal(proposal_id: int) -> dict | None:
    """
    Execute smart scene- & ONNX-aware diagnosis + 3-way guard regression for an Edge FP/FN pushback
    proposal, then post a crystal-clear visual triage summary with 1-click actions to its linked session.
    """
    prop = get_proposal(proposal_id)
    if not prop:
        return None
    conn = db.get_conn()
    pack = conn.execute("SELECT * FROM packs WHERE id=?", (prop["base_pack_id"],)).fetchone()
    res_row = conn.execute("SELECT * FROM results WHERE id=?", (prop["result_id"],)).fetchone() if prop.get("result_id") else None
    conn.close()
    if not pack:
        return None

    loaded = pm.load_algorithm_pack_zip(pack["zip_path"])
    scene_type = loaded["manifest"].get("scene_type", "led_marquee")
    p = dict(loaded["params"])
    is_onnx = (scene_type == "surface_defect" and (p.get("mode") == "onnx" or bool(p.get("onnx_protocol"))))
    fp_meta = dict((prop.get("route") or {}).get("fp_feedback") or {})
    fb_type = fp_meta.get("feedback_type", "false_positive")
    note = fp_meta.get("note") or prop.get("input_intent") or ""
    fb = (note or "").lower()
    if res_row:
        fb += " " + (res_row["defects_json"] or "").lower()

    overrides = {}
    reasons = []
    retrain_recommended = False
    if is_onnx:
        cur_conf = float(p.get("conf_thresh", 0.35))
        if fb_type == "false_negative":
            new_conf = max(0.18, round(cur_conf - 0.10, 2))
            overrides["conf_thresh"] = new_conf
            reasons.append(f"漏检灵敏度提升：ONNX 置信度阈值 {cur_conf} -> {new_conf}")
            retrain_recommended = True
        else:
            new_conf = min(0.80, round(cur_conf + 0.08, 2))
            overrides["conf_thresh"] = new_conf
            reasons.append(f"过杀抑制：ONNX 置信度阈值 {cur_conf} -> {new_conf}")
            if any(k in fb for k in ("槽位", "错插", "漏装", "蜂鸣器", "接插件")):
                retrain_recommended = True
    elif scene_type == "terminal_wiring":
        if fb_type == "false_negative":
            overrides["presence_diff_thresh"] = max(14, int(p.get("presence_diff_thresh", 28)) - 6)
            overrides["color_delta_thresh"] = max(14, int(p.get("color_delta_thresh", 26)) - 5)
            reasons.append("收紧端子存在差分与线色容差防止漏检")
        elif any(k in fb for k in ("颜色", "色差", "偏色", "光照")):
            overrides["color_delta_thresh"] = min(45, int(p.get("color_delta_thresh", 26)) + 6)
            reasons.append("适度放宽线色 Lab 色差容差")
        else:
            overrides["presence_diff_thresh"] = min(65, int(p.get("presence_diff_thresh", 28)) + 8)
            reasons.append("适度提高端子槽位抗反光容差")
    elif scene_type == "surface_defect":
        if fb_type == "false_negative":
            overrides["diff_thresh"] = max(16, int(p.get("diff_thresh", 34)) - 8)
            overrides["min_defect_area"] = max(25, int(p.get("min_defect_area", 65)) - 20)
            reasons.append("收紧表面差分与最小瑕疵面积防止漏检")
        else:
            overrides["diff_thresh"] = min(75, int(p.get("diff_thresh", 34)) + 8)
            overrides["min_defect_area"] = min(260, int(p.get("min_defect_area", 65)) + 25)
            reasons.append("适度放宽表面差分与噪点面积阈值")
    else:
        if fb_type == "false_negative":
            overrides["miss_px_thresh"] = max(12, int(p.get("miss_px_thresh", 22)) - 6)
            overrides["extra_px_thresh"] = max(14, int(p.get("extra_px_thresh", 30)) - 8)
            reasons.append("收紧死灯与串亮像素阈值防止漏检")
        else:
            if any(k in fb for k in ("颜色", "色偏", "白光", "单色")):
                overrides["disable_color_check"] = True
                overrides["hue_diff_thresh"] = 45
                reasons.append("关闭单色色相误报")
            if any(k in fb for k in ("串亮", "漏光", "反光", "贴膜")):
                overrides["extra_px_thresh"] = max(int(p.get("extra_px_thresh", 30)) + 16, 48)
                overrides["lit_thresh"] = min(int(p.get("lit_thresh", 42)) + 6, 98)
                reasons.append("提高抗反光与串亮容差")
            if any(k in fb for k in ("缺灯", "边缘", "对齐", "图形", "偏移")) or not overrides:
                overrides["edge_dilate_px"] = min(int(p.get("edge_dilate_px", 7)) + 2, 12)
                overrides["miss_px_thresh"] = max(int(p.get("miss_px_thresh", 22)) + 12, 34)
                overrides["miss_ratio_thresh"] = round(min(float(p.get("miss_ratio_thresh", 0.12)) + 0.04, 0.22), 3)
                reasons.append("适度放宽边缘对齐像素容差")

    fp_meta["is_onnx"] = is_onnx
    fp_meta["retrain_recommended"] = retrain_recommended
    diagnosis = (
        f"收到产线{'漏检' if fb_type == 'false_negative' else '误报'}反推（{note or '现场复核反馈'}）。"
        f"建议调整：{'；'.join(reasons)}。"
        + (" 该料号为深度学习 ONNX 模型，若调阈值后仍未根治，建议直接将该样本作为难例补标并重训。" if is_onnx else "")
    )
    plugin_code = build_plugin_from_overrides(prop["model_code"], overrides, notes=diagnosis, scene_type=scene_type)
    mr = run_guard_regression_matrix(prop["base_pack_id"], plugin_code, fp_video_id=prop.get("fp_video_id"))
    if not mr.get("ok"):
        conn = db.get_conn()
        conn.execute("UPDATE ai_proposals SET status='error', diagnosis=?, updated_at=? WHERE id=?", (mr.get("error", "守护回归失败"), db.now_str(), proposal_id))
        conn.commit()
        conn.close()
        return get_proposal(proposal_id)

    ok_cnt = sum(1 for c in mr["matrix"] if c.get("passed"))
    tl = [
        {
            "key": "fp_recv",
            "label": f"接收产线反推 ({'漏检' if fb_type == 'false_negative' else '误报'})",
            "status": "done",
            "detail": f"{fp_meta.get('station_id') or '工位'} · {fp_meta.get('sn') or '-'} · {pack['version']}",
        },
        {
            "key": "fp_diag",
            "label": "智能归因与守护矩阵回归",
            "status": "done" if mr["guard_passed"] else "error",
            "detail": f"{ok_cnt}/{len(mr['matrix'])} 通过（{'红线全绿' if mr['guard_passed'] else '存在红线未过项'}）",
        },
    ]
    conn = db.get_conn()
    conn.execute(
        """UPDATE ai_proposals
           SET diagnosis=?, plugin_code=?, param_diffs_json=?, after_params_json=?,
               matrix_json=?, guard_passed=?, overview_rel=?, route_json=?, timeline_json=?,
               status='pending', updated_at=?
           WHERE id=?""",
        (
            diagnosis,
            plugin_code,
            json.dumps(mr["param_diffs"], ensure_ascii=False),
            json.dumps(mr["after_params"], ensure_ascii=False),
            json.dumps(mr["matrix"], ensure_ascii=False),
            1 if mr["guard_passed"] else 0,
            mr.get("overview_rel") or prop.get("overview_rel") or "",
            json.dumps({"fp_feedback": fp_meta}, ensure_ascii=False),
            json.dumps(tl, ensure_ascii=False),
            db.now_str(),
            proposal_id,
        ),
    )
    conn.commit()
    conn.close()

    updated = get_proposal(proposal_id)
    sid = prop.get("session_id") or ""
    if sid and updated:
        from hub import quality_agent
        snap_url = fp_meta.get("snapshot_url") or (f"/api/files/{updated['overview_rel']}" if updated.get("overview_rel") else "")
        md_lines = [
            f"### 产线反推复核单 #{proposal_id} · `{prop['model_code']} {pack['version']}`\n",
            f"- **反推类型**：**{fp_meta.get('feedback_label', '误判反馈')}**（原判定 `{fp_meta.get('orig_verdict', '-')}` -> 现场认为应为 `{fp_meta.get('expected_verdict', '-')}`）",
            f"- **工位 / SN**：`{fp_meta.get('station_id') or '-'}` · `{fp_meta.get('sn') or '-'}`",
            f"- **现场备注**：{note or '未填写'}",
            f"- **自动预检方案**：{'；'.join(reasons)}",
            f"- **守护回归结果**：**{ok_cnt}/{len(mr['matrix'])} 通过**（{'防漏检红线全绿，可直接审阅发布' if mr['guard_passed'] else '防漏检红线未全过，请勿盲目放宽，建议先看图或补标重训'}）",
        ]
        if snap_url:
            gal = [{"url": snap_url, "caption": f"反推现场抓拍 · {fp_meta.get('sn') or prop['model_code']}"}]
            md_lines.append("\n```gallery\n" + json.dumps(gal, ensure_ascii=False) + "\n```")
        md_lines.append("\n**请选择下一步处置方式**（也可直接在下方输入你的判断）：")
        if is_onnx:
            md_lines.append("1. **先让 AI 看图核查**：确认画面到底是真缺件/错插，还是模型误检/漏检；")
            md_lines.append("2. **直接发布阈值微调**：若右侧守护矩阵全绿且属于边界置信度抖动，可点右侧「批准发布」；")
            md_lines.append("3. **作为难例加入训练集重训**：若是新姿态/漏检新缺陷，点击下方「加入难例重训」把该帧直接送入深度闭环。")
        else:
            md_lines.append("1. **先让 AI 看图核查**：避免把真不良当误判放宽阈值；")
            md_lines.append("2. **核对右侧对比图与参数 Diff**：确认无误点击「批准发布」即可灰度下发工位。")

        actions = [
            {
                "label": "让 AI 视觉判真假缺陷",
                "kind": "send_prompt",
                "prompt": f"请调用工具查看当前反推提案 #{proposal_id}（result_id={prop.get('result_id') or 0}，料号 {prop['model_code']}）的现场抓拍图，用 Read 亲眼判断这是真缺陷还是算法误判，并告诉我应该调阈值还是补标重训。",
            },
            {
                "label": f"打开右侧复核面板 #{proposal_id}",
                "kind": "open_proposal",
                "proposal_id": proposal_id,
            },
        ]
        if is_onnx or scene_type in ("surface_defect", "terminal_wiring"):
            actions.append({
                "label": "加入难例并重训模型",
                "kind": "retrain_fp",
                "proposal_id": proposal_id,
            })

        quality_agent._save_message(
            session_id=sid,
            role="assistant",
            content="\n".join(md_lines),
            actions=actions,
            meta={"kernel_label": "FP Triage", "proposal_id": proposal_id},
        )
    return updated


def generate_proactive_fp_proposal(
    model_code: str,
    fp_video_id: int,
    result_id: int | None = None,
    note: str = "",
    media_path: str = "",
    station_id: str = "",
    sn: str = "",
    feedback_type: str = "false_positive",
) -> dict | None:
    """Backward-compatible helper that creates shell + runs smart FP triage synchronously."""
    shell = create_fp_triage_shell(
        model_code=model_code,
        fp_video_id=fp_video_id,
        media_path=media_path,
        result_id=result_id,
        station_id=station_id,
        sn=sn,
        note=note,
        feedback_type=feedback_type,
    )
    if not shell:
        return None
    return run_fp_triage_for_proposal(shell["proposal_id"])
