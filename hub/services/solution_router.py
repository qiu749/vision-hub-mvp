"""
AI-Native Intent-to-Pack Solution Router & Bounded 6-State Agent Closed-Loop (S0 -> S5).
Unifies:
  - New Scene Intake (None -> V1.0): 8089 captured video/photo + natural language intent
  - Tuning Proposals (V1.0 -> V1.1): 8089 false-positive pushback or conversational tuning
  - Bounded Self-Correction (MAX_RETRY=2, 90s budget) verified by deterministic Guard Matrix
  - Single-Worker Concurrency Cap & Debounce (protects industrial PC CPU from overload)
"""
import os
import re
import time
import json
import asyncio
import threading
import queue
import cv2
import numpy as np

from hub import db
from hub import agent_runner
from core import pack_manager as pm
from core.scenes import get_scene, list_scenes
from core.runtime.quality_gate import check_media_intake
from hub.services import vlm_annotator

try:
    from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions, AssistantMessage, TextBlock, ResultMessage
    HAS_CLAUDE_SDK = True
except Exception:
    HAS_CLAUDE_SDK = False


# Single-worker bounded background queue (Production Hardening: never starve Edge/Hub CPU)
_JOB_QUEUE: queue.Queue = queue.Queue(maxsize=16)
_WORKER_STARTED = False
_WORKER_LOCK = threading.Lock()
_RECENT_DEBOUNCE: dict[str, float] = {}
_PROPOSAL_EPOCH: dict[int, int] = {}


def _bump_epoch(proposal_id: int) -> int:
    with _WORKER_LOCK:
        ep = _PROPOSAL_EPOCH.get(proposal_id, 0) + 1
        _PROPOSAL_EPOCH[proposal_id] = ep
        return ep


def _is_stale(proposal_id: int, epoch: int) -> bool:
    return _PROPOSAL_EPOCH.get(proposal_id, epoch) != epoch


def _ensure_worker():
    global _WORKER_STARTED
    with _WORKER_LOCK:
        if _WORKER_STARTED:
            return
        t = threading.Thread(target=_worker_loop, daemon=True, name="vision-router-worker")
        t.start()
        _WORKER_STARTED = True


def _worker_loop():
    while True:
        fn, args = _JOB_QUEUE.get()
        try:
            fn(*args)
        except Exception as e:
            print(f"[ROUTER WORKER ERR] {e}")
        finally:
            _JOB_QUEUE.task_done()


def enqueue_background_job(debounce_key: str, fn, *args, debounce_sec: float = 0.0) -> bool:
    _ensure_worker()
    now = time.time()
    if debounce_sec > 0 and debounce_key:
        last = _RECENT_DEBOUNCE.get(debounce_key, 0.0)
        if now - last < debounce_sec:
            return False
        _RECENT_DEBOUNCE[debounce_key] = now
    try:
        _JOB_QUEUE.put_nowait((fn, args))
        return True
    except queue.Full:
        return False


def _append_timeline(proposal_id: int, step_key: str, label: str, status: str, detail: str = ""):
    conn = db.get_conn()
    r = conn.execute("SELECT timeline_json FROM ai_proposals WHERE id=?", (proposal_id,)).fetchone()
    if not r:
        conn.close()
        return
    tl = json.loads(r["timeline_json"] or "[]")
    hit = next((x for x in tl if x.get("key") == step_key), None)
    if hit:
        hit["status"] = status
        if detail:
            hit["detail"] = detail
    else:
        tl.append({"key": step_key, "label": label, "status": status, "detail": detail})
    conn.execute("UPDATE ai_proposals SET timeline_json=?, updated_at=? WHERE id=?", (json.dumps(tl, ensure_ascii=False), db.now_str(), proposal_id))
    conn.commit()
    conn.close()


def _heuristic_route(intent: str, s0_stats: dict, media_kind: str) -> dict:
    """Fast deterministic router fallback when Claude Code is offline or forced local."""
    low = (intent or "").lower()
    if any(k in low for k in ("微米", "0.1mm", "金属划痕", "复杂纹理", "深度学习", "训onnx", "需要训练")):
        return {
            "feasibility": "need_training_data",
            "scene_type": "surface_defect",
            "confidence": 0.88,
            "rationale": "该需求涉及细微复杂表面瑕疵，免训练规则容易漏检或过杀，建议采集 30 张良品与 5 张不良样本走 ONNX 异常检测训练。",
            "alt_scene": "surface_defect",
            "preset_overrides": {},
            "risk_notes": "免训练差分方案对此类微弱纹理瑕疵稳定性不足，已自动建立训练数据收集任务。",
            "clarify_options": [],
        }

    is_dyn = bool(s0_stats.get("is_dynamic_video"))
    want_led = any(k in low for k in ("跑马灯", "亮灭", "死灯", "串亮", "灯序", "数码管", "led", "显控"))
    want_term = any(k in low for k in ("端子", "插头", "漏插", "反插", "线序", "插序", "线束", "接插件"))
    want_surf = any(k in low for k in ("划痕", "脏污", "外观", "缺件", "丝印", "表面", "异物", "瑕疵", "污渍"))

    if want_term and not want_led:
        return {
            "feasibility": "ready",
            "scene_type": "terminal_wiring",
            "confidence": 0.94,
            "rationale": "需求明确指向端子防漏插/线束插序检测，路由至免训练端子槽位与 Lab 线色引擎。",
            "alt_scene": "surface_defect",
            "preset_overrides": {"disable_color_check": ("不查色" in low or "仅查漏插" in low)},
            "risk_notes": "请核对右侧预标的槽位框是否精准覆盖每根导线与插槽区域。",
            "clarify_options": [],
        }

    if want_surf and not want_led and not want_term:
        return {
            "feasibility": "ready",
            "scene_type": "surface_defect",
            "confidence": 0.90,
            "rationale": "需求指向表面外观/缺件/脏污检测，先采用免训练对齐差分快速上线，后续样本积累后可平滑升级 ONNX。",
            "alt_scene": "terminal_wiring",
            "preset_overrides": {},
            "risk_notes": "若产线表面存在强反光或极细划痕，建议后续补采 30 张良品图升级 ONNX 模型。",
            "clarify_options": [],
        }

    if want_led or (media_kind == "video" and is_dyn and not want_term and not want_surf):
        overrides = {}
        notes = []
        if any(k in low for k in ("单色", "白光", "绿光")):
            overrides["disable_color_check"] = True
            notes.append("已按单色板预设关闭色相误报")
        if s0_stats.get("bg_mode") == "nondark_glare":
            overrides["extra_px_thresh"] = 42
            notes.append("检测到非全黑反光底板，已预调抗串亮阈值")
        return {
            "feasibility": "ready",
            "scene_type": "led_marquee",
            "confidence": 0.95,
            "rationale": f"检测到视频包含 {s0_stats.get('estimated_transitions', 0)} 次动态亮灭状态变化（{'非全黑环境' if s0_stats.get('bg_mode') == 'nondark_glare' else '暗箱环境'}），路由至跑马灯时序引擎。{'；'.join(notes)}",
            "alt_scene": "surface_defect",
            "preset_overrides": overrides,
            "risk_notes": "请通过右侧关键步骤画廊确认无多余过渡杂帧，且样板本身无死灯。",
            "clarify_options": [],
        }

    # Ambiguous case: vague/empty intent on static image OR non-LED PCB/terminal video -> ask human with 3 clickable cards!
    if not intent.strip() and not is_dyn:
        return {
            "feasibility": "ambiguous",
            "scene_type": "terminal_wiring",
            "confidence": 0.55,
            "rationale": "检测到该素材为静态/未通电板卡画面（非通电跑马灯），且未填写具体检测意图，请点选下方卡片确认检测目标：",
            "alt_scene": "surface_defect",
            "preset_overrides": {},
            "risk_notes": "",
            "clarify_options": [
                {"label": "端子防漏插与线序/接插件检测", "scene_type": "terminal_wiring", "desc": "自动预标各彩色/白色接插件端子槽位，检查漏插、错插与色序"},
                {"label": "PCBA 表面外观 / 元器件缺件检测", "scene_type": "surface_defect", "desc": "模板对齐差分检查蜂鸣器/元器件漏装、硅胶垫贴附、划痕与污渍"},
                {"label": "需要收集样本走 ONNX 深度学习", "scene_type": "need_training_data", "desc": "复杂微弱瑕疵，先建立 30 张良品数据收集与标注任务"},
            ],
        }

    return {
        "feasibility": "ready",
        "scene_type": "surface_defect",
        "confidence": 0.80,
        "rationale": "按静态外观检测路由至模板对齐差分引擎。",
        "alt_scene": "terminal_wiring",
        "preset_overrides": {},
        "risk_notes": "如需改测端子槽位，可在右侧一键切换路由。",
        "clarify_options": [],
    }


async def _claude_multimodal_route(intent: str, s0_res: dict, memories: list[dict]) -> dict:
    """S1 Multimodal Router using Claude Code SDK to inspect the 1-shot contact sheet + S0 stats."""
    caps = agent_runner.get_runtime_capabilities()
    if not HAS_CLAUDE_SDK or not caps.get("claude_installed"):
        raise RuntimeError("Claude Code 离线")

    kfs = s0_res.get("keyframes") or []
    sheet = kfs[0] if kfs else None
    kf_line = f"- {sheet['label']}: {sheet['local_path']}" if sheet else "(无关键帧)"
    mem_lines = "\n".join(f"- [{m['scope']}/{m.get('scene_type','all')}] {m['title']}: {m['content']}" for m in memories[:4]) or "暂无历史经验"
    prompt = (
        f"请用 Read 工具仅查看这一张总览图：{kf_line}\n\n"
        f"S0 前置统计特征：{json.dumps(s0_res.get('stats', {}), ensure_ascii=False)}\n"
        f"现场自然语言需求：{intent or '(未填写具体需求)'}\n"
        f"工厂历史工艺记忆：\n{mem_lines}\n\n"
        "判断规则（极其重要）：\n"
        "- 只有画面中能**肉眼明确看到通电点亮的 LED 灯珠/数码管逐个亮灭**时，才选 `led_marquee`！\n"
        "- 如果是未通电的绿色 PCB/PCBA 电路板、带红/白/黄/黑接插件或线束，即使视频有轻微抖动或移动，也**绝对不能选 `led_marquee`**！\n"
        "- 可选场景插件：\n"
        "  1. `led_marquee`: 通电跑马灯/数码管时序亮灭检测\n"
        "  2. `terminal_wiring`: 端子/接插件防漏插、彩色线束插序检测\n"
        "  3. `surface_defect`: PCBA 元器件缺件（如蜂鸣器漏装/导热垫/电容）、表面划痕脏污检测\n"
        "- 若画面清晰看到接插件端子或 PCBA 缺件特征但需求未填写，可按最显著特征直接路由或返回 `ambiguous` 并给出具体针对画面的选项。\n\n"
        "请只返回一个合法 JSON 对象（不要多余文字）：\n"
        '{"feasibility": "ready|ambiguous|need_training_data", "scene_type": "led_marquee|terminal_wiring|surface_defect", '
        '"confidence": 0.92, "rationale": "2句以内中文选型理由（描述你在画面中实际看到的产品特征）", "alt_scene": "备选场景", '
        '"preset_overrides": {}, "risk_notes": "1句以内风险提醒（如肉眼发现样板本身存在缺件或差异务必指出）", '
        '"clarify_options": [{"label":"选项名","scene_type":"terminal_wiring","desc":"简短说明"}]}'
    )
    opts = ClaudeAgentOptions(
        cli_path=caps["claude_path"] or None,
        cwd=db.STORAGE_DIR,
        setting_sources=[],
        strict_mcp_config=True,
        system_prompt="你是工业视觉方案路由器。调用 Read 一次看图后立即输出精准路由 JSON。严禁把未通电的 PCB/端子视频误判为跑马灯。",
        tools=["Read"],
        allowed_tools=["Read"],
        disallowed_tools=["Bash", "Glob", "Grep", "Write", "Edit", "NotebookEdit", "WebFetch", "WebSearch", "Agent", "Skill"],
        permission_mode="bypassPermissions",
        max_turns=3,
        **agent_runner.get_claude_provider_options(),
    )
    saved_guard = os.environ.pop("CLAUDECODE", None)
    parts = []
    try:
        async with ClaudeSDKClient(options=opts) as client:
            await client.query(prompt)
            async for msg in client.receive_response():
                if isinstance(msg, AssistantMessage):
                    for b in msg.content:
                        if isinstance(b, TextBlock) and b.text:
                            parts.append(b.text)
                elif isinstance(msg, ResultMessage) and msg.result and not parts:
                    parts.append(msg.result)
    finally:
        if saved_guard is not None:
            os.environ["CLAUDECODE"] = saved_guard

    raw = "\n".join(parts)
    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        raise ValueError("Router 未输出合法 JSON")
    dec = json.loads(m.group(0))
    if dec.get("scene_type") not in ("led_marquee", "terminal_wiring", "surface_defect"):
        dec["scene_type"] = "led_marquee" if s0_res.get("stats", {}).get("is_dynamic_video") else "surface_defect"
    return dec


def _save_guard_overview(model_code: str, tag: str, bgr) -> str:
    ts = int(time.time() * 1000)
    rel = f"results/GUARD_{model_code}_{tag}_{ts}.jpg"
    cv2.imwrite(os.path.join(db.STORAGE_DIR, rel), bgr, [cv2.IMWRITE_JPEG_QUALITY, 84])
    return rel


def _draft_verify_and_self_fix(
    proposal_id: int,
    scene_type: str,
    model_code: str,
    media_path: str,
    intent: str,
    preset_overrides: dict | None = None,
    annotations: list[dict] | None = None,
    fp_media_path: str | None = None,
    use_vlm_ann: bool = True,
    epoch: int = 0,
):
    """Execute S2 (Draft Build) -> S3 (Deterministic Verifier) -> S4 (Bounded Self-Fix, max 2 retries)."""
    if epoch == 0:
        epoch = _PROPOSAL_EPOCH.get(proposal_id, 0)
    engine = get_scene(scene_type)

    # S2.1: If single-frame scene & no annotations yet, run VLM pre-annotation
    ann_boxes = annotations
    if scene_type in ("terminal_wiring", "surface_defect") and not ann_boxes:
        _append_timeline(proposal_id, "vlm_ann", "VLM 自动预标注关键区域", "running", "调用视觉预标中...")
        ann_res = vlm_annotator.pre_annotate_image(media_path, scene_type=scene_type, intent=intent, use_vlm=use_vlm_ann)
        ann_boxes = ann_res["boxes"]
        vlm_annotator.save_annotation_record(model_code, scene_type, media_path, ann_res["width"], ann_res["height"], ann_boxes, source=ann_res["source"])
        _append_timeline(proposal_id, "vlm_ann", "VLM 自动预标注关键区域", "done", ann_res["note"])

    overrides = dict(preset_overrides or {})
    draft_zip_path = os.path.join(db.STORAGE_DIR, "packs", f"DRAFT_{model_code}_{proposal_id}_{int(time.time())}.zip")
    best_state = None
    cached_tmpl = None
    verify_start = time.monotonic()

    for attempt in range(1, 4):  # 1 initial + up to MAX_RETRY=2 bounded self-corrections
        if _is_stale(proposal_id, epoch):
            return
        if attempt > 1 and (time.monotonic() - verify_start) > 90.0:
            _append_timeline(proposal_id, "self_fix", "有界自纠错保护", "done", "触发 90s 预算上限，保留最佳草案交人工审核")
            break

        step_label = "沙箱自动试建模" if attempt == 1 else f"第 {attempt - 1} 轮有界自纠错重试"
        _append_timeline(proposal_id, f"draft_{attempt}", step_label, "running", f"场景: {engine.display_name}")

        if cached_tmpl is None:
            cached_tmpl = engine.build_template(media_path, config={"param_overrides": overrides, "annotations": ann_boxes})
        tmpl = cached_tmpl
        plugin_code = agent_runner.build_plugin_from_overrides(model_code, overrides, notes=f"AI 路由预设 ({scene_type})", scene_type=scene_type)
        manifest = pm.build_algorithm_pack_zip(model_code, "DRAFT", tmpl, draft_zip_path, custom_plugin_code=plugin_code, notes=intent or engine.display_name)
        loaded_draft = pm.load_algorithm_pack_zip(draft_zip_path, verify_dry_run=True)

        # Save draft preview image
        prev_rel = f"previews/DRAFT_{model_code}_{proposal_id}.png"
        cv2.imwrite(os.path.join(db.STORAGE_DIR, prev_rel), tmpl["preview_bgr"])
        _append_timeline(proposal_id, f"draft_{attempt}", step_label, "done", f"草案就绪 ({manifest['step_count']} 单元)")

        # S3: Deterministic Guard Matrix Verifier
        _append_timeline(proposal_id, f"verify_{attempt}", "三维防漏检守护矩阵验收", "running", "正在执行稳健性与防漏检红线...")
        matrix = engine.run_guard_scenarios(
            loaded_draft, loaded_draft, media_path, fp_media_path=fp_media_path,
            save_ov_fn=lambda tag, bgr: _save_guard_overview(model_code, f"p{proposal_id}_{tag}", bgr),
        )
        ok_cnt = sum(1 for c in matrix if c["passed"])
        guard_ok = all(c["passed"] for c in matrix if c.get("critical", True))
        _append_timeline(
            proposal_id, f"verify_{attempt}", "三维防漏检守护矩阵验收",
            "done" if guard_ok else "error",
            f"{ok_cnt}/{len(matrix)} 通过（{'红线全绿' if guard_ok else '存在未过项'}）",
        )

        best_state = {
            "tmpl": tmpl, "manifest": manifest, "loaded": loaded_draft,
            "plugin_code": plugin_code, "matrix": matrix, "guard_ok": guard_ok,
            "prev_rel": prev_rel, "overrides": dict(overrides),
        }
        if guard_ok and ok_cnt == len(matrix):
            break

        # S4: Bounded Self-Correction based on specific failed Verifier case!
        if attempt < 3:
            failed_keys = {c["key"] for c in matrix if not c["passed"]}
            p = loaded_draft["params"]
            adjusted = []
            if scene_type == "led_marquee":
                if "brightness" in failed_keys:
                    overrides["lit_thresh"] = max(18, int(p.get("lit_thresh", 42)) - 6)
                    adjusted.append(f"暗光误报→降亮区阈值至 {overrides['lit_thresh']}")
                if "tilt" in failed_keys:
                    overrides["edge_dilate_px"] = min(13, int(p.get("edge_dilate_px", 7)) + 2)
                    overrides["extra_px_thresh"] = min(80, int(p.get("extra_px_thresh", 30)) + 10)
                    adjusted.append(f"倾斜误报→边缘容差 {overrides['edge_dilate_px']}px")
                if "dead_led" in failed_keys:
                    overrides["miss_px_thresh"] = max(12, int(p.get("miss_px_thresh", 22)) - 6)
                    overrides["edge_dilate_px"] = max(4, int(p.get("edge_dilate_px", 7)) - 2)
                    adjusted.append("死灯漏检→收紧缺亮与边缘阈值")
                if "extra_led" in failed_keys:
                    overrides["extra_px_thresh"] = max(14, int(p.get("extra_px_thresh", 30)) - 8)
                    adjusted.append("串亮漏检→收紧串亮阈值")
            elif scene_type == "terminal_wiring":
                if "brightness" in failed_keys or "tilt" in failed_keys:
                    overrides["color_delta_thresh"] = min(46, int(p.get("color_delta_thresh", 26)) + 6)
                    adjusted.append(f"稳健性微调→色差容差 {overrides['color_delta_thresh']}")
                if "missing_terminal" in failed_keys:
                    overrides["presence_ratio_thresh"] = min(0.75, round(float(p.get("presence_ratio_thresh", 0.42)) + 0.12, 2))
                    adjusted.append("漏插红线→提高特征比阈值")
                if "swap_wire" in failed_keys:
                    overrides["color_delta_thresh"] = max(12, int(p.get("color_delta_thresh", 26)) - 6)
                    adjusted.append("错序红线→收紧色差阈值")
            elif scene_type == "surface_defect":
                if "brightness" in failed_keys:
                    overrides["diff_thresh"] = min(80, int(p.get("diff_thresh", 34)) + 8)
                    adjusted.append(f"暗光误报→提高差分阈值至 {overrides['diff_thresh']}")
                if "scratch" in failed_keys or "stain" in failed_keys:
                    overrides["diff_thresh"] = max(16, int(p.get("diff_thresh", 34)) - 8)
                    overrides["min_defect_area"] = max(25, int(p.get("min_defect_area", 65)) - 20)
                    adjusted.append("瑕疵红线→收紧差分阈值与最小面积")
            if not adjusted:
                break
            _append_timeline(proposal_id, f"fix_{attempt}", f"自纠错调整 #{attempt}", "done", "；".join(adjusted))

    if not best_state or _is_stale(proposal_id, epoch):
        return

    # Persist completed draft into ai_proposals (S5 Ready for Human Approval!)
    loaded_final = best_state["loaded"]
    schema_keys = [f["key"] for f in engine.get_param_schema()]
    clean_after = {k: loaded_final["params"].get(k) for k in schema_keys if k in loaded_final["params"]}
    final_boxes = loaded_final.get("slots") or loaded_final.get("roi_zones") or ann_boxes or []
    ov_rel = best_state["matrix"][0]["overview_rel"] if best_state["matrix"] else best_state["prev_rel"]

    conn = db.get_conn()
    existing_spec = conn.execute("SELECT inspection_spec_json FROM ai_proposals WHERE id=?", (proposal_id,)).fetchone()
    spec_json_val = (existing_spec["inspection_spec_json"] if existing_spec else "") or ""
    if not spec_json_val and scene_type in ("terminal_wiring", "surface_defect"):
        from hub.services import inspection_spec as ispec_mod
        compiled = ispec_mod.compile_inspection_spec(intent or "", scene_type=scene_type, annotations=final_boxes)
        spec_json_val = json.dumps(compiled, ensure_ascii=False)
    conn.execute(
        """UPDATE ai_proposals
           SET scene_type=?, draft_zip_path=?, plugin_code=?, after_params_json=?,
               matrix_json=?, annotations_json=?, guard_passed=?, overview_rel=?,
               inspection_spec_json=?, status='pending', updated_at=?
           WHERE id=?""",
        (
            scene_type,
            draft_zip_path,
            best_state["plugin_code"],
            json.dumps(clean_after, ensure_ascii=False),
            json.dumps(best_state["matrix"], ensure_ascii=False),
            json.dumps(final_boxes, ensure_ascii=False),
            1 if best_state["guard_ok"] else 0,
            ov_rel,
            spec_json_val,
            db.now_str(),
            proposal_id,
        ),
    )
    prop_row = conn.execute("SELECT * FROM ai_proposals WHERE id=?", (proposal_id,)).fetchone()
    conn.commit()
    conn.close()

    # Write a concise 3-line summary into linked Agent session so Left Pane tells the clear story!
    if prop_row and prop_row["session_id"]:
        route_obj = json.loads(prop_row["route_json"] or "{}")
        ok_cnt = sum(1 for c in best_state["matrix"] if c["passed"])
        summary = (
            f"### 方案蓝图 #{proposal_id} 已就绪（{engine.display_name}）\n\n"
            f"- **路由理由**：{route_obj.get('rationale', '按素材特征自动路由')}\n"
            f"- **守护验收**：**{ok_cnt}/{len(best_state['matrix'])} 项通过**（{'防漏检红线全绿，可审阅发布' if best_state['guard_ok'] else '存在红线告警，请右侧微调后复测'}）\n"
            + (f"- **注意事项**：{route_obj.get('risk_notes')}\n" if route_obj.get("risk_notes") else "")
            + "\n请在右侧画布核对" + ("关键步骤与对比图" if scene_type == "led_marquee" else "标注框与线序/区域") + "，确认无误后点击底部「批准生成 V1.0 并下发」。"
        )
        from hub import quality_agent
        quality_agent._save_message(
            session_id=prop_row["session_id"],
            role="assistant",
            content=summary,
            actions=[{"label": f"打开右侧方案审批 #{proposal_id}", "kind": "open_proposal", "proposal_id": proposal_id}],
            meta={"kernel_label": "Solution Router", "proposal_id": proposal_id},
        )


def _execute_intake_pipeline(proposal_id: int, model_code: str, media_path: str, intent: str, forced_scene: str, fp_media_path: str, use_vlm: bool, s0_res: dict):
    epoch = _bump_epoch(proposal_id)
    try:
        # S1: Route decision
        if forced_scene and forced_scene in ("led_marquee", "terminal_wiring", "surface_defect"):
            route_dec = {
                "feasibility": "ready",
                "scene_type": forced_scene,
                "confidence": 1.0,
                "rationale": f"工程师已手动指定场景为「{get_scene(forced_scene).display_name}」，直接跳过 AI 路由进入建模与守护验证。",
                "alt_scene": "",
                "preset_overrides": {},
                "risk_notes": "",
                "clarify_options": [],
            }
            _append_timeline(proposal_id, "route", "场景路由决策", "done", f"手动指定: {forced_scene}")
        else:
            _append_timeline(proposal_id, "route", "AI 多模态场景路由", "running", "Claude Code 正在看关键帧与需求...")
            memories = agent_runner.list_factory_memory(model_code)
            route_dec = None
            if use_vlm:
                try:
                    route_dec = asyncio.run(asyncio.wait_for(_claude_multimodal_route(intent, s0_res, memories), timeout=45.0))
                except Exception:
                    route_dec = None
            if not route_dec:
                route_dec = _heuristic_route(intent, s0_res.get("stats", {}), s0_res.get("media_kind", "video"))
            if _is_stale(proposal_id, epoch):
                return
            _append_timeline(
                proposal_id, "route", "AI 多模态场景路由", "done",
                f"{route_dec['scene_type']} (置信度 {int(float(route_dec.get('confidence', 0.9)) * 100)}%)",
            )

        conn = db.get_conn()
        conn.execute(
            "UPDATE ai_proposals SET scene_type=?, diagnosis=?, route_json=?, clarify_options_json=?, updated_at=? WHERE id=?",
            (
                route_dec.get("scene_type", "led_marquee"),
                route_dec.get("rationale", ""),
                json.dumps(route_dec, ensure_ascii=False),
                json.dumps(route_dec.get("clarify_options") or [], ensure_ascii=False),
                db.now_str(),
                proposal_id,
            ),
        )
        prop_row = conn.execute("SELECT session_id FROM ai_proposals WHERE id=?", (proposal_id,)).fetchone()
        conn.commit()
        conn.close()
        sid = prop_row["session_id"] if prop_row else ""

        feas = route_dec.get("feasibility", "ready")
        if feas == "ambiguous":
            conn = db.get_conn()
            conn.execute("UPDATE ai_proposals SET status='needs_clarify', updated_at=? WHERE id=?", (db.now_str(), proposal_id))
            conn.commit()
            conn.close()
            if sid:
                from hub import quality_agent
                quality_agent._save_message(
                    session_id=sid, role="assistant",
                    content=f"### 需要你确认检测目标\n\n{route_dec.get('rationale', '请点选本次要检测的场景路线：')}",
                    actions=[
                        {"label": opt["label"], "kind": "clarify_choice", "proposal_id": proposal_id, "scene_type": opt["scene_type"], "desc": opt.get("desc", "")}
                        for opt in (route_dec.get("clarify_options") or [])
                    ],
                    meta={"kernel_label": "Solution Router", "proposal_id": proposal_id},
                )
            return

        if feas == "need_training_data":
            now = db.now_str()
            conn = db.get_conn()
            conn.execute("UPDATE ai_proposals SET status='need_training_data', updated_at=? WHERE id=?", (now, proposal_id))
            conn.execute(
                "INSERT INTO training_jobs (model_code, scene_type, target_protocol, status, required_good, current_good, required_ng, current_ng, notes, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (model_code, "surface_defect", "anomaly_map", "collecting_data", 30, 1, 5, 0, route_dec.get("rationale", ""), now, now),
            )
            conn.commit()
            conn.close()
            if sid:
                from hub import quality_agent
                quality_agent._save_message(
                    session_id=sid, role="assistant",
                    content=f"### 诚实边界提示：建议走 ONNX 深度学习训练\n\n- **原因**：{route_dec.get('rationale')}\n- **建议补采**：至少 **30 张良品图 + 5 张典型不良图**，已在右侧建立训练样本收集与标注任务；若已有外部训好的 `.onnx`，可直接在右侧拖入打包上线。",
                    actions=[{"label": f"打开数据收集与 ONNX 面板 #{proposal_id}", "kind": "open_proposal", "proposal_id": proposal_id}],
                    meta={"kernel_label": "Solution Router", "proposal_id": proposal_id},
                )
            return

        # Proceed to S2 -> S3 -> S4
        _draft_verify_and_self_fix(
            proposal_id=proposal_id,
            scene_type=route_dec["scene_type"],
            model_code=model_code,
            media_path=media_path,
            intent=intent,
            preset_overrides=route_dec.get("preset_overrides") or {},
            fp_media_path=fp_media_path or None,
            use_vlm_ann=use_vlm,
            epoch=epoch,
        )
    except Exception as e:
        conn = db.get_conn()
        conn.execute("UPDATE ai_proposals SET status='error', diagnosis=?, updated_at=? WHERE id=?", (f"规划执行异常: {e}", db.now_str(), proposal_id))
        conn.commit()
        conn.close()
        _append_timeline(proposal_id, "err", "执行异常", "error", str(e))


def submit_intake(
    model_code: str,
    media_path: str,
    intent: str = "",
    forced_scene: str = "",
    fp_media_path: str = "",
    trigger_source: str = "hub_intake",
    use_vlm: bool = True,
    sync_run: bool = False,
    session_id: str = "",
) -> dict:
    """
    Unified Intent-to-Pack entry point (called by Edge 8089, Hub 8088 Wizard, and AI Chat Composer).
    Runs S0 deterministic quality gate synchronously (<1s); if clean, creates/reuses Session + Proposal
    and enqueues S1->S5 in the bounded background worker (or runs synchronously for tests).
    """
    code = (model_code or f"MODEL-{int(time.time()) % 10000}").strip().upper()
    kf_dir = os.path.join(db.STORAGE_DIR, "keyframes")
    s0 = check_media_intake(media_path, keyframe_dir=kf_dir, prefix=f"{code}_{int(time.time())}")
    if not s0["ok"]:
        return {
            "ok": False,
            "status": "rejected_media",
            "reject_reason": s0["reject_reason"],
            "stats": s0.get("stats", {}),
        }

    # Ensure model & video record exist
    now = db.now_str()
    conn = db.get_conn()
    conn.execute(
        "INSERT OR IGNORE INTO models (model_code, model_name, customer, description, scene_type, created_at) VALUES (?,?,?,?,?,?)",
        (code, code, "", intent[:120], forced_scene or ("led_marquee" if s0["stats"].get("is_dynamic_video") else "surface_defect"), now),
    )
    conn.execute(
        "INSERT INTO videos (model_code, filename, filepath, video_type, notes, uploaded_at) VALUES (?,?,?,?,?,?)",
        (code, os.path.basename(media_path), media_path, "golden", intent or "AI 规划提交素材", now),
    )
    conn.commit()
    conn.close()

    # Reuse active Agent Session when uploaded from AI Chat, or create a fresh linked session
    from hub import quality_agent
    sess = quality_agent.get_session_detail(session_id) if session_id else None
    if not sess:
        sess = quality_agent.create_session(title=f"[规划] {code} · {(intent or '新场景建包')[:14]}", kernel="claude_code")
    quality_agent._save_message(
        session_id=sess["id"],
        role="user",
        content=f"为料号 **{code}** 规划视觉检测方案：{intent or '请自动识别画面场景并生成通过防漏检守护的首版方案'}（素材：`{os.path.basename(media_path)}`）",
    )

    init_tl = [{
        "key": "s0", "label": "S0 素材质量前置体检", "status": "done",
        "detail": f"{s0['media_kind']} · {s0['stats'].get('width')}x{s0['stats'].get('height')} · 亮度 {s0['stats'].get('mean_luma')} · 跳变 {s0['stats'].get('estimated_transitions')}",
    }]
    kf_first = f"keyframes/{s0['keyframes'][0]['filename']}" if s0.get("keyframes") else ""

    conn = db.get_conn()
    cur = conn.execute(
        """INSERT INTO ai_proposals
           (model_code, base_pack_id, base_version, scene_type, proposal_kind, trigger_source,
            title, diagnosis, input_intent, media_path, plugin_code, timeline_json,
            overview_rel, session_id, status, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            code, 0, "NEW", forced_scene or "pending_route", "new_scene", trigger_source,
            f"{code} 新场景 AI 方案规划", "正在路由与沙箱试建模...", intent, media_path, "",
            json.dumps(init_tl, ensure_ascii=False), kf_first, sess["id"], "planning", now, now,
        ),
    )
    pid = cur.lastrowid
    conn.commit()
    conn.close()

    if sync_run:
        _execute_intake_pipeline(pid, code, media_path, intent, forced_scene, fp_media_path, use_vlm, s0)
    else:
        enqueue_background_job(
            f"intake:{code}",
            _execute_intake_pipeline,
            pid, code, media_path, intent, forced_scene, fp_media_path, use_vlm, s0,
        )

    return {
        "ok": True,
        "status": "planning" if not sync_run else agent_runner.get_proposal(pid)["status"],
        "proposal_id": pid,
        "session_id": sess["id"],
        "model_code": code,
        "s0_stats": s0["stats"],
        "proposal": agent_runner.get_proposal(pid),
    }


def resolve_clarification(proposal_id: int, chosen_scene: str, use_vlm: bool = True) -> dict:
    """Human clicked an ambiguity choice card or switched route -> cancel stale job & resume S2 -> S4."""
    epoch = _bump_epoch(proposal_id)
    prop = agent_runner.get_proposal(proposal_id)
    if not prop:
        raise ValueError("提案不存在")
    if chosen_scene == "need_training_data":
        conn = db.get_conn()
        conn.execute("UPDATE ai_proposals SET status='need_training_data', updated_at=? WHERE id=?", (db.now_str(), proposal_id))
        conn.commit()
        conn.close()
        return agent_runner.get_proposal(proposal_id)

    conn = db.get_conn()
    conn.execute("UPDATE ai_proposals SET scene_type=?, status='planning', clarify_options_json='[]', updated_at=? WHERE id=?", (chosen_scene, db.now_str(), proposal_id))
    conn.commit()
    conn.close()
    _append_timeline(proposal_id, "clarify", "人工确认检测目标", "done", f"已选定: {get_scene(chosen_scene).display_name}")
    _draft_verify_and_self_fix(
        proposal_id=proposal_id,
        scene_type=chosen_scene,
        model_code=prop["model_code"],
        media_path=prop["media_path"],
        intent=prop["input_intent"],
        use_vlm_ann=use_vlm,
        epoch=epoch,
    )
    return agent_runner.get_proposal(proposal_id)


def update_proposal_annotations_and_reverify(proposal_id: int, boxes: list[dict]) -> dict:
    """Human adjusted Canvas ROI/Terminal boxes -> rebuild draft pack & re-run deterministic Guard Matrix!"""
    prop = agent_runner.get_proposal(proposal_id)
    if not prop:
        raise ValueError("提案不存在")
    scene_type = prop.get("scene_type", "terminal_wiring")
    media_path = prop.get("media_path", "")
    if not media_path or not os.path.isfile(media_path):
        raise ValueError("找不到关联素材图像")

    from core.scenes.terminal_wiring import _load_single_frame
    bgr = _load_single_frame(media_path, max_w=720)
    vlm_annotator.save_annotation_record(prop["model_code"], scene_type, media_path, bgr.shape[1], bgr.shape[0], boxes, source="human_canvas")
    _append_timeline(proposal_id, "human_canvas", "人工 Canvas 精修标注框", "done", f"已保存 {len(boxes)} 个标注框并重跑守护验证")

    _draft_verify_and_self_fix(
        proposal_id=proposal_id,
        scene_type=scene_type,
        model_code=prop["model_code"],
        media_path=media_path,
        intent=prop.get("input_intent", ""),
        preset_overrides=prop.get("after_params") or {},
        annotations=boxes,
        use_vlm_ann=False,
    )
    return agent_runner.get_proposal(proposal_id)
