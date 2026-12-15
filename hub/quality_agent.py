"""
Vision Hub AI-Native Unified Agent (Claude Code Kernel Default)
Combines Quality Analytics + Multimodal Visual NG Diagnosis + 3-Way Guard Algorithm Tuning + Factory Memory
into ONE cohesive Claude Code Agent with in-process MCP tools and live Artifact streaming.
"""
import os
import re
import time
import json
import uuid
import asyncio
from typing import Any

from hub import db
from hub import agent_runner
from core import pack_manager as pm
from core.scenes import get_scene, list_scenes

try:
    from claude_agent_sdk import (
        ClaudeSDKClient,
        ClaudeAgentOptions,
        AssistantMessage,
        TextBlock,
        ThinkingBlock,
        ToolUseBlock,
        ResultMessage,
        StreamEvent,
        tool as claude_tool,
        create_sdk_mcp_server,
    )
    HAS_CLAUDE_SDK = True
except Exception:
    HAS_CLAUDE_SDK = False


TOOL_LABELS = {
    "get_factory_overview": "读取全厂良率与工位总览",
    "query_inspection_results": "检索质检明细记录",
    "analyze_defect_patterns": "聚类高频不良与步骤热点",
    "get_model_packs_and_params": "读取料号算法包与阈值参数",
    "inspect_ng_record_images": "调取 NG 抓拍图进行视觉归因",
    "get_factory_memory": "检索工厂工艺经验记忆库",
    "save_factory_memory": "沉淀工艺经验到记忆库",
    "stage_tuning_proposal": "生成候选插件并跑三维防漏检守护回归",
    "get_proposal_detail": "读取当前提案详情与守护对比图",
    "retest_proposal": "微调提案参数并重跑守护矩阵",
    "update_proposal_annotations": "VLM 直接重标并保存画布框",
    "set_inspection_spec": "制定检验规程与标注任务单",
    "trigger_vlm_annotate": "触发 VLM 单板精标第 1 张",
    "override_proposal_route": "切换当前提案检测场景路线",
    "start_maskflow_training": "发起深度学习试标与训练",
    "get_maskflow_status": "查询深度学习试标与训练进度",
    "refine_maskflow_pilot": "改写 SAM3 提示词并重跑试标",
    "confirm_pilot_and_batch": "确认试标并放行批量标注",
    "list_pending_proposals": "查看待审方案提案列表",
    "run_sql_readonly": "执行只读 SQL 质量查询",
    "Read": "视觉看图检查板面抓拍",
}

SANDBOX_DISALLOWED_TOOLS = [
    "Bash", "Glob", "Grep", "Write", "Edit", "MultiEdit",
    "NotebookEdit", "WebFetch", "WebSearch", "Agent", "TodoWrite", "Skill", "LS",
]

AGENT_SYSTEM_PROMPT = """你是国星光电 Vision Hub 视觉质检中枢的 AI-Native 视觉质量与方案专家。
平台支持三大工业视觉场景插件：
- `led_marquee`（跑马灯/数码管动态时序）
- `terminal_wiring`（端子防漏插与线束颜色插序）
- `surface_defect`（外观划痕/脏污/缺件，支持免训练差分及轻量 ONNX 深度学习推理）

【绝对角色与安全边界（严禁越界）】
1. **你是视觉质检业务专家，不是程序员**：严禁提及源码文件、项目目录结构、`package.json`、`hub/`、`core/`、API 路由、Bash 或脚本！你的工作目录已被物理隔离在抓拍图片区，`Read` 工具**仅用于查看检测抓拍图和样本参考图**。
2. **无缝承接当前提案（严禁反问）**：当消息中带有 `[当前工作台上下文]` 和活跃提案 `#ID` 时，用户说的“这个”“重新标”“倾斜那一帧”“改成端子/外观”指的就是右侧打开的该提案！
3. **全自动自驱动闭环（检验规程 → VLM 精标 → ECC 迁移或 SAM3 深度训练 → 守护成包待审）**：
   - 支持用户输入的 `/规程`、`/vlm标图`、`/ecc训练`、`/sam3试标`、`/闭环`、`/状态`、`/良率`、`/判图`、`/调优` 等斜杠指令，收到指令后立即执行对应工具链，不要反问！
   - 当用户发起 `/闭环` 或表达「自动跑通全流程/直接训出可用模型」时，按以下顺序自主串联推进，每步主动汇报进度：
     (1) 调用 `set_inspection_spec` 制定检验规程（`slot_check` 槽位防漏装+防错插 / `counting` 漏装计数 / `state_check` 反插浮高 / `defect` 瑕疵零容忍）并确定 `target_labels` 与 `annotation_engine`（刚体固定板件优先 `ecc_transfer`，散件/划痕用 `sam3_pilot`）；
     (2) 若画布尚无精标框（或用户要求重新标），调用 `trigger_vlm_annotate` 完成第 1 张单板精标并自动写回右侧画布；
     (3) 立即调用 `start_maskflow_training` 启动训练（刚体走 `ecc_transfer` 自动迁移多帧 + 20% 空位缺件负样本合成 → YOLO11 自动训练 → 训完自动拉回 ONNX 成包并跑通 4 项防漏检守护矩阵）；
     (4) 明确告诉用户右侧卡片的实时进度，以及完成后只需点「批准发布」即可热下发到产线工位（`8089`）。
   - 若走 `sam3_pilot`，则遵循 1 张试标校准 → `get_maskflow_status` → `Read` 核查试标图 → `refine_maskflow_pilot`（最多 2 轮止损）→ `confirm_pilot_and_batch`。
   - 用户要求调优现有提案参数（含计数模式 `expected_counts` / 置信度）时，直接调用 `retest_proposal(proposal_id, overrides_json, notes)`；
   - 针对线上已有料号发起新调优时，调用 `stage_tuning_proposal`。
5. **真看图辨真假缺陷**：判断真不良/误判时，用 `Read` 亲眼看对比图；若是真死灯/真漏插/真缺件，明确劝阻盲目调松参数。
6. **输出规范**：简洁专业中文 Markdown，横向数据可用 `chart` 代码块，引用抓拍图可用 `gallery` 代码块，**严禁使用 emoji**。
"""


# ---------------------------------------------------------------------------
# Pure Python Tool Implementations
# ---------------------------------------------------------------------------

def _tool_get_factory_overview() -> dict:
    conn = db.get_conn()
    total = conn.execute("SELECT COUNT(*) FROM results").fetchone()[0]
    pass_cnt = conn.execute("SELECT COUNT(*) FROM results WHERE overall='PASS'").fetchone()[0]
    ng_cnt = total - pass_cnt
    fp_cnt = conn.execute("SELECT COUNT(*) FROM results WHERE flagged_fp=1").fetchone()[0]
    fp_vids = conn.execute("SELECT COUNT(*) FROM videos WHERE video_type='fp_sample'").fetchone()[0]
    pending_props = conn.execute("SELECT COUNT(*) FROM ai_proposals WHERE status='pending'").fetchone()[0]
    by_model = [dict(r) for r in conn.execute(
        """SELECT model_code, COUNT(*) AS total,
                  SUM(CASE WHEN overall='PASS' THEN 1 ELSE 0 END) AS pass_cnt,
                  SUM(CASE WHEN overall='NG' THEN 1 ELSE 0 END) AS ng_cnt,
                  SUM(CASE WHEN flagged_fp=1 THEN 1 ELSE 0 END) AS fp_cnt,
                  ROUND(AVG(ecc), 4) AS avg_ecc,
                  ROUND(AVG(ABS(angle_deg)), 2) AS avg_abs_angle
           FROM results GROUP BY model_code ORDER BY total DESC"""
    ).fetchall()]
    for m in by_model:
        m["yield_rate"] = round(m["pass_cnt"] * 100.0 / m["total"], 1) if m["total"] else 0.0

    by_station = [dict(r) for r in conn.execute(
        """SELECT station_id, COUNT(*) AS total,
                  SUM(CASE WHEN overall='PASS' THEN 1 ELSE 0 END) AS pass_cnt,
                  SUM(CASE WHEN overall='NG' THEN 1 ELSE 0 END) AS ng_cnt,
                  ROUND(AVG(total_ms), 1) AS avg_ms
           FROM results GROUP BY station_id ORDER BY station_id"""
    ).fetchall()]
    for s in by_station:
        s["yield_rate"] = round(s["pass_cnt"] * 100.0 / s["total"], 1) if s["total"] else 0.0

    stations_live = [dict(r) for r in conn.execute(
        "SELECT station_id, loaded_model, loaded_version, ip_addr, last_heartbeat FROM stations ORDER BY station_id"
    ).fetchall()]
    models_all = [dict(r) for r in conn.execute(
        """SELECT id, model_code, version, step_count, lit_thresh, fps, is_nondark, status, notes
           FROM packs WHERE status='published' ORDER BY model_code"""
    ).fetchall()]
    conn.close()
    return {
        "kpi": {
            "total": total,
            "pass": pass_cnt,
            "ng": ng_cnt,
            "yield_rate": round(pass_cnt * 100.0 / total, 1) if total else 0.0,
            "flagged_fp": fp_cnt,
            "fp_videos": fp_vids,
            "pending_proposals": pending_props,
        },
        "by_model": by_model,
        "by_station": by_station,
        "stations_live": stations_live,
        "published_packs": models_all,
    }


def _tool_query_inspection_results(
    model_code: str = "",
    station_id: str = "",
    overall: str = "",
    flagged_fp: int = -1,
    limit: int = 15,
) -> dict:
    limit = max(1, min(int(limit or 15), 40))
    sql = """SELECT id, created_at, station_id, sn, model_code, pack_version, overall,
                    ng_count, checked_steps, angle_deg, ecc, total_ms, flagged_fp, fp_note,
                    image_rel, ng_cards_json, defects_json
             FROM results WHERE 1=1"""
    params = []
    if model_code:
        sql += " AND model_code=?"
        params.append(model_code.strip())
    if station_id:
        sql += " AND station_id=?"
        params.append(station_id.strip())
    if overall in ("PASS", "NG"):
        sql += " AND overall=?"
        params.append(overall)
    if flagged_fp in (0, 1):
        sql += " AND flagged_fp=?"
        params.append(int(flagged_fp))
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    conn = db.get_conn()
    rows = []
    for r in conn.execute(sql, params).fetchall():
        d = dict(r)
        defs = json.loads(d.pop("defects_json") or "[]")
        cards = json.loads(d.pop("ng_cards_json") or "[]")
        img_rel = d.pop("image_rel", "")
        d["image_url"] = f"/api/files/{img_rel}" if img_rel else ""
        d["ng_card_urls"] = [f"/api/files/{c['image_rel']}" for c in cards[:3] if c.get("image_rel")]
        d["top_defects"] = [f"Step {x.get('step')}: {x.get('reason')}" for x in defs[:4]]
        rows.append(d)
    conn.close()
    return {"count": len(rows), "records": rows}


def _tool_analyze_defect_patterns(model_code: str = "") -> dict:
    conn = db.get_conn()
    if model_code:
        rows = conn.execute(
            "SELECT model_code, station_id, sn, overall, flagged_fp, defects_json FROM results WHERE overall='NG' AND model_code=? ORDER BY id DESC LIMIT 200",
            (model_code.strip(),),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT model_code, station_id, sn, overall, flagged_fp, defects_json FROM results WHERE overall='NG' ORDER BY id DESC LIMIT 200"
        ).fetchall()
    conn.close()

    cat_cnt: dict[str, int] = {}
    step_cnt: dict[str, int] = {}
    reason_cnt: dict[str, int] = {}
    for r in rows:
        defs = json.loads(r["defects_json"] or "[]")
        for d in defs:
            reason = str(d.get("reason") or "未知")
            if "死灯" in reason or "漏步" in reason:
                cat = "死灯/漏步"
            elif "串亮" in reason or "漏光" in reason:
                cat = "串亮/漏光"
            elif "颜色" in reason or "色" in reason:
                cat = "颜色/色偏"
            elif "错序" in reason or "错乱" in reason:
                cat = "灯序错乱"
            elif "缺灯" in reason or "不亮" in reason:
                cat = "缺灯/亮度不足"
            elif "图形" in reason or "亮区" in reason:
                cat = "图形/对齐偏差"
            else:
                cat = "其他异常"
            cat_cnt[cat] = cat_cnt.get(cat, 0) + 1
            reason_cnt[reason] = reason_cnt.get(reason, 0) + 1
            sk = f"{r['model_code']} · Step {d.get('step', '?')}"
            step_cnt[sk] = step_cnt.get(sk, 0) + 1

    return {
        "ng_board_count": len(rows),
        "by_category": [{"category": k, "count": v} for k, v in sorted(cat_cnt.items(), key=lambda x: -x[1])],
        "top_hot_steps": [{"step_key": k, "count": v} for k, v in sorted(step_cnt.items(), key=lambda x: -x[1])[:10]],
        "top_raw_reasons": [{"reason": k, "count": v} for k, v in sorted(reason_cnt.items(), key=lambda x: -x[1])[:8]],
    }


def _tool_get_model_packs_and_params(model_code: str = "") -> dict:
    conn = db.get_conn()
    if model_code:
        rows = conn.execute(
            "SELECT id, model_code, version, zip_path, step_count, lit_thresh, fps, is_nondark, status, source, notes, created_at FROM packs WHERE model_code=? ORDER BY id DESC LIMIT 8",
            (model_code.strip(),),
        ).fetchall()
        vids = [dict(r) for r in conn.execute(
            "SELECT id, video_type, filename, notes, uploaded_at FROM videos WHERE model_code=? ORDER BY id DESC LIMIT 10",
            (model_code.strip(),),
        ).fetchall()]
    else:
        rows = conn.execute(
            "SELECT id, model_code, version, zip_path, step_count, lit_thresh, fps, is_nondark, status, source, notes, created_at FROM packs WHERE status='published' ORDER BY model_code"
        ).fetchall()
        vids = []
    conn.close()
    out = []
    for r in rows:
        item = dict(r)
        zp = item.pop("zip_path", "")
        if zp and os.path.isfile(zp):
            try:
                loaded = pm.load_algorithm_pack_zip(zp)
                sc = loaded["manifest"].get("scene_type", "led_marquee")
                item["scene_type"] = sc
                p = loaded["params"]
                schema = get_scene(sc).get_param_schema()
                item["param_schema"] = schema
                item["key_params"] = {f["key"]: p.get(f["key"]) for f in schema if f["key"] in p}
                if "is_nondark" in p:
                    item["key_params"]["is_nondark"] = p.get("is_nondark")
            except Exception as e:
                item["key_params_error"] = str(e)
        out.append(item)
    return {"packs": out, "videos": vids, "available_scenes": [s["scene_type"] for s in list_scenes()]}


def _tool_inspect_ng_record_images(result_id: int = 0, model_code: str = "") -> dict:
    """Return exact local file paths + web URLs for NG snapshot images so Claude Code can visually inspect them via Read."""
    conn = db.get_conn()
    if result_id and int(result_id) > 0:
        row = conn.execute("SELECT * FROM results WHERE id=?", (int(result_id),)).fetchone()
    elif model_code:
        row = conn.execute(
            "SELECT * FROM results WHERE model_code=? AND overall='NG' ORDER BY id DESC LIMIT 1",
            (model_code.strip(),),
        ).fetchone()
    else:
        row = conn.execute("SELECT * FROM results WHERE overall='NG' ORDER BY id DESC LIMIT 1").fetchone()
    conn.close()
    if not row:
        return {"error": "未找到匹配的 NG 检测记录"}

    d = dict(row)
    cards = json.loads(d.get("ng_cards_json") or "[]")
    defs = json.loads(d.get("defects_json") or "[]")
    images = []
    for c in cards[:3]:
        rel = c.get("image_rel") or ""
        full = os.path.join(db.STORAGE_DIR, rel)
        if rel and os.path.isfile(full):
            images.append({
                "kind": "ng_step_compare",
                "step": c.get("step"),
                "reason": c.get("reason"),
                "local_path": full,
                "image_url": f"/api/files/{rel}",
            })
    if d.get("image_rel"):
        full_ov = os.path.join(db.STORAGE_DIR, d["image_rel"])
        if os.path.isfile(full_ov):
            images.append({
                "kind": "overview",
                "step": None,
                "reason": "整板结果总览图",
                "local_path": full_ov,
                "image_url": f"/api/files/{d['image_rel']}",
            })

    return {
        "result_id": d["id"],
        "sn": d["sn"],
        "model_code": d["model_code"],
        "pack_version": d["pack_version"],
        "station_id": d["station_id"],
        "overall": d["overall"],
        "ng_count": d["ng_count"],
        "angle_deg": d["angle_deg"],
        "ecc": d["ecc"],
        "flagged_fp": bool(d["flagged_fp"]),
        "fp_note": d["fp_note"],
        "defects": defs[:6],
        "images": images,
        "instruction": "你可以调用 Read 工具直接查看上述 local_path 图片（左图为标准模板、右图为实测叠加框），用肉眼判断是真不良还是误判，并在回答中用 gallery 代码块引用 image_url。",
    }


def _tool_run_sql_readonly(sql: str) -> dict:
    q = (sql or "").strip()
    low = re.sub(r"\s+", " ", q.lower())
    if not low.startswith("select "):
        return {"error": "安全拦截：仅允许只读 SELECT 查询"}
    forbidden = ("insert ", "update ", "delete ", "drop ", "alter ", "pragma ", "attach ", "replace ", "create ", ";")
    if any(tok in low.rstrip(";") for tok in forbidden):
        return {"error": "安全拦截：SQL 包含禁止写入或多语句关键字"}
    conn = db.get_conn()
    try:
        rows = [dict(r) for r in conn.execute(q).fetchmany(40)]
        return {"row_count": len(rows), "rows": rows}
    except Exception as e:
        return {"error": f"SQL 执行错误: {e}"}
    finally:
        conn.close()


def _summarize_tool_output(short_name: str, res_obj: Any) -> str:
    if not isinstance(res_obj, dict):
        return str(res_obj)[:100]
    if "error" in res_obj:
        return f"错误: {res_obj['error']}"
    if short_name == "get_factory_overview":
        k = res_obj.get("kpi", {})
        return f"共 {k.get('total', 0)} 块板 · 良率 {k.get('yield_rate', 0)}% · 待审提案 {k.get('pending_proposals', 0)}"
    if short_name == "query_inspection_results":
        return f"命中 {res_obj.get('count', 0)} 条检测记录"
    if short_name == "analyze_defect_patterns":
        cats = res_obj.get("by_category", [])
        top = f"Top: {cats[0]['category']}({cats[0]['count']})" if cats else "无 NG 缺陷"
        return f"分析 {res_obj.get('ng_board_count', 0)} 块 NG 板 · {top}"
    if short_name == "get_model_packs_and_params":
        return f"读取 {len(res_obj.get('packs', []))} 个算法包参数"
    if short_name == "inspect_ng_record_images":
        return f"{res_obj.get('sn', '')} · {len(res_obj.get('images', []))} 张对比图就绪"
    if short_name == "get_factory_memory":
        return f"命中 {len(res_obj.get('memories', []))} 条工艺经验"
    if short_name == "save_factory_memory":
        return f"已存入经验 #{res_obj.get('id', '')}"
    if short_name == "stage_tuning_proposal":
        p = res_obj.get("proposal") or {}
        m = p.get("matrix") or []
        ok_cnt = sum(1 for x in m if x.get("passed"))
        return f"提案 #{p.get('id', '')} · 守护矩阵 {ok_cnt}/{len(m)} 通过"
    if short_name == "get_proposal_detail":
        p = res_obj.get("proposal") or res_obj
        m = p.get("matrix") or []
        ok_cnt = sum(1 for x in m if x.get("passed"))
        return f"提案 #{p.get('id', '')} ({p.get('model_code', '')}) · 守护 {ok_cnt}/{len(m)}"
    if short_name == "retest_proposal":
        p = res_obj.get("proposal") or {}
        m = p.get("matrix") or []
        ok_cnt = sum(1 for x in m if x.get("passed"))
        return f"已复测 #{p.get('id', '')} · 守护矩阵 {ok_cnt}/{len(m)} 通过"
    if short_name == "update_proposal_annotations":
        p = res_obj.get("proposal") or {}
        m = p.get("matrix") or []
        ok_cnt = sum(1 for x in m if x.get("passed"))
        return f"已更新 {len(p.get('annotations') or [])} 个框 · 守护 {ok_cnt}/{len(m)}"
    if short_name == "override_proposal_route":
        p = res_obj.get("proposal") or {}
        return f"已切换为 {p.get('scene_display_name', p.get('scene_type', ''))}"
    if short_name in ("start_maskflow_training", "get_maskflow_status", "refine_maskflow_pilot", "confirm_pilot_and_batch"):
        j = res_obj.get("job") or res_obj
        return f"任务 #{j.get('id', '')} · {j.get('stage_label', j.get('status', ''))}"
    if short_name == "list_pending_proposals":
        return f"当前 {len(res_obj.get('proposals', []))} 项提案"
    if short_name == "run_sql_readonly":
        return f"返回 {res_obj.get('row_count', 0)} 行"
    return "已完成"


def _expand_slash_prompt(raw_prompt: str, active_pid: int = 0) -> tuple[str, str, str]:
    """Parse /command [args] into (slash_cmd, arg_text, expanded_prompt_for_llm)."""
    txt = (raw_prompt or "").strip()
    if not txt.startswith("/"):
        return "", "", txt
    parts = txt.split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    pid_hint = f"（当前活跃提案 #{active_pid}）" if active_pid else "（若无活跃提案，先查 list_pending_proposals 获取最新提案）"
    mapping = {
        "/闭环": f"请为当前提案{pid_hint}执行全自动深度学习闭环：1）调用 set_inspection_spec 确认检验规程与目标类别{('：' + arg) if arg else ''}；2）若画布尚未精标，调用 trigger_vlm_annotate 完成第 1 张单板精标；3）立即调用 start_maskflow_training 启动训练（刚体板件优先 ecc_transfer），并向我汇报右侧进度与下一步审批操作。",
        "/规程": f"请为当前提案{pid_hint}调用 set_inspection_spec 制定或更新「检验规程与标注任务单」：{arg or '根据画面与需求确定最合适的判定模式、标注类别和迁移引擎'}。",
        "/vlm标图": f"请立即为当前提案{pid_hint}调用 trigger_vlm_annotate 按当前检验规程对第 1 张样图执行 VLM 单板精标并刷新右侧画布。{('补充要求：' + arg) if arg else ''}",
        "/ecc训练": f"请立即为当前提案{pid_hint}调用 start_maskflow_training(annotation_engine='ecc_transfer')，直接复用右侧画布精标框走 SIFT+RANSAC+ECC 刚体迁移并合成 20% 缺件负样本送训 YOLO11。{('补充说明：' + arg) if arg else ''}",
        "/sam3试标": f"请立即为当前提案{pid_hint}调用 start_maskflow_training(annotation_engine='sam3_pilot')，先用 1 张样图执行 SAM3 试标校准，再通过 get_maskflow_status 汇报试标效果。{('目标：' + arg) if arg else ''}",
        "/状态": f"请调用 get_factory_overview、list_pending_proposals 和 get_maskflow_status，简明汇总当前在线工位算法包、待审提案以及深度学习训练任务的实时状态。{arg}",
        "/良率": f"请调用 get_factory_overview 和 analyze_defect_patterns，分析全厂整体良率与各料号表现，找出良率最低的料号并用 chart 图表对比。{arg}",
        "/判图": f"请调用 inspect_ng_record_images 获取最新一条 NG 抓拍图（{arg or '全厂最新'}），用 Read 亲眼看图判断是真不良还是算法误判，并在回答中用 gallery 展示对比图。",
        "/调优": f"请诊断{arg or '当前良率最低料号'}的误报原因，查阅工厂工艺记忆后调用 stage_tuning_proposal 生成一份通过三维防漏检守护回归的候选调优提案。",
    }
    return cmd, arg, mapping.get(cmd, txt)


def _extract_suggested_actions(text: str, latest_proposal: dict | None = None, overview: dict | None = None) -> list[dict]:
    actions = []
    if latest_proposal:
        actions.append({
            "label": f"审阅提案 #{latest_proposal['id']} ({latest_proposal['model_code']})",
            "kind": "open_proposal",
            "proposal_id": latest_proposal["id"],
        })
    if any(k in text for k in ("NG", "不良", "死灯", "误判", "异常", "缺灯")):
        actions.append({"label": "查看 NG 检测记录", "kind": "results_ng"})
    return actions[:3]


# ---------------------------------------------------------------------------
# Session CRUD helpers (SQLite)
# ---------------------------------------------------------------------------

def list_sessions(limit: int = 30) -> list[dict]:
    conn = db.get_conn()
    rows = conn.execute(
        """SELECT s.id, s.title, s.kernel, s.sdk_session_id, s.created_at, s.updated_at,
                  (SELECT COUNT(*) FROM agent_messages m WHERE m.session_id = s.id) AS msg_count
           FROM agent_sessions s ORDER BY s.updated_at DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_session(title: str = "新分析对话", kernel: str = "claude_code") -> dict:
    sid = uuid.uuid4().hex[:12]
    now = db.now_str()
    conn = db.get_conn()
    conn.execute(
        "INSERT INTO agent_sessions (id, title, kernel, sdk_session_id, created_at, updated_at) VALUES (?,?,?,?,?,?)",
        (sid, title, kernel, "", now, now),
    )
    conn.commit()
    conn.close()
    return {"id": sid, "title": title, "kernel": kernel, "sdk_session_id": "", "created_at": now, "updated_at": now, "msg_count": 0}


def get_session_detail(session_id: str) -> dict | None:
    conn = db.get_conn()
    s = conn.execute("SELECT * FROM agent_sessions WHERE id=?", (session_id,)).fetchone()
    if not s:
        conn.close()
        return None
    msgs = []
    for r in conn.execute(
        "SELECT id, role, content, thinking, tools_json, actions_json, meta_json, created_at FROM agent_messages WHERE session_id=? ORDER BY id ASC",
        (session_id,),
    ).fetchall():
        d = dict(r)
        d["tools"] = json.loads(d.pop("tools_json") or "[]")
        d["actions"] = json.loads(d.pop("actions_json") or "[]")
        d["meta"] = json.loads(d.pop("meta_json") or "{}")
        msgs.append(d)
    conn.close()
    out = dict(s)
    out["messages"] = msgs
    return out


def delete_session(session_id: str):
    conn = db.get_conn()
    conn.execute("DELETE FROM agent_messages WHERE session_id=?", (session_id,))
    conn.execute("DELETE FROM agent_sessions WHERE id=?", (session_id,))
    conn.commit()
    conn.close()


def _save_message(session_id: str, role: str, content: str, thinking: str = "", tools: list | None = None, actions: list | None = None, meta: dict | None = None, new_title: str = "", sdk_session_id: str = "", kernel: str = ""):
    now = db.now_str()
    conn = db.get_conn()
    conn.execute(
        """INSERT INTO agent_messages (session_id, role, content, thinking, tools_json, actions_json, meta_json, created_at)
           VALUES (?,?,?,?,?,?,?,?)""",
        (
            session_id, role, content, thinking,
            json.dumps(tools or [], ensure_ascii=False),
            json.dumps(actions or [], ensure_ascii=False),
            json.dumps(meta or {}, ensure_ascii=False),
            now,
        ),
    )
    updates = ["updated_at=?"]
    vals: list[Any] = [now]
    if new_title:
        updates.append("title=?")
        vals.append(new_title[:32])
    if sdk_session_id:
        updates.append("sdk_session_id=?")
        vals.append(sdk_session_id)
    if kernel:
        updates.append("kernel=?")
        vals.append(kernel)
    vals.append(session_id)
    conn.execute(f"UPDATE agent_sessions SET {', '.join(updates)} WHERE id=?", vals)
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Streaming Agent Execution (Claude Code Default + Local Fallback)
# ---------------------------------------------------------------------------

async def _run_claude_code_stream(
    session_id: str,
    sdk_session_id: str,
    prompt: str,
    context: dict,
    send_event,
    cancel_event: asyncio.Event,
) -> dict:
    caps = agent_runner.get_runtime_capabilities()
    if not HAS_CLAUDE_SDK or not caps.get("claude_installed"):
        raise RuntimeError("本机未检测到 Claude Code CLI 或 claude-agent-sdk")

    tool_traces: list[dict] = []
    full_text_parts: list[str] = []
    full_thinking_parts: list[str] = []
    staged_proposal_holder: dict[str, Any] = {"proposal": None}
    t_start = time.time()

    async def wrap_tool(short_name: str, fn, args: dict):
        tid = f"tc_{uuid.uuid4().hex[:8]}"
        t0 = time.time()
        entry = {
            "id": tid,
            "name": f"mcp__vision_hub__{short_name}",
            "short_name": short_name,
            "label": TOOL_LABELS.get(short_name, short_name),
            "input": args or {},
            "status": "running",
            "duration_ms": 0,
            "summary": "",
            "output": "",
        }
        tool_traces.append(entry)
        await send_event({"type": "tool_start", "tool": entry})
        try:
            res = await asyncio.to_thread(fn)
        except Exception as e:
            res = {"error": str(e)}
        dur = round((time.time() - t0) * 1000, 1)
        out_str = json.dumps(res, ensure_ascii=False, indent=2)
        entry["status"] = "error" if (isinstance(res, dict) and "error" in res) else "done"
        entry["duration_ms"] = dur
        entry["summary"] = _summarize_tool_output(short_name, res)
        entry["output"] = out_str[:3500]
        await send_event({"type": "tool_result", "tool": entry})
        if short_name in (
            "stage_tuning_proposal", "retest_proposal", "update_proposal_annotations", "override_proposal_route",
            "set_inspection_spec", "trigger_vlm_annotate",
            "start_maskflow_training", "refine_maskflow_pilot", "confirm_pilot_and_batch",
        ) and isinstance(res, dict) and res.get("proposal"):
            staged_proposal_holder["proposal"] = res["proposal"]
            await send_event({"type": "proposal", "proposal": res["proposal"]})
        if full_text_parts and not full_text_parts[-1].endswith("\n"):
            full_text_parts.append("\n\n")
            await send_event({"type": "text_delta", "text": "\n\n"})
        return {"content": [{"type": "text", "text": out_str}]}

    @claude_tool("get_factory_overview", "获取全厂实时质检KPI、各料号良率、双工位统计与现行算法包列表", {})
    async def mcp_overview(args):
        return await wrap_tool("get_factory_overview", _tool_get_factory_overview, args)

    @claude_tool(
        "query_inspection_results",
        "按条件查询质检明细记录（含抓拍图 URL、SN、摆正角、ECC 与缺陷摘要）",
        {"model_code": str, "station_id": str, "overall": str, "flagged_fp": int, "limit": int},
    )
    async def mcp_results(args):
        return await wrap_tool(
            "query_inspection_results",
            lambda: _tool_query_inspection_results(
                args.get("model_code", ""),
                args.get("station_id", ""),
                args.get("overall", ""),
                int(args.get("flagged_fp", -1)) if args.get("flagged_fp") is not None else -1,
                int(args.get("limit", 15) or 15),
            ),
            args,
        )

    @claude_tool(
        "analyze_defect_patterns",
        "统计高频不良类型、Top 缺陷步骤热点和原始缺陷原因（可指定料号或留空查全厂）",
        {"model_code": str},
    )
    async def mcp_defects(args):
        return await wrap_tool(
            "analyze_defect_patterns",
            lambda: _tool_analyze_defect_patterns(args.get("model_code", "")),
            args,
        )

    @claude_tool(
        "get_model_packs_and_params",
        "读取料号算法包版本、核心视觉阈值参数及已挂载的样板/产线反推视频列表",
        {"model_code": str},
    )
    async def mcp_packs(args):
        return await wrap_tool(
            "get_model_packs_and_params",
            lambda: _tool_get_model_packs_and_params(args.get("model_code", "")),
            args,
        )

    @claude_tool(
        "inspect_ng_record_images",
        "获取指定 NG 记录（或料号最新 NG）的对比抓拍图本地路径与 web URL，便于你使用 Read 工具看图辨真假缺陷",
        {"result_id": int, "model_code": str},
    )
    async def mcp_inspect_img(args):
        return await wrap_tool(
            "inspect_ng_record_images",
            lambda: _tool_inspect_ng_record_images(
                int(args.get("result_id", 0) or 0),
                args.get("model_code", ""),
            ),
            args,
        )

    @claude_tool(
        "get_factory_memory",
        "查询工厂工艺经验库（包含历史已验证调优规则与全局产线经验）",
        {"model_code": str},
    )
    async def mcp_get_mem(args):
        return await wrap_tool(
            "get_factory_memory",
            lambda: {"memories": agent_runner.list_factory_memory(args.get("model_code", ""))},
            args,
        )

    @claude_tool(
        "save_factory_memory",
        "将重要工艺规律或排查结论沉淀进工厂工艺经验库（scope 传料号名或 global）",
        {"scope": str, "title": str, "content": str},
    )
    async def mcp_save_mem(args):
        return await wrap_tool(
            "save_factory_memory",
            lambda: agent_runner.add_factory_memory(
                args.get("scope", "global"),
                args.get("title", "产线经验"),
                args.get("content", ""),
                category="agent_insight",
            ),
            args,
        )

    @claude_tool(
        "stage_tuning_proposal",
        "为指定料号（支持 led_marquee / terminal_wiring / surface_defect 任意场景）生成候选算法插件并自动执行三维防漏检守护回归，推入右侧面板等待人工审核发布。overrides_json 为 JSON 字符串。",
        {"model_code": str, "title": str, "diagnosis": str, "overrides_json": str, "fp_video_id": int},
    )
    async def mcp_stage_proposal(args):
        def _do_stage():
            mc = (args.get("model_code") or context.get("model_code") or "").strip().upper()
            if not mc:
                return {"error": "请指定 model_code"}
            conn = db.get_conn()
            pack = conn.execute(
                "SELECT id, zip_path, scene_type FROM packs WHERE model_code=? ORDER BY (status='published') DESC, id DESC LIMIT 1",
                (mc,),
            ).fetchone()
            conn.close()
            if not pack:
                return {"error": f"找不到料号 {mc} 的算法包"}
            try:
                overrides = json.loads(args.get("overrides_json") or "{}")
            except Exception as e:
                return {"error": f"overrides_json 不是合法 JSON: {e}"}
            sc = pack["scene_type"] or "led_marquee"
            title = (args.get("title") or f"{mc} AI 调优候选方案").strip()
            diag = (args.get("diagnosis") or title).strip()
            fp_vid = int(args.get("fp_video_id") or context.get("fp_video_id") or 0) or None
            res_id = int(context.get("result_id") or 0) or None
            plugin_code = agent_runner.build_plugin_from_overrides(mc, overrides, notes=diag, scene_type=sc)
            prop = agent_runner.save_proposal(
                model_code=mc,
                base_pack_id=pack["id"],
                plugin_code=plugin_code,
                title=title,
                diagnosis=diag,
                trigger_source="agent",
                fp_video_id=fp_vid,
                result_id=res_id,
                session_id=session_id,
            )
            return {
                "ok": True,
                "proposal": prop,
                "guard_passed": prop["guard_passed"],
                "matrix_summary": [
                    f"{c['group']}/{c['label']}: {c['actual']} ({'通过' if c['passed'] else '未通过'})"
                    for c in prop["matrix"]
                ],
            }
        return await wrap_tool("stage_tuning_proposal", _do_stage, args)

    def _tool_get_proposal_detail(pid: int) -> dict:
        p = agent_runner.get_proposal(int(pid))
        if not p:
            return {"error": f"提案 #{pid} 不存在"}
        cases = []
        for c in (p.get("matrix") or []):
            rel = c.get("overview_rel") or ""
            full = os.path.join(db.STORAGE_DIR, rel) if rel else ""
            cases.append({
                "key": c.get("key"),
                "group": c.get("group"),
                "label": c.get("label"),
                "expected": c.get("expected"),
                "actual": c.get("actual"),
                "passed": c.get("passed"),
                "ng_count": c.get("ng_count"),
                "ecc": c.get("ecc"),
                "angle_deg": c.get("angle_deg"),
                "local_path": full if (full and os.path.isfile(full)) else "",
                "image_url": f"/api/files/{rel}" if rel else "",
            })
        ref_local = ""
        murl = p.get("media_url") or ""
        if murl.startswith("/api/files/"):
            cand_ref = os.path.join(db.STORAGE_DIR, murl[len("/api/files/"):])
            if os.path.isfile(cand_ref):
                ref_local = cand_ref
        return {
            "id": p["id"],
            "model_code": p["model_code"],
            "scene_type": p.get("scene_type"),
            "scene_display_name": p.get("scene_display_name"),
            "status": p["status"],
            "guard_passed": p["guard_passed"],
            "input_intent": p.get("input_intent"),
            "diagnosis": p.get("diagnosis"),
            "reference_image_path": ref_local,
            "annotations": p.get("annotations") or [],
            "after_params": p.get("after_params"),
            "param_schema": p.get("param_schema"),
            "matrix": cases,
            "instruction": "可调用 Read 查看 reference_image_path 或 matrix 对比图；重标画布框请直接调用 update_proposal_annotations；改参数请调 retest_proposal。",
        }

    @claude_tool(
        "get_proposal_detail",
        "读取指定提案（含新场景建包草案或调优提案）的完整参数、守护矩阵结果以及每一项对比图的本地路径 local_path（供 Read 看图核查）",
        {"proposal_id": int},
    )
    async def mcp_get_proposal(args):
        return await wrap_tool(
            "get_proposal_detail",
            lambda: _tool_get_proposal_detail(int(args.get("proposal_id") or 0)),
            args,
        )

    @claude_tool(
        "retest_proposal",
        "修改指定提案的候选参数并立即重跑三维防漏检守护矩阵，实时更新右侧审批面板。overrides_json 为 JSON 字符串，例如 {\"disable_color_check\": true} 或 {\"hue_diff_thresh\": 40}",
        {"proposal_id": int, "overrides_json": str, "notes": str},
    )
    async def mcp_retest_proposal(args):
        def _do_retest():
            pid = int(args.get("proposal_id") or 0)
            if pid <= 0:
                return {"error": "请提供有效的 proposal_id"}
            try:
                overrides = json.loads(args.get("overrides_json") or "{}")
            except Exception as e:
                return {"error": f"overrides_json 不是合法 JSON: {e}"}
            updated = agent_runner.retest_proposal_with_overrides(pid, overrides, notes=args.get("notes", "AI 对话微调复测"))
            return {
                "ok": True,
                "proposal": updated,
                "guard_passed": updated["guard_passed"],
                "after_params": updated["after_params"],
                "matrix_summary": [
                    f"{c['group']}/{c['label']}: {c['actual']} ({'通过' if c['passed'] else '未通过'})"
                    for c in (updated.get("matrix") or [])
                ],
            }
        return await wrap_tool("retest_proposal", _do_retest, args)

    @claude_tool(
        "update_proposal_annotations",
        "将你通过 Read 看图识别出的端子槽位/外观ROI标注框写回指定提案，自动重建草案、重跑守护矩阵并实时刷新右侧交互画布！boxes_json 为 JSON 数组字符串，每项支持 {\"label\":\"Slot 1\",\"bbox_norm\":[x1,y1,x2,y2](0~1000整数),\"expected_color\":\"红|黄|蓝|绿|白|黑\"}",
        {"proposal_id": int, "boxes_json": str},
    )
    async def mcp_update_annotations(args):
        def _do_ann():
            from hub.services import solution_router, vlm_annotator
            from core.scenes.terminal_wiring import _load_single_frame
            pid = int(args.get("proposal_id") or 0)
            prop = agent_runner.get_proposal(pid)
            if not prop:
                return {"error": f"提案 #{pid} 不存在"}
            try:
                raw_boxes = json.loads(args.get("boxes_json") or "[]")
            except Exception as e:
                return {"error": f"boxes_json 不是合法 JSON 数组: {e}"}
            if not isinstance(raw_boxes, list) or not raw_boxes:
                return {"error": "boxes_json 至少包含 1 个有效标注框"}
            mp = prop.get("media_path") or ""
            bgr = _load_single_frame(mp, max_w=720)
            H, W = bgr.shape[:2]
            sc = prop.get("scene_type") or "terminal_wiring"
            clamped = vlm_annotator._clamp_boxes(raw_boxes, W, H, bgr, sc)
            if not clamped:
                return {"error": "所有标注框坐标无效或面积过小，请检查 0~1000 归一化坐标 [x1,y1,x2,y2]"}
            updated = solution_router.update_proposal_annotations_and_reverify(pid, clamped)
            return {
                "ok": True,
                "box_count": len(clamped),
                "proposal": updated,
                "guard_passed": updated["guard_passed"],
                "matrix_summary": [
                    f"{c['group']}/{c['label']}: {c['actual']} ({'通过' if c['passed'] else '未通过'})"
                    for c in (updated.get("matrix") or [])
                ],
            }
        return await wrap_tool("update_proposal_annotations", _do_ann, args)

    @claude_tool(
        "override_proposal_route",
        "切换指定提案的场景路线（led_marquee | terminal_wiring | surface_defect）并重新生成草案与守护矩阵",
        {"proposal_id": int, "scene_type": str},
    )
    async def mcp_override_route(args):
        def _do_route():
            from hub.services import solution_router
            pid = int(args.get("proposal_id") or 0)
            sc = (args.get("scene_type") or "").strip()
            if sc not in ("led_marquee", "terminal_wiring", "surface_defect", "need_training_data"):
                return {"error": f"不支持的场景类型: {sc}"}
            updated = solution_router.resolve_clarification(pid, sc, use_vlm=False)
            return {"ok": True, "proposal": updated}
        return await wrap_tool("override_proposal_route", _do_route, args)

    @claude_tool(
        "set_inspection_spec",
        "为当前提案制定结构化「检验规程与标注任务单」（决定判定模式 slot_check/counting/state_check/defect、标注类别与推荐标注引擎 ecc_transfer/sam3_pilot）。target_labels_json 为 JSON 数组字符串，如 [\"白色接插件\",\"黄色接插件\"]。",
        {"proposal_id": int, "intent": str, "judgement_mode": str, "annotation_engine": str, "target_labels_json": str},
    )
    async def mcp_set_spec(args):
        def _do():
            pid = int(args.get("proposal_id") or 0)
            raw_lbls = (args.get("target_labels_json") or "").strip()
            lbls = json.loads(raw_lbls) if raw_lbls else None
            updated = agent_runner.update_proposal_inspection_spec(
                pid,
                intent=str(args.get("intent") or ""),
                judgement_mode=str(args.get("judgement_mode") or ""),
                annotation_engine=str(args.get("annotation_engine") or ""),
                target_labels=lbls if isinstance(lbls, list) else None,
            )
            return {"ok": True, "inspection_spec": updated.get("inspection_spec"), "proposal": updated}
        return await wrap_tool("set_inspection_spec", _do, args)

    @claude_tool(
        "trigger_vlm_annotate",
        "按当前提案的检验规程与目标类别，直接调用 VLM 对第 1 张样图执行单板精标并将标注框写入右侧交互画布。",
        {"proposal_id": int, "intent": str},
    )
    async def mcp_trigger_vlm(args):
        def _do():
            from hub.services import solution_router, vlm_annotator
            pid = int(args.get("proposal_id") or 0)
            prop = agent_runner.get_proposal(pid)
            if not prop:
                return {"error": f"提案 #{pid} 不存在"}
            mp = prop.get("media_path") or ""
            if not mp or not os.path.isfile(mp):
                return {"error": "提案缺少可供 VLM 标注的样图"}
            spec = prop.get("inspection_spec") or {}
            res = vlm_annotator.pre_annotate_image(
                mp,
                scene_type=prop.get("scene_type") or "surface_defect",
                intent=str(args.get("intent") or prop.get("input_intent") or ""),
                use_vlm=True,
                target_labels=spec.get("target_labels") or None,
                board_crop_mode=spec.get("board_crop_mode") or "none",
            )
            if res.get("source") == "opencv_fallback":
                return {"error": res.get("vlm_error") or "VLM 精标失败", "fallback_count": len(res.get("boxes") or [])}
            updated = solution_router.update_proposal_annotations_and_reverify(pid, res["boxes"])
            return {"ok": True, "source": res["source"], "box_count": len(res["boxes"]), "proposal": updated}
        return await wrap_tool("trigger_vlm_annotate", _do, args)

    @claude_tool(
        "start_maskflow_training",
        "为当前提案发起深度学习训练任务。annotation_engine 可选 ecc_transfer（刚体板件复用画布精标框自动迁移全批次样图，零 SAM3 猜词）或 sam3_pilot（通用 SAM3 1 张试标校准）。chinese_labels 可传中文目标名，mode 可选 detection 或 segmentation。",
        {"proposal_id": int, "chinese_labels": str, "mode": str, "annotation_engine": str},
    )
    async def mcp_start_mf(args):
        def _do():
            from hub.services import maskflow_training
            pid = int(args.get("proposal_id") or 0)
            prop = agent_runner.get_proposal(pid)
            if not prop:
                return {"error": f"提案 #{pid} 不存在"}
            mp = prop.get("media_path") or ""
            if not mp or not os.path.isfile(mp):
                return {"error": "当前提案没有可用的参考素材文件"}
            spec = prop.get("inspection_spec") or {}
            ann_eng = (args.get("annotation_engine") or spec.get("annotation_engine") or "sam3_pilot").strip()
            if ann_eng == "ecc_transfer" and not (prop.get("annotations") or []):
                ann_eng = "sam3_pilot"
            job = maskflow_training.create_job(
                prop["model_code"],
                (args.get("mode") or "detection").strip(),
                args.get("chinese_labels") or "、".join(spec.get("target_labels") or []) or prop.get("input_intent") or "",
                [],
                proposal_media=mp,
                proposal_id=pid,
                pilot_first=(ann_eng == "sam3_pilot"),
                annotation_engine=ann_eng,
                inspection_spec=spec,
                template_annotations=prop.get("annotations") or None,
                board_crop_mode=spec.get("board_crop_mode") or "none",
                auto_epochs=True,
            )
            return {"ok": True, "job": job, "proposal": agent_runner.get_proposal(pid)}
        return await wrap_tool("start_maskflow_training", _do, args)

    @claude_tool(
        "get_maskflow_status",
        "查询指定提案关联的深度学习训练任务阶段、SAM3 英文提示词、试标图本地路径 pilot_preview_local、漏标警告与复核链接",
        {"proposal_id": int},
    )
    async def mcp_get_mf(args):
        def _do():
            from hub.services import maskflow_training
            pid = int(args.get("proposal_id") or 0)
            job = maskflow_training.get_job_for_proposal(pid) if pid else None
            if not job:
                jobs = maskflow_training.list_jobs()
                return {"jobs": jobs[:5], "note": "当前提案尚未创建 MaskFlow 训练任务"}
            return {"ok": True, "job": job}
        return await wrap_tool("get_maskflow_status", _do, args)

    @claude_tool(
        "refine_maskflow_pilot",
        "在看完试标图后，改写 SAM3 英文视觉提示词并仅重跑第 1 张试标图（最多 2 轮止损）。updated_prompts_json 为 JSON 对象字符串，如 {\"白色接插件\": \"small white 4-pin PCB socket at board edge\"}",
        {"job_id": int, "updated_prompts_json": str},
    )
    async def mcp_refine_mf(args):
        def _do():
            from hub.services import maskflow_training
            jid = int(args.get("job_id") or 0)
            prompts = json.loads(args.get("updated_prompts_json") or "{}")
            job = maskflow_training.refine_pilot_prompts(jid, prompts)
            prop = agent_runner.get_proposal(job["proposal_id"]) if job.get("proposal_id") else None
            return {"ok": True, "job": job, "proposal": prop}
        return await wrap_tool("refine_maskflow_pilot", _do, args)

    @claude_tool(
        "confirm_pilot_and_batch",
        "工程师确认第 1 张 SAM3 试标效果满意后，放行对全部样图的批量自动标注",
        {"job_id": int},
    )
    async def mcp_confirm_mf(args):
        def _do():
            from hub.services import maskflow_training
            job = maskflow_training.confirm_pilot_and_batch(int(args.get("job_id") or 0))
            prop = agent_runner.get_proposal(job["proposal_id"]) if job.get("proposal_id") else None
            return {"ok": True, "job": job, "proposal": prop}
        return await wrap_tool("confirm_pilot_and_batch", _do, args)

    @claude_tool(
        "list_pending_proposals",
        "查询收件箱中待审批/待确认的新场景规划或调优提案列表",
        {"status": str},
    )
    async def mcp_list_proposals(args):
        return await wrap_tool(
            "list_pending_proposals",
            lambda: {"proposals": [
                {k: p.get(k) for k in ("id", "model_code", "scene_type", "proposal_kind", "status", "title", "guard_passed", "created_at")}
                for p in agent_runner.list_proposals(status=args.get("status", ""), limit=12)
            ]},
            args,
        )

    @claude_tool(
        "run_sql_readonly",
        "在只读模式下对 vision_hub.db 执行 SELECT SQL 查询",
        {"sql": str},
    )
    async def mcp_sql(args):
        return await wrap_tool(
            "run_sql_readonly",
            lambda: _tool_run_sql_readonly(args.get("sql", "")),
            args,
        )

    sdk_server = create_sdk_mcp_server(
        name="vision_hub",
        version="2.1.0",
        tools=[
            mcp_overview, mcp_results, mcp_defects, mcp_packs,
            mcp_inspect_img, mcp_get_mem, mcp_save_mem, mcp_stage_proposal,
            mcp_get_proposal, mcp_retest_proposal, mcp_update_annotations,
            mcp_set_spec, mcp_trigger_vlm,
            mcp_override_route, mcp_start_mf, mcp_get_mf, mcp_refine_mf, mcp_confirm_mf,
            mcp_list_proposals, mcp_sql,
        ],
    )

    provider_options = agent_runner.get_claude_provider_options()
    opts_kwargs = dict(
        system_prompt=AGENT_SYSTEM_PROMPT,
        mcp_servers={"vision_hub": sdk_server},
        strict_mcp_config=True,
        cwd=db.STORAGE_DIR,
        setting_sources=[],
        tools=["Read"],
        disallowed_tools=SANDBOX_DISALLOWED_TOOLS,
        allowed_tools=[
            "Read",
            "mcp__vision_hub__get_factory_overview",
            "mcp__vision_hub__query_inspection_results",
            "mcp__vision_hub__analyze_defect_patterns",
            "mcp__vision_hub__get_model_packs_and_params",
            "mcp__vision_hub__inspect_ng_record_images",
            "mcp__vision_hub__get_factory_memory",
            "mcp__vision_hub__save_factory_memory",
            "mcp__vision_hub__stage_tuning_proposal",
            "mcp__vision_hub__get_proposal_detail",
            "mcp__vision_hub__retest_proposal",
            "mcp__vision_hub__update_proposal_annotations",
            "mcp__vision_hub__set_inspection_spec",
            "mcp__vision_hub__trigger_vlm_annotate",
            "mcp__vision_hub__override_proposal_route",
            "mcp__vision_hub__start_maskflow_training",
            "mcp__vision_hub__get_maskflow_status",
            "mcp__vision_hub__refine_maskflow_pilot",
            "mcp__vision_hub__confirm_pilot_and_batch",
            "mcp__vision_hub__list_pending_proposals",
            "mcp__vision_hub__run_sql_readonly",
        ],
        cli_path=caps["claude_path"] or None,
        permission_mode="bypassPermissions",
        max_turns=8,
        include_partial_messages=True,
        **provider_options,
    )
    if sdk_session_id:
        opts_kwargs["resume"] = sdk_session_id

    options = ClaudeAgentOptions(**opts_kwargs)

    # Resolve linked active proposal (either passed by UI or linked to this session_id in SQLite!)
    active_pid = int(context.get("proposal_id") or 0)
    if not active_pid and session_id:
        conn = db.get_conn()
        pr = conn.execute("SELECT id FROM ai_proposals WHERE session_id=? ORDER BY id DESC LIMIT 1", (session_id,)).fetchone()
        conn.close()
        if pr:
            active_pid = int(pr["id"])

    ctx_notes = []
    if active_pid:
        pdet = _tool_get_proposal_detail(active_pid)
        if "error" not in pdet:
            mat_lines = []
            for c in pdet["matrix"]:
                lp = f" | 对比图本地路径: {c['local_path']} (URL: {c['image_url']})" if c.get("local_path") else ""
                mat_lines.append(f"  - [{c['group']}] {c['label']}: 实测={c['actual']} ({'通过' if c['passed'] else '未通过'}){lp}")
            mf_job = agent_runner.get_proposal(active_pid).get("training_job")
            mf_line = ""
            if mf_job:
                mf_line = (
                    f"关联深度学习训练任务 #{mf_job['id']}: 阶段={mf_job['stage_label']} ({mf_job['status']}) | "
                    f"提示词={json.dumps(mf_job.get('prompts', {}), ensure_ascii=False)} | 试标重试={mf_job['pilot_retry_count']}/{mf_job['pilot_max_retries']}\n"
                    + (f"试标叠加图本地路径 (可直接 Read 核查): {mf_job['pilot_preview_local']}\n" if mf_job.get("pilot_preview_local") else "")
                )
            ctx_notes.append(
                f"当前活跃提案 #{pdet['id']} | 料号: {pdet['model_code']} | 场景: {pdet['scene_type']} ({pdet['scene_display_name']}) | 状态: {pdet['status']}\n"
                + (f"样本参考图本地路径 (可直接 Read 看图重新标注): {pdet['reference_image_path']}\n" if pdet.get("reference_image_path") else "")
                + mf_line
                + f"当前已标注框数量: {len(pdet.get('annotations') or [])}\n"
                + f"当前候选参数: {json.dumps(pdet['after_params'], ensure_ascii=False)}\n"
                + "守护矩阵结果:\n" + "\n".join(mat_lines)
            )
    if context.get("model_code") and not active_pid:
        ctx_notes.append(f"当前聚焦料号: {context['model_code']}")
    if context.get("result_id"):
        ctx_notes.append(f"关联检测记录 result_id={context['result_id']}（可调用 inspect_ng_record_images 并 Read 看图）")
    if context.get("fp_video_id"):
        ctx_notes.append(f"已挂载产线反推误判视频 fp_video_id={context['fp_video_id']}")

    # If starting a fresh Claude CLI turn on an existing SQLite thread (e.g. Solution Router session), replay last 4 turns briefly
    if not sdk_session_id and session_id:
        sdet = get_session_detail(session_id)
        prior = (sdet.get("messages") or [])[:-1][-4:] if sdet else []
        if prior:
            hist_txt = "\n".join(f"- {m['role']}: {(m['content'] or '')[:240]}" for m in prior)
            ctx_notes.append(f"该对话此前记录:\n{hist_txt}")

    _, _, expanded_prompt = _expand_slash_prompt(prompt, active_pid=active_pid)
    final_prompt = f"[当前工作台上下文]\n" + "\n\n".join(ctx_notes) + f"\n\n[用户问题]\n{expanded_prompt}" if ctx_notes else expanded_prompt

    got_stream_text = False
    got_stream_thinking = False
    new_sdk_sid = sdk_session_id
    cost_usd = None

    saved_guard = os.environ.pop("CLAUDECODE", None)
    try:
        async with ClaudeSDKClient(options=options) as client:
            await client.query(final_prompt)
            async for msg in client.receive_response():
                if cancel_event.is_set():
                    try:
                        await client.interrupt()
                    except Exception:
                        pass
                    break

                if getattr(msg, "session_id", None):
                    new_sdk_sid = msg.session_id
                elif getattr(msg, "data", None) and isinstance(msg.data, dict) and msg.data.get("session_id"):
                    new_sdk_sid = msg.data["session_id"]

                if isinstance(msg, StreamEvent):
                    ev = msg.event or {}
                    if ev.get("type") == "content_block_delta":
                        delta = ev.get("delta") or {}
                        dtype = delta.get("type")
                        if dtype == "text_delta" and delta.get("text"):
                            got_stream_text = True
                            chunk = delta["text"]
                            full_text_parts.append(chunk)
                            await send_event({"type": "text_delta", "text": chunk})
                        elif dtype == "thinking_delta" and delta.get("thinking"):
                            got_stream_thinking = True
                            chunk = delta["thinking"]
                            full_thinking_parts.append(chunk)
                            await send_event({"type": "thinking_delta", "text": chunk})
                elif isinstance(msg, AssistantMessage):
                    if msg.error:
                        raise RuntimeError(f"Claude Code 返回错误: {msg.error}")
                    for b in msg.content:
                        if isinstance(b, ToolUseBlock) and b.name == "Read":
                            fp = str((b.input or {}).get("file_path", ""))
                            if fp:
                                entry = {
                                    "id": b.id or f"rd_{uuid.uuid4().hex[:6]}",
                                    "name": "Read",
                                    "short_name": "Read",
                                    "label": "视觉看图检查板面抓拍",
                                    "input": {"file": os.path.basename(fp)},
                                    "status": "done",
                                    "duration_ms": 0,
                                    "summary": os.path.basename(fp),
                                    "output": fp,
                                }
                                tool_traces.append(entry)
                                await send_event({"type": "tool_result", "tool": entry})
                                if full_text_parts and not full_text_parts[-1].endswith("\n"):
                                    full_text_parts.append("\n\n")
                                    await send_event({"type": "text_delta", "text": "\n\n"})
                        elif isinstance(b, ThinkingBlock) and getattr(b, "thinking", "") and not got_stream_thinking:
                            full_thinking_parts.append(b.thinking)
                            await send_event({"type": "thinking_delta", "text": b.thinking})
                        elif isinstance(b, TextBlock) and b.text and not got_stream_text:
                            full_text_parts.append(b.text)
                            await send_event({"type": "text_delta", "text": b.text})
                elif isinstance(msg, ResultMessage):
                    cost_usd = getattr(msg, "total_cost_usd", None)
                    if msg.session_id:
                        new_sdk_sid = msg.session_id
                    if msg.is_error:
                        err_txt = "; ".join(msg.errors or []) or (msg.result or "Claude Code 执行失败")
                        raise RuntimeError(err_txt)
                    if msg.result and not full_text_parts:
                        full_text_parts.append(msg.result)
                        await send_event({"type": "text_delta", "text": msg.result})
    finally:
        if saved_guard is not None:
            os.environ["CLAUDECODE"] = saved_guard

    text = "".join(full_text_parts).strip()
    thinking = "".join(full_thinking_parts).strip()
    return {
        "text": text,
        "thinking": thinking,
        "tools": tool_traces,
        "proposal": staged_proposal_holder["proposal"],
        "sdk_session_id": new_sdk_sid,
        "duration_ms": round((time.time() - t_start) * 1000, 1),
        "cost_usd": cost_usd,
        "kernel_label": f"Claude Code ({provider_options['model'] or '默认'})",
    }


async def _run_local_tool_agent_stream(
    session_id: str,
    prompt: str,
    context: dict,
    send_event,
    cancel_event: asyncio.Event,
    fallback_note: str = "",
) -> dict:
    """Fast local tool-calling fallback supporting BOTH analytics AND 3-way guard tuning proposals."""
    t_start = time.time()
    tool_traces: list[dict] = []
    staged_proposal = None

    async def exec_local(short_name: str, fn, args: dict):
        tid = f"tc_{uuid.uuid4().hex[:8]}"
        t0 = time.time()
        entry = {
            "id": tid,
            "name": f"mcp__vision_hub__{short_name}",
            "short_name": short_name,
            "label": TOOL_LABELS.get(short_name, short_name),
            "input": args,
            "status": "running",
            "duration_ms": 0,
            "summary": "",
            "output": "",
        }
        tool_traces.append(entry)
        await send_event({"type": "tool_start", "tool": entry})
        res = await asyncio.to_thread(fn)
        entry["status"] = "error" if (isinstance(res, dict) and "error" in res) else "done"
        entry["duration_ms"] = round((time.time() - t0) * 1000, 1)
        entry["summary"] = _summarize_tool_output(short_name, res)
        entry["output"] = json.dumps(res, ensure_ascii=False, indent=2)[:3500]
        await send_event({"type": "tool_result", "tool": entry})
        return res

    active_pid = int(context.get("proposal_id") or 0)
    if not active_pid and session_id:
        conn = db.get_conn()
        pr = conn.execute("SELECT id FROM ai_proposals WHERE session_id=? ORDER BY id DESC LIMIT 1", (session_id,)).fetchone()
        conn.close()
        if pr:
            active_pid = int(pr["id"])
    slash_cmd, slash_arg, _ = _expand_slash_prompt(prompt, active_pid=active_pid)

    is_tune = (slash_cmd == "/调优") or (not slash_cmd and (any(k in prompt for k in ("调优", "调参", "放宽", "阈值", "色偏", "抗反光", "容差", "修复", "误报")) or bool(context.get("fp_video_id"))))
    thinking_txt = f"正在执行「{slash_cmd or prompt[:44]}」工具链..."
    await send_event({"type": "thinking_delta", "text": thinking_txt})

    ov = await exec_local("get_factory_overview", _tool_get_factory_overview, {})
    lines = []
    if fallback_note:
        lines.append(f"> {fallback_note}\n")

    handled_slash = False
    if slash_cmd == "/状态":
        handled_slash = True
        from hub.services import maskflow_training
        mf_jobs = await exec_local("get_maskflow_status", lambda: {"jobs": maskflow_training.list_jobs()[:5]}, {})
        props = await exec_local("list_pending_proposals", lambda: {"proposals": agent_runner.list_proposals(limit=8)}, {})
        lines.append("### 产线与深度学习闭环实时状态\n")
        if ov.get("stations_live"):
            lines.append("| 工位 | 当前加载算法 | IP | 心跳 |")
            lines.append("| :--- | :--- | :--- | :--- |")
            for st in ov["stations_live"]:
                lines.append(f"| **{st['station_id']}** | `{st.get('loaded_model') or '-'} {st.get('loaded_version') or ''}` | {st.get('ip_addr') or '-'} | {st.get('last_heartbeat') or '-'} |")
        jobs_list = mf_jobs.get("jobs") or []
        if jobs_list:
            lines.append("\n### 近期深度学习训练任务\n")
            for j in jobs_list[:4]:
                lines.append(f"- **任务 #{j['id']}**（{j.get('model_code')} · 提案 #{j.get('proposal_id') or '-'}）：`{j.get('stage_label') or j.get('status')}` — {j.get('detail') or ''}")
        pend = [p for p in (props.get("proposals") or []) if p.get("status") in ("pending", "training_active", "planning", "needs_clarify")]
        if pend:
            lines.append(f"\n当前待处理提案共 **{len(pend)} 项**：" + "、".join(f"#{p['id']} {p['model_code']}" for p in pend[:5]))

    elif slash_cmd == "/规程" and active_pid:
        handled_slash = True
        sp_res = await exec_local(
            "set_inspection_spec",
            lambda: {"ok": True, "proposal": agent_runner.update_proposal_inspection_spec(active_pid, intent=slash_arg)},
            {"proposal_id": active_pid, "intent": slash_arg},
        )
        if sp_res.get("proposal"):
            staged_proposal = sp_res["proposal"]
            await send_event({"type": "proposal", "proposal": staged_proposal})
            sp = staged_proposal.get("inspection_spec") or {}
            lines.append(f"### 提案 #{active_pid} 检验规程与标注任务单已更新\n")
            lines.append(f"- **判定模式**：`{sp.get('judgement_mode')}`")
            lines.append(f"- **推荐迁移引擎**：`{sp.get('annotation_engine')}`")
            lines.append(f"- **目标类别**：`{'、'.join(sp.get('target_labels') or []) or '沿用画布框'}`")
            lines.append("\n下一步可输入 `/vlm标图` 精标第 1 张，或直接输入 `/ecc训练` 启动自动迁移训练。")

    elif slash_cmd in ("/ecc训练", "/sam3试标", "/闭环") and active_pid:
        handled_slash = True
        from hub.services import maskflow_training
        prop_cur = agent_runner.get_proposal(active_pid)
        if not prop_cur:
            lines.append(f"未找到活跃提案 #{active_pid}，请先点选右侧提案或点击左下角「+ 上传样图」。")
        else:
            if slash_cmd == "/闭环" and slash_arg:
                sp_res = await exec_local(
                    "set_inspection_spec",
                    lambda: {"ok": True, "proposal": agent_runner.update_proposal_inspection_spec(active_pid, intent=slash_arg)},
                    {"proposal_id": active_pid, "intent": slash_arg},
                )
                if sp_res.get("proposal"):
                    prop_cur = sp_res["proposal"]
            spec = prop_cur.get("inspection_spec") or {}
            eng = "sam3_pilot" if slash_cmd == "/sam3试标" else (spec.get("annotation_engine") or "ecc_transfer")
            if eng == "ecc_transfer" and not (prop_cur.get("annotations") or []):
                eng = "sam3_pilot"
            mf_res = await exec_local(
                "start_maskflow_training",
                lambda: {
                    "ok": True,
                    "job": maskflow_training.create_job(
                        prop_cur["model_code"], "detection",
                        slash_arg or "、".join(spec.get("target_labels") or []) or prop_cur.get("input_intent") or "",
                        [], proposal_media=prop_cur.get("media_path"), proposal_id=active_pid,
                        pilot_first=(eng == "sam3_pilot"), annotation_engine=eng,
                        inspection_spec=spec, template_annotations=prop_cur.get("annotations") or None,
                        board_crop_mode=spec.get("board_crop_mode") or "none", auto_epochs=True,
                    ),
                    "proposal": agent_runner.get_proposal(active_pid),
                },
                {"proposal_id": active_pid, "annotation_engine": eng},
            )
            if mf_res.get("proposal"):
                staged_proposal = mf_res["proposal"]
                await send_event({"type": "proposal", "proposal": staged_proposal})
            j = mf_res.get("job") or {}
            if mf_res.get("error"):
                lines.append(f"启动深度学习任务失败：{mf_res['error']}")
            else:
                lines.append(f"### 已启动深度学习闭环任务 #{j.get('id', '')}（`{eng}`）\n")
                lines.append(f"- **状态**：{j.get('stage_label') or j.get('status')} — {j.get('detail') or ''}")
                lines.append("- **自动化链路**：标注迁移 → YOLO11 自动训练 → 达标后自动拉回 ONNX 成包并跑通防漏检守护矩阵。")
                lines.append("\n右侧面板已自动切换为实时进度卡，完成后只需点击「批准发布」即可下发工位。")

    elif slash_cmd == "/判图":
        handled_slash = True
        ng_res = await exec_local("inspect_ng_record_images", lambda: _tool_inspect_ng_record_images(0, slash_arg), {"model_code": slash_arg})
        if ng_res.get("error"):
            lines.append(f"当前暂无可核查的 NG 记录：{ng_res['error']}")
        else:
            lines.append(f"### 最新 NG 抓拍记录：`{ng_res['sn']}`（{ng_res['model_code']} {ng_res['pack_version']}）\n")
            lines.append(f"- **工位**：{ng_res['station_id']} · **摆正角**：{ng_res['angle_deg']}° · **ECC**：{ng_res['ecc']}")
            if ng_res.get("defects"):
                lines.append("- **缺陷摘要**：" + "；".join(f"Step {d.get('step')}: {d.get('reason')}" for d in ng_res["defects"][:3]))
            imgs = ng_res.get("images") or []
            if imgs:
                gal = [{"url": im["image_url"], "caption": f"Step {im['step']}: {im['reason']}" if im.get("step") else im.get("reason", "总览图")} for im in imgs[:3]]
                lines.append("\n```gallery\n" + json.dumps(gal, ensure_ascii=False) + "\n```\n")
            lines.append("切换到 **Claude Code** 内核可由视觉模型直接看图辨别真不良与算法误判。")

    if is_tune and not handled_slash:
        # Resolve target model
        mc = (context.get("model_code") or "").strip().upper()
        if not mc:
            for p in ov.get("published_packs", []):
                if p["model_code"] in prompt:
                    mc = p["model_code"]
                    break
        if not mc and ov.get("by_model"):
            mc = min(ov["by_model"], key=lambda x: x["yield_rate"])["model_code"]
        if mc:
            await exec_local("get_factory_memory", lambda: {"memories": agent_runner.list_factory_memory(mc)}, {"model_code": mc})
            packs_info = await exec_local("get_model_packs_and_params", lambda: _tool_get_model_packs_and_params(mc), {"model_code": mc})
            cur_p = (packs_info["packs"][0].get("key_params") or {}) if packs_info.get("packs") else {}
            base_pack_id = packs_info["packs"][0]["id"] if packs_info.get("packs") else None
            if base_pack_id:
                overrides = {}
                if any(k in prompt for k in ("单色", "白光", "色偏", "颜色")):
                    overrides["disable_color_check"] = True
                    overrides["hue_diff_thresh"] = 45
                if any(k in prompt for k in ("反光", "贴膜", "串亮", "漏光")):
                    overrides["extra_px_thresh"] = max(int(cur_p.get("extra_px_thresh") or 30) + 15, 46)
                    overrides["lit_thresh"] = min(int(cur_p.get("lit_thresh") or 42) + 6, 98)
                if any(k in prompt for k in ("边缘", "容差", "偏移", "歪")) or not overrides:
                    overrides["edge_dilate_px"] = min(int(cur_p.get("edge_dilate_px") or 7) + 2, 12)
                    overrides["miss_px_thresh"] = max(int(cur_p.get("miss_px_thresh") or 22) + 12, 34)
                plugin_code = agent_runner.build_plugin_from_overrides(mc, overrides, notes=prompt[:60])
                stage_res = await exec_local(
                    "stage_tuning_proposal",
                    lambda: {
                        "ok": True,
                        "proposal": agent_runner.save_proposal(
                            model_code=mc,
                            base_pack_id=base_pack_id,
                            plugin_code=plugin_code,
                            title=f"{mc} 参数调优提案",
                            diagnosis=prompt,
                            trigger_source="agent",
                            fp_video_id=context.get("fp_video_id"),
                            result_id=context.get("result_id"),
                            session_id=session_id,
                        ),
                    },
                    {"model_code": mc, "overrides": overrides},
                )
                if stage_res.get("proposal"):
                    staged_proposal = stage_res["proposal"]
                    await send_event({"type": "proposal", "proposal": staged_proposal})
                    lines.append(f"### {mc} 候选调优提案 #{staged_proposal['id']} 已就绪\n")
                    lines.append("| 守护维度 | 测试场景 | 修改前 | 候选实测 | 结论 |")
                    lines.append("| :--- | :--- | :--- | :--- | :--- |")
                    for c in staged_proposal["matrix"]:
                        lines.append(f"| {c['group']} | {c['label']} | {c['before']} | **{c['actual']}** | {'通过' if c['passed'] else '未通过'} |")
                    lines.append("\n已在右侧打开验证与审批面板，你可以直接点击任意测试行看对比图、手工微调参数一键复测，确认无误后点击「确认发布并下发工位」。")

    if not staged_proposal and not handled_slash:
        df = await exec_local("analyze_defect_patterns", _tool_analyze_defect_patterns, {})
        k = ov["kpi"]
        lines.append("### 全厂质检态势总览\n")
        lines.append(f"累计检测 **{k['total']} 块**（PASS **{k['pass']}** / NG **{k['ng']}**），直通良率 **{k['yield_rate']}%**；待审 AI 提案 **{k['pending_proposals']} 项**。\n")
        if ov["by_model"]:
            lines.append("| 料号 | 总测 | PASS | NG | 良率 | 平均 ECC |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            citems = []
            for m in ov["by_model"]:
                lines.append(f"| **{m['model_code']}** | {m['total']} | {m['pass_cnt']} | {m['ng_cnt']} | **{m['yield_rate']}%** | {m['avg_ecc'] or '-'} |")
                citems.append({"label": m["model_code"], "value": m["yield_rate"], "color": "green" if m["yield_rate"] >= 85 else ("amber" if m["yield_rate"] >= 60 else "red")})
            lines.append("\n```chart\n" + json.dumps({"title": "各料号直通良率 (%)", "unit": "%", "items": citems}, ensure_ascii=False) + "\n```\n")
        if df["by_category"]:
            lines.append("### 高频不良分布\n")
            for c in df["by_category"][:5]:
                lines.append(f"- **{c['category']}**：{c['count']} 次")

    full_text = "\n".join(lines)
    for i in range(0, len(full_text), 30):
        if cancel_event.is_set():
            break
        await send_event({"type": "text_delta", "text": full_text[i:i + 30]})
        await asyncio.sleep(0.01)

    return {
        "text": full_text,
        "thinking": thinking_txt,
        "tools": tool_traces,
        "proposal": staged_proposal,
        "sdk_session_id": "",
        "duration_ms": round((time.time() - t_start) * 1000, 1),
        "cost_usd": None,
        "kernel_label": "本地分析引擎",
    }


async def stream_agent_turn(
    session_id: str,
    prompt: str,
    kernel: str,
    send_event,
    cancel_event: asyncio.Event,
    context: dict | None = None,
):
    ctx = context or {}
    sess = get_session_detail(session_id)
    if not sess:
        sess = create_session(title=prompt[:24] or "新分析对话", kernel=kernel or "claude_code")
        session_id = sess["id"]

    is_first_turn = len(sess.get("messages", [])) == 0
    new_title = prompt.strip().replace("\n", " ")[:28] if is_first_turn else ""
    _save_message(session_id, "user", prompt, new_title=new_title, kernel=kernel)

    await send_event({
        "type": "session_init",
        "session_id": session_id,
        "title": new_title or sess["title"],
        "kernel": kernel,
        "tools_available": list(TOOL_LABELS.keys()),
    })

    result = None
    if kernel == "claude_code":
        try:
            result = await _run_claude_code_stream(
                session_id=session_id,
                sdk_session_id=sess.get("sdk_session_id", ""),
                prompt=prompt,
                context=ctx,
                send_event=send_event,
                cancel_event=cancel_event,
            )
        except Exception as e:
            if not cancel_event.is_set():
                result = await _run_local_tool_agent_stream(
                    session_id=session_id,
                    prompt=prompt,
                    context=ctx,
                    send_event=send_event,
                    cancel_event=cancel_event,
                    fallback_note=f"Claude Code 内核暂时不可用（{e}），已自动回退至本地工具链。",
                )
    else:
        result = await _run_local_tool_agent_stream(
            session_id=session_id,
            prompt=prompt,
            context=ctx,
            send_event=send_event,
            cancel_event=cancel_event,
        )

    if not result:
        await send_event({"type": "done", "session_id": session_id, "aborted": True})
        return

    prop = result.get("proposal")
    actions = _extract_suggested_actions(result["text"], latest_proposal=prop)
    if actions:
        await send_event({"type": "actions", "actions": actions})

    meta = {
        "kernel": kernel,
        "kernel_label": result["kernel_label"],
        "duration_ms": result["duration_ms"],
        "cost_usd": result.get("cost_usd"),
        "proposal_id": prop["id"] if prop else None,
        "aborted": cancel_event.is_set(),
    }
    _save_message(
        session_id=session_id,
        role="assistant",
        content=result["text"],
        thinking=result["thinking"],
        tools=result["tools"],
        actions=actions,
        meta=meta,
        sdk_session_id=result.get("sdk_session_id", ""),
        kernel=kernel,
    )
    await send_event({
        "type": "done",
        "session_id": session_id,
        "meta": meta,
        "proposal": prop,
        "aborted": cancel_event.is_set(),
    })
