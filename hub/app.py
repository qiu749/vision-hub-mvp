import os
import json
import time
import shutil
import base64
import asyncio
import datetime
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from hub import db
from hub import agent_runner
from hub import quality_agent
from hub.services import maskflow_training, storage_gc, solution_router, vlm_annotator
from core import vision_engine as ve
from core import pack_manager as pm
from core.scenes import get_scene, list_scenes
from core.runtime.onnx_runner import inspect_onnx_bytes

db.init_db()

app = FastAPI(title="国星视觉质检中枢平台 (Vision Hub v2.0)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
DESKTOP_DIR = os.path.expanduser("~/Desktop")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
async def _start_periodic_gc():
    async def _gc_loop():
        while True:
            try:
                await asyncio.sleep(3600)
                await asyncio.to_thread(storage_gc.run_storage_gc)
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[GC LOOP ERR] {e}")
    asyncio.create_task(_gc_loop())


@app.on_event("startup")
async def _start_maskflow_jobs():
    if not maskflow_training.config()["configured"]:
        return

    async def _sync_jobs():
        while True:
            try:
                await asyncio.to_thread(maskflow_training.advance_jobs)
            except Exception as exc:
                print(f"[MaskFlow] 任务同步失败: {type(exc).__name__}")
            await asyncio.sleep(5)

    app.state.maskflow_jobs = asyncio.create_task(_sync_jobs())


@app.on_event("shutdown")
async def _stop_maskflow_jobs():
    worker = getattr(app.state, "maskflow_jobs", None)
    if worker:
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass


class ModelCreate(BaseModel):
    model_code: str
    model_name: str
    customer: str = ""
    description: str = ""


class DesktopImportReq(BaseModel):
    model_code: str
    desktop_filename: str
    video_type: str = "golden"
    notes: str = ""


class GeneratePackReq(BaseModel):
    video_id: int
    notes: str = "标准免训练自动生成"
    auto_publish: bool = True


class AssignStationReq(BaseModel):
    pack_id: int


class HeartbeatReq(BaseModel):
    station_id: str
    station_name: str = "产线1号测试工位"
    loaded_pack_id: Optional[int] = None
    loaded_model: str = ""
    loaded_version: str = ""
    mode: str = "video"


class ReportResultReq(BaseModel):
    station_id: str
    sn: str
    model_code: str
    pack_version: str
    overall: str
    ng_count: int
    checked_steps: int
    defects: list
    ecc: float
    angle_deg: float
    total_ms: float
    overview_jpg_b64: str = ""
    ng_cards_b64: list = []
    scene_type: str = "led_marquee"
    metrics: dict = {}
    reported_at: str = ""


class FlagFpReq(BaseModel):
    note: str = "产线反馈误报，需AI重新调优"


class AiOptimizeReq(BaseModel):
    model_code: str
    base_pack_id: Optional[int] = None
    result_id: Optional[int] = None
    feedback: str = ""
    disable_color: bool = False
    relax_edge: bool = False
    anti_glare: bool = False
    push_station_id: str = "STATION-01"


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(
            content=f.read(),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )


class AnalyticsAskReq(BaseModel):
    question: str
    history: list = []


def _compute_quality_analytics() -> dict:
    """Aggregate real-time factory quality metrics straight from SQLite."""
    conn = db.get_conn()
    results = [dict(r) for r in conn.execute("SELECT * FROM results ORDER BY id DESC LIMIT 300").fetchall()]
    packs = [dict(r) for r in conn.execute("SELECT model_code, version, step_count, status, source, created_at FROM packs ORDER BY id DESC").fetchall()]
    stations = [dict(r) for r in conn.execute("SELECT station_id, loaded_model, loaded_version, last_heartbeat FROM stations").fetchall()]
    fp_vids = conn.execute("SELECT COUNT(*) FROM videos WHERE video_type='fp_sample'").fetchone()[0]
    conn.close()

    total = len(results)
    pass_cnt = sum(1 for r in results if r["overall"] == "PASS")
    ng_cnt = total - pass_cnt
    fp_cnt = sum(1 for r in results if r.get("flagged_fp"))
    yield_rate = round(pass_cnt * 100.0 / total, 1) if total else 100.0

    by_model = {}
    by_station = {}
    defect_types = {}
    defect_steps = {}

    for r in results:
        mc = r["model_code"]
        m = by_model.setdefault(mc, {"model_code": mc, "total": 0, "pass": 0, "ng": 0, "fp": 0})
        m["total"] += 1
        if r["overall"] == "PASS":
            m["pass"] += 1
        else:
            m["ng"] += 1
        if r.get("flagged_fp"):
            m["fp"] += 1

        sid = r["station_id"]
        s = by_station.setdefault(sid, {"station_id": sid, "total": 0, "pass": 0, "ng": 0})
        s["total"] += 1
        if r["overall"] == "PASS":
            s["pass"] += 1
        else:
            s["ng"] += 1

        try:
            defs = json.loads(r.get("defects_json") or "[]")
        except Exception:
            defs = []
        for d in defs:
            reason = str(d.get("reason", ""))
            cat = "其他异常"
            if "死灯" in reason or "漏步" in reason:
                cat = "死灯 / 漏步"
            elif "缺灯" in reason or "不亮" in reason:
                cat = "缺灯 / 亮度不足"
            elif "串亮" in reason or "漏光" in reason:
                cat = "IC 串亮 / 漏光"
            elif "颜色" in reason or "色相" in reason:
                cat = "颜色 / 色偏"
            elif "错乱" in reason:
                cat = "灯序错乱"
            elif "图形" in reason:
                cat = "图形 / 对齐偏差"
            defect_types[cat] = defect_types.get(cat, 0) + 1
            key = f"{mc} · Step {d.get('step','?')}"
            defect_steps[key] = defect_steps.get(key, 0) + 1

    model_list = []
    for m in by_model.values():
        m["yield_rate"] = round(m["pass"] * 100.0 / m["total"], 1) if m["total"] else 0.0
        model_list.append(m)
    model_list.sort(key=lambda x: (-x["total"], x["yield_rate"]))

    station_list = []
    for s in by_station.values():
        s["yield_rate"] = round(s["pass"] * 100.0 / s["total"], 1) if s["total"] else 0.0
        station_list.append(s)

    top_defects = [{"category": k, "count": v} for k, v in sorted(defect_types.items(), key=lambda kv: -kv[1])[:6]]
    top_steps = [{"target": k, "count": v} for k, v in sorted(defect_steps.items(), key=lambda kv: -kv[1])[:6]]

    return {
        "total": total,
        "pass": pass_cnt,
        "ng": ng_cnt,
        "yield_rate": yield_rate,
        "flagged_fp": fp_cnt,
        "fp_videos": fp_vids,
        "by_model": model_list,
        "by_station": station_list,
        "top_defects": top_defects,
        "top_steps": top_steps,
        "stations_live": stations,
        "packs_count": len(packs),
    }


@app.get("/api/analytics/summary")
def get_analytics_summary():
    return _compute_quality_analytics()


@app.post("/api/analytics/ask")
async def ask_quality_agent(req: AnalyticsAskReq):
    """
    Factory Quality Analyst AI Agent (runs centrally on Vision Hub 8088 over full SQLite data).
    Uses active configured AI SDK when available, or deterministic zero-hallucination SQL analytics.
    """
    q = (req.question or "").strip()
    if not q:
        raise HTTPException(400, "请输入分析问题")
    stats = _compute_quality_analytics()
    engine = agent_runner.AGENT_CONFIG.get("engine", "offline_fast")

    # Deterministic, zero-hallucination grounded synthesis (fast + always works offline)
    def build_grounded_answer() -> str:
        lines = []
        if any(k in q for k in ["简报", "汇总", "总结", "总览", "今天", "整体", "良率"]):
            lines.append(f"【全厂质检概览】累计检测 {stats['total']} 块板（PASS {stats['pass']} / NG {stats['ng']}），综合直通良率 {stats['yield_rate']}%，其中已标记误判/反推 {stats['flagged_fp']} 条（回传视频 {stats['fp_videos']} 段）。")
            if stats["by_model"]:
                lines.append("\n【各料号良率表现】")
                for m in stats["by_model"][:5]:
                    lines.append(f"- {m['model_code']}：测 {m['total']} 块，良率 {m['yield_rate']}%（PASS {m['pass']} / NG {m['ng']}，反推 {m['fp']}）")
        if any(k in q for k in ["原因", "缺陷", "top", "Top", "不良", "步骤", "问题", "简报", "总结"]):
            if stats["top_defects"]:
                lines.append("\n【高频不良类型 Top】")
                for i, d in enumerate(stats["top_defects"][:5], 1):
                    lines.append(f"{i}. {d['category']}：{d['count']} 次")
            if stats["top_steps"]:
                lines.append("\n【高频报错步骤】")
                for s in stats["top_steps"][:4]:
                    lines.append(f"- {s['target']}（触发 {s['count']} 次）")
        if any(k in q for k in ["工位", "station", "STATION", "产线", "对比"]):
            lines.append("\n【产线工位运行对比】")
            for s in stats["by_station"]:
                lines.append(f"- {s['station_id']}：累计 {s['total']} 块，良率 {s['yield_rate']}%（PASS {s['pass']} / NG {s['ng']}）")
        if any(k in q for k in ["误报", "反推", "调优", "建议", "怎么改", "优化"]):
            lines.append("\n【工艺与算法优化建议】")
            if stats["top_defects"] and "颜色" in stats["top_defects"][0]["category"]:
                lines.append("- 首要异常为「颜色 / 色偏」：若属单色白光面板，建议在「AI 调优」中开启单色免色检（disable_color_check=True）。")
            if any("图形" in d["category"] or "缺灯" in d["category"] for d in stats["top_defects"]):
                lines.append("- 存在图形/边缘缺亮异常：建议先核查建模源视频是否选对良品板，并在压测中核验 +12.5° 倾斜对齐度（ECC 应 ≥ 0.92）。")
            if stats["flagged_fp"] > 0:
                lines.append(f"- 当前有 {stats['flagged_fp']} 条已反推误判记录，建议优先在「AI 调优」挂载反推视频跑回归并确认参数 Diff 后下发。")
        if not lines:
            lines.append(f"当前全厂累计检测 {stats['total']} 块，直通良率 {stats['yield_rate']}%（PASS {stats['pass']} / NG {stats['ng']}）。")
            if stats["top_defects"]:
                top = stats["top_defects"][0]
                lines.append(f"最主要异常为「{top['category']}」（共 {top['count']} 次）；可继续追问各料号良率、高频报错步骤、工位对比或调优建议。")
        return "\n".join(lines)

    # Optionally enhance with configured live Antigravity Gemini SDK if key is set
    if engine == "antigravity_gemini" and agent_runner.HAS_AGY_SDK and agent_runner.AGENT_CONFIG.get("gemini_api_key"):
        try:
            sel_model = (agent_runner.AGENT_CONFIG.get("gemini_model") or "").strip()
            sdk_model = None if (not sel_model or sel_model == "auto") else sel_model
            cfg = agent_runner.LocalAgentConfig(
                system_instructions="你是国星光电视觉质检中枢的资深质量数据分析师。严格依据提供的真实 JSON 统计数据回答问题，禁止编造未出现的数字，回答简洁、结构化、给出可执行产线建议。",
                api_key=agent_runner.AGENT_CONFIG["gemini_api_key"],
                model=sdk_model,
            )
            prompt = f"真实质检统计数据：\n{json.dumps(stats, ensure_ascii=False)}\n\n用户问题：{q}"
            chunks = []
            async with agent_runner.AgyAgent(cfg) as ag:
                resp = await ag.chat(prompt)
                async for tok in resp:
                    if tok:
                        chunks.append(tok)
            if chunks:
                return {"ok": True, "answer": "".join(chunks).strip(), "engine": f"Antigravity · {sdk_model or 'latest'}", "stats": stats}
        except Exception:
            pass

    return {"ok": True, "answer": build_grounded_answer(), "engine": "中枢实时 SQL 分析引擎", "stats": stats}


@app.get("/api/dashboard")
def get_dashboard():
    conn = db.get_conn()
    cur = conn.cursor()
    models_cnt = cur.execute("SELECT COUNT(*) FROM models").fetchone()[0]
    packs_cnt = cur.execute("SELECT COUNT(*) FROM packs").fetchone()[0]
    published_cnt = cur.execute("SELECT COUNT(*) FROM packs WHERE status='published'").fetchone()[0]
    res_total = cur.execute("SELECT COUNT(*) FROM results").fetchone()[0]
    res_pass = cur.execute("SELECT COUNT(*) FROM results WHERE overall='PASS'").fetchone()[0]
    fp_cnt = cur.execute("SELECT COUNT(*) FROM results WHERE flagged_fp=1").fetchone()[0]

    stations = [dict(r) for r in cur.execute("SELECT * FROM stations").fetchall()]
    now_ts = time.time()
    online_stations = 0
    for s in stations:
        if s["last_heartbeat"]:
            try:
                t = datetime.datetime.strptime(s["last_heartbeat"], "%Y-%m-%d %H:%M:%S").timestamp()
                if now_ts - t <= 12:
                    online_stations += 1
            except Exception:
                pass
    conn.close()
    yield_rate = round(res_pass * 100.0 / res_total, 1) if res_total > 0 else 100.0
    return {
        "models_cnt": models_cnt,
        "packs_cnt": packs_cnt,
        "published_cnt": published_cnt,
        "online_stations": online_stations,
        "total_stations": len(stations),
        "res_total": res_total,
        "res_pass": res_pass,
        "res_ng": res_total - res_pass,
        "yield_rate": yield_rate,
        "fp_cnt": fp_cnt,
    }


@app.get("/api/models")
def list_models():
    conn = db.get_conn()
    rows = [dict(r) for r in conn.execute("SELECT * FROM models ORDER BY created_at DESC").fetchall()]
    conn.close()
    return rows


@app.post("/api/models")
def create_model(req: ModelCreate):
    code = req.model_code.strip().upper()
    if not code:
        raise HTTPException(400, "料号编码不能为空")
    conn = db.get_conn()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO models (model_code, model_name, customer, description, created_at) VALUES (?,?,?,?,?)",
            (code, req.model_name.strip() or code, req.customer.strip(), req.description.strip(), db.now_str()),
        )
        conn.commit()
    finally:
        conn.close()
    return {"ok": True, "model_code": code}


@app.get("/api/desktop_videos")
def list_desktop_videos():
    if not os.path.isdir(DESKTOP_DIR):
        return []
    out = []
    for fn in sorted(os.listdir(DESKTOP_DIR)):
        if fn.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            fp = os.path.join(DESKTOP_DIR, fn)
            out.append({"filename": fn, "size_mb": round(os.path.getsize(fp) / (1024 * 1024), 2), "path": fp})
    return out


@app.get("/api/videos")
def list_videos():
    conn = db.get_conn()
    rows = [dict(r) for r in conn.execute("SELECT * FROM videos ORDER BY id DESC").fetchall()]
    conn.close()
    return rows


@app.post("/api/videos/push_fp")
async def push_fp_video(
    model_code: str = Form(...),
    result_id: str = Form(""),
    station_id: str = Form(""),
    sn: str = Form(""),
    note: str = Form(""),
    feedback_type: str = Form("false_positive"),
    file: UploadFile = File(...),
):
    """Receive an Edge false-positive / false-negative sample and create a linked FP Triage Session + Proposal immediately."""
    code = model_code.strip().upper()
    fb_type = "false_negative" if feedback_type == "false_negative" else "false_positive"
    safe_name = f"FP_{code}_{int(time.time())}_{os.path.basename(file.filename)}"
    dst = os.path.join(db.STORAGE_DIR, "videos", safe_name)
    with open(dst, "wb") as f:
        shutil.copyfileobj(file.file, f)

    default_note = f"产线 {station_id} {'漏检放行反推' if fb_type == 'false_negative' else '误报反推'} ({sn})"
    note_txt = note.strip() or default_note
    conn = db.get_conn()
    conn.execute(
        "INSERT OR IGNORE INTO models (model_code, model_name, customer, description, created_at) VALUES (?,?,?,?,?)",
        (code, code, "", "", db.now_str()),
    )
    cur = conn.execute(
        "INSERT INTO videos (model_code, filename, filepath, video_type, notes, uploaded_at) VALUES (?,?,?,?,?,?)",
        (code, file.filename, dst, "fp_sample", note_txt, db.now_str()),
    )
    vid_id = cur.lastrowid
    rid = int(result_id) if str(result_id).isdigit() else None
    if rid:
        conn.execute("UPDATE results SET flagged_fp=1, fp_note=? WHERE id=?", (note_txt, rid))
    conn.commit()
    conn.close()

    # Synchronously create the linked Session + Proposal shell so Edge gets exact proposal_id & session_id immediately!
    shell = agent_runner.create_fp_triage_shell(
        model_code=code,
        fp_video_id=vid_id,
        media_path=dst,
        result_id=rid,
        station_id=station_id,
        sn=sn,
        note=note_txt,
        feedback_type=fb_type,
    )
    queued = False
    if shell:
        queued = solution_router.enqueue_background_job(
            f"fp:{code}:{shell['proposal_id']}",
            agent_runner.run_fp_triage_for_proposal,
            shell["proposal_id"],
            debounce_sec=0.0,
        )

    return {
        "ok": True,
        "video_id": vid_id,
        "model_code": code,
        "result_id": rid,
        "feedback_type": fb_type,
        "proposal_id": shell["proposal_id"] if shell else None,
        "session_id": shell["session_id"] if shell else "",
        "auto_proposal_queued": queued,
    }


@app.post("/api/videos/upload")
async def upload_video(
    model_code: str = Form(...),
    video_type: str = Form("golden"),
    notes: str = Form(""),
    file: UploadFile = File(...),
):
    code = model_code.strip().upper()
    safe_name = f"{code}_{int(time.time())}_{os.path.basename(file.filename)}"
    dst = os.path.join(db.STORAGE_DIR, "videos", safe_name)
    with open(dst, "wb") as f:
        shutil.copyfileobj(file.file, f)

    conn = db.get_conn()
    conn.execute(
        "INSERT OR IGNORE INTO models (model_code, model_name, customer, description, created_at) VALUES (?,?,?,?,?)",
        (code, code, "", "", db.now_str()),
    )
    cur = conn.execute(
        "INSERT INTO videos (model_code, filename, filepath, video_type, notes, uploaded_at) VALUES (?,?,?,?,?,?)",
        (code, file.filename, dst, video_type, notes, db.now_str()),
    )
    vid_id = cur.lastrowid
    conn.commit()
    conn.close()
    return {"ok": True, "video_id": vid_id, "filepath": dst}


@app.post("/api/videos/import_desktop")
def import_desktop_video(req: DesktopImportReq):
    src = os.path.join(DESKTOP_DIR, os.path.basename(req.desktop_filename))
    if not os.path.isfile(src):
        raise HTTPException(404, f"桌面找不到视频文件: {req.desktop_filename}")
    code = req.model_code.strip().upper()
    safe_name = f"{code}_{int(time.time())}_{os.path.basename(req.desktop_filename)}"
    dst = os.path.join(db.STORAGE_DIR, "videos", safe_name)
    shutil.copy2(src, dst)

    conn = db.get_conn()
    conn.execute(
        "INSERT OR IGNORE INTO models (model_code, model_name, customer, description, created_at) VALUES (?,?,?,?,?)",
        (code, code, "", "", db.now_str()),
    )
    cur = conn.execute(
        "INSERT INTO videos (model_code, filename, filepath, video_type, notes, uploaded_at) VALUES (?,?,?,?,?,?)",
        (code, req.desktop_filename, dst, req.video_type, req.notes or "从桌面快捷导入", db.now_str()),
    )
    vid_id = cur.lastrowid
    conn.commit()
    conn.close()
    return {"ok": True, "video_id": vid_id, "filepath": dst}


def _next_version(conn, model_code: str) -> str:
    cnt = conn.execute("SELECT COUNT(*) FROM packs WHERE model_code=?", (model_code,)).fetchone()[0]
    return f"V1.{cnt}"


@app.post("/api/packs/generate")
def generate_pack(req: GeneratePackReq):
    conn = db.get_conn()
    vid = conn.execute("SELECT * FROM videos WHERE id=?", (req.video_id,)).fetchone()
    if not vid:
        conn.close()
        raise HTTPException(404, "样板视频不存在")

    model_code = vid["model_code"]
    version = _next_version(conn, model_code)
    conn.close()

    try:
        tmpl = ve.learn_template_from_video(vid["filepath"], target_w=560)
    except Exception as e:
        raise HTTPException(400, f"自动建模失败: {e}")

    zip_name = f"PKG_{model_code}_{version}_{int(time.time())}.zip"
    zip_path = os.path.join(db.STORAGE_DIR, "packs", zip_name)
    manifest = pm.build_algorithm_pack_zip(model_code, version, tmpl, zip_path, notes=req.notes)

    prev_name = f"PREV_{model_code}_{version}_{int(time.time())}.png"
    prev_rel = f"previews/{prev_name}"
    prev_path = os.path.join(db.STORAGE_DIR, prev_rel)
    import cv2
    cv2.imwrite(prev_path, tmpl["preview_bgr"])

    status = "published" if req.auto_publish else "draft"
    conn = db.get_conn()
    if req.auto_publish:
        conn.execute("UPDATE packs SET status='archived' WHERE model_code=? AND status='published'", (model_code,))
    cur = conn.execute(
        """INSERT INTO packs (model_code, version, zip_path, preview_path, step_count, lit_thresh, fps, is_nondark, status, source, notes, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            model_code,
            version,
            zip_path,
            prev_rel,
            manifest["step_count"],
            manifest["lit_thresh"],
            manifest["fps"],
            1 if manifest["is_nondark"] else 0,
            status,
            "auto_engine",
            req.notes,
            db.now_str(),
        ),
    )
    pack_id = cur.lastrowid
    conn.commit()
    conn.close()
    return {"ok": True, "pack_id": pack_id, "version": version, "manifest": manifest}


@app.post("/api/packs/upload_zip")
async def upload_antigravity_pack(
    notes: str = Form("由反重力 AI 定制生成"),
    auto_publish: bool = Form(True),
    file: UploadFile = File(...),
):
    tmp_name = f"UPLOAD_{int(time.time())}_{os.path.basename(file.filename)}"
    dst = os.path.join(db.STORAGE_DIR, "packs", tmp_name)
    with open(dst, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        loaded = pm.load_algorithm_pack_zip(dst)
    except Exception as e:
        os.remove(dst)
        raise HTTPException(400, f"算法包校验失败(或被安全沙箱拦截): {e}")

    manifest = loaded["manifest"]
    model_code = manifest["model_code"].strip().upper()
    conn = db.get_conn()
    version = manifest.get("version") or _next_version(conn, model_code)
    # Ensure unique version string if same version re-uploaded
    dup = conn.execute("SELECT COUNT(*) FROM packs WHERE model_code=? AND version=?", (model_code, version)).fetchone()[0]
    if dup > 0:
        version = _next_version(conn, model_code)

    prev_rel = ""
    if loaded["preview_bytes"]:
        prev_rel = f"previews/PREV_{model_code}_{version}_{int(time.time())}.png"
        with open(os.path.join(db.STORAGE_DIR, prev_rel), "wb") as pf:
            pf.write(loaded["preview_bytes"])

    conn.execute(
        "INSERT OR IGNORE INTO models (model_code, model_name, customer, description, created_at) VALUES (?,?,?,?,?)",
        (model_code, model_code, "", "", db.now_str()),
    )
    status = "published" if auto_publish else "draft"
    if auto_publish:
        conn.execute("UPDATE packs SET status='archived' WHERE model_code=? AND status='published'", (model_code,))
    cur = conn.execute(
        """INSERT INTO packs (model_code, version, zip_path, preview_path, step_count, lit_thresh, fps, is_nondark, status, source, notes, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            model_code,
            version,
            dst,
            prev_rel,
            manifest.get("step_count", len(loaded["steps"])),
            manifest.get("lit_thresh", 38),
            manifest.get("fps", 30.0),
            1 if manifest.get("is_nondark") else 0,
            status,
            "antigravity_ai",
            notes or manifest.get("notes", "反重力定制上传"),
            db.now_str(),
        ),
    )
    pack_id = cur.lastrowid
    conn.commit()
    conn.close()
    return {"ok": True, "pack_id": pack_id, "model_code": model_code, "version": version}


@app.get("/api/packs")
def list_packs():
    conn = db.get_conn()
    rows = [dict(r) for r in conn.execute("SELECT * FROM packs ORDER BY id DESC").fetchall()]
    conn.close()
    return rows


@app.post("/api/packs/{pack_id}/publish")
def publish_pack(pack_id: int):
    conn = db.get_conn()
    row = conn.execute("SELECT * FROM packs WHERE id=?", (pack_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, "算法包不存在")
    conn.execute("UPDATE packs SET status='archived' WHERE model_code=? AND status='published'", (row["model_code"],))
    conn.execute("UPDATE packs SET status='published' WHERE id=?", (pack_id,))
    conn.commit()
    conn.close()
    return {"ok": True}


@app.get("/api/packs/{pack_id}/download")
def download_pack(pack_id: int):
    conn = db.get_conn()
    row = conn.execute("SELECT * FROM packs WHERE id=?", (pack_id,)).fetchone()
    conn.close()
    if not row or not os.path.isfile(row["zip_path"]):
        raise HTTPException(404, "算法包文件不存在")
    sha = row["sha256_zip"] or pm.compute_file_sha256(row["zip_path"])
    return FileResponse(
        row["zip_path"],
        filename=f"PKG_{row['model_code']}_{row['version']}.zip",
        headers={"X-Pack-Sha256": sha},
    )


@app.get("/api/antigravity_prompt/{model_code}")
def get_antigravity_prompt(model_code: str):
    code = model_code.strip().upper()
    conn = db.get_conn()
    vids = [dict(r) for r in conn.execute("SELECT * FROM videos WHERE model_code=? ORDER BY id DESC", (code,)).fetchall()]
    fps = [dict(r) for r in conn.execute("SELECT * FROM results WHERE model_code=? AND flagged_fp=1 ORDER BY id DESC LIMIT 5", (code,)).fetchall()]
    conn.close()
    vid_lines = "\n".join([f"  - [{v['video_type']}] {v['filepath']} ({v['notes']})" for v in vids]) or "  - (请先上传该料号样板视频)"
    fp_lines = "\n".join([f"  - SN={f['sn']} 版本={f['pack_version']} 原因={f['defects_json']} 备注={f['fp_note']}" for f in fps]) or "  - 暂无误报反馈"
    prompt = (
        f"请帮我为国星光电料号【{code}】重新生成/优化标准视觉检测算法包（.zip）：\n"
        f"1. 样板视频路径：\n{vid_lines}\n"
        f"2. 产线反馈的误报/问题记录：\n{fp_lines}\n"
        f"3. 请基于 {os.path.join(db.BASE_DIR, 'core', 'pack_manager.py')} 的标准算法包格式生成新版 .zip（含 manifest.json / recipe_params.json / template_golden.npz / custom_plugin.py），并在上述所有视频上回归验证确认 0 误报后，直接调用 http://localhost:8088/api/packs/upload_zip 上传发布！"
    )
    return {"model_code": code, "prompt": prompt}


@app.get("/api/stations")
def list_stations():
    conn = db.get_conn()
    rows = [dict(r) for r in conn.execute("SELECT * FROM stations ORDER BY station_id").fetchall()]
    packs = {r["id"]: dict(r) for r in conn.execute("SELECT id, model_code, version, status, scene_type FROM packs").fetchall()}
    conn.close()
    now_ts = time.time()
    for s in rows:
        online = False
        if s["last_heartbeat"]:
            try:
                t = datetime.datetime.strptime(s["last_heartbeat"], "%Y-%m-%d %H:%M:%S").timestamp()
                online = (now_ts - t) <= 12
            except Exception:
                pass
        s["online"] = online
        tp = packs.get(s["target_pack_id"])
        s["target_label"] = f"{tp['model_code']} ({tp['version']})" if tp else "未指派"
        s["scene_type"] = tp.get("scene_type", "led_marquee") if tp else "led_marquee"
        lkg = packs.get(s.get("lkg_pack_id"))
        s["lkg_label"] = f"{lkg['model_code']} ({lkg['version']})" if lkg else ""
        s["canary_total"] = int(s.get("canary_total") or 0)
        s["canary_done"] = int(s.get("canary_done") or 0)
        s["consec_ng"] = int(s.get("consec_ng") or 0)
        s["overkill_alert"] = s["consec_ng"] >= 5
    return rows


@app.post("/api/stations/heartbeat")
def station_heartbeat(req: HeartbeatReq, request: Request):
    ip = request.client.host if request.client else "127.0.0.1"
    conn = db.get_conn()
    existing = conn.execute("SELECT * FROM stations WHERE station_id=?", (req.station_id,)).fetchone()
    if existing:
        conn.execute(
            """UPDATE stations SET station_name=?, loaded_pack_id=?, loaded_model=?, loaded_version=?, last_heartbeat=?, ip_addr=?, mode=?
               WHERE station_id=?""",
            (req.station_name, req.loaded_pack_id, req.loaded_model, req.loaded_version, db.now_str(), ip, req.mode, req.station_id),
        )
        target_pack_id = existing["target_pack_id"]
    else:
        latest = conn.execute("SELECT id FROM packs WHERE status='published' ORDER BY id DESC LIMIT 1").fetchone()
        target_pack_id = latest["id"] if latest else None
        conn.execute(
            """INSERT INTO stations (station_id, station_name, target_pack_id, loaded_pack_id, loaded_model, loaded_version, last_heartbeat, ip_addr, mode)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (req.station_id, req.station_name, target_pack_id, req.loaded_pack_id, req.loaded_model, req.loaded_version, db.now_str(), ip, req.mode),
        )
    conn.commit()

    target_pack = None
    if target_pack_id:
        row = conn.execute("SELECT id, model_code, version, step_count, notes, scene_type, sha256_zip FROM packs WHERE id=?", (target_pack_id,)).fetchone()
        if row:
            target_pack = dict(row)
    conn.close()
    return {"ok": True, "target_pack": target_pack}


@app.post("/api/stations/{station_id}/assign")
def assign_station_pack(station_id: str, req: AssignStationReq):
    conn = db.get_conn()
    p = conn.execute("SELECT * FROM packs WHERE id=?", (req.pack_id,)).fetchone()
    if not p:
        conn.close()
        raise HTTPException(404, "算法包不存在")
    st = conn.execute("SELECT * FROM stations WHERE station_id=?", (station_id,)).fetchone()
    if not st:
        conn.execute(
            "INSERT INTO stations (station_id, station_name, target_pack_id, consec_ng) VALUES (?,?,?,0)",
            (station_id, station_id, req.pack_id),
        )
    else:
        prev_id = st["target_pack_id"]
        if prev_id and prev_id != req.pack_id:
            conn.execute(
                "UPDATE stations SET lkg_pack_id=?, target_pack_id=?, canary_total=0, canary_done=0, consec_ng=0 WHERE station_id=?",
                (prev_id, req.pack_id, station_id),
            )
        else:
            conn.execute(
                "UPDATE stations SET target_pack_id=?, canary_total=0, canary_done=0, consec_ng=0 WHERE station_id=?",
                (req.pack_id, station_id),
            )
    conn.commit()
    conn.close()
    return {"ok": True, "station_id": station_id, "assigned": f"{p['model_code']} {p['version']}"}


@app.post("/api/stations/{station_id}/rollback")
def rollback_station_pack(station_id: str):
    """One-click instant LKG rollback when a Canary release causes consecutive NG overkill."""
    conn = db.get_conn()
    st = conn.execute("SELECT * FROM stations WHERE station_id=?", (station_id,)).fetchone()
    if not st:
        conn.close()
        raise HTTPException(404, "工位不存在")
    lkg_id = st["lkg_pack_id"]
    if not lkg_id:
        conn.close()
        raise HTTPException(400, "该工位暂无可回滚的上一稳定版本 (LKG)")
    p = conn.execute("SELECT * FROM packs WHERE id=?", (lkg_id,)).fetchone()
    if not p:
        conn.close()
        raise HTTPException(404, "上一稳定版本算法包已被清理")
    conn.execute(
        "UPDATE stations SET target_pack_id=?, canary_total=0, canary_done=0, consec_ng=0 WHERE station_id=?",
        (lkg_id, station_id),
    )
    conn.commit()
    conn.close()
    return {"ok": True, "station_id": station_id, "rolled_back_to": f"{p['model_code']} {p['version']}", "pack_id": lkg_id}


@app.get("/api/models/studio")
def get_models_studio():
    """Model-centric unified view combining models, sample videos, and all versioned packs."""
    conn = db.get_conn()
    models = [dict(r) for r in conn.execute("SELECT * FROM models ORDER BY created_at DESC").fetchall()]
    videos = [dict(r) for r in conn.execute("SELECT * FROM videos ORDER BY id DESC").fetchall()]
    packs = [dict(r) for r in conn.execute("SELECT * FROM packs ORDER BY id DESC").fetchall()]
    conn.close()

    by_code = {}
    for m in models:
        by_code[m["model_code"]] = {**m, "videos": [], "packs": [], "active_pack": None}
    for v in videos:
        c = v["model_code"]
        if c not in by_code:
            by_code[c] = {"model_code": c, "model_name": c, "customer": "", "description": "", "created_at": v["uploaded_at"], "videos": [], "packs": [], "active_pack": None}
        by_code[c]["videos"].append(v)
    for p in packs:
        c = p["model_code"]
        if c not in by_code:
            by_code[c] = {"model_code": c, "model_name": c, "customer": "", "description": "", "created_at": p["created_at"], "videos": [], "packs": [], "active_pack": None}
        by_code[c]["packs"].append(p)
        if p["status"] == "published" and by_code[c]["active_pack"] is None:
            by_code[c]["active_pack"] = p
    for item in by_code.values():
        if item["active_pack"] is None and item["packs"]:
            item["active_pack"] = item["packs"][0]
    return list(by_code.values())


def _safe_remove_storage_file(path_str: str):
    if not path_str:
        return
    try:
        norm_root = os.path.normpath(db.STORAGE_DIR)
        full = path_str if os.path.isabs(path_str) else os.path.join(db.STORAGE_DIR, path_str)
        norm_full = os.path.normpath(full)
        if norm_full.startswith(norm_root) and os.path.isfile(norm_full):
            os.remove(norm_full)
    except Exception:
        pass


@app.delete("/api/packs/{pack_id}")
def delete_pack(pack_id: int):
    conn = db.get_conn()
    p = conn.execute("SELECT * FROM packs WHERE id=?", (pack_id,)).fetchone()
    if not p:
        conn.close()
        raise HTTPException(404, "算法包不存在")
    mc = p["model_code"]
    ver = p["version"]
    zip_path = p["zip_path"]
    was_published = (p["status"] == "published")

    # Find fallback pack for the same model if any remains
    fallback = conn.execute(
        "SELECT id FROM packs WHERE model_code=? AND id!=? ORDER BY (status='published') DESC, id DESC LIMIT 1",
        (mc, pack_id),
    ).fetchone()
    fallback_id = fallback["id"] if fallback else None

    if was_published and fallback_id:
        conn.execute("UPDATE packs SET status='published' WHERE id=?", (fallback_id,))

    # Safely detach or fallback any station referencing this pack
    conn.execute(
        "UPDATE stations SET target_pack_id=?, canary_total=0, canary_done=0, consec_ng=0 WHERE target_pack_id=?",
        (fallback_id, pack_id),
    )
    conn.execute("UPDATE stations SET lkg_pack_id=NULL WHERE lkg_pack_id=?", (pack_id,))
    conn.execute("DELETE FROM packs WHERE id=?", (pack_id,))
    conn.commit()
    conn.close()

    _safe_remove_storage_file(zip_path)
    return {
        "ok": True,
        "deleted_pack_id": pack_id,
        "model_code": mc,
        "version": ver,
        "promoted_pack_id": fallback_id if was_published else None,
    }


@app.delete("/api/models/{model_code}")
def delete_model(model_code: str):
    code = model_code.strip()
    if not code:
        raise HTTPException(400, "缺少料号编码")
    conn = db.get_conn()
    packs = conn.execute("SELECT id, zip_path, preview_path FROM packs WHERE model_code=?", (code,)).fetchall()
    pack_ids = [r["id"] for r in packs]
    for pid in pack_ids:
        conn.execute(
            "UPDATE stations SET target_pack_id=NULL, canary_total=0, canary_done=0, consec_ng=0 WHERE target_pack_id=?",
            (pid,),
        )
        conn.execute("UPDATE stations SET lkg_pack_id=NULL WHERE lkg_pack_id=?", (pid,))
    conn.execute("DELETE FROM packs WHERE model_code=?", (code,))
    conn.execute("DELETE FROM videos WHERE model_code=?", (code,))
    conn.execute("DELETE FROM annotations WHERE model_code=?", (code,))
    conn.execute("DELETE FROM training_jobs WHERE model_code=?", (code,))
    conn.execute("DELETE FROM ai_proposals WHERE model_code=?", (code,))
    conn.execute("DELETE FROM models WHERE model_code=?", (code,))
    conn.commit()
    conn.close()

    for r in packs:
        _safe_remove_storage_file(r["zip_path"])
        _safe_remove_storage_file(r["preview_path"])
    return {"ok": True, "model_code": code, "deleted_packs": len(pack_ids)}


@app.get("/api/results")
def list_results(limit: int = 80, overall: str = "", model_code: str = "", q: str = ""):
    conn = db.get_conn()
    sql = "SELECT * FROM results WHERE 1=1"
    args = []
    if overall in ("PASS", "NG", "ENV_WARN"):
        sql += " AND overall=?"
        args.append(overall)
    if model_code:
        sql += " AND model_code=?"
        args.append(model_code)
    if q:
        sql += " AND (sn LIKE ? OR model_code LIKE ? OR defects_json LIKE ?)"
        like = f"%{q}%"
        args.extend([like, like, like])
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(limit)
    rows = [dict(r) for r in conn.execute(sql, args).fetchall()]
    conn.close()
    for r in rows:
        try:
            r["defects"] = json.loads(r["defects_json"])
            r["ng_cards"] = json.loads(r["ng_cards_json"])
        except Exception:
            r["defects"] = []
            r["ng_cards"] = []
    return rows


@app.post("/api/results/report")
def report_result(req: ReportResultReq):
    created_at = (req.reported_at or "").strip() or db.now_str()
    conn = db.get_conn()
    # Idempotency check for Edge Outbox reconnect replay
    if req.reported_at:
        dup = conn.execute(
            "SELECT id FROM results WHERE station_id=? AND sn=? AND created_at=?",
            (req.station_id, req.sn, created_at),
        ).fetchone()
        if dup:
            conn.close()
            return {"ok": True, "result_id": dup["id"], "deduplicated": True}

    ts = int(time.time() * 1000)
    img_rel = ""
    if req.overview_jpg_b64:
        img_rel = f"results/RES_{req.station_id}_{ts}.jpg"
        with open(os.path.join(db.STORAGE_DIR, img_rel), "wb") as f:
            f.write(base64.b64decode(req.overview_jpg_b64))

    saved_cards = []
    for idx, card in enumerate(req.ng_cards_b64[:6]):
        c_rel = f"results/NG_{req.station_id}_{ts}_{idx}.jpg"
        with open(os.path.join(db.STORAGE_DIR, c_rel), "wb") as f:
            f.write(base64.b64decode(card["jpg_b64"]))
        saved_cards.append({"step": card["step"], "reason": card["reason"], "image_rel": c_rel})

    cur = conn.execute(
        """INSERT INTO results (station_id, sn, model_code, pack_version, overall, ng_count, checked_steps, defects_json, ecc, angle_deg, total_ms, image_rel, ng_cards_json, scene_type, metrics_json, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            req.station_id,
            req.sn,
            req.model_code,
            req.pack_version,
            req.overall,
            req.ng_count,
            req.checked_steps,
            json.dumps(req.defects, ensure_ascii=False),
            req.ecc,
            req.angle_deg,
            req.total_ms,
            img_rel,
            json.dumps(saved_cards, ensure_ascii=False),
            req.scene_type or "led_marquee",
            json.dumps(req.metrics or {}, ensure_ascii=False),
            created_at,
        ),
    )
    rid = cur.lastrowid

    # Update Canary progress & consecutive-NG overkill counter (ENV_WARN never triggers overkill!)
    st = conn.execute("SELECT canary_total, canary_done, consec_ng FROM stations WHERE station_id=?", (req.station_id,)).fetchone()
    if st:
        ct = int(st["canary_total"] or 0)
        cd = int(st["canary_done"] or 0)
        cng = int(st["consec_ng"] or 0)
        if req.overall == "PASS":
            cng = 0
            if ct > 0 and cd < ct:
                cd += 1
        elif req.overall == "NG":
            cng += 1
            if ct > 0 and cd < ct:
                cd += 1
        conn.execute(
            "UPDATE stations SET canary_done=?, consec_ng=? WHERE station_id=?",
            (cd, cng, req.station_id),
        )

    conn.commit()
    conn.close()
    return {"ok": True, "result_id": rid}


@app.post("/api/results/{result_id}/flag_fp")
def flag_false_positive(result_id: int, req: FlagFpReq):
    conn = db.get_conn()
    conn.execute("UPDATE results SET flagged_fp=1, fp_note=? WHERE id=?", (req.note, result_id))
    conn.commit()
    conn.close()
    return {"ok": True}


@app.post("/api/packs/ai_optimize")
def ai_optimize_pack(req: AiOptimizeReq):
    """
    In-page Headless AI Optimization (zero need to open Antigravity IDE!):
    Reads user's plain Chinese feedback + base pack, automatically synthesizes
    a sandboxed custom_plugin.py & tuned recipe_params.json, builds a new .zip version,
    publishes it, and optionally hot-pushes straight to the station!
    """
    code = req.model_code.strip().upper()
    conn = db.get_conn()
    if req.base_pack_id:
        base_row = conn.execute("SELECT * FROM packs WHERE id=?", (req.base_pack_id,)).fetchone()
    else:
        base_row = conn.execute(
            "SELECT * FROM packs WHERE model_code=? ORDER BY (status='published') DESC, id DESC LIMIT 1",
            (code,),
        ).fetchone()
    if not base_row:
        conn.close()
        raise HTTPException(404, f"找不到料号 {code} 的基础算法包")

    if req.result_id:
        conn.execute("UPDATE results SET flagged_fp=1, fp_note=? WHERE id=?", (req.feedback or "已一键AI优化", req.result_id))

    version = _next_version(conn, code)
    conn.close()

    loaded = pm.load_algorithm_pack_zip(base_row["zip_path"])
    fb = (req.feedback or "").strip()

    # Smart intent parsing from Chinese feedback + quick checkboxes (in production, calls internal Qwen/DeepSeek API)
    turn_off_color = req.disable_color or any(k in fb for k in ["单色", "白光", "颜色", "色相", "偏色"])
    relax_edge = req.relax_edge or any(k in fb for k in ["容差", "偏移", "透视", "边缘", "细线", "漏步", "放宽"])
    boost_glare = req.anti_glare or any(k in fb for k in ["反光", "贴膜", "亮区", "串亮", "漏光"])

    changes = []
    override_lines = []
    if turn_off_color:
        override_lines.append('    params["disable_color_check"] = True')
        override_lines.append('    params["hue_diff_thresh"] = 180.0')
        changes.append("关闭单色板色相误报检测")
    if relax_edge:
        new_dil = min(13, int(loaded["params"].get("edge_dilate_px", 7)) + 3)
        new_mpx = min(60, int(loaded["params"].get("miss_px_thresh", 22)) + 15)
        override_lines.append(f'    params["edge_dilate_px"] = {new_dil}')
        override_lines.append(f'    params["miss_px_thresh"] = {new_mpx}')
        override_lines.append('    params["miss_ratio_thresh"] = 0.30')
        changes.append(f"放宽无夹具边缘容差(膨胀={new_dil}px, 缺亮阈值={new_mpx}px)")
    if boost_glare:
        new_th = min(115, int(loaded["params"].get("lit_thresh", 55)) + 12)
        new_ext = min(90, int(loaded["params"].get("extra_px_thresh", 30)) + 25)
        override_lines.append(f'    params["lit_thresh"] = {new_th}')
        override_lines.append(f'    params["extra_px_thresh"] = {new_ext}')
        changes.append(f"增强抗贴膜反光(阈值={new_th}, 串亮阈值={new_ext}px)")

    if not override_lines:
        # Default gentle tuning if user gave generic feedback
        override_lines.append('    params["edge_dilate_px"] = 9')
        override_lines.append('    params["miss_px_thresh"] = 30')
        changes.append("自动综合放宽微小偏差容差")

    plugin_code = (
        '"""\n'
        f'由中枢平台后台 AI 引擎自动生成的定制算法插件 ({code} {version})\n'
        f'优化依据: {fb or "一键智能纠偏"}\n'
        f'调优动作: {"; ".join(changes)}\n'
        '"""\n\n'
        'def override_params(params: dict) -> dict:\n'
        + "\n".join(override_lines) + "\n"
        '    return params\n\n'
        'def post_filter_defects(defects: list, context: dict) -> list:\n'
        + ('    defects = [d for d in defects if "颜色错误" not in d.get("reason", "")]\n' if turn_off_color else '')
        + '    return defects\n'
    )

    # Re-pack into new version .zip and verify sandbox execution immediately!
    preview_bgr = None
    if loaded.get("preview_bytes"):
        import numpy as np, cv2
        preview_bgr = cv2.imdecode(np.frombuffer(loaded["preview_bytes"], np.uint8), cv2.IMREAD_COLOR)
    else:
        preview_bgr = loaded["vfull"]

    tmpl_data = {
        "params": loaded["params"],
        "vfull": loaded["vfull"],
        "cluster_mask": loaded["cluster_mask"],
        "steps": loaded["steps"],
        "preview_bgr": preview_bgr,
    }
    notes_str = f"AI一键优化: {' + '.join(changes)}"
    zip_name = f"PKG_{code}_{version}_{int(time.time())}.zip"
    zip_path = os.path.join(db.STORAGE_DIR, "packs", zip_name)
    manifest = pm.build_algorithm_pack_zip(code, version, tmpl_data, zip_path, custom_plugin_code=plugin_code, notes=notes_str)
    # Sandbox self-test before publishing
    pm.load_algorithm_pack_zip(zip_path)

    conn = db.get_conn()
    conn.execute("UPDATE packs SET status='archived' WHERE model_code=? AND status='published'", (code,))
    cur = conn.execute(
        """INSERT INTO packs (model_code, version, zip_path, preview_path, step_count, lit_thresh, fps, is_nondark, status, source, notes, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            code, version, zip_path, base_row["preview_path"],
            manifest["step_count"], manifest["lit_thresh"], manifest["fps"],
            1 if manifest["is_nondark"] else 0, "published", "antigravity_ai", notes_str, db.now_str(),
        ),
    )
    new_pack_id = cur.lastrowid
    if req.push_station_id:
        conn.execute("UPDATE stations SET target_pack_id=? WHERE station_id=?", (new_pack_id, req.push_station_id))
    conn.commit()
    conn.close()

    return {
        "ok": True,
        "pack_id": new_pack_id,
        "model_code": code,
        "version": version,
        "changes": changes,
        "plugin_code": plugin_code,
        "pushed_to": req.push_station_id,
    }


@app.get("/api/files/{subpath:path}")
def serve_storage_file(subpath: str):
    full = os.path.normpath(os.path.join(db.STORAGE_DIR, subpath))
    if not full.startswith(os.path.normpath(db.STORAGE_DIR)) or not os.path.isfile(full):
        raise HTTPException(404, "文件不存在")
    return FileResponse(full)


class AgentCfgReq(BaseModel):
    engine: str = "offline_fast"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-4-neon"
    codex_bin: str = ""
    codex_model: str = ""
    codex_api_key: str = ""
    codex_base_url: str = ""
    claude_bin: str = ""
    claude_model: str = ""
    claude_api_key: str = ""
    openai_base_url: str = "http://127.0.0.1:11434/v1"
    openai_api_key: str = "sk-local"
    openai_model: str = "qwen2.5-coder:32b"


def _mask_secret(k: str) -> str:
    if not k:
        return ""
    return (k[:6] + "..." + k[-4:]) if len(k) > 12 else "***"


@app.get("/api/agent_config")
def get_agent_config():
    cfg = dict(agent_runner.AGENT_CONFIG)
    cfg.update(agent_runner.get_runtime_capabilities())
    for field in ("gemini_api_key", "codex_api_key", "claude_api_key"):
        raw = cfg.get(field, "")
        cfg["has_" + field] = bool(raw)
        cfg[field] = _mask_secret(raw)
    cfg["has_gemini_key"] = cfg["has_gemini_api_key"]
    return cfg


@app.post("/api/agent_config")
def save_agent_config(req: AgentCfgReq):
    agent_runner.AGENT_CONFIG["engine"] = req.engine
    for field in ("gemini_api_key", "codex_api_key", "claude_api_key"):
        val = getattr(req, field, "")
        if val and not val.endswith("***") and "..." not in val:
            agent_runner.AGENT_CONFIG[field] = val.strip()
    agent_runner.AGENT_CONFIG["gemini_model"] = req.gemini_model.strip() or "gemini-4-neon"
    if req.codex_bin.strip():
        agent_runner.AGENT_CONFIG["codex_bin"] = req.codex_bin.strip()
    agent_runner.AGENT_CONFIG["codex_model"] = req.codex_model.strip()
    agent_runner.AGENT_CONFIG["codex_base_url"] = req.codex_base_url.strip()
    if req.claude_bin.strip():
        agent_runner.AGENT_CONFIG["claude_bin"] = req.claude_bin.strip()
    agent_runner.AGENT_CONFIG["claude_model"] = req.claude_model.strip()
    agent_runner.AGENT_CONFIG["openai_base_url"] = req.openai_base_url.strip()
    if req.openai_api_key:
        agent_runner.AGENT_CONFIG["openai_api_key"] = req.openai_api_key.strip()
    agent_runner.AGENT_CONFIG["openai_model"] = req.openai_model.strip()
    return {"ok": True, "engine": req.engine}


class CommitCandidateReq(BaseModel):
    model_code: str
    base_pack_id: int
    plugin_code: str
    notes: str = "AI调优确认发布"
    push_station_id: str = "STATION-01"


@app.get("/api/packs/{pack_id}/inspect_context")
def get_pack_inspect_context(pack_id: int):
    conn = db.get_conn()
    pack = conn.execute("SELECT * FROM packs WHERE id=?", (pack_id,)).fetchone()
    if not pack:
        conn.close()
        raise HTTPException(404, "算法包不存在")
    vids = [dict(r) for r in conn.execute("SELECT id, filename, video_type, notes FROM videos WHERE model_code=? ORDER BY id DESC", (pack["model_code"],)).fetchall()]
    conn.close()
    loaded = pm.load_algorithm_pack_zip(pack["zip_path"])
    return {
        "pack_id": pack["id"],
        "model_code": pack["model_code"],
        "version": pack["version"],
        "preview_path": pack["preview_path"],
        "params": loaded["params"],
        "plugin_code": loaded["plugin_code"],
        "manifest": loaded["manifest"],
        "videos": vids,
    }


SCENARIO_META = {
    "normal": ("标准良品直通", "PASS"),
    "tilt": ("无夹具倾斜 (+12.5°)", "PASS"),
    "brightness": ("环境光波动 (-14% 暗光)", "PASS"),
    "dead_led": ("死灯/漏步注入", "NG"),
    "extra_led": ("IC 串亮/漏光注入", "NG"),
    "color_shift": ("色偏/混料注入 (+65°)", "AUTO_COLOR"),
    "swap_order": ("灯序错乱注入", "NG"),
}


class ConfirmStepsReq(BaseModel):
    excluded_steps: list[int] = []


class VerifyScenarioReq(BaseModel):
    scenario: str = "tilt"


@app.get("/api/packs/{pack_id}/steps_preview")
def get_pack_steps_preview(pack_id: int):
    """Render compact thumbnails for every extracted step so engineer can inspect & confirm key steps."""
    import cv2
    import numpy as np

    conn = db.get_conn()
    pack = conn.execute("SELECT * FROM packs WHERE id=?", (pack_id,)).fetchone()
    conn.close()
    if not pack:
        raise HTTPException(404, "算法包不存在")

    loaded = pm.load_algorithm_pack_zip(pack["zip_path"])
    vfull = loaded["vfull"]
    steps = loaded["steps"]
    lit_th = int(loaded["params"].get("lit_thresh", 38))
    vfull_lit = max(1, int((vfull.max(axis=2) > lit_th).sum()))
    dim_bg = (vfull.astype(np.float32) * 0.20).astype(np.uint8)

    out_steps = []
    n = len(steps)
    key_stride = max(1, n // 10)
    for i, st in enumerate(steps):
        vis = np.clip(dim_bg.astype(np.float32) + st["img"].astype(np.float32) * 1.45, 0, 255).astype(np.uint8)
        x1, y1, x2, y2 = st["bbox"]
        cv2.rectangle(vis, (max(0, x1 - 3), max(0, y1 - 3)), (x2 + 3, y2 + 3), (40, 235, 90), 2)
        h, w = vis.shape[:2]
        tw = 340
        th = max(1, int(h * tw / max(1, w)))
        thumb = cv2.resize(vis, (tw, th), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 78])
        is_full = (st["area"] / float(vfull_lit)) >= 0.45
        is_key = (i == 0) or (i == n - 1) or is_full or (i % key_stride == 0)
        out_steps.append({
            "step_no": i + 1,
            "area": int(st["area"]),
            "dur_s": round(float(st.get("dur_s", 0.0)), 2),
            "is_full_on": is_full,
            "is_key": is_key,
            "thumb_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            "full_url": f"/api/packs/{pack_id}/step_image/{i + 1}",
        })

    return {
        "pack_id": pack_id,
        "model_code": pack["model_code"],
        "version": pack["version"],
        "total_steps": n,
        "steps": out_steps,
    }


@app.get("/api/packs/{pack_id}/step_image/{step_no}")
def get_pack_step_full_image(pack_id: int, step_no: int):
    """Serve a crisp high-resolution annotated image for a single step in the Lightbox viewer."""
    import cv2
    import numpy as np
    from fastapi.responses import Response

    conn = db.get_conn()
    pack = conn.execute("SELECT * FROM packs WHERE id=?", (pack_id,)).fetchone()
    conn.close()
    if not pack:
        raise HTTPException(404, "算法包不存在")

    loaded = pm.load_algorithm_pack_zip(pack["zip_path"])
    steps = loaded["steps"]
    idx = step_no - 1
    if idx < 0 or idx >= len(steps):
        raise HTTPException(404, "步骤不存在")

    vfull = loaded["vfull"]
    st = steps[idx]
    dim_bg = (vfull.astype(np.float32) * 0.24).astype(np.uint8)
    vis = np.clip(dim_bg.astype(np.float32) + st["img"].astype(np.float32) * 1.45, 0, 255).astype(np.uint8)
    h, w = vis.shape[:2]
    scale = 920.0 / max(1, w)
    vis_hi = cv2.resize(vis, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    x1, y1, x2, y2 = [int(v * scale) for v in st["bbox"]]
    cv2.rectangle(vis_hi, (max(0, x1 - 4), max(0, y1 - 4)), (x2 + 4, y2 + 4), (40, 235, 90), 2)
    _, buf = cv2.imencode(".jpg", vis_hi, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/packs/{pack_id}/confirm_steps")
def confirm_pack_steps(pack_id: int, req: ConfirmStepsReq):
    """Confirm extracted steps (and optionally exclude spurious glare/transition steps, rebuilding pack)."""
    import cv2
    import numpy as np

    conn = db.get_conn()
    pack = conn.execute("SELECT * FROM packs WHERE id=?", (pack_id,)).fetchone()
    if not pack:
        conn.close()
        raise HTTPException(404, "算法包不存在")

    excl = set(int(x) for x in req.excluded_steps)
    loaded = pm.load_algorithm_pack_zip(pack["zip_path"])
    if not excl:
        note = pack["notes"] or "自动建模"
        if "步骤已确认" not in note:
            note = note + " · 步骤已确认"
        conn.execute("UPDATE packs SET notes=? WHERE id=?", (note, pack_id))
        conn.commit()
        conn.close()
        return {"ok": True, "pack_id": pack_id, "step_count": len(loaded["steps"]), "excluded": 0, "preview_url": f"/api/files/{pack['preview_path']}"}

    kept = [st for i, st in enumerate(loaded["steps"]) if (i + 1) not in excl]
    if len(kept) < 1:
        conn.close()
        raise HTTPException(400, "至少保留 1 个检测步骤")

    for idx, st in enumerate(kept):
        st["step_id"] = idx + 1
    new_vfull = np.zeros_like(loaded["vfull"])
    for st in kept:
        new_vfull = np.maximum(new_vfull, st["img"])

    params = dict(loaded["params"])
    params["step_count"] = len(kept)
    if loaded.get("preview_bytes"):
        prev_bgr = cv2.imdecode(np.frombuffer(loaded["preview_bytes"], np.uint8), cv2.IMREAD_COLOR)
    else:
        prev_bgr = np.clip(new_vfull.astype(np.float32) * 1.45, 0, 255).astype(np.uint8)

    tmpl_data = {
        "params": params,
        "vfull": new_vfull,
        "cluster_mask": loaded["cluster_mask"],
        "steps": kept,
        "preview_bgr": prev_bgr,
    }
    note = f"步骤已人工确认({len(kept)}步, 剔除{len(excl)}步)"
    pm.build_algorithm_pack_zip(
        pack["model_code"], pack["version"], tmpl_data, pack["zip_path"],
        custom_plugin_code=loaded.get("plugin_code"), notes=note,
    )
    conn.execute("UPDATE packs SET step_count=?, notes=? WHERE id=?", (len(kept), note, pack_id))
    conn.commit()
    conn.close()
    return {
        "ok": True,
        "pack_id": pack_id,
        "step_count": len(kept),
        "excluded": len(excl),
        "preview_url": f"/api/files/{pack['preview_path']}",
    }


@app.post("/api/packs/{pack_id}/verify_scenario")
def verify_pack_scenario(pack_id: int, req: VerifyScenarioReq):
    """Run a targeted stress/defect test scenario on a pack and save visual proof."""
    import cv2

    sc = (req.scenario or "tilt").strip()
    if sc not in SCENARIO_META:
        raise HTTPException(400, f"未知测试场景: {sc}")
    label, exp_raw = SCENARIO_META[sc]

    conn = db.get_conn()
    pack = conn.execute("SELECT * FROM packs WHERE id=?", (pack_id,)).fetchone()
    if not pack:
        conn.close()
        raise HTTPException(404, "算法包不存在")
    vid = conn.execute(
        "SELECT * FROM videos WHERE model_code=? ORDER BY (video_type='golden') DESC, id DESC LIMIT 1",
        (pack["model_code"],),
    ).fetchone()
    conn.close()
    if not vid or not os.path.isfile(vid["filepath"]):
        raise HTTPException(404, "找不到该料号的样板视频")

    loaded = pm.load_algorithm_pack_zip(pack["zip_path"])
    expected = ("PASS" if loaded["params"].get("disable_color_check") else "NG") if exp_raw == "AUTO_COLOR" else exp_raw

    frames, fps = ve.load_video_frames(vid["filepath"], target_w=int(loaded["params"].get("target_w", 560)))
    res = pm.run_pack_inspection(
        loaded, frames, fps,
        simulate_tilt=(sc == "tilt"),
        simulate_defect=(None if sc in ("normal", "tilt") else sc),
    )

    ts = int(time.time() * 1000)
    ov_rel = f"results/VERIFY_{pack['model_code']}_{sc}_{ts}.jpg"
    cv2.imwrite(os.path.join(db.STORAGE_DIR, ov_rel), res["overview_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 86])

    ng_cards = []
    for idx, c in enumerate(res.get("ng_cards", [])[:4]):
        c_rel = f"results/VERIFY_NG_{pack['model_code']}_{sc}_{ts}_{idx}.jpg"
        cv2.imwrite(os.path.join(db.STORAGE_DIR, c_rel), c["img_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 86])
        ng_cards.append({"step": c["step"], "reason": c["reason"], "url": f"/api/files/{c_rel}"})

    return {
        "ok": True,
        "scenario": sc,
        "label": label,
        "expected": expected,
        "actual": res["overall"],
        "passed_expectation": (res["overall"] == expected),
        "ng_count": res["ng_count"],
        "checked_steps": res["checked_steps"],
        "angle_deg": res["angle_deg"],
        "ecc": res["ecc"],
        "total_ms": res["total_ms"],
        "defects": res["defects"][:6],
        "overview_url": f"/api/files/{ov_rel}",
        "ng_cards": ng_cards,
    }


@app.websocket("/ws/preview_pack_detect")
async def ws_preview_pack_detect(ws: WebSocket):
    """
    Live frame-by-frame detection effect playback right inside Vision Hub 8088.
    Supports ALL 7 test scenarios (normal, tilt, brightness, dead_led, extra_led,
    color_shift, swap_order) with real-time annotated video streaming + saved proof.
    """
    import asyncio
    import cv2
    import numpy as np
    from core.realtime_inspector import RealtimeInspectionSession

    await ws.accept()
    try:
        cfg = await ws.receive_json()
        pack_id = int(cfg.get("pack_id") or 0)
        sc = (cfg.get("scenario") or "normal").strip()
        speed = float(cfg.get("speed") or 2.2)

        label, exp_raw = SCENARIO_META.get(sc, ("标准良品直通", "PASS"))

        conn = db.get_conn()
        pack = conn.execute("SELECT * FROM packs WHERE id=?", (pack_id,)).fetchone()
        if not pack:
            conn.close()
            await ws.send_json({"type": "error", "msg": "算法包不存在"})
            return
        vid = conn.execute(
            "SELECT * FROM videos WHERE model_code=? ORDER BY (video_type='golden') DESC, id DESC LIMIT 1",
            (pack["model_code"],),
        ).fetchone()
        conn.close()
        if not vid or not os.path.isfile(vid["filepath"]):
            await ws.send_json({"type": "error", "msg": "找不到样板视频"})
            return

        loaded = pm.load_algorithm_pack_zip(pack["zip_path"])
        expected = ("PASS" if loaded["params"].get("disable_color_check") else "NG") if exp_raw == "AUTO_COLOR" else exp_raw
        tw = int(loaded["params"].get("target_w", 560))
        stop_req = False

        async def check_stop():
            nonlocal stop_req
            try:
                msg = await asyncio.wait_for(ws.receive_text(), timeout=0.001)
                if "stop" in msg:
                    stop_req = True
            except asyncio.TimeoutError:
                pass
            except Exception:
                stop_req = True

        # Unified zero-preload direct streaming path for ALL 7 scenarios (<100ms first frame!)
        await ws.send_json({"type": "status", "msg": f"正在启动「{label}」实时检测流..."})
        cap = cv2.VideoCapture(vid["filepath"])
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        th, tw_ref = loaded["vfull"].shape[:2]

        # Precompute fault-injection target directly from pack steps (<1ms, zero video preload)
        lit_th = int(loaded["params"]["lit_thresh"])
        vfull_a = max(1, int((loaded["vfull"].max(axis=2) > lit_th).sum()))
        pack_steps = loaded["steps"]
        mid_idxs = [i for i, s in enumerate(pack_steps) if 2 <= i <= len(pack_steps) - 2 and s["area"] < vfull_a * 0.35]
        if not mid_idxs and len(pack_steps) >= 4:
            mid_idxs = list(range(1, len(pack_steps) - 1))

        inj_cfg = {}
        if sc == "dead_led" and mid_idxs:
            inj_cfg["sd"] = pack_steps[mid_idxs[len(mid_idxs) // 2]]
        elif sc == "extra_led" and len(mid_idxs) >= 2:
            sa = pack_steps[mid_idxs[len(mid_idxs) // 3]]
            non_ov = [pack_steps[ci] for ci in mid_idxs if np.logical_and(sa["mask"] > 0, pack_steps[ci]["mask"] > 0).sum() == 0]
            sb = max(non_ov, key=lambda s: s["area"]) if non_ov else pack_steps[mid_idxs[-1]]
            inj_cfg["sa"] = sa
            inj_cfg["inj"] = (np.maximum(sb["img"], 210) * (sb["mask"][:, :, None] > 0)).astype(np.int16)
        elif sc == "color_shift" and mid_idxs:
            ti = max(mid_idxs, key=lambda i: pack_steps[i]["mean_sat"])
            inj_cfg["sc_st"] = pack_steps[ti]
            inj_cfg["m_sc"] = pack_steps[ti]["mask"] > 0
        elif sc == "swap_order" and len(mid_idxs) >= 2:
            ia = mid_idxs[len(mid_idxs) // 2]
            ib = ia + 1 if ia + 1 < len(pack_steps) else ia - 1
            sa, sb = pack_steps[ia], pack_steps[ib]
            inj_cfg["sa"], inj_cfg["sb"] = sa, sb
            inj_cfg["inj_a"] = (sa["img"] * sa["mask"][:, :, None]).astype(np.int16)
            inj_cfg["inj_b"] = (sb["img"] * sb["mask"][:, :, None]).astype(np.int16)

        session = RealtimeInspectionSession(loaded, fps=fps)
        send_every = max(1, int(round(fps / 20.0)))
        frame_interval = (1.0 / max(12.0, fps)) / max(0.5, speed)
        fidx = 0
        bg_ref = None
        try:
            while not stop_req:
                ret, raw = await asyncio.to_thread(cap.read)
                if not ret:
                    break
                if raw.shape[1] != tw_ref or raw.shape[0] != th:
                    raw = cv2.resize(raw, (tw_ref, th), interpolation=cv2.INTER_AREA)

                # Track unlit per-pixel background on the fly before fault window
                if sc in ("dead_led", "swap_order"):
                    if bg_ref is None:
                        bg_ref = raw.copy()
                    else:
                        guard_start = inj_cfg["sd"]["start"] if sc == "dead_led" and "sd" in inj_cfg else (
                            min(inj_cfg["sa"]["start"], inj_cfg["sb"]["start"]) if "sa" in inj_cfg else 0
                        )
                        if fidx < guard_start:
                            bg_ref = np.minimum(bg_ref, raw)

                if sc == "tilt":
                    M = cv2.getRotationMatrix2D((tw_ref / 2.0, th / 2.0), 12.5, 1.0)
                    M[0, 2] += tw_ref * 0.04
                    M[1, 2] -= th * 0.03
                    raw = cv2.warpAffine(raw, M, (tw_ref, th), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
                elif sc == "brightness":
                    raw = np.clip(raw.astype(np.float32) * 0.86, 0, 255).astype(np.uint8)
                elif sc == "dead_led" and "sd" in inj_cfg:
                    sd = inj_cfg["sd"]
                    if sd["start"] <= fidx < sd["end"]:
                        x1, y1, x2, y2 = sd["bbox"]
                        ya, yb = max(0, y1 - 4), min(th, y2 + 5)
                        xa, xb = max(0, x1 - 4), min(tw_ref, x2 + 5)
                        raw = raw.copy()
                        raw[ya:yb, xa:xb] = bg_ref[ya:yb, xa:xb]
                elif sc == "extra_led" and "sa" in inj_cfg:
                    sa = inj_cfg["sa"]
                    if sa["start"] <= fidx < sa["end"]:
                        raw = np.clip(raw.astype(np.int16) + inj_cfg["inj"], 0, 255).astype(np.uint8)
                elif sc == "color_shift" and "sc_st" in inj_cfg:
                    sc_st = inj_cfg["sc_st"]
                    if sc_st["start"] <= fidx < sc_st["end"]:
                        m_sc = inj_cfg["m_sc"]
                        hsv = cv2.cvtColor(raw, cv2.COLOR_BGR2HSV)
                        hsv[:, :, 0] = np.where(m_sc, (hsv[:, :, 0].astype(np.int16) + 65) % 180, hsv[:, :, 0]).astype(np.uint8)
                        hsv[:, :, 1] = np.where(m_sc, np.maximum(hsv[:, :, 1], 215), hsv[:, :, 1])
                        raw = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                elif sc == "swap_order" and "sa" in inj_cfg:
                    sa, sb = inj_cfg["sa"], inj_cfg["sb"]
                    if sa["start"] <= fidx < sa["end"]:
                        raw = np.clip(bg_ref.astype(np.int16) + inj_cfg["inj_b"], 0, 255).astype(np.uint8)
                    elif sb["start"] <= fidx < sb["end"]:
                        raw = np.clip(bg_ref.astype(np.int16) + inj_cfg["inj_a"], 0, 255).astype(np.uint8)

                fidx += 1
                t0 = time.time()
                out = await asyncio.to_thread(session.process_frame, raw)
                if (fidx % send_every == 0) or len(out["events"]) > 0 or fidx == 1:
                    _, buf = cv2.imencode(".jpg", out["vis_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 76])
                    await ws.send_json({
                        "type": "frame",
                        "jpg_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                        "pct": round(min(100.0, fidx * 100.0 / max(1, total_frames)), 1),
                        "step": out["step"],
                        "total_steps": out["total_steps"],
                        "ng_count": out["ng_count"],
                        "angle_deg": out["angle_deg"],
                        "ecc": out["ecc"],
                        "events": out["events"],
                    })
                    await check_stop()
                dt = time.time() - t0
                if frame_interval - dt > 0.002:
                    await asyncio.sleep(min(frame_interval - dt, 0.04))
        finally:
            cap.release()

        if stop_req:
            await ws.send_json({"type": "aborted"})
            return

        await ws.send_json({"type": "status", "msg": "正在汇总判定结果..."})
        final_res = await asyncio.to_thread(session.finalize)
        plugin_ns = loaded.get("plugin_ns", {})
        if "post_filter_defects" in plugin_ns:
            final_res["defects"] = plugin_ns["post_filter_defects"](final_res["defects"], {"manifest": loaded["manifest"]})
            final_res["ng_count"] = len(final_res["defects"])
            final_res["overall"] = "PASS" if final_res["ng_count"] == 0 else "NG"

        ts = int(time.time() * 1000)
        ov_rel = f"results/VERIFY_{pack['model_code']}_{sc}_{ts}.jpg"
        cv2.imwrite(os.path.join(db.STORAGE_DIR, ov_rel), final_res["overview_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 86])
        _, ov = cv2.imencode(".jpg", final_res["overview_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 86])

        await ws.send_json({
            "type": "final",
            "scenario": sc,
            "label": label,
            "expected": expected,
            "actual": final_res["overall"],
            "overall": final_res["overall"],
            "passed_expectation": (final_res["overall"] == expected),
            "ng_count": final_res["ng_count"],
            "checked_steps": final_res["checked_steps"],
            "angle_deg": final_res["angle_deg"],
            "ecc": final_res["ecc"],
            "total_ms": final_res["total_ms"],
            "defects": final_res["defects"][:6],
            "overview_url": f"/api/files/{ov_rel}",
            "overview_b64": base64.b64encode(ov.tobytes()).decode("ascii"),
        })
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "msg": str(e)})
        except Exception:
            pass


@app.post("/api/packs/{pack_id}/quick_verify")
def quick_verify_pack(pack_id: int, simulate_tilt: bool = True):
    """Run immediate real-video (+12.5° tilt) verification on a newly built or existing pack."""
    conn = db.get_conn()
    pack = conn.execute("SELECT * FROM packs WHERE id=?", (pack_id,)).fetchone()
    if not pack:
        conn.close()
        raise HTTPException(404, "算法包不存在")
    vid = conn.execute(
        "SELECT * FROM videos WHERE model_code=? ORDER BY (video_type='golden') DESC, id DESC LIMIT 1",
        (pack["model_code"],),
    ).fetchone()
    conn.close()
    if not vid or not os.path.isfile(vid["filepath"]):
        raise HTTPException(404, "找不到该料号的样板视频")

    loaded = pm.load_algorithm_pack_zip(pack["zip_path"])
    ev = agent_runner.run_regression_with_evidence(
        pack_id, loaded.get("plugin_code", ""), vid["filepath"], simulate_tilt=simulate_tilt
    )
    if not ev.get("ok"):
        raise HTTPException(400, ev.get("error", "实测失败"))
    return ev


@app.post("/api/agent_tune/commit")
def commit_agent_tune(req: CommitCandidateReq):
    try:
        out = agent_runner.commit_candidate_pack(
            req.model_code.strip().upper(),
            req.base_pack_id,
            req.plugin_code,
            req.notes,
            req.push_station_id,
        )
        return out
    except Exception as e:
        raise HTTPException(400, str(e))


@app.websocket("/ws/build_model")
async def ws_build_model(ws: WebSocket):
    """Streaming 4-stage New Model Builder with real-time progress and ROI template preview."""
    import asyncio
    import cv2

    await ws.accept()
    try:
        req = await ws.receive_json()
        code = req.get("model_code", "").strip().upper()
        notes = req.get("notes", "").strip()
        src = req.get("source_type", "desktop")
        if not code:
            await ws.send_json({"type": "error", "msg": "请填写料号编码"})
            return

        # Stage 1: Import video
        await ws.send_json({"type": "step", "idx": 1, "pct": 18, "title": "读取样板视频流", "detail": "解析视频分辨率与帧率..."})
        if src == "desktop":
            desk_fn = os.path.basename(req.get("desktop_filename", ""))
            src_path = os.path.join(DESKTOP_DIR, desk_fn)
            if not os.path.isfile(src_path):
                await ws.send_json({"type": "error", "msg": f"桌面找不到视频: {desk_fn}"})
                return
            safe_name = f"{code}_{int(time.time())}_{desk_fn}"
            dst = os.path.join(db.STORAGE_DIR, "videos", safe_name)
            await asyncio.to_thread(shutil.copy2, src_path, dst)
            conn = db.get_conn()
            conn.execute(
                "INSERT OR IGNORE INTO models (model_code, model_name, customer, description, created_at) VALUES (?,?,?,?,?)",
                (code, code, "", "", db.now_str()),
            )
            cur = conn.execute(
                "INSERT INTO videos (model_code, filename, filepath, video_type, notes, uploaded_at) VALUES (?,?,?,?,?,?)",
                (code, desk_fn, dst, "golden", notes or "桌面导入", db.now_str()),
            )
            vid_id = cur.lastrowid
            conn.commit()
            conn.close()
            vpath = dst
        else:
            vid_id = int(req.get("video_id") or 0)
            conn = db.get_conn()
            vrow = conn.execute("SELECT * FROM videos WHERE id=?", (vid_id,)).fetchone()
            conn.close()
            if not vrow or not os.path.isfile(vrow["filepath"]):
                await ws.send_json({"type": "error", "msg": "上传视频未就绪"})
                return
            vpath = vrow["filepath"]

        cap = cv2.VideoCapture(vpath)
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        vfps = round(float(cap.get(cv2.CAP_PROP_FPS) or 30.0), 1)
        vcnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        await ws.send_json({
            "type": "step", "idx": 2, "pct": 42,
            "title": "自动扣底与 LED 面板定位",
            "detail": f"视频 {vw}×{vh} · {vfps}fps · {vcnt} 帧，正在识别暗箱/反光模式...",
        })

        # Stage 2 & 3: Learn template
        tmpl = await asyncio.to_thread(ve.learn_template_from_video, vpath, 560)
        m_steps = len(tmpl["steps"])
        m_th = tmpl["params"]["lit_thresh"]
        m_nd = tmpl["params"].get("is_nondark", False)

        # Save preview image early so UI can reveal it smoothly
        conn = db.get_conn()
        version = _next_version(conn, code)
        conn.close()

        prev_name = f"PREV_{code}_{version}_{int(time.time())}.png"
        prev_rel = f"previews/{prev_name}"
        prev_path = os.path.join(db.STORAGE_DIR, prev_rel)
        cv2.imwrite(prev_path, tmpl["preview_bgr"])

        await ws.send_json({
            "type": "step", "idx": 3, "pct": 78,
            "title": "提取跑马灯步骤与像素级 ROI",
            "detail": f"已识别 {m_steps} 个步骤 · 阈值 {m_th} · {'非全黑抗反光' if m_nd else '暗箱模式'}",
            "preview_url": f"/api/files/{prev_rel}",
        })
        await asyncio.sleep(0.25)

        # Stage 4: Package zip & store
        await ws.send_json({"type": "step", "idx": 4, "pct": 94, "title": "封装标准 .zip 算法包", "detail": f"写入 {code} {version} 模板与参数..."})
        zip_name = f"PKG_{code}_{version}_{int(time.time())}.zip"
        zip_path = os.path.join(db.STORAGE_DIR, "packs", zip_name)
        manifest = await asyncio.to_thread(
            pm.build_algorithm_pack_zip, code, version, tmpl, zip_path, notes=notes or "自动建模"
        )

        conn = db.get_conn()
        conn.execute("UPDATE packs SET status='archived' WHERE model_code=? AND status='published'", (code,))
        cur = conn.execute(
            """INSERT INTO packs (model_code, version, zip_path, preview_path, step_count, lit_thresh, fps, is_nondark, status, source, notes, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                code, version, zip_path, prev_rel,
                manifest["step_count"], manifest["lit_thresh"], manifest["fps"],
                1 if manifest["is_nondark"] else 0, "published", "auto_engine",
                notes or "自动建模", db.now_str(),
            ),
        )
        pack_id = cur.lastrowid
        conn.commit()
        conn.close()

        await ws.send_json({
            "type": "done",
            "pct": 100,
            "pack_id": pack_id,
            "model_code": code,
            "version": version,
            "manifest": manifest,
            "preview_url": f"/api/files/{prev_rel}",
        })
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "msg": str(e)})
        except Exception:
            pass


@app.websocket("/ws/agent_tune")
async def ws_agent_tune(ws: WebSocket):
    """Live streaming WebSocket for Multi-SDK AI Workbench tuning + Before/After regression proof."""
    await ws.accept()
    try:
        req = await ws.receive_json()
        model_code = req["model_code"].strip().upper()
        base_pack_id = req.get("base_pack_id")
        result_id = req.get("result_id")

        conn = db.get_conn()
        if not base_pack_id:
            row = conn.execute(
                "SELECT id FROM packs WHERE model_code=? ORDER BY (status='published') DESC, id DESC LIMIT 1",
                (model_code,),
            ).fetchone()
            base_pack_id = row["id"] if row else None
        if result_id:
            conn.execute("UPDATE results SET flagged_fp=1, fp_note=? WHERE id=?", (req.get("feedback", "AI调优"), result_id))
            conn.commit()
        conn.close()

        if not base_pack_id:
            await ws.send_json({"type": "error", "text": f"找不到料号 {model_code} 的基础算法包"})
            return

        async def send_ev(ev):
            await ws.send_json(ev)

        await agent_runner.run_streaming_agent_optimization(
            model_code=model_code,
            base_pack_id=int(base_pack_id),
            feedback=req.get("feedback", ""),
            disable_color=bool(req.get("disable_color", False)),
            relax_edge=bool(req.get("relax_edge", False)),
            anti_glare=bool(req.get("anti_glare", False)),
            push_station_id=req.get("push_station_id", "STATION-01"),
            send_event=send_ev,
            auto_publish=bool(req.get("auto_publish", False)),
            history=req.get("history") or [],
            engine_override=req.get("engine_override", ""),
            fp_video_id=req.get("fp_video_id"),
        )
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "text": str(e)})
        except Exception:
            pass


# =========================================================================
# STANDARD QUALITY AGENT (CLAUDE CODE KERNEL + PERSISTENT THREADS + WS STREAM)
# =========================================================================

class CreateAgentSessionReq(BaseModel):
    title: str = "新分析对话"
    kernel: str = "claude_code"


@app.get("/api/agent/sessions")
def api_list_agent_sessions():
    caps = agent_runner.get_runtime_capabilities()
    return {
        "sessions": quality_agent.list_sessions(40),
        "default_kernel": "claude_code" if caps.get("claude_installed") else "local_fast",
        "claude_ready": bool(caps.get("claude_installed")),
        "claude_model": agent_runner.AGENT_CONFIG.get("claude_model") or "默认模型",
        "tools": [
            {"name": k, "label": v}
            for k, v in quality_agent.TOOL_LABELS.items()
        ],
    }


@app.post("/api/agent/sessions")
def api_create_agent_session(req: CreateAgentSessionReq):
    return quality_agent.create_session(title=req.title or "新分析对话", kernel=req.kernel or "claude_code")


@app.get("/api/agent/sessions/{session_id}")
def api_get_agent_session(session_id: str):
    detail = quality_agent.get_session_detail(session_id)
    if not detail:
        raise HTTPException(404, "对话会话不存在")
    return detail


@app.delete("/api/agent/sessions/{session_id}")
def api_delete_agent_session(session_id: str):
    quality_agent.delete_session(session_id)
    return {"ok": True}


@app.websocket("/ws/agent_chat")
async def ws_agent_chat(ws: WebSocket):
    """Standard streaming Agent WebSocket (Claude Code kernel default + real-time stop/cancel)."""
    import asyncio

    await ws.accept()
    cancel_ev = asyncio.Event()
    run_task: asyncio.Task | None = None

    async def send_ev(ev: dict):
        try:
            await ws.send_json(ev)
        except Exception:
            cancel_ev.set()

    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except Exception:
                continue
            mtype = msg.get("type")
            if mtype == "stop":
                cancel_ev.set()
                continue
            if mtype == "message":
                prompt = (msg.get("prompt") or "").strip()
                if not prompt:
                    continue
                if run_task and not run_task.done():
                    cancel_ev.set()
                    try:
                        await asyncio.wait_for(run_task, timeout=2.0)
                    except Exception:
                        pass
                cancel_ev = asyncio.Event()
                session_id = (msg.get("session_id") or "").strip()
                kernel = (msg.get("kernel") or "claude_code").strip()
                context = msg.get("context") or {}
                run_task = asyncio.create_task(
                    quality_agent.stream_agent_turn(
                        session_id=session_id,
                        prompt=prompt,
                        kernel=kernel,
                        send_event=send_ev,
                        cancel_event=cancel_ev,
                        context=context,
                    )
                )
    except WebSocketDisconnect:
        cancel_ev.set()
    except Exception as e:
        cancel_ev.set()
        try:
            await ws.send_json({"type": "error", "text": str(e)})
        except Exception:
            pass
    finally:
        if run_task and not run_task.done():
            cancel_ev.set()
            run_task.cancel()


# =========================================================================
# AI-NATIVE PROPOSALS (PROACTIVE / AGENT STAGED) & FACTORY MEMORY APIs
# =========================================================================

class RetestProposalReq(BaseModel):
    overrides: dict = {}
    notes: str = ""


class ApproveProposalReq(BaseModel):
    push_station_id: str = "STATION-01"
    save_memory: bool = True
    canary_total: int = 20


class CreateMemoryReq(BaseModel):
    scope: str = "global"
    title: str
    content: str
    category: str = "manual_rule"
    scene_type: str = "all"


class ClarifyProposalReq(BaseModel):
    scene_type: str


class UpdateAnnotationsReq(BaseModel):
    boxes: list


class VlmAnnotateReq(BaseModel):
    proposal_id: Optional[int] = None
    media_path: str = ""
    scene_type: str = "terminal_wiring"
    intent: str = ""
    use_vlm: bool = True


@app.get("/api/scenes")
def api_list_scenes():
    return list_scenes()


@app.get("/api/system/health")
def api_system_health():
    health = storage_gc.get_disk_health()
    conn = db.get_conn()
    pending_props = conn.execute("SELECT COUNT(*) FROM ai_proposals WHERE status IN ('pending','needs_clarify','planning','need_training_data','training_active')").fetchone()[0]
    alert_stations = conn.execute("SELECT COUNT(*) FROM stations WHERE consec_ng >= 5").fetchone()[0]
    conn.close()
    health["pending_proposals"] = pending_props
    health["overkill_alert_stations"] = alert_stations
    return health


@app.post("/api/system/gc")
def api_run_storage_gc():
    return storage_gc.run_storage_gc()


@app.post("/api/intake/check_media")
async def api_intake_check_media(file: UploadFile = File(...)):
    """Instant (<0.5s) S0 deterministic media quality check before planning."""
    tmp_name = f"CHK_{int(time.time() * 1000)}_{os.path.basename(file.filename)}"
    tmp_path = os.path.join(db.STORAGE_DIR, "keyframes", tmp_name)
    with open(tmp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        res = await asyncio.to_thread(solution_router.check_media_intake, tmp_path)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
    return res


@app.post("/api/intake/submit")
async def api_intake_submit(
    model_code: str = Form(""),
    intent: str = Form(""),
    forced_scene: str = Form(""),
    trigger_source: str = Form("hub_intake"),
    desktop_filename: str = Form(""),
    session_id: str = Form(""),
    use_vlm: bool = Form(True),
    sync_run: bool = Form(False),
    file: Optional[UploadFile] = File(None),
):
    """Unified Intent-to-Pack entry point (video or static photo from 8089 Edge, 8088 Hub Wizard, or AI Chat Composer)."""
    code = (model_code or f"NEW-{int(time.time()) % 10000}").strip().upper()
    dst = ""
    if file and file.filename:
        safe_name = f"INTAKE_{code}_{int(time.time())}_{os.path.basename(file.filename)}"
        dst = os.path.join(db.STORAGE_DIR, "videos", safe_name)
        with open(dst, "wb") as f:
            shutil.copyfileobj(file.file, f)
    elif desktop_filename:
        src = os.path.join(DESKTOP_DIR, os.path.basename(desktop_filename))
        if not os.path.isfile(src):
            raise HTTPException(404, f"桌面找不到素材文件: {desktop_filename}")
        safe_name = f"INTAKE_{code}_{int(time.time())}_{os.path.basename(desktop_filename)}"
        dst = os.path.join(db.STORAGE_DIR, "videos", safe_name)
        shutil.copy2(src, dst)
    else:
        raise HTTPException(400, "请上传样板视频/照片或选择桌面素材")

    res = await asyncio.to_thread(
        solution_router.submit_intake,
        model_code=code,
        media_path=dst,
        intent=intent,
        forced_scene=forced_scene.strip(),
        trigger_source=trigger_source,
        use_vlm=use_vlm,
        sync_run=sync_run,
        session_id=session_id.strip(),
    )
    return res


@app.post("/api/proposals/{proposal_id}/clarify")
async def api_clarify_proposal(proposal_id: int, req: ClarifyProposalReq):
    try:
        return await asyncio.to_thread(solution_router.resolve_clarification, proposal_id, req.scene_type.strip(), True)
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/proposals/{proposal_id}/override_route")
async def api_override_proposal_route(proposal_id: int, req: ClarifyProposalReq):
    """Switch scene route (e.g. surface_defect <-> terminal_wiring) and re-run S2->S4 with VLM pre-annotation."""
    try:
        return await asyncio.to_thread(solution_router.resolve_clarification, proposal_id, req.scene_type.strip(), True)
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/proposals/{proposal_id}/annotations")
async def api_update_proposal_annotations(proposal_id: int, req: UpdateAnnotationsReq):
    try:
        return await asyncio.to_thread(solution_router.update_proposal_annotations_and_reverify, proposal_id, req.boxes)
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/api/proposals/{proposal_id}/steps_preview")
def api_proposal_steps_preview(proposal_id: int):
    """Serve key-step thumbnails for a led_marquee proposal (from draft_zip_path or base_pack_id)."""
    import cv2
    import numpy as np

    prop = agent_runner.get_proposal(proposal_id)
    if not prop:
        raise HTTPException(404, "提案不存在")
    zp = prop.get("draft_zip_path") or ""
    if (not zp or not os.path.isfile(zp)) and prop.get("base_pack_id"):
        conn = db.get_conn()
        pr = conn.execute("SELECT zip_path FROM packs WHERE id=?", (prop["base_pack_id"],)).fetchone()
        conn.close()
        zp = pr["zip_path"] if pr else ""
    if not zp or not os.path.isfile(zp):
        return {"proposal_id": proposal_id, "total_steps": 0, "steps": []}

    loaded = pm.load_algorithm_pack_zip(zp)
    if loaded["manifest"].get("scene_type", "led_marquee") != "led_marquee" or loaded.get("vfull") is None:
        return {"proposal_id": proposal_id, "total_steps": 0, "steps": []}

    vfull = loaded["vfull"]
    steps = loaded["steps"]
    lit_th = int(loaded["params"].get("lit_thresh", 38))
    vfull_lit = max(1, int((vfull.max(axis=2) > lit_th).sum()))
    dim_bg = (vfull.astype(np.float32) * 0.20).astype(np.uint8)
    n = len(steps)
    key_stride = max(1, n // 8)
    out_steps = []
    for i, st in enumerate(steps):
        vis = np.clip(dim_bg.astype(np.float32) + st["img"].astype(np.float32) * 1.45, 0, 255).astype(np.uint8)
        x1, y1, x2, y2 = st["bbox"]
        cv2.rectangle(vis, (max(0, x1 - 3), max(0, y1 - 3)), (x2 + 3, y2 + 3), (40, 235, 90), 2)
        h, w = vis.shape[:2]
        tw = 300
        th = max(1, int(h * tw / max(1, w)))
        thumb = cv2.resize(vis, (tw, th), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 76])
        is_full = (st["area"] / float(vfull_lit)) >= 0.45
        is_key = (i == 0) or (i == n - 1) or is_full or (i % key_stride == 0)
        out_steps.append({
            "step_no": i + 1,
            "area": int(st["area"]),
            "dur_s": round(float(st.get("dur_s", 0.0)), 2),
            "is_full_on": is_full,
            "is_key": is_key,
            "thumb_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            "full_url": f"/api/proposals/{proposal_id}/step_image/{i + 1}",
        })
    return {"proposal_id": proposal_id, "total_steps": n, "steps": out_steps}


@app.get("/api/proposals/{proposal_id}/step_image/{step_no}")
def api_proposal_step_image(proposal_id: int, step_no: int):
    import cv2
    import numpy as np

    prop = agent_runner.get_proposal(proposal_id)
    if not prop:
        raise HTTPException(404, "提案不存在")
    zp = prop.get("draft_zip_path") or ""
    if (not zp or not os.path.isfile(zp)) and prop.get("base_pack_id"):
        conn = db.get_conn()
        pr = conn.execute("SELECT zip_path FROM packs WHERE id=?", (prop["base_pack_id"],)).fetchone()
        conn.close()
        zp = pr["zip_path"] if pr else ""
    if not zp or not os.path.isfile(zp):
        raise HTTPException(404, "算法包文件不存在")
    loaded = pm.load_algorithm_pack_zip(zp)
    steps = loaded.get("steps") or []
    idx = step_no - 1
    if idx < 0 or idx >= len(steps):
        raise HTTPException(404, "步骤不存在")
    vfull = loaded["vfull"]
    st = steps[idx]
    dim_bg = (vfull.astype(np.float32) * 0.24).astype(np.uint8)
    vis = np.clip(dim_bg.astype(np.float32) + st["img"].astype(np.float32) * 1.45, 0, 255).astype(np.uint8)
    h, w = vis.shape[:2]
    scale = 920.0 / max(1, w)
    vis_hi = cv2.resize(vis, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    x1, y1, x2, y2 = [int(v * scale) for v in st["bbox"]]
    cv2.rectangle(vis_hi, (max(0, x1 - 4), max(0, y1 - 4)), (x2 + 4, y2 + 4), (40, 235, 90), 2)
    _, buf = cv2.imencode(".jpg", vis_hi, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


class UpdateInspectionSpecReq(BaseModel):
    intent: str = ""
    judgement_mode: str = ""
    annotation_engine: str = ""
    board_crop_mode: str = ""
    target_labels: Optional[list[str]] = None


@app.post("/api/proposals/{proposal_id}/inspection_spec")
async def api_update_proposal_inspection_spec(proposal_id: int, req: UpdateInspectionSpecReq):
    try:
        return await asyncio.to_thread(
            agent_runner.update_proposal_inspection_spec,
            proposal_id,
            intent=req.intent,
            judgement_mode=req.judgement_mode,
            annotation_engine=req.annotation_engine,
            board_crop_mode=req.board_crop_mode,
            target_labels=req.target_labels,
        )
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/vlm/annotate")
async def api_vlm_annotate(req: VlmAnnotateReq):
    media_path = req.media_path
    scene_type = req.scene_type
    intent = req.intent
    target_labels = None
    board_crop_mode = "none"
    if req.proposal_id:
        prop = agent_runner.get_proposal(req.proposal_id)
        if not prop:
            raise HTTPException(404, "提案不存在")
        media_path = media_path or prop.get("media_path", "")
        scene_type = scene_type or prop.get("scene_type", "terminal_wiring")
        intent = intent or prop.get("input_intent", "")
        spec = prop.get("inspection_spec") or {}
        target_labels = spec.get("target_labels") or None
        board_crop_mode = spec.get("board_crop_mode") or "none"
    if not media_path or not os.path.isfile(media_path):
        raise HTTPException(400, "找不到可供标注的素材图像")
    res = await asyncio.to_thread(
        vlm_annotator.pre_annotate_image,
        media_path,
        scene_type,
        intent,
        req.use_vlm,
        120.0,
        target_labels,
        board_crop_mode,
    )
    return res


@app.get("/api/annotations/{model_code}/export")
def api_export_annotations(model_code: str, fmt: str = "yolo"):
    import io, zipfile
    code = model_code.strip().upper()
    out = vlm_annotator.export_model_annotations(code, fmt=fmt)
    if fmt == "coco":
        raw = json.dumps(out["data"], ensure_ascii=False, indent=2).encode("utf-8")
        return Response(
            content=raw,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{code}_coco.json"'},
        )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("classes.txt", "\n".join(out.get("classes", [])))
        for fn, txt in (out.get("files") or {}).items():
            zf.writestr(f"labels/{fn}", txt)
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{code}_yolo.zip"'},
    )


@app.post("/api/packs/import_onnx")
async def api_import_onnx_pack(
    model_code: str = Form(...),
    onnx_protocol: str = Form("yolo_det"),
    conf_thresh: float = Form(0.45),
    labels: str = Form("scratch,stain,missing_part"),
    notes: str = Form("ONNX 深度学习模型包"),
    push_station_id: str = Form("NONE"),
    onnx_file: UploadFile = File(...),
    ref_file: Optional[UploadFile] = File(None),
    expected_counts: Optional[str] = Form(None),
):
    """Import an external .onnx model, inspect tensors + Dry-Run + SHA256, package as v2 surface_defect .zip!"""
    import cv2
    import numpy as np

    code = model_code.strip().upper()
    if not code:
        raise HTTPException(400, "请填写料号编码")
    label_list = [x.strip() for x in labels.split(",") if x.strip()] or ["defect"]
    part_counts = None
    if expected_counts is not None:
        try:
            part_counts = json.loads(expected_counts)
        except json.JSONDecodeError as exc:
            raise HTTPException(400, "预期数量需填写为 JSON 对象") from exc
        if (
            onnx_protocol != "yolo_det" or not isinstance(part_counts, dict)
            or set(part_counts) != set(label_list) or len(part_counts) != len(label_list)
            or any(type(count) is not int or count < 0 for count in part_counts.values())
        ):
            raise HTTPException(400, "预期数量仅支持 YOLO 检测，需为每个标签填写一个非负整数")
    onnx_bytes = await onnx_file.read()
    if len(onnx_bytes) < 16:
        raise HTTPException(400, "ONNX 文件为空或损坏")
    meta = inspect_onnx_bytes(onnx_bytes)
    if not meta.get("ok"):
        raise HTTPException(400, f"ONNX 模型校验失败: {meta.get('error', '未知错误')}")

    # Optional reference image (or clean synthetic dark canvas so pack preview & Dry-Run work)
    ref_bgr = None
    if ref_file and ref_file.filename:
        raw = await ref_file.read()
        ref_bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if ref_bgr is None:
        ref_bgr = np.full((420, 640, 3), 24, dtype=np.uint8)
        cv2.putText(ref_bgr, f"ONNX: {code} ({onnx_protocol})", (32, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 230, 245), 2, cv2.LINE_AA)

    onnx_meta = {
        "protocol": onnx_protocol or meta.get("protocol", "classifier"),
        "input_name": meta["input_name"],
        "input_shape": meta["input_shape"],
        "input_h": meta["input_hw"][0],
        "input_w": meta["input_hw"][1],
        "layout": meta["layout"],
        "channels": meta["channels"],
        "outputs": meta["outputs"],
        "dry_run_ms": meta["dry_run_ms"],
        "class_names": label_list,
    }
    params = {
        "scene_type": "surface_defect",
        "mode": "onnx",
        "onnx_protocol": onnx_protocol,
        "conf_thresh": float(conf_thresh),
        "diff_thresh": 34,
        "min_defect_area": 65,
        "labels": label_list,
    }
    if part_counts is not None:
        params["expected_counts"] = part_counts
    tmpl_data = {
        "scene_type": "surface_defect",
        "input_mode": "single_frame",
        "params": params,
        "ref_bgr": ref_bgr,
        "roi_zones": [],
        "onnx_bytes": onnx_bytes,
        "onnx_spec": onnx_meta,
        "preview_bgr": ref_bgr,
    }

    conn = db.get_conn()
    version = _next_version(conn, code)
    conn.close()

    zip_name = f"PKG_{code}_{version}_{int(time.time())}.zip"
    zip_path = os.path.join(db.STORAGE_DIR, "packs", zip_name)
    manifest = pm.build_algorithm_pack_zip(code, version, tmpl_data, zip_path, notes=notes)
    try:
        pm.load_algorithm_pack_zip(zip_path, verify_dry_run=True)
    except Exception as e:
        try:
            os.remove(zip_path)
        except Exception:
            pass
        raise HTTPException(400, f"ONNX 打包干跑测试 (Dry-Run) 失败: {e}")

    sha256_zip = pm.compute_file_sha256(zip_path)
    prev_rel = f"previews/PREV_{code}_{version}_{int(time.time())}.png"
    cv2.imwrite(os.path.join(db.STORAGE_DIR, prev_rel), ref_bgr)

    conn = db.get_conn()
    conn.execute(
        "INSERT OR IGNORE INTO models (model_code, model_name, customer, description, scene_type, created_at) VALUES (?,?,?,?,?,?)",
        (code, code, "", notes, "surface_defect", db.now_str()),
    )
    conn.execute("UPDATE models SET scene_type='surface_defect' WHERE model_code=?", (code,))
    conn.execute("UPDATE packs SET status='archived' WHERE model_code=? AND status='published'", (code,))
    cur = conn.execute(
        """INSERT INTO packs (model_code, version, zip_path, preview_path, step_count, lit_thresh, fps, is_nondark, status, source, notes, scene_type, sha256_zip, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (code, version, zip_path, prev_rel, 1, 0, 0.0, 0, "published", "onnx_import", notes, "surface_defect", sha256_zip, db.now_str()),
    )
    pack_id = cur.lastrowid
    pushed = agent_runner._assign_station_with_canary(conn, pack_id, push_station_id, canary_total=20)
    conn.commit()
    conn.close()
    return {
        "ok": True,
        "pack_id": pack_id,
        "model_code": code,
        "version": version,
        "scene_type": "surface_defect",
        "sha256_zip": sha256_zip,
        "onnx_meta": onnx_meta,
        "pushed_to": ", ".join(pushed) if pushed else "仅存库",
    }


@app.get("/api/training_jobs")
def api_list_training_jobs(model_code: str = ""):
    conn = db.get_conn()
    if model_code:
        rows = conn.execute("SELECT * FROM training_jobs WHERE model_code=? ORDER BY id DESC", (model_code.strip().upper(),)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM training_jobs ORDER BY id DESC LIMIT 30").fetchall()
    conn.close()
    return [dict(r) for r in rows]


class RefinePilotReq(BaseModel):
    prompts: dict


@app.get("/api/maskflow/jobs")
def api_maskflow_jobs(proposal_id: Optional[int] = None, model_code: str = ""):
    return {**maskflow_training.config(), "jobs": maskflow_training.list_jobs(proposal_id=proposal_id, model_code=model_code)}


@app.post("/api/maskflow/jobs", status_code=201)
def api_create_maskflow_job(
    model_code: str = Form(""),
    mode: str = Form("detection"),
    labels: str = Form(""),
    epochs: int = Form(50),
    image_size: int = Form(640),
    proposal_id: Optional[int] = Form(None),
    pilot_first: bool = Form(True),
    annotation_engine: str = Form("sam3_pilot"),
    board_crop_mode: str = Form(""),
    files: list[UploadFile] = File(default=[]),
):
    media = None
    prop = None
    if proposal_id:
        prop = agent_runner.get_proposal(proposal_id)
        media = (prop or {}).get("media_path")
        if not media or not os.path.isfile(media):
            raise HTTPException(404, "提案的参考素材不存在")
        model_code = model_code.strip() or prop["model_code"]
    spec = (prop or {}).get("inspection_spec") or {}
    eff_crop = board_crop_mode.strip() or spec.get("board_crop_mode") or "none"
    tmpl_anns = (prop or {}).get("annotations") if annotation_engine == "ecc_transfer" else None
    try:
        return maskflow_training.create_job(
            model_code, mode, labels, [(file.filename or "", file.file) for file in files], media,
            epochs=epochs, image_size=image_size, proposal_id=proposal_id, pilot_first=pilot_first,
            annotation_engine=annotation_engine, inspection_spec=spec,
            template_annotations=tmpl_anns, board_crop_mode=eff_crop,
            auto_epochs=(epochs == 50),
        )
    except maskflow_training.MaskFlowError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/maskflow/jobs/{job_id}/confirm_pilot")
def api_confirm_maskflow_pilot(job_id: int):
    try:
        return maskflow_training.confirm_pilot_and_batch(job_id)
    except maskflow_training.MaskFlowError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@app.post("/api/maskflow/jobs/{job_id}/refine_pilot")
def api_refine_maskflow_pilot(job_id: int, req: RefinePilotReq):
    try:
        return maskflow_training.refine_pilot_prompts(job_id, req.prompts)
    except maskflow_training.MaskFlowError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/maskflow/jobs/{job_id}/samples")
def api_add_maskflow_samples(job_id: int, files: list[UploadFile] = File(...)):
    try:
        return maskflow_training.add_samples(job_id, [(file.filename or "", file.file) for file in files])
    except maskflow_training.MaskFlowError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/maskflow/jobs/{job_id}/retry")
def api_retry_maskflow_job(job_id: int):
    try:
        return maskflow_training.retry_job(job_id)
    except maskflow_training.MaskFlowError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@app.get("/api/maskflow/jobs/{job_id}/download/{kind}")
def api_download_maskflow_artifact(job_id: int, kind: str):
    try:
        remote = maskflow_training.download_artifact(job_id, kind)
    except maskflow_training.MaskFlowError as exc:
        raise HTTPException(exc.status, str(exc)) from exc

    def chunks():
        with remote:
            yield from remote.iter_content(chunk_size=1024 * 1024)

    extension = "onnx" if kind == "onnx" else "zip"
    return StreamingResponse(
        chunks(),
        media_type="application/octet-stream" if kind == "onnx" else "application/zip",
        headers={"Content-Disposition": f'attachment; filename="training_{job_id}_{kind}.{extension}"'},
    )


@app.get("/api/proposals")
def api_list_proposals(status: str = "", limit: int = 20):
    return agent_runner.list_proposals(status=status, limit=limit)


@app.get("/api/proposals/{proposal_id}")
def api_get_proposal(proposal_id: int):
    prop = agent_runner.get_proposal(proposal_id)
    if not prop:
        raise HTTPException(404, "提案不存在")
    return prop


@app.post("/api/proposals/{proposal_id}/retest")
def api_retest_proposal(proposal_id: int, req: RetestProposalReq):
    try:
        return agent_runner.retest_proposal_with_overrides(proposal_id, req.overrides, req.notes)
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/proposals/{proposal_id}/approve")
def api_approve_proposal(proposal_id: int, req: ApproveProposalReq):
    try:
        return agent_runner.approve_proposal(proposal_id, req.push_station_id, req.save_memory, canary_total=req.canary_total)
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/proposals/archive_all")
def api_archive_all_proposals():
    conn = db.get_conn()
    cur = conn.execute(
        """UPDATE ai_proposals SET status='archived', updated_at=?
           WHERE status IN ('pending', 'needs_clarify', 'planning', 'need_training_data', 'training_active')""",
        (db.now_str(),),
    )
    cnt = cur.rowcount
    conn.commit()
    conn.close()
    return {"ok": True, "archived_count": cnt}


@app.post("/api/proposals/clear_archived")
def api_clear_archived_proposals():
    conn = db.get_conn()
    cur = conn.execute(
        "DELETE FROM ai_proposals WHERE status IN ('archived', 'dismissed', 'approved', 'error')"
    )
    cnt = cur.rowcount
    conn.commit()
    conn.close()
    return {"ok": True, "deleted_count": cnt}


@app.post("/api/proposals/{proposal_id}/archive")
def api_archive_proposal(proposal_id: int):
    conn = db.get_conn()
    conn.execute("UPDATE ai_proposals SET status='archived', updated_at=? WHERE id=?", (db.now_str(), proposal_id))
    conn.commit()
    conn.close()
    return {"ok": True, "id": proposal_id, "status": "archived"}


@app.post("/api/proposals/{proposal_id}/restore")
def api_restore_proposal(proposal_id: int):
    conn = db.get_conn()
    conn.execute("UPDATE ai_proposals SET status='pending', updated_at=? WHERE id=?", (db.now_str(), proposal_id))
    conn.commit()
    conn.close()
    return {"ok": True, "id": proposal_id, "status": "pending"}


@app.delete("/api/proposals/{proposal_id}")
def api_delete_proposal(proposal_id: int):
    conn = db.get_conn()
    conn.execute("DELETE FROM ai_proposals WHERE id=?", (proposal_id,))
    conn.commit()
    conn.close()
    return {"ok": True, "id": proposal_id}


@app.post("/api/proposals/{proposal_id}/dismiss")
def api_dismiss_proposal(proposal_id: int):
    conn = db.get_conn()
    conn.execute("UPDATE ai_proposals SET status='archived', updated_at=? WHERE id=?", (db.now_str(), proposal_id))
    conn.commit()
    conn.close()
    return {"ok": True, "status": "archived"}


@app.get("/api/memory")
def api_list_memory(model_code: str = ""):
    return agent_runner.list_factory_memory(model_code=model_code)


@app.post("/api/memory")
def api_add_memory(req: CreateMemoryReq):
    return agent_runner.add_factory_memory(req.scope, req.title, req.content, req.category, scene_type=req.scene_type)


@app.delete("/api/memory/{mem_id}")
def api_delete_memory(mem_id: int):
    agent_runner.delete_factory_memory(mem_id)
    return {"ok": True}
