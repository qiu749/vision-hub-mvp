import os
import time
import json
import base64
import shutil
import sqlite3
import asyncio
import threading
import datetime
from urllib.parse import quote
import cv2
import numpy as np
import requests
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from core import pack_manager as pm
from core.scenes import get_scene
from core.runtime.quality_gate import check_media_intake, compute_frame_motion

# Low-latency TCP RTSP transport for Hikvision industrial / IP cameras
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000|rw_timeout;5000000")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "edge_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
DESKTOP_DIR = os.path.expanduser("~/Desktop")

HUB_URL = os.environ.get("VISION_HUB_URL", "http://127.0.0.1:8088")
STATION_IDS = ["STATION-01", "STATION-02"]

app = FastAPI(title="产线双工位实时视觉检测端")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class StationState:
    def __init__(self, station_id: str, station_name: str, default_ip: str):
        self.station_id = station_id
        self.station_name = station_name
        self.lock = threading.Lock()
        self.hub_online = False
        self.loaded_pack_id = None
        self.loaded_pack = None
        self.loaded_zip_path = ""
        self.lkg_pack_id = None
        self.lkg_zip_path = ""
        self.infer_error_streak = 0
        self.last_sync_msg = "初始化中"
        self.total_run = 0
        self.pass_run = 0
        self.last_run_info = None
        self.last_captured_video = None
        self.hik_cfg = {
            "ip": default_ip,
            "port": 554,
            "username": "admin",
            "password": "",
            "channel": "101",
            "stream_url": f"rtsp://admin:12345@{default_ip}:554/Streaming/Channels/101",
        }


STATIONS: dict[str, StationState] = {
    "STATION-01": StationState("STATION-01", "产线1号工位", "192.168.1.64"),
    "STATION-02": StationState("STATION-02", "产线2号工位", "192.168.1.65"),
}
LOCAL_RECORDS: list[dict] = []
RECORDS_LOCK = threading.Lock()
OUTBOX_DB = os.path.join(CACHE_DIR, "edge_outbox.db")
OUTBOX_LOCK = threading.Lock()


def _init_outbox():
    with OUTBOX_LOCK:
        conn = sqlite3.connect(OUTBOX_DB, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """CREATE TABLE IF NOT EXISTS outbox (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                payload_json TEXT NOT NULL,
                attempts INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )"""
        )
        conn.commit()
        conn.close()


def _enqueue_outbox(payload: dict):
    with OUTBOX_LOCK:
        conn = sqlite3.connect(OUTBOX_DB, timeout=5.0)
        conn.execute(
            "INSERT INTO outbox (payload_json, attempts, created_at) VALUES (?,0,?)",
            (json.dumps(payload, ensure_ascii=False), datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()


def _count_outbox_pending() -> int:
    try:
        with OUTBOX_LOCK:
            conn = sqlite3.connect(OUTBOX_DB, timeout=3.0)
            cnt = conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0]
            conn.close()
            return int(cnt)
    except Exception:
        return 0


def outbox_sync_loop():
    """Exponential backoff background sync worker for offline-queued inspection results."""
    backoff = 2.0
    while True:
        try:
            with OUTBOX_LOCK:
                conn = sqlite3.connect(OUTBOX_DB, timeout=5.0)
                conn.row_factory = sqlite3.Row
                rows = conn.execute("SELECT id, payload_json, attempts FROM outbox ORDER BY id ASC LIMIT 8").fetchall()
                conn.close()
            if not rows:
                backoff = 2.0
                time.sleep(3.0)
                continue
            synced_any = False
            for r in rows:
                payload = json.loads(r["payload_json"])
                resp = requests.post(f"{HUB_URL}/api/results/report", json=payload, timeout=5)
                if resp.ok:
                    with OUTBOX_LOCK:
                        conn = sqlite3.connect(OUTBOX_DB, timeout=5.0)
                        conn.execute("DELETE FROM outbox WHERE id=?", (r["id"],))
                        conn.commit()
                        conn.close()
                    synced_any = True
                else:
                    raise RuntimeError(f"HTTP {resp.status_code}")
            if synced_any:
                backoff = 2.0
        except Exception:
            backoff = min(30.0, backoff * 2.0)
        time.sleep(backoff)


def _persist_station_lkg(st: StationState, pack_id: int, zip_path: str):
    try:
        meta_p = os.path.join(CACHE_DIR, f"lkg_{st.station_id}.json")
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump({"pack_id": pack_id, "zip_path": zip_path}, f)
    except Exception:
        pass


def _restore_station_lkg_on_boot():
    for st in STATIONS.values():
        meta_p = os.path.join(CACHE_DIR, f"lkg_{st.station_id}.json")
        if os.path.isfile(meta_p):
            try:
                info = json.load(open(meta_p, "r", encoding="utf-8"))
                zp = info.get("zip_path", "")
                if zp and os.path.isfile(zp):
                    loaded = pm.load_algorithm_pack_zip(zp, verify_dry_run=True)
                    with st.lock:
                        st.loaded_pack_id = info.get("pack_id")
                        st.loaded_pack = loaded
                        st.loaded_zip_path = zp
                        st.lkg_pack_id = st.loaded_pack_id
                        st.lkg_zip_path = zp
                        m = loaded["manifest"]
                        st.last_sync_msg = f"本地缓存自启 {m['model_code']} {m['version']}"
            except Exception:
                pass


def _rollback_station_to_lkg(st: StationState, reason: str) -> bool:
    """Automatic LKG rollback when new pack fails Dry-Run or hits 3 consecutive inference crashes."""
    with st.lock:
        lkg_zip = st.lkg_zip_path
        lkg_id = st.lkg_pack_id
    if not lkg_zip or not os.path.isfile(lkg_zip):
        return False
    try:
        loaded = pm.load_algorithm_pack_zip(lkg_zip)
        with st.lock:
            st.loaded_pack_id = lkg_id
            st.loaded_pack = loaded
            st.loaded_zip_path = lkg_zip
            st.infer_error_streak = 0
            m = loaded["manifest"]
            st.last_sync_msg = f"[自动回滚 LKG] {reason} -> 已切回 {m['model_code']} {m['version']}"
        print(f"[EDGE:{st.station_id}] Auto-rolled back to LKG #{lkg_id}: {reason}")
        return True
    except Exception:
        return False


def get_station(station_id: str) -> StationState:
    sid = (station_id or "STATION-01").strip().upper()
    if sid not in STATIONS:
        raise HTTPException(404, f"未知工位: {sid}")
    return STATIONS[sid]


def build_hik_rtsp_url(ip: str, port: int, username: str, password: str, channel: str) -> str:
    u = quote((username or "admin").strip(), safe="")
    p = quote(password or "", safe="")
    ch = (channel or "101").strip()
    auth = f"{u}:{p}@" if p else (f"{u}@" if u else "")
    return f"rtsp://{auth}{ip.strip()}:{int(port or 554)}/Streaming/Channels/{ch}"


def hot_load_pack_from_hub(st: StationState, pack_id: int):
    """Atomic SHA256 + synthetic Dry-Run verified hot-load with automatic LKG preservation."""
    url = f"{HUB_URL}/api/packs/{pack_id}/download"
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    expected_sha = (r.headers.get("X-Pack-Sha256") or "").strip().lower()
    tmp_dst = os.path.join(CACHE_DIR, f"pack_{pack_id}_{int(time.time()*1000)}.tmp.zip")
    dst = os.path.join(CACHE_DIR, f"pack_{pack_id}.zip")
    with open(tmp_dst, "wb") as f:
        f.write(r.content)
    try:
        if expected_sha:
            actual_sha = pm.compute_file_sha256(tmp_dst).lower()
            if actual_sha != expected_sha:
                raise ValueError(f"SHA256 校验不匹配 ({actual_sha[:10]} != {expected_sha[:10]})")
        loaded = pm.load_algorithm_pack_zip(tmp_dst, verify_dry_run=True)
        os.replace(tmp_dst, dst)
    except Exception:
        try:
            os.remove(tmp_dst)
        except Exception:
            pass
        raise

    with st.lock:
        if st.loaded_pack_id and st.loaded_pack_id != pack_id and st.loaded_zip_path and os.path.isfile(st.loaded_zip_path):
            st.lkg_pack_id = st.loaded_pack_id
            st.lkg_zip_path = st.loaded_zip_path
        st.loaded_pack_id = pack_id
        st.loaded_pack = loaded
        st.loaded_zip_path = dst
        st.infer_error_streak = 0
        m = loaded["manifest"]
        st.last_sync_msg = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] SHA256+干跑通过 · 已加载 {m['model_code']} {m['version']}"
    _persist_station_lkg(st, pack_id, dst)
    print(f"[EDGE:{st.station_id}] Hot-loaded pack #{pack_id} ({loaded['manifest'].get('scene_type','led_marquee')}): {loaded['manifest']['model_code']} {loaded['manifest']['version']}")


def heartbeat_loop():
    while True:
        for st in STATIONS.values():
            try:
                with st.lock:
                    lid = st.loaded_pack_id
                    lmod = st.loaded_pack["manifest"]["model_code"] if st.loaded_pack else ""
                    lver = st.loaded_pack["manifest"]["version"] if st.loaded_pack else ""
                resp = requests.post(
                    f"{HUB_URL}/api/stations/heartbeat",
                    json={
                        "station_id": st.station_id,
                        "station_name": st.station_name,
                        "loaded_pack_id": lid,
                        "loaded_model": lmod,
                        "loaded_version": lver,
                        "mode": "dual-multi-scene",
                    },
                    timeout=3,
                )
                if resp.ok:
                    st.hub_online = True
                    data = resp.json()
                    tp = data.get("target_pack")
                    if tp and tp["id"] != lid:
                        try:
                            hot_load_pack_from_hub(st, tp["id"])
                        except Exception as e:
                            st.last_sync_msg = f"包 #{tp['id']} 校验拦截(保留旧版): {e}"
                else:
                    st.hub_online = False
            except Exception:
                st.hub_online = False
        time.sleep(2.0)


@app.on_event("startup")
def start_bg_sync():
    _init_outbox()
    _restore_station_lkg_on_boot()
    threading.Thread(target=heartbeat_loop, daemon=True, name="edge-heartbeat").start()
    threading.Thread(target=outbox_sync_loop, daemon=True, name="edge-outbox-sync").start()


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(
            content=f.read(),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )


def _serialize_station(st: StationState) -> dict:
    with st.lock:
        manifest = st.loaded_pack["manifest"] if st.loaded_pack else None
        preview_b64 = ""
        if st.loaded_pack and st.loaded_pack.get("preview_bytes"):
            preview_b64 = base64.b64encode(st.loaded_pack["preview_bytes"]).decode("ascii")
        return {
            "station_id": st.station_id,
            "station_name": st.station_name,
            "hub_online": st.hub_online,
            "loaded_pack_id": st.loaded_pack_id,
            "lkg_pack_id": st.lkg_pack_id,
            "scene_type": (manifest.get("scene_type", "led_marquee") if manifest else "led_marquee"),
            "input_mode": (manifest.get("input_mode", "video_stream") if manifest else "video_stream"),
            "expected_counts": st.loaded_pack["params"].get("expected_counts") if st.loaded_pack else None,
            "manifest": manifest,
            "preview_b64": preview_b64,
            "last_sync_msg": st.last_sync_msg,
            "total_run": st.total_run,
            "pass_run": st.pass_run,
            "hik_cfg": dict(st.hik_cfg),
        }


@app.get("/api/status")
def get_status():
    st_dict = {sid: _serialize_station(st) for sid, st in STATIONS.items()}
    s1 = st_dict["STATION-01"]
    return {
        "hub_url": HUB_URL,
        "hub_online": any(s["hub_online"] for s in st_dict.values()),
        "outbox_pending": _count_outbox_pending(),
        "station_ids": STATION_IDS,
        "stations": st_dict,
        "station_id": s1["station_id"],
        "manifest": s1["manifest"],
        "total_run": sum(s["total_run"] for s in st_dict.values()),
        "pass_run": sum(s["pass_run"] for s in st_dict.values()),
    }


@app.get("/api/desktop_videos")
def list_desktop_videos():
    if not os.path.isdir(DESKTOP_DIR):
        return []
    out = []
    for fn in sorted(os.listdir(DESKTOP_DIR)):
        if fn.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            fp = os.path.join(DESKTOP_DIR, fn)
            out.append({"filename": fn, "size_mb": round(os.path.getsize(fp) / (1024 * 1024), 2)})
    return out


@app.post("/api/upload_temp_video")
async def upload_temp_video(file: UploadFile = File(...)):
    name = f"up_{int(time.time()*1000)}_{os.path.basename(file.filename)}"
    dst = os.path.join(CACHE_DIR, name)
    with open(dst, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"ok": True, "temp_name": name}


class HikConfigReq(BaseModel):
    station_id: str = "STATION-01"
    ip: str = "192.168.1.64"
    port: int = 554
    username: str = "admin"
    password: str = ""
    channel: str = "101"
    stream_url: str = ""


class HikTestReq(BaseModel):
    stream_url: str


@app.post("/api/hikvision/config")
def save_hik_config(req: HikConfigReq):
    st = get_station(req.station_id)
    url = req.stream_url.strip() or build_hik_rtsp_url(req.ip, req.port, req.username, req.password, req.channel)
    with st.lock:
        st.hik_cfg = {
            "ip": req.ip.strip(),
            "port": int(req.port or 554),
            "username": req.username.strip(),
            "password": req.password,
            "channel": req.channel.strip() or "101",
            "stream_url": url,
        }
    return {"ok": True, "station_id": st.station_id, "stream_url": url}


class NetworkStreamReader:
    """
    Unified low-latency network video stream reader supporting:
      1. Hikvision RTSP streams (rtsp://user:pass@ip:554/Streaming/Channels/101) via FFmpeg TCP
      2. Hikvision HTTP MJPEG / ISAPI httpPreview & local mock MJPEG streams via chunked HTTP
    """

    def __init__(self, url: str):
        self.url = url.replace("://localhost:", "://127.0.0.1:")
        self.is_http = self.url.lower().startswith(("http://", "https://"))
        self.cap = None
        self.resp = None
        self.chunk_iter = None
        self.buf = bytearray()
        self.fps = 25.0
        self.closed = False

    def open(self, timeout_s: float = 5.0):
        if self.is_http:
            try:
                self.resp = requests.get(self.url, stream=True, timeout=(timeout_s, timeout_s))
                if not self.resp.ok:
                    return None, f"HTTP 网络流返回状态码 {self.resp.status_code}"
                hdr_fps = self.resp.headers.get("X-Stream-Fps")
                if hdr_fps:
                    try:
                        self.fps = float(hdr_fps)
                    except Exception:
                        pass
                self.chunk_iter = self.resp.iter_content(chunk_size=16384)
                frm = self.read()
                if frm is None:
                    self.release()
                    return None, "已连接 HTTP 流但未解析到有效 JPEG 视频帧"
                return frm, None
            except Exception as e:
                self.release()
                return None, f"无法连接 HTTP 网络流: {e}"

        # RTSP / other FFmpeg streams
        result = {"cap": None, "frame": None, "fps": 25.0, "err": None}

        def _worker():
            try:
                cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(self.url)
                if not cap.isOpened():
                    result["err"] = "无法打开 RTSP 网络流（请检查海康相机 IP、554 端口、账号密码及局域网连通性）"
                    return
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ret, frm = cap.read()
                if not ret or frm is None:
                    cap.release()
                    result["err"] = "已连接但未能读取视频帧（请确认海康相机已开启 RTSP 及通道 101/102）"
                    return
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not fps or fps <= 1.0 or fps > 120.0:
                    fps = 25.0
                result["cap"] = cap
                result["frame"] = frm
                result["fps"] = float(fps)
            except Exception as e:
                result["err"] = str(e)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        t.join(timeout=timeout_s)
        if t.is_alive():
            return None, f"RTSP 连接超时 ({timeout_s:.0f}s)，请检查相机网络连通性"
        if result["err"] or result["cap"] is None:
            return None, result["err"] or "连接失败"
        self.cap = result["cap"]
        self.fps = result["fps"]
        return result["frame"], None

    def read(self):
        if self.closed:
            return None
        if self.is_http:
            if self.chunk_iter is None:
                return None
            try:
                while not self.closed:
                    start = self.buf.find(b"\xff\xd8")
                    if start != -1:
                        end = self.buf.find(b"\xff\xd9", start + 2)
                        if end != -1:
                            jpg = bytes(self.buf[start : end + 2])
                            del self.buf[: end + 2]
                            frm = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                            if frm is not None:
                                return frm
                            continue
                    chunk = next(self.chunk_iter, None)
                    if not chunk:
                        return None
                    self.buf.extend(chunk)
                    if len(self.buf) > 4 * 1024 * 1024:
                        del self.buf[: len(self.buf) // 2]
            except Exception:
                return None
            return None
        if self.cap is None:
            return None
        ret, frm = self.cap.read()
        return frm if ret else None

    def release(self):
        self.closed = True
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        if self.resp is not None:
            try:
                self.resp.close()
            except Exception:
                pass
            self.resp = None


@app.post("/api/hikvision/test")
def test_hikvision_stream(req: HikTestReq):
    url = req.stream_url.strip()
    if not url:
        raise HTTPException(400, "请填写网络流地址")
    reader = NetworkStreamReader(url)
    frm, err = reader.open(timeout_s=5.0)
    fps = reader.fps
    reader.release()
    if err or frm is None:
        return {"ok": False, "error": err or "连接失败"}
    h, w = frm.shape[:2]
    scale = min(1.0, 640.0 / max(1, w))
    snap = cv2.resize(frm, (int(w * scale), int(h * scale))) if scale < 1.0 else frm
    _, buf = cv2.imencode(".jpg", snap, [cv2.IMWRITE_JPEG_QUALITY, 78])
    return {
        "ok": True,
        "width": w,
        "height": h,
        "fps": round(fps, 1),
        "snapshot_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
    }


@app.get("/api/mock_hikvision/{filename}")
async def mock_hikvision_mjpeg(filename: str, speed: float = 1.5, loop: int = 0):
    """
    Async HTTP MJPEG network video stream simulator for testing the exact
    network-stream capture pipeline without physical Hikvision hardware.
    """
    vpath = os.path.join(DESKTOP_DIR, os.path.basename(filename))
    if not os.path.isfile(vpath):
        raise HTTPException(404, f"找不到测试视频: {filename}")

    probe = cv2.VideoCapture(vpath)
    src_fps = probe.get(cv2.CAP_PROP_FPS) or 30.0
    probe.release()

    async def gen():
        while True:
            cap = cv2.VideoCapture(vpath)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            delay = (1.0 / max(10.0, fps)) / max(0.3, min(3.0, speed))
            try:
                while True:
                    t0 = time.time()
                    ret, frm = await asyncio.to_thread(cap.read)
                    if not ret:
                        break
                    h, w = frm.shape[:2]
                    if w > 1280:
                        frm = cv2.resize(frm, (1280, int(h * 1280 / w)))
                    ok, jpg = cv2.imencode(".jpg", frm, [cv2.IMWRITE_JPEG_QUALITY, 94])
                    if ok:
                        raw = jpg.tobytes()
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
                            + raw
                            + b"\r\n"
                        )
                    dt = time.time() - t0
                    if delay - dt > 0.002:
                        await asyncio.sleep(min(delay - dt, 0.05))
            finally:
                cap.release()
            if not loop:
                break

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"X-Stream-Fps": f"{src_fps:.2f}", "Cache-Control": "no-cache"},
    )


class PushCapturedReq(BaseModel):
    station_id: str = "STATION-01"
    model_code: str
    video_type: str = "golden"
    notes: str = ""
    filename: str = ""


class PushFpReq(BaseModel):
    station_id: str = "STATION-01"
    note: str = ""
    local_id: str = ""
    feedback_type: str = "false_positive"


@app.get("/api/local_records")
def get_local_records(station_id: str = "", overall: str = ""):
    with RECORDS_LOCK:
        rows = list(LOCAL_RECORDS)
    if station_id:
        rows = [r for r in rows if r["station_id"] == station_id]
    if overall in ("PASS", "NG"):
        rows = [r for r in rows if r["overall"] == overall]
    return rows[:100]


@app.get("/api/captured_list")
def list_captured_videos():
    """List sample videos (.mp4) and static photos (.png/.jpg) captured locally on this Edge machine."""
    out = []
    for fn in sorted(os.listdir(CACHE_DIR), reverse=True):
        low = fn.lower()
        if fn.startswith("CAP_") and low.endswith((".mp4", ".png", ".jpg", ".jpeg")):
            fp = os.path.join(CACHE_DIR, fn)
            sz = round(os.path.getsize(fp) / (1024 * 1024), 2)
            mtime = datetime.datetime.fromtimestamp(os.path.getmtime(fp)).strftime("%m-%d %H:%M:%S")
            parts = fn.split("_")
            sid = parts[1] if len(parts) >= 2 else "STATION-01"
            kind = "image" if low.endswith((".png", ".jpg", ".jpeg")) else "video"
            out.append({
                "filename": fn,
                "station_id": sid,
                "media_kind": kind,
                "size_mb": sz,
                "created_at": mtime,
                "download_url": f"/api/captured/{fn}",
            })
    return out[:30]


@app.get("/api/captured/{filename}")
def download_captured_video(filename: str):
    fp = os.path.join(CACHE_DIR, os.path.basename(filename))
    if not os.path.isfile(fp):
        raise HTTPException(404, "找不到已采集的素材文件")
    low = filename.lower()
    mt = "image/png" if low.endswith(".png") else ("image/jpeg" if low.endswith((".jpg", ".jpeg")) else "video/mp4")
    return FileResponse(fp, media_type=mt, filename=os.path.basename(filename))


class CaptureSnapshotReq(BaseModel):
    station_id: str = "STATION-01"
    stream_url: str = ""


class SubmitIntakeReq(BaseModel):
    station_id: str = "STATION-01"
    model_code: str = ""
    filename: str
    intent: str = ""
    forced_scene: str = ""


@app.post("/api/capture_snapshot")
async def capture_static_snapshot(req: CaptureSnapshotReq):
    """Grab a single crisp PNG snapshot from Hikvision stream + run instant 0.5s S0 quality check."""
    st = get_station(req.station_id)
    url = (req.stream_url or st.hik_cfg.get("stream_url") or "").strip()
    if not url:
        raise HTTPException(400, "请先填写相机流地址或点击模拟海康流")
    reader = NetworkStreamReader(url)
    frm, err = await asyncio.to_thread(reader.open, 5.0)
    reader.release()
    if err or frm is None:
        raise HTTPException(400, err or "抓拍失败")
    fname = f"CAP_{st.station_id}_{datetime.datetime.now().strftime('%H%M%S')}.png"
    fpath = os.path.join(CACHE_DIR, fname)
    cv2.imwrite(fpath, frm)
    s0 = await asyncio.to_thread(check_media_intake, fpath)
    _, buf = cv2.imencode(".jpg", frm, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return {
        "ok": True,
        "filename": fname,
        "media_kind": "image",
        "s0": s0,
        "snapshot_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
        "download_url": f"/api/captured/{fname}",
    }


@app.post("/api/upload_captured_sample")
async def upload_captured_sample(station_id: str = Form("STATION-01"), file: UploadFile = File(...)):
    """Upload a local photo/video into Edge captured list + run instant 0.5s S0 check (for Moment 1 demos)."""
    st = get_station(station_id)
    ext = os.path.splitext(file.filename or "")[1].lower() or ".png"
    fname = f"CAP_{st.station_id}_{datetime.datetime.now().strftime('%H%M%S')}{ext}"
    fpath = os.path.join(CACHE_DIR, fname)
    with open(fpath, "wb") as f:
        shutil.copyfileobj(file.file, f)
    s0 = await asyncio.to_thread(check_media_intake, fpath)
    return {"ok": True, "filename": fname, "s0": s0, "download_url": f"/api/captured/{fname}"}


@app.post("/api/captured/quality_check")
async def quality_check_captured(filename: str = Form(...)):
    fp = os.path.join(CACHE_DIR, os.path.basename(filename))
    if not os.path.isfile(fp):
        raise HTTPException(404, "素材文件不存在")
    return await asyncio.to_thread(check_media_intake, fp)


@app.post("/api/captured/submit_intake")
def submit_captured_to_ai_router(req: SubmitIntakeReq):
    """Moment 1: Non-blocking push of captured video/photo + natural language intent to Hub 8088 AI Router."""
    st = get_station(req.station_id)
    fpath = os.path.join(CACHE_DIR, os.path.basename(req.filename))
    if not os.path.isfile(fpath):
        raise HTTPException(404, "找不到已采集的素材文件")
    code = (req.model_code or f"NEW-{datetime.datetime.now().strftime('%H%M')}").strip().upper()
    try:
        with open(fpath, "rb") as f:
            resp = requests.post(
                f"{HUB_URL}/api/intake/submit",
                data={
                    "model_code": code,
                    "intent": req.intent.strip(),
                    "forced_scene": req.forced_scene.strip(),
                    "trigger_source": f"edge:{st.station_id}",
                    "use_vlm": "true",
                },
                files={"file": (os.path.basename(fpath), f, "application/octet-stream")},
                timeout=20,
            )
        if not resp.ok:
            raise HTTPException(resp.status_code, f"提交中枢失败: {resp.text}")
        data = resp.json()
        if not data.get("ok"):
            return data
        pid = data.get("proposal_id")
        sid = data.get("session_id", "")
        data["hub_proposal_url"] = f"http://localhost:8088/?view=agent&proposal_id={pid}&session_id={quote(sid)}"
        return data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"提交中枢 AI 规划失败: {e}")


@app.get("/api/proposal_status/{proposal_id}")
def proxy_proposal_status(proposal_id: int):
    try:
        r = requests.get(f"{HUB_URL}/api/proposals/{proposal_id}", timeout=4)
        if not r.ok:
            return {"ok": False, "status": "unknown"}
        p = r.json()
        return {
            "ok": True,
            "proposal_id": p["id"],
            "model_code": p["model_code"],
            "status": p["status"],
            "scene_type": p.get("scene_type"),
            "scene_display_name": p.get("scene_display_name"),
            "guard_passed": p.get("guard_passed"),
            "hub_proposal_url": f"http://localhost:8088/?view=agent&proposal_id={p['id']}&session_id={quote(p.get('session_id') or '')}",
        }
    except Exception:
        return {"ok": False, "status": "offline"}


@app.post("/api/inspect_single_frame")
async def inspect_single_frame(
    station_id: str = Form("STATION-01"),
    sn: str = Form(""),
    simulate_tilt: bool = Form(False),
    file: UploadFile = File(...),
):
    """Single-frame inspection endpoint for terminal_wiring / surface_defect / ONNX packs with LKG crash protection."""
    st = get_station(station_id)
    with st.lock:
        pack = st.loaded_pack
    if pack is None:
        raise HTTPException(400, f"{st.station_id} 尚未加载算法包")

    raw_bytes = await file.read()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise HTTPException(400, "无法解码上传图像")
    if simulate_tilt:
        frame_bgr = _apply_tilt(frame_bgr)

    save_name = f"IMG_{st.station_id}_{int(time.time()*1000)}.png"
    save_path = os.path.join(CACHE_DIR, save_name)
    cv2.imwrite(save_path, frame_bgr)

    sc = pack["manifest"].get("scene_type", "led_marquee")
    try:
        session = get_scene(sc).create_session(pack, fps=25.0)
        await asyncio.to_thread(session.process_frame, frame_bgr)
        final_res = await asyncio.to_thread(session.finalize)
        with st.lock:
            st.infer_error_streak = 0
    except Exception as e:
        with st.lock:
            st.infer_error_streak += 1
            streak = st.infer_error_streak
        if streak >= 3:
            _rollback_station_to_lkg(st, f"连续 {streak} 次推理异常: {e}")
        raise HTTPException(500, f"单帧推理异常: {e}")

    return await asyncio.to_thread(_report_final_to_hub, st, pack, final_res, sn, save_path)


@app.post("/api/captured/push_to_hub")
def push_captured_video_to_hub(req: PushCapturedReq):
    """Upload the freshly captured sample video from Edge station directly to Vision Hub for modeling."""
    st = get_station(req.station_id)
    code = req.model_code.strip().upper()
    if not code:
        raise HTTPException(400, "请填写料号编码")
    if req.filename:
        fpath = os.path.join(CACHE_DIR, os.path.basename(req.filename))
        cap_info = {"filepath": fpath, "filename": os.path.basename(req.filename), "duration_s": 0} if os.path.isfile(fpath) else None
    else:
        with st.lock:
            cap_info = dict(st.last_captured_video) if st.last_captured_video else None
    if not cap_info or not os.path.isfile(cap_info["filepath"]):
        raise HTTPException(400, f"{st.station_id} 尚未采集样板视频")

    try:
        with open(cap_info["filepath"], "rb") as f:
            resp = requests.post(
                f"{HUB_URL}/api/videos/upload",
                data={
                    "model_code": code,
                    "video_type": req.video_type or "golden",
                    "notes": req.notes.strip() or f"{st.station_id} 现场采集 ({cap_info['duration_s']}s)",
                },
                files={"file": (cap_info["filename"], f, "video/mp4")},
                timeout=30,
            )
        if not resp.ok:
            raise HTTPException(resp.status_code, f"上传中枢失败: {resp.text}")
        data = resp.json()
        vid_id = data.get("video_id")
        hub_url = f"http://localhost:8088/?action=build_video&model={quote(code)}&video_id={vid_id}"
        return {
            "ok": True,
            "video_id": vid_id,
            "model_code": code,
            "hub_build_url": hub_url,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"上传中枢失败: {e}")


@app.websocket("/ws/capture_video")
async def ws_capture_video(ws: WebSocket):
    """Record a clean sample .mp4 video directly from Hikvision RTSP/HTTP network stream."""
    await ws.accept()
    reader = None
    writer = None
    try:
        cfg = await ws.receive_json()
        st = get_station(cfg.get("station_id", "STATION-01"))
        stream_url = (cfg.get("stream_url") or "").strip()
        if not stream_url:
            await ws.send_json({"type": "error", "msg": "请先填写海康网络流地址（或点击模拟海康流）"})
            return

        await ws.send_json({"type": "status", "msg": f"连接网络流准备采集: {stream_url}"})
        reader = NetworkStreamReader(stream_url)
        first_frame, err = await asyncio.to_thread(reader.open, 6.0)
        if err or first_frame is None:
            await ws.send_json({"type": "error", "msg": err or "无法连接网络流"})
            return

        fps = max(10.0, min(60.0, float(reader.fps or 25.0)))
        rh, rw = first_frame.shape[:2]
        fname = f"CAP_{st.station_id}_{datetime.datetime.now().strftime('%H%M%S')}.mp4"
        fpath = os.path.join(CACHE_DIR, fname)
        writer = cv2.VideoWriter(fpath, cv2.VideoWriter_fourcc(*"mp4v"), fps, (rw, rh))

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

        t_start = time.time()
        frm = first_frame
        count = 0
        send_every = max(1, int(round(fps / 15.0)))

        while not stop_req and frm is not None:
            if frm.shape[1] != rw or frm.shape[0] != rh:
                frm = cv2.resize(frm, (rw, rh))
            writer.write(frm)
            count += 1
            if count % send_every == 0 or count == 1:
                disp = cv2.resize(frm, (640, int(rh * 640 / rw))) if rw > 640 else frm
                _, buf = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 74])
                await ws.send_json({
                    "type": "cap_frame",
                    "jpg_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                    "frames": count,
                    "elapsed_s": round(time.time() - t_start, 1),
                    "fps": round(fps, 1),
                })
                await check_stop()
            if stop_req:
                break
            frm = await asyncio.to_thread(reader.read)

        writer.release()
        writer = None
        reader.release()
        reader = None
        dur_s = round(count / fps, 1)
        size_mb = round(os.path.getsize(fpath) / (1024 * 1024), 2) if os.path.isfile(fpath) else 0.0
        with st.lock:
            st.last_captured_video = {
                "filename": fname,
                "filepath": fpath,
                "frames": count,
                "duration_s": dur_s,
                "fps": round(fps, 1),
                "size_mb": size_mb,
            }
        await ws.send_json({
            "type": "cap_done",
            "filename": fname,
            "frames": count,
            "duration_s": dur_s,
            "size_mb": size_mb,
            "download_url": f"/api/captured/{fname}",
        })
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "msg": str(e)})
        except Exception:
            pass
    finally:
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass
        if reader is not None:
            reader.release()


@app.post("/api/push_fp_video")
def push_fp_video_to_hub(req: PushFpReq):
    """Push an NG inspection's actual test video + metadata back to Vision Hub for AI tuning."""
    st = get_station(req.station_id)
    info = None
    if req.local_id:
        with RECORDS_LOCK:
            for r in LOCAL_RECORDS:
                if r["local_id"] == req.local_id:
                    info = dict(r)
                    break
    if info is None:
        with st.lock:
            info = dict(st.last_run_info) if st.last_run_info else None
    if not info:
        raise HTTPException(400, f"{st.station_id} 暂无可反推的检测记录")
    vpath = info.get("video_path", "")
    if not vpath or not os.path.isfile(vpath):
        raise HTTPException(400, "找不到本次检测对应的视频文件")

    fb_type = "false_negative" if req.feedback_type == "false_negative" else "false_positive"
    try:
        with open(vpath, "rb") as f:
            resp = requests.post(
                f"{HUB_URL}/api/videos/push_fp",
                data={
                    "model_code": info["model_code"],
                    "result_id": str(info.get("result_id") or ""),
                    "station_id": info.get("station_id") or st.station_id,
                    "sn": info.get("sn", ""),
                    "feedback_type": fb_type,
                    "note": req.note.strip() or f"产线 {st.station_id} {'漏检放行反推' if fb_type == 'false_negative' else '误报反推'} ({info.get('sn','')})",
                },
                files={"file": (os.path.basename(vpath), f, "application/octet-stream")},
                timeout=30,
            )
        if not resp.ok:
            raise HTTPException(resp.status_code, f"中枢接收失败: {resp.text}")
        data = resp.json()
        pid = data.get("proposal_id")
        sid_hub = data.get("session_id") or ""
        hub_url = (
            f"http://localhost:8088/?view=analytics&session_id={quote(sid_hub)}&proposal_id={pid}"
            if pid else (
                f"http://localhost:8088/?view=workbench"
                f"&model={quote(info['model_code'])}"
                f"&result_id={info.get('result_id') or ''}"
                f"&fp_video_id={data.get('video_id') or ''}"
            )
        )
        with RECORDS_LOCK:
            for r in LOCAL_RECORDS:
                if (req.local_id and r["local_id"] == req.local_id) or (info.get("sn") and r["sn"] == info.get("sn")):
                    r["fp_pushed"] = True
                    r["fp_proposal_id"] = pid
                    r["fp_hub_url"] = hub_url
        return {
            "ok": True,
            "video_id": data.get("video_id"),
            "proposal_id": pid,
            "session_id": sid_hub,
            "feedback_type": fb_type,
            "model_code": info["model_code"],
            "result_id": info.get("result_id"),
            "hub_workbench_url": hub_url,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"反推至中枢失败: {e}")


def _report_final_to_hub(st: StationState, pack: dict, res: dict, sn: str, video_path: str = ""):
    _, ov_buf = cv2.imencode(".jpg", res["overview_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 86])
    ov_b64 = base64.b64encode(ov_buf.tobytes()).decode("ascii")

    cards_b64 = []
    for c in res.get("ng_cards", [])[:6]:
        _, cb = cv2.imencode(".jpg", c["img_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 86])
        cards_b64.append({
            "step": c["step"],
            "reason": c["reason"],
            "jpg_b64": base64.b64encode(cb.tobytes()).decode("ascii"),
        })

    sn_val = sn.strip() or f"SN-{st.station_id[-2:]}-{datetime.datetime.now().strftime('%H%M%S')}"
    m = pack["manifest"]
    scene_type = m.get("scene_type", "led_marquee")
    reported_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = {
        "station_id": st.station_id,
        "sn": sn_val,
        "model_code": m["model_code"],
        "pack_version": m["version"],
        "scene_type": scene_type,
        "metrics": res.get("metrics") or {},
        "reported_at": reported_at,
        "overall": res["overall"],
        "ng_count": res["ng_count"],
        "checked_steps": res["checked_steps"],
        "defects": res["defects"],
        "ecc": res["ecc"],
        "angle_deg": res["angle_deg"],
        "total_ms": res["total_ms"],
        "overview_jpg_b64": ov_b64,
        "ng_cards_b64": cards_b64,
    }
    hub_ok = False
    result_id = None
    try:
        r = requests.post(f"{HUB_URL}/api/results/report", json=payload, timeout=5)
        hub_ok = r.ok
        if r.ok:
            result_id = r.json().get("result_id")
    except Exception:
        hub_ok = False
    if not hub_ok:
        _enqueue_outbox(payload)

    local_id = f"LOC-{int(time.time()*1000)}"
    ov_name = f"OV_{st.station_id}_{int(time.time()*1000)}.jpg"
    cv2.imwrite(os.path.join(CACHE_DIR, ov_name), res["overview_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 84])

    with st.lock:
        if res["overall"] in ("PASS", "NG"):
            st.total_run += 1
            if res["overall"] == "PASS":
                st.pass_run += 1
        st.last_run_info = {
            "local_id": local_id,
            "station_id": st.station_id,
            "result_id": result_id,
            "sn": sn_val,
            "model_code": m["model_code"],
            "pack_version": m["version"],
            "scene_type": scene_type,
            "overall": res["overall"],
            "ng_count": res["ng_count"],
            "defects": res["defects"],
            "video_path": video_path,
        }

    with RECORDS_LOCK:
        LOCAL_RECORDS.insert(0, {
            "local_id": local_id,
            "created_at": datetime.datetime.now().strftime("%m-%d %H:%M:%S"),
            "station_id": st.station_id,
            "result_id": result_id,
            "sn": sn_val,
            "model_code": m["model_code"],
            "pack_version": m["version"],
            "overall": res["overall"],
            "ng_count": res["ng_count"],
            "checked_steps": res["checked_steps"],
            "angle_deg": res["angle_deg"],
            "ecc": res["ecc"],
            "defects": res["defects"][:5],
            "overview_url": f"/api/captured/{ov_name}",
            "video_path": video_path,
            "can_push_fp": bool(video_path and os.path.isfile(video_path)),
            "hub_reported": hub_ok,
            "fp_pushed": False,
        })
        del LOCAL_RECORDS[120:]

    return {
        "type": "final",
        "station_id": st.station_id,
        "result_id": result_id,
        "sn": sn_val,
        "model_code": m["model_code"],
        "pack_version": m["version"],
        "overall": res["overall"],
        "ng_count": res["ng_count"],
        "checked_steps": res["checked_steps"],
        "ecc": res["ecc"],
        "angle_deg": res["angle_deg"],
        "total_ms": res["total_ms"],
        "defects": res["defects"],
        "metrics": payload["metrics"],
        "overview_jpg_b64": ov_b64,
        "ng_cards_b64": cards_b64,
        "hub_reported": hub_ok,
        "can_push_fp": bool(video_path and os.path.isfile(video_path)),
    }


def _apply_tilt(raw: np.ndarray) -> np.ndarray:
    h, w = raw.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 12.5, 1.0)
    M[0, 2] += w * 0.04
    M[1, 2] -= h * 0.03
    return cv2.warpAffine(raw, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def _inspection_frame_message(out: dict, *, auto_done: bool, **progress) -> dict:
    vis = out["vis_bgr"]
    if vis is not None and vis.shape[1] > 960:
        nh = max(1, int(round(vis.shape[0] * 960.0 / vis.shape[1])))
        vis = cv2.resize(vis, (960, nh), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 78])
    return {
        "type": "frame",
        "jpg_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
        "state": out.get("state", out.get("status", "OK")),
        "step": out["step"],
        "total_steps": out["total_steps"],
        "ng_count": out["ng_count"],
        "aligned": out.get("aligned", False),
        "angle_deg": out["angle_deg"],
        "ecc": out["ecc"],
        "events": [{"status": "NG", **event} for event in out["events"]],
        "auto_done": auto_done,
        **progress,
    }


@app.websocket("/ws/hikvision_stream")
async def ws_hikvision_stream(ws: WebSocket):
    """
    Real-time Hikvision RTSP / HTTP network camera stream WebSocket.
    Supports both live preview (mode='preview') and frame-by-frame inspection (mode='inspect').
    """
    await ws.accept()
    reader = None
    writer = None
    try:
        cfg = await ws.receive_json()
        st = get_station(cfg.get("station_id", "STATION-01"))
        stream_url = (cfg.get("stream_url") or "").strip()
        mode = cfg.get("mode", "inspect")  # preview | inspect
        sn = cfg.get("sn", "")
        simulate_tilt = bool(cfg.get("simulate_tilt", False))

        if not stream_url:
            await ws.send_json({"type": "error", "msg": "请填写海康相机网络流地址 (RTSP / HTTP)"})
            return

        pack = None
        if mode == "inspect":
            with st.lock:
                pack = st.loaded_pack
            if pack is None:
                await ws.send_json({"type": "error", "msg": f"{st.station_id} 尚未加载算法包，请先在中枢下发"})
                return

        await ws.send_json({"type": "status", "msg": f"正在连接网络流: {stream_url}"})
        reader = NetworkStreamReader(stream_url)
        first_frame, err = await asyncio.to_thread(reader.open, 6.0)
        if err or first_frame is None:
            await ws.send_json({"type": "error", "msg": err or "无法连接海康相机网络流"})
            return
        fps = reader.fps

        stop_requested = False

        async def check_stop():
            nonlocal stop_requested
            try:
                msg = await asyncio.wait_for(ws.receive_text(), timeout=0.001)
                if "stop" in msg:
                    stop_requested = True
            except asyncio.TimeoutError:
                pass
            except Exception:
                stop_requested = True

        # Preview mode: stream raw camera frames with minimal latency
        if mode == "preview":
            frm = first_frame
            while not stop_requested:
                if frm is not None:
                    h, w = frm.shape[:2]
                    if w > 720:
                        frm = cv2.resize(frm, (720, int(h * 720 / w)))
                    _, buf = cv2.imencode(".jpg", frm, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    await ws.send_json({
                        "type": "preview_frame",
                        "jpg_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                        "fps": round(fps, 1),
                    })
                await check_stop()
                if stop_requested:
                    break
                frm = await asyncio.to_thread(reader.read)
                if frm is None:
                    await ws.send_json({"type": "preview_ended"})
                    break
                await asyncio.sleep(0.02)
            reader.release()
            reader = None
            return

        # Inspect mode: continuous real-time video stream inspection for ALL scene types
        scene_type = pack["manifest"].get("scene_type", "led_marquee")
        per_frame_scene = pack["manifest"].get("input_mode") == "single_frame"
        session = get_scene(scene_type).create_session(pack, fps=fps)
        send_every = 1 if per_frame_scene else max(1, int(round(fps / 18.0)))
        infer_stride = max(1, int(round(fps / 8.0))) if per_frame_scene else 1
        idx = 0
        frm = first_frame
        rec_path = os.path.join(CACHE_DIR, f"rec_{st.station_id}_{int(time.time())}.mp4")
        rh, rw = first_frame.shape[:2]
        writer = cv2.VideoWriter(rec_path, cv2.VideoWriter_fourcc(*"mp4v"), max(10.0, min(60.0, fps)), (rw, rh))
        last_out = None

        while not stop_requested and frm is not None:
            idx += 1
            if simulate_tilt:
                frm = _apply_tilt(frm)
            if writer is not None and writer.isOpened():
                if frm.shape[1] == rw and frm.shape[0] == rh:
                    writer.write(frm)

            if not per_frame_scene or idx == 1 or (idx % infer_stride == 0):
                t_inf = time.time()
                out = await asyncio.to_thread(session.process_frame, frm)
                infer_ms = round((time.time() - t_inf) * 1000.0, 1)
                last_out = out
                auto_done = out.get("auto_done", False) if not per_frame_scene else False
                should_push = (idx % send_every == 0) or out["events"] or auto_done
                if should_push:
                    await ws.send_json(_inspection_frame_message(
                        out, auto_done=auto_done, frame_idx=idx, total_frames=0,
                        infer_ms=infer_ms, continuous=per_frame_scene,
                    ))
                    await check_stop()
                if auto_done:
                    break
            else:
                await check_stop()

            frm = await asyncio.to_thread(reader.read)
            if frm is None:
                break

        if writer is not None:
            writer.release()
            writer = None
        reader.release()
        reader = None
        final_res = await asyncio.to_thread(session.finalize)
        final_msg = await asyncio.to_thread(_report_final_to_hub, st, pack, final_res, sn, rec_path)
        await ws.send_json(final_msg)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "msg": str(e)})
        except Exception:
            pass
    finally:
        if writer is not None:
            writer.release()
        if reader is not None:
            reader.release()


@app.websocket("/ws/stream_video")
async def ws_stream_video(ws: WebSocket):
    """Real-time play-while-inspecting WebSocket for desktop or uploaded video files."""
    await ws.accept()
    cap = None
    try:
        cfg = await ws.receive_json()
        st = get_station(cfg.get("station_id", "STATION-01"))
        source_type = cfg.get("source_type", "desktop")
        filename = os.path.basename(cfg.get("filename", ""))
        sn = cfg.get("sn", "")
        simulate_tilt = bool(cfg.get("simulate_tilt", False))
        speed = float(cfg.get("speed", 1.0))

        with st.lock:
            pack = st.loaded_pack
        if pack is None:
            await ws.send_json({"type": "error", "msg": f"{st.station_id} 尚未加载算法包，请先在中枢下发"})
            return

        vpath = os.path.join(DESKTOP_DIR if source_type == "desktop" else CACHE_DIR, filename)
        if not os.path.isfile(vpath):
            await ws.send_json({"type": "error", "msg": f"找不到视频文件: {filename}"})
            return

        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            await ws.send_json({"type": "error", "msg": f"无法打开视频文件：{filename}"})
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        scene_type = pack["manifest"].get("scene_type", "led_marquee")
        per_frame_scene = pack["manifest"].get("input_mode") == "single_frame"
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        session = get_scene(scene_type).create_session(pack, fps=fps)
        send_every = 1 if per_frame_scene else max(1, int(round(fps / 20.0)))
        # For per-frame ONNX/alignment scenes, sample ~6-8 FPS across the video so playback stays real-time & fluid
        infer_stride = max(1, int(round(fps / (6.0 * max(0.5, min(3.0, speed)))))) if per_frame_scene else 1
        frame_interval = (1.0 / max(10.0, fps)) / max(0.25, speed)

        idx = 0
        stop_requested = False

        async def check_stop():
            nonlocal stop_requested
            try:
                msg = await asyncio.wait_for(ws.receive_text(), timeout=0.001)
                if "stop" in msg:
                    stop_requested = True
            except asyncio.TimeoutError:
                pass
            except Exception:
                stop_requested = True

        while not stop_requested:
            ret, raw = cap.read()
            if not ret:
                break
            idx += 1

            if per_frame_scene and idx > 1 and (idx % infer_stride != 0):
                continue

            if simulate_tilt:
                raw = _apply_tilt(raw)

            t_proc = time.time()
            out = await asyncio.to_thread(session.process_frame, raw)
            infer_ms = round((time.time() - t_proc) * 1000.0, 1)

            should_push = per_frame_scene or (idx % send_every == 0) or out["events"]
            if should_push:
                await ws.send_json(_inspection_frame_message(
                    out, auto_done=False, frame_idx=idx, total_frames=total_frames,
                    infer_ms=infer_ms, continuous=per_frame_scene,
                ))
                await check_stop()

            elapsed = time.time() - t_proc
            target_dt = frame_interval * (infer_stride if per_frame_scene else 1)
            wait_s = target_dt - elapsed
            if wait_s > 0.002:
                await asyncio.sleep(min(wait_s, 0.12))

        if idx == 0 and not stop_requested:
            await ws.send_json({"type": "error", "msg": f"视频没有可读画面：{filename}"})
            return
        final_res = await asyncio.to_thread(session.finalize)
        final_msg = await asyncio.to_thread(_report_final_to_hub, st, pack, final_res, sn, vpath)
        await ws.send_json(final_msg)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "msg": str(e)})
        except Exception:
            pass
    finally:
        if cap is not None:
            cap.release()


@app.websocket("/ws/live_camera")
async def ws_live_camera(ws: WebSocket):
    """True real-time live local camera frame-by-frame inspection over WebSocket."""
    await ws.accept()
    session = None
    pack = None
    single_frame = False
    st = STATIONS["STATION-01"]
    sn = ""
    try:
        while True:
            msg = await ws.receive_json()
            mtype = msg.get("type")

            if mtype == "start":
                st = get_station(msg.get("station_id", "STATION-01"))
                with st.lock:
                    pack = st.loaded_pack
                if pack is None:
                    await ws.send_json({"type": "error", "msg": f"{st.station_id} 尚未加载算法包"})
                    continue
                sn = msg.get("sn", "")
                fps = float(msg.get("fps", 15.0))
                scene_type = pack["manifest"].get("scene_type", "led_marquee")
                per_frame_scene = pack["manifest"].get("input_mode") == "single_frame"
                scene = get_scene(scene_type)
                session_options = {}
                if scene_type == "led_marquee" and msg.get("bg_jpg_b64"):
                    arr = np.frombuffer(base64.b64decode(msg["bg_jpg_b64"]), dtype=np.uint8)
                    session_options["initial_bg"] = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                session = scene.create_session(pack, fps=fps, **session_options)
                await ws.send_json({"type": "started", "total_steps": len(pack.get("steps") or pack.get("slots") or []) or 1})

            elif mtype == "frame" and session is not None:
                arr = np.frombuffer(base64.b64decode(msg["jpg_b64"]), dtype=np.uint8)
                frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame_bgr is None:
                    continue
                t_inf = time.time()
                out = await asyncio.to_thread(session.process_frame, frame_bgr)
                infer_ms = round((time.time() - t_inf) * 1000.0, 1)
                auto_done = out.get("auto_done", False) if not per_frame_scene else False
                await ws.send_json(_inspection_frame_message(
                    out, auto_done=auto_done, infer_ms=infer_ms, continuous=per_frame_scene,
                ))
                if auto_done:
                    final_res = await asyncio.to_thread(session.finalize)
                    final_msg = await asyncio.to_thread(_report_final_to_hub, st, pack, final_res, sn)
                    await ws.send_json(final_msg)
                    session = None

            elif mtype == "stop" and session is not None:
                final_res = await asyncio.to_thread(session.finalize)
                final_msg = await asyncio.to_thread(_report_final_to_hub, st, pack, final_res, sn)
                await ws.send_json(final_msg)
                session = None
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "msg": str(e)})
        except Exception:
            pass
