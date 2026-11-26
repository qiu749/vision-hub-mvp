"""
一键启动「国星视觉质检中枢平台 (8088)」 + 「产线轻量检测端 (8089)」
并在首次启动时自动导入桌面真实视频生成示范算法包。
"""
import os
import sys
import time
import subprocess
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DESKTOP = os.path.expanduser("~/Desktop")


def wait_http(url, timeout=15):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=1).ok:
                return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def seed_initial_data():
    packs = requests.get("http://127.0.0.1:8088/api/packs", timeout=5).json()
    if len(packs) > 0:
        print(f"[SEED] 已有 {len(packs)} 个算法包，跳过初始化预置。")
        # Ensure STATION-02 also has an assigned pack on upgrade from single-station DB
        stations = requests.get("http://127.0.0.1:8088/api/stations", timeout=5).json()
        st_map = {s["station_id"]: s for s in stations}
        if "STATION-02" not in st_map or not st_map["STATION-02"].get("target_pack_id"):
            pub = [p for p in packs if p.get("status") == "published"]
            pick = pub[1] if len(pub) > 1 else (pub[0] if pub else packs[0])
            requests.post("http://127.0.0.1:8088/api/stations/STATION-02/assign", json={"pack_id": pick["id"]}, timeout=5)
            print(f"[SEED] 已为 STATION-02 预置默认算法包 #{pick['id']} ({pick['model_code']} {pick['version']})")
        return

    candidates = [
        ("AC-COLOR-76", "Video_20260520165703980.avi", "golden", "彩色空调板 60fps 标准良品(76步)"),
        ("GREE-NONDARK", "右Video_20261116152609519.avi", "golden", "格力非全黑带贴膜白面板(34步)"),
        ("GREE-1864", "Video_20261119133727624.mp4", "golden", "国星1864空调显示板(30步)"),
    ]
    first_pack_id = None
    for code, fn, vtype, notes in candidates:
        if not os.path.isfile(os.path.join(DESKTOP, fn)):
            continue
        print(f"[SEED] 正在导入桌面视频并自动生成算法包: {code} ({fn}) ...")
        r1 = requests.post(
            "http://127.0.0.1:8088/api/videos/import_desktop",
            json={"model_code": code, "desktop_filename": fn, "video_type": vtype, "notes": notes},
            timeout=30,
        )
        if not r1.ok:
            print("  导入失败:", r1.text)
            continue
        vid_id = r1.json()["video_id"]
        r2 = requests.post(
            "http://127.0.0.1:8088/api/packs/generate",
            json={"video_id": vid_id, "notes": notes, "auto_publish": True},
            timeout=120,
        )
        if r2.ok:
            pid = r2.json()["pack_id"]
            if first_pack_id is None:
                first_pack_id = pid
            print(f"  ✓ 生成成功: pack_id={pid}, version={r2.json()['version']}, steps={r2.json()['manifest']['step_count']}")
        else:
            print("  生成失败:", r2.text)

    if first_pack_id:
        requests.post("http://127.0.0.1:8088/api/stations/STATION-01/assign", json={"pack_id": first_pack_id}, timeout=5)
        print(f"[SEED] 已自动向 STATION-01 下发默认算法包 #{first_pack_id}")


def main():
    env = os.environ.copy()
    env["PYTHONPATH"] = BASE_DIR
    hub_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "hub.app:app", "--host", "127.0.0.1", "--port", "8088"],
        cwd=BASE_DIR, env=env,
    )
    edge_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "edge.app:app", "--host", "127.0.0.1", "--port", "8089"],
        cwd=BASE_DIR, env=env,
    )
    print("正在启动服务...")
    if wait_http("http://127.0.0.1:8088/api/dashboard"):
        print("✓ 视觉质检中枢平台已启动: http://localhost:8088")
        seed_initial_data()
    if wait_http("http://127.0.0.1:8089/api/status"):
        print("✓ 产线轻量检测端已启动:   http://localhost:8089")

    print("\n按 Ctrl+C 停止两个服务（内置进程守护，异常退出自动拉起）。")
    try:
        while True:
            time.sleep(2.0)
            if hub_proc.poll() is not None:
                print(f"[WATCHDOG] Hub (8088) 已退出 (code={hub_proc.returncode})，正在自动重启...")
                hub_proc = subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "hub.app:app", "--host", "127.0.0.1", "--port", "8088"],
                    cwd=BASE_DIR, env=env,
                )
            if edge_proc.poll() is not None:
                print(f"[WATCHDOG] Edge (8089) 已退出 (code={edge_proc.returncode})，正在自动重启...")
                edge_proc = subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "edge.app:app", "--host", "127.0.0.1", "--port", "8089"],
                    cwd=BASE_DIR, env=env,
                )
    except KeyboardInterrupt:
        hub_proc.terminate()
        edge_proc.terminate()


if __name__ == "__main__":
    main()
