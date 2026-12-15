"""
Production Hardening: Automated Storage Rotation GC & System Health Monitor.
Protects golden videos, fp_sample videos, published .zip packs, and SQLite DB permanently,
while pruning expired VERIFY_*/GUARD_* temporary images and aging PASS snapshots.
"""
import os
import time
import shutil
from hub import db


def get_disk_health() -> dict:
    usage = shutil.disk_usage(db.STORAGE_DIR)
    free_pct = round(usage.free * 100.0 / max(1, usage.total), 1)
    db_mb = round(os.path.getsize(db.DB_PATH) / (1024 * 1024), 2) if os.path.isfile(db.DB_PATH) else 0.0
    return {
        "disk_free_gb": round(usage.free / (1024 ** 3), 2),
        "disk_total_gb": round(usage.total / (1024 ** 3), 2),
        "disk_free_pct": free_pct,
        "low_disk_warning": free_pct < 10.0,
        "db_size_mb": db_mb,
        "sqlite_wal": True,
    }


def run_storage_gc(max_temp_files: int = 180, temp_max_age_h: float = 24.0, pass_max_age_days: float = 7.0) -> dict:
    """Safely prune temporary verification/guard images & old PASS snapshots without touching golden/pack assets."""
    res_dir = os.path.join(db.STORAGE_DIR, "results")
    kf_dir = os.path.join(db.STORAGE_DIR, "keyframes")
    now = time.time()
    removed = 0
    freed_bytes = 0

    # 1. Prune VERIFY_* and GUARD_* temp images in storage/results
    if os.path.isdir(res_dir):
        temps = []
        for fn in os.listdir(res_dir):
            if fn.startswith(("VERIFY_", "GUARD_", "TUNE_")):
                fp = os.path.join(res_dir, fn)
                if os.path.isfile(fp):
                    temps.append((os.path.getmtime(fp), fp))
        temps.sort(reverse=True)
        for idx, (mt, fp) in enumerate(temps):
            if idx >= max_temp_files or (now - mt) > temp_max_age_h * 3600:
                try:
                    sz = os.path.getsize(fp)
                    os.remove(fp)
                    removed += 1
                    freed_bytes += sz
                except Exception:
                    pass

    # 2. Prune old keyframes (> 48h)
    if os.path.isdir(kf_dir):
        for fn in os.listdir(kf_dir):
            fp = os.path.join(kf_dir, fn)
            if os.path.isfile(fp) and (now - os.path.getmtime(fp)) > 48 * 3600:
                try:
                    sz = os.path.getsize(fp)
                    os.remove(fp)
                    removed += 1
                    freed_bytes += sz
                except Exception:
                    pass

    # 3. Prune old PASS result thumbnails (> pass_max_age_days), keep all NG/flagged_fp images
    cutoff = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now - pass_max_age_days * 86400))
    conn = db.get_conn()
    old_pass = conn.execute(
        "SELECT id, image_rel FROM results WHERE overall='PASS' AND flagged_fp=0 AND created_at < ? AND image_rel != ''",
        (cutoff,),
    ).fetchall()
    for r in old_pass:
        fp = os.path.join(db.STORAGE_DIR, r["image_rel"])
        if os.path.isfile(fp):
            try:
                sz = os.path.getsize(fp)
                os.remove(fp)
                removed += 1
                freed_bytes += sz
                conn.execute("UPDATE results SET image_rel='' WHERE id=?", (r["id"],))
            except Exception:
                pass
    conn.commit()
    conn.close()

    return {"removed_files": removed, "freed_mb": round(freed_bytes / (1024 * 1024), 2)}
