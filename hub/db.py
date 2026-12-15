import os
import sqlite3
import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORAGE_DIR = os.path.join(BASE_DIR, "storage")
DB_PATH = os.path.join(STORAGE_DIR, "vision_hub.db")

for sub in ["videos", "packs", "previews", "results", "keyframes", "onnx"]:
    os.makedirs(os.path.join(STORAGE_DIR, sub), exist_ok=True)


def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_conn():
    conn = sqlite3.connect(DB_PATH, timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA synchronous=NORMAL")
    except Exception:
        pass
    return conn


def _ensure_column(conn, table: str, col: str, col_def: str):
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if col not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_def}")


def init_db():
    conn = get_conn()
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS models (
            model_code TEXT PRIMARY KEY,
            model_name TEXT NOT NULL,
            customer TEXT DEFAULT '',
            description TEXT DEFAULT '',
            scene_type TEXT DEFAULT 'led_marquee',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS videos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_code TEXT NOT NULL,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            video_type TEXT DEFAULT 'golden',
            notes TEXT DEFAULT '',
            uploaded_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS packs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_code TEXT NOT NULL,
            version TEXT NOT NULL,
            zip_path TEXT NOT NULL,
            preview_path TEXT DEFAULT '',
            step_count INTEGER DEFAULT 0,
            lit_thresh INTEGER DEFAULT 38,
            fps REAL DEFAULT 30.0,
            is_nondark INTEGER DEFAULT 0,
            scene_type TEXT DEFAULT 'led_marquee',
            input_mode TEXT DEFAULT 'video_stream',
            sha256_zip TEXT DEFAULT '',
            status TEXT DEFAULT 'draft',
            source TEXT DEFAULT 'auto',
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS stations (
            station_id TEXT PRIMARY KEY,
            station_name TEXT NOT NULL,
            target_pack_id INTEGER DEFAULT NULL,
            loaded_pack_id INTEGER DEFAULT NULL,
            lkg_pack_id INTEGER DEFAULT NULL,
            loaded_model TEXT DEFAULT '',
            loaded_version TEXT DEFAULT '',
            canary_total INTEGER DEFAULT 0,
            canary_done INTEGER DEFAULT 0,
            consec_ng INTEGER DEFAULT 0,
            last_heartbeat TEXT DEFAULT '',
            ip_addr TEXT DEFAULT '',
            mode TEXT DEFAULT 'video'
        );

        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            station_id TEXT NOT NULL,
            sn TEXT NOT NULL,
            model_code TEXT NOT NULL,
            pack_version TEXT NOT NULL,
            scene_type TEXT DEFAULT 'led_marquee',
            overall TEXT NOT NULL,
            ng_count INTEGER DEFAULT 0,
            checked_steps INTEGER DEFAULT 0,
            defects_json TEXT DEFAULT '[]',
            metrics_json TEXT DEFAULT '{}',
            ecc REAL DEFAULT 0.0,
            angle_deg REAL DEFAULT 0.0,
            total_ms REAL DEFAULT 0.0,
            image_rel TEXT DEFAULT '',
            ng_cards_json TEXT DEFAULT '[]',
            flagged_fp INTEGER DEFAULT 0,
            fp_note TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS agent_sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            kernel TEXT DEFAULT 'claude_code',
            sdk_session_id TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS agent_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT DEFAULT '',
            thinking TEXT DEFAULT '',
            tools_json TEXT DEFAULT '[]',
            actions_json TEXT DEFAULT '[]',
            meta_json TEXT DEFAULT '{}',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ai_proposals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_code TEXT NOT NULL,
            base_pack_id INTEGER DEFAULT 0,
            base_version TEXT DEFAULT '',
            scene_type TEXT DEFAULT 'led_marquee',
            proposal_kind TEXT DEFAULT 'tune',
            trigger_source TEXT DEFAULT 'agent',
            title TEXT NOT NULL,
            diagnosis TEXT DEFAULT '',
            input_intent TEXT DEFAULT '',
            media_path TEXT DEFAULT '',
            draft_zip_path TEXT DEFAULT '',
            plugin_code TEXT NOT NULL DEFAULT '',
            param_diffs_json TEXT DEFAULT '[]',
            after_params_json TEXT DEFAULT '{}',
            matrix_json TEXT DEFAULT '[]',
            route_json TEXT DEFAULT '{}',
            annotations_json TEXT DEFAULT '[]',
            clarify_options_json TEXT DEFAULT '[]',
            timeline_json TEXT DEFAULT '[]',
            guard_passed INTEGER DEFAULT 0,
            overview_rel TEXT DEFAULT '',
            fp_video_id INTEGER DEFAULT NULL,
            result_id INTEGER DEFAULT NULL,
            session_id TEXT DEFAULT '',
            status TEXT DEFAULT 'pending',
            published_pack_id INTEGER DEFAULT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS factory_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scope TEXT DEFAULT 'global',
            scene_type TEXT DEFAULT 'all',
            category TEXT DEFAULT 'tuning_rule',
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            source_pack_version TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS annotations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_code TEXT NOT NULL,
            scene_type TEXT DEFAULT 'terminal_wiring',
            media_path TEXT NOT NULL,
            width INTEGER DEFAULT 0,
            height INTEGER DEFAULT 0,
            boxes_json TEXT DEFAULT '[]',
            source TEXT DEFAULT 'vlm',
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS training_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_code TEXT NOT NULL,
            scene_type TEXT DEFAULT 'surface_defect',
            target_protocol TEXT DEFAULT 'anomaly_map',
            status TEXT DEFAULT 'collecting_data',
            required_good INTEGER DEFAULT 30,
            current_good INTEGER DEFAULT 0,
            required_ng INTEGER DEFAULT 5,
            current_ng INTEGER DEFAULT 0,
            notes TEXT DEFAULT '',
            onnx_path TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS maskflow_training_state (
            job_id INTEGER PRIMARY KEY REFERENCES training_jobs(id),
            job_json TEXT NOT NULL
        );
        """
    )

    # Safe incremental migrations for existing databases
    _ensure_column(conn, "models", "scene_type", "TEXT DEFAULT 'led_marquee'")
    _ensure_column(conn, "packs", "scene_type", "TEXT DEFAULT 'led_marquee'")
    _ensure_column(conn, "packs", "input_mode", "TEXT DEFAULT 'video_stream'")
    _ensure_column(conn, "packs", "sha256_zip", "TEXT DEFAULT ''")
    _ensure_column(conn, "stations", "lkg_pack_id", "INTEGER DEFAULT NULL")
    _ensure_column(conn, "stations", "canary_total", "INTEGER DEFAULT 0")
    _ensure_column(conn, "stations", "canary_done", "INTEGER DEFAULT 0")
    _ensure_column(conn, "stations", "consec_ng", "INTEGER DEFAULT 0")
    _ensure_column(conn, "results", "scene_type", "TEXT DEFAULT 'led_marquee'")
    _ensure_column(conn, "results", "metrics_json", "TEXT DEFAULT '{}'")
    _ensure_column(conn, "factory_memory", "scene_type", "TEXT DEFAULT 'all'")
    _ensure_column(conn, "ai_proposals", "scene_type", "TEXT DEFAULT 'led_marquee'")
    _ensure_column(conn, "ai_proposals", "proposal_kind", "TEXT DEFAULT 'tune'")
    _ensure_column(conn, "ai_proposals", "input_intent", "TEXT DEFAULT ''")
    _ensure_column(conn, "ai_proposals", "media_path", "TEXT DEFAULT ''")
    _ensure_column(conn, "ai_proposals", "draft_zip_path", "TEXT DEFAULT ''")
    _ensure_column(conn, "ai_proposals", "route_json", "TEXT DEFAULT '{}'")
    _ensure_column(conn, "ai_proposals", "annotations_json", "TEXT DEFAULT '[]'")
    _ensure_column(conn, "ai_proposals", "clarify_options_json", "TEXT DEFAULT '[]'")
    _ensure_column(conn, "ai_proposals", "timeline_json", "TEXT DEFAULT '[]'")
    _ensure_column(conn, "ai_proposals", "inspection_spec_json", "TEXT DEFAULT '{}'")
    _ensure_column(conn, "training_jobs", "proposal_id", "INTEGER DEFAULT NULL")

    conn.commit()
    conn.close()
