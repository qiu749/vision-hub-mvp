import os
import sqlite3
import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORAGE_DIR = os.path.join(BASE_DIR, "storage")
DB_PATH = os.path.join(STORAGE_DIR, "vision_hub.db")

for sub in ["videos", "packs", "previews", "results"]:
    os.makedirs(os.path.join(STORAGE_DIR, sub), exist_ok=True)


def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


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
            status TEXT DEFAULT 'draft',
            source TEXT DEFAULT 'auto',
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS pack_validations (
            pack_digest TEXT NOT NULL,
            model_code TEXT NOT NULL,
            sample_digest TEXT NOT NULL,
            policy TEXT NOT NULL,
            checked_at TEXT NOT NULL,
            PRIMARY KEY (pack_digest, model_code, sample_digest, policy)
        );

        CREATE TABLE IF NOT EXISTS stations (
            station_id TEXT PRIMARY KEY,
            station_name TEXT NOT NULL,
            target_pack_id INTEGER DEFAULT NULL,
            loaded_pack_id INTEGER DEFAULT NULL,
            loaded_model TEXT DEFAULT '',
            loaded_version TEXT DEFAULT '',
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
            overall TEXT NOT NULL,
            ng_count INTEGER DEFAULT 0,
            checked_steps INTEGER DEFAULT 0,
            defects_json TEXT DEFAULT '[]',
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
            base_pack_id INTEGER NOT NULL,
            base_version TEXT DEFAULT '',
            trigger_source TEXT DEFAULT 'agent',
            title TEXT NOT NULL,
            diagnosis TEXT DEFAULT '',
            plugin_code TEXT NOT NULL,
            param_diffs_json TEXT DEFAULT '[]',
            after_params_json TEXT DEFAULT '{}',
            matrix_json TEXT DEFAULT '[]',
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
            category TEXT DEFAULT 'tuning_rule',
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            source_pack_version TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );
        """
    )
    columns = {r["name"] for r in conn.execute("PRAGMA table_info(results)")}
    if "inspection_id" not in columns:
        conn.execute("ALTER TABLE results ADD COLUMN inspection_id TEXT")
    if "required_steps" not in columns:
        conn.execute("ALTER TABLE results ADD COLUMN required_steps INTEGER")
    if "fp_video_id" not in columns:
        conn.execute("ALTER TABLE results ADD COLUMN fp_video_id INTEGER")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_inspection_id ON results(inspection_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_result_time ON results(created_at DESC, id DESC)")
    conn.commit()
    conn.close()
