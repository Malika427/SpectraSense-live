"""Database access for SpectraSense — SQLite locally, Postgres in the cloud.

Cloud copy change (2026-12-22, for FastAPI Cloud + Neon deployment):
- If the DATABASE_URL environment variable is set (postgresql://...), all
  queries run against Postgres via psycopg. This is how the deployed app
  uses Neon, because cloud disks are ephemeral and a SQLite file would be
  wiped on every restart.
- If DATABASE_URL is not set, behaviour is exactly as before: a local
  SQLite file (SPECTRASENSE_DB env var or data/spectrasense.db).

The rest of the app was written against sqlite3 idioms, so connect()
returns a small wrapper that keeps those idioms working on both backends:
  * "?" placeholders            -> "%s" on Postgres
  * cur.lastrowid               -> INSERT ... RETURNING id on Postgres
  * INSERT OR IGNORE            -> ON CONFLICT DO NOTHING
  * INSERT OR REPLACE (registry)-> ON CONFLICT (version) DO UPDATE
  * PRAGMA table_info(t)        -> information_schema.columns lookup
  * rows support row["col"], dict(row) and row.keys() on both backends
  * `with connect() as con:` commits on success, rolls back on error and
    always closes the connection.
"""
import os
import re
import sqlite3
from pathlib import Path

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
USE_POSTGRES = DATABASE_URL.startswith(("postgres://", "postgresql://"))

DB_PATH = Path(os.environ.get("SPECTRASENSE_DB", str(Path(__file__).resolve().parents[2] / "data" / "spectrasense.db")))
if not USE_POSTGRES:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# Tables whose primary key column is called "id" (for RETURNING id).
_ID_TABLES = {
    "bands", "sessions", "detections", "alerts", "users", "auth_sessions",
    "dataset_samples", "audit_log", "model_registry", "alert_rules",
    "predictions", "user_datasets", "training_runs",
}


def _translate_for_postgres(sql):
    """Translate one SQLite-flavoured statement to Postgres.

    Returns (sql, wants_returning_id)."""
    text = sql.strip()
    wants_id = False

    if re.fullmatch(r"BEGIN(\s+IMMEDIATE)?", text, flags=re.IGNORECASE):
        # psycopg is already inside a transaction; an advisory lock gives the
        # same serialization SQLite's BEGIN IMMEDIATE provided (used to make
        # exactly one first-administrator registration win).
        return "SELECT pg_advisory_xact_lock(727272)", False

    pragma = re.fullmatch(r"PRAGMA\s+table_info\((\w+)\)", text, flags=re.IGNORECASE)
    if pragma:
        return (
            "SELECT column_name AS name FROM information_schema.columns "
            f"WHERE table_schema='public' AND table_name='{pragma.group(1)}'",
            False,
        )

    if re.match(r"INSERT\s+OR\s+IGNORE\s+INTO", text, flags=re.IGNORECASE):
        text = re.sub(r"INSERT\s+OR\s+IGNORE\s+INTO", "INSERT INTO", text,
                      count=1, flags=re.IGNORECASE)
        text = text.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"
    elif re.match(r"INSERT\s+OR\s+REPLACE\s+INTO", text, flags=re.IGNORECASE):
        # Only model_registry uses this; its unique key is `version`.
        m = re.match(r"INSERT\s+OR\s+REPLACE\s+INTO\s+(\w+)\s*\(([^)]*)\)\s*VALUES\s*(\(.+\))\s*;?$",
                     text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            table = m.group(1)
            cols = [c.strip() for c in m.group(2).split(",")]
            values = m.group(3)
            updates = ", ".join(f"{c}=EXCLUDED.{c}" for c in cols if c != "version")
            text = (f"INSERT INTO {table}({', '.join(cols)}) VALUES{values} "
                    f"ON CONFLICT (version) DO UPDATE SET {updates}")
            wants_id = table in _ID_TABLES
        else:  # pragma: no cover - defensive; no such statement exists today
            text = re.sub(r"INSERT\s+OR\s+REPLACE\s+INTO", "INSERT INTO", text,
                          count=1, flags=re.IGNORECASE)
    else:
        m = re.match(r"INSERT\s+INTO\s+(\w+)", text, flags=re.IGNORECASE)
        if m and m.group(1) in _ID_TABLES and "RETURNING" not in text.upper():
            wants_id = True

    if wants_id:
        text = text.rstrip().rstrip(";") + " RETURNING id"
    return text, wants_id


class _Cursor:
    """Cursor wrapper exposing the sqlite3 surface the app relies on."""

    def __init__(self, cursor, lastrowid=None):
        self._cursor = cursor
        self.lastrowid = lastrowid

    def fetchone(self):
        return self._cursor.fetchone()

    def fetchall(self):
        return self._cursor.fetchall()

    def __iter__(self):
        return iter(self._cursor)

    @property
    def rowcount(self):
        return self._cursor.rowcount


class _Connection:
    def __init__(self, raw, postgres):
        self._raw = raw
        self._postgres = postgres

    def execute(self, sql, params=()):
        params = tuple(params) if params is not None else ()
        if not self._postgres:
            cur = self._raw.execute(sql, params)
            return _Cursor(cur, lastrowid=cur.lastrowid)
        text, wants_id = _translate_for_postgres(sql)
        if params:
            # psycopg uses %s placeholders; escape any literal % first.
            text = text.replace("%", "%%").replace("?", "%s")
        cur = self._raw.cursor()
        cur.execute(text, params if params else None)
        lastrowid = None
        if wants_id:
            row = cur.fetchone()
            if row is not None:
                lastrowid = row["id"] if isinstance(row, dict) else row[0]
        return _Cursor(cur, lastrowid=lastrowid)

    def executemany(self, sql, seq_of_params):
        seq = [tuple(p) for p in seq_of_params]
        if not self._postgres:
            cur = self._raw.executemany(sql, seq)
            return _Cursor(cur, lastrowid=cur.lastrowid)
        text, _ = _translate_for_postgres(sql)
        text = text.replace("%", "%%").replace("?", "%s")
        cur = self._raw.cursor()
        cur.executemany(text, seq)
        return _Cursor(cur)

    def executescript(self, script):
        if not self._postgres:
            self._raw.executescript(script)
            return
        cur = self._raw.cursor()
        for statement in script.split(";\n"):
            statement = statement.strip()
            if statement:
                cur.execute(statement)

    def commit(self):
        self._raw.commit()

    def rollback(self):
        self._raw.rollback()

    def close(self):
        self._raw.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self._raw.commit()
            else:
                self._raw.rollback()
        finally:
            self._raw.close()
        return False


def connect():
    if USE_POSTGRES:
        import psycopg
        from psycopg.rows import dict_row
        # prepare_threshold=None: Neon's pooled endpoint (PgBouncer in
        # transaction mode) does not support server-side prepared statements.
        raw = psycopg.connect(DATABASE_URL, row_factory=dict_row,
                              connect_timeout=15, prepare_threshold=None)
        return _Connection(raw, postgres=True)
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return _Connection(con, postgres=False)


_SCHEMA = """
        CREATE TABLE IF NOT EXISTS bands(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL UNIQUE,center_mhz REAL NOT NULL,sample_rate REAL,enabled INTEGER NOT NULL DEFAULT 1,dwell_seconds INTEGER NOT NULL DEFAULT 5);
        CREATE TABLE IF NOT EXISTS sessions(id INTEGER PRIMARY KEY AUTOINCREMENT,source TEXT NOT NULL,mode TEXT NOT NULL,started_at TEXT NOT NULL,ended_at TEXT,notes TEXT);
        CREATE TABLE IF NOT EXISTS detections(id INTEGER PRIMARY KEY AUTOINCREMENT,session_id INTEGER,timestamp TEXT NOT NULL,frequency_mhz REAL,signal_strength_dbm REAL,bandwidth REAL,protocol TEXT,modulation TEXT,confidence REAL,anomaly INTEGER NOT NULL DEFAULT 0,source_row_index INTEGER,source TEXT NOT NULL,model_version TEXT,FOREIGN KEY(session_id) REFERENCES sessions(id));
        CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY AUTOINCREMENT,detection_id INTEGER,timestamp TEXT NOT NULL,severity TEXT NOT NULL,message TEXT NOT NULL,acknowledged INTEGER NOT NULL DEFAULT 0,FOREIGN KEY(detection_id) REFERENCES detections(id));
        CREATE TABLE IF NOT EXISTS system_settings(
          setting_key TEXT PRIMARY KEY, setting_value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS users(
          id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE COLLATE NOCASE,
          password_hash TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('operator','researcher','administrator')),
          active INTEGER NOT NULL DEFAULT 1, failed_login_count INTEGER NOT NULL DEFAULT 0,
          locked_until TEXT, created_at TEXT NOT NULL, last_login_at TEXT,
          approval_status TEXT NOT NULL DEFAULT 'approved'
        );
        CREATE TABLE IF NOT EXISTS auth_sessions(
          id INTEGER PRIMARY KEY AUTOINCREMENT, token_hash TEXT NOT NULL UNIQUE, user_id INTEGER NOT NULL,
          created_at TEXT NOT NULL, expires_at TEXT NOT NULL,
          FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS dataset_samples(
          id INTEGER PRIMARY KEY AUTOINCREMENT, file_name TEXT NOT NULL, stored_path TEXT NOT NULL,
          label TEXT NOT NULL, snr_db REAL, source TEXT NOT NULL, labeler_id INTEGER NOT NULL,
          reviewer_id INTEGER, reviewed_at TEXT, sample_count INTEGER NOT NULL, sample_shape TEXT NOT NULL,
          created_at TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
          FOREIGN KEY(labeler_id) REFERENCES users(id), FOREIGN KEY(reviewer_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS audit_log(
          id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, action_type TEXT NOT NULL,
          target_type TEXT NOT NULL, target_id TEXT, occurred_at TEXT NOT NULL, details TEXT,
          FOREIGN KEY(user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS model_registry(
          id INTEGER PRIMARY KEY AUTOINCREMENT, model_name TEXT NOT NULL, version TEXT NOT NULL UNIQUE,
          algorithm TEXT NOT NULL, model_path TEXT NOT NULL, metrics_json TEXT NOT NULL,
          dataset_reference TEXT NOT NULL, trained_at TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS alert_rules(
          id INTEGER PRIMARY KEY AUTOINCREMENT, severity TEXT NOT NULL UNIQUE,
          anomaly_threshold REAL NOT NULL DEFAULT 0.0, quiet_period_seconds INTEGER NOT NULL DEFAULT 60,
          email_enabled INTEGER NOT NULL DEFAULT 0, sms_enabled INTEGER NOT NULL DEFAULT 0,
          updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS predictions(
          id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, user_id INTEGER,
          task TEXT NOT NULL, algorithm TEXT NOT NULL, model_display_name TEXT,
          input_source TEXT NOT NULL, source_ref TEXT, frequency_mhz REAL,
          predicted_label TEXT, confidence REAL, actual_label TEXT,
          feedback_status TEXT NOT NULL DEFAULT 'unreviewed', session_id INTEGER,
          features_json TEXT,
          FOREIGN KEY(user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS user_datasets(
          id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, task_type TEXT NOT NULL,
          stored_filename TEXT NOT NULL, rows INTEGER NOT NULL DEFAULT 0, columns_json TEXT,
          uploaded_by INTEGER, uploaded_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'ready',
          used_in_training INTEGER NOT NULL DEFAULT 0, notes TEXT,
          FOREIGN KEY(uploaded_by) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS training_runs(
          id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL, finished_at TEXT,
          triggered_by INTEGER, status TEXT NOT NULL DEFAULT 'running',
          dataset_summary TEXT, results_json TEXT,
          FOREIGN KEY(triggered_by) REFERENCES users(id)
        );
        """


def _postgres_schema():
    ddl = _SCHEMA.replace("INTEGER PRIMARY KEY AUTOINCREMENT",
                          "INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY")
    # Emails are lower-cased by the app before insert/lookup, so a plain
    # unique constraint gives the same behaviour as SQLite's COLLATE NOCASE.
    ddl = ddl.replace(" COLLATE NOCASE", "")
    # Postgres REAL is float4; keep full double precision like SQLite.
    ddl = re.sub(r"\bREAL\b", "DOUBLE PRECISION", ddl)
    return ddl


def init_db():
    with connect() as con:
        con.executescript(_postgres_schema() if USE_POSTGRES else _SCHEMA)
        defaults=[("FM broadcast",98.0,240000,1,5),("Aviation voice",127.0,250000,1,5),("NOAA weather",162.4,250000,1,5),("VHF data / pager",150.0,250000,1,5),("433 MHz ISM",433.92,250000,1,5),("ADS-B",1090.0,2400000,1,5)]
        # Idempotent migration for databases created by earlier project chunks.
        detection_columns={r["name"] for r in con.execute("PRAGMA table_info(detections)").fetchall()}
        if "anomaly_score" not in detection_columns:
            con.execute("ALTER TABLE detections ADD COLUMN anomaly_score DOUBLE PRECISION")
        if "snr_db" not in detection_columns:
            con.execute("ALTER TABLE detections ADD COLUMN snr_db DOUBLE PRECISION")
        for _col, _ddl in (("predicted_modulation", "ALTER TABLE detections ADD COLUMN predicted_modulation TEXT"),
                           ("prediction_model", "ALTER TABLE detections ADD COLUMN prediction_model TEXT"),
                           ("prediction_confidence", "ALTER TABLE detections ADD COLUMN prediction_confidence DOUBLE PRECISION")):
            if _col not in detection_columns:
                con.execute(_ddl)
        if "archived" not in detection_columns:
            con.execute("ALTER TABLE detections ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
        alert_columns={r["name"] for r in con.execute("PRAGMA table_info(alerts)").fetchall()}
        if "acknowledged_by" not in alert_columns:
            con.execute("ALTER TABLE alerts ADD COLUMN acknowledged_by INTEGER")
        if "acknowledged_at" not in alert_columns:
            con.execute("ALTER TABLE alerts ADD COLUMN acknowledged_at TEXT")
        user_columns={r["name"] for r in con.execute("PRAGMA table_info(users)").fetchall()}
        if "approval_status" not in user_columns:
            con.execute("ALTER TABLE users ADD COLUMN approval_status TEXT NOT NULL DEFAULT 'approved'")
            # Accounts that were waiting for activation when this feature was
            # added are pending requests, not approved or denied ones.
            con.execute("UPDATE users SET approval_status='pending' WHERE active=0")
        session_columns={r["name"] for r in con.execute("PRAGMA table_info(sessions)").fetchall()}
        if "band_id" not in session_columns:
            con.execute("ALTER TABLE sessions ADD COLUMN band_id INTEGER")
        if "sample_rate" not in session_columns:
            con.execute("ALTER TABLE sessions ADD COLUMN sample_rate DOUBLE PRECISION")
        for row in defaults:
            con.execute("INSERT OR IGNORE INTO bands(name,center_mhz,sample_rate,enabled,dwell_seconds) VALUES(?,?,?,?,?)",row)
        from datetime import datetime, timezone
        # Previous development chunks used 25 kS/s defaults, below typical RTL-SDR rates.
        # Bring those specific legacy defaults up to 250 kS/s; preserve any other admin-set rates.
        con.execute("UPDATE bands SET sample_rate=250000 WHERE name IN ('Aviation voice','NOAA weather','VHF data / pager') AND sample_rate=25000")
        con.execute("UPDATE bands SET sample_rate=2400000 WHERE name='ADS-B' AND sample_rate=2000000")
        # One-time first-administrator bootstrap migration.
        # If older versions already contain pending administrator registrations but
        # no active administrator, activate only the earliest registered administrator.
        # Persist completion so later pending administrators are never auto-approved.
        setting = con.execute(
            "SELECT setting_value FROM system_settings WHERE setting_key='first_admin_bootstrap_complete'"
        ).fetchone()
        if setting is None:
            active_admin = con.execute(
                "SELECT id FROM users WHERE role='administrator' AND active=1 ORDER BY id LIMIT 1"
            ).fetchone()
            if active_admin:
                con.execute(
                    "INSERT INTO system_settings(setting_key,setting_value) VALUES('first_admin_bootstrap_complete','1')"
                )
            else:
                first_pending_admin = con.execute(
                    "SELECT id FROM users WHERE role='administrator' ORDER BY id LIMIT 1"
                ).fetchone()
                if first_pending_admin:
                    con.execute("UPDATE users SET active=1 WHERE id=?", (first_pending_admin['id'],))
                    con.execute(
                        "INSERT INTO system_settings(setting_key,setting_value) VALUES('first_admin_bootstrap_complete','1')"
                    )
                else:
                    con.execute(
                        "INSERT INTO system_settings(setting_key,setting_value) VALUES('first_admin_bootstrap_complete','0')"
                    )
        else:
            # Complete a bootstrap that was left at 0 if the first admin was
            # registered before the updated registration endpoint was installed.
            if setting['setting_value'] == '0':
                first_pending_admin = con.execute(
                    "SELECT id FROM users WHERE role='administrator' ORDER BY id LIMIT 1"
                ).fetchone()
                if first_pending_admin:
                    con.execute("UPDATE users SET active=1 WHERE id=?", (first_pending_admin['id'],))
                    con.execute(
                        "UPDATE system_settings SET setting_value='1' WHERE setting_key='first_admin_bootstrap_complete'"
                    )
        stamp=datetime.now(timezone.utc).isoformat()
        for severity, threshold, quiet in [("low",0.55,120),("medium",0.70,60),("high",0.85,30)]:
            con.execute("INSERT OR IGNORE INTO alert_rules(severity,anomaly_threshold,quiet_period_seconds,updated_at) VALUES(?,?,?,?)",
                        (severity,threshold,quiet,stamp))
