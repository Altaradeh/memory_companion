import sqlite3, json, datetime, uuid
from pathlib import Path

DB_PATH = Path("backend/memories.db")

class MemoryDB:
    def __init__(self):
        init_needed = not DB_PATH.exists()
        self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        if init_needed:
            self._init_db()
        else:
            self._maybe_migrate()

    def _init_db(self):
        c = self.conn.cursor()
        c.execute("""
            CREATE TABLE memories (
                id TEXT PRIMARY KEY,
                timestamp TEXT,
                content TEXT,
                summary TEXT,
                embedding_json TEXT
            )
        """)
        c.execute("""
            CREATE TABLE alerts (
                id TEXT PRIMARY KEY,
                timestamp TEXT,
                alert_type TEXT,
                message TEXT,
                severity INTEGER DEFAULT 0,
                read INTEGER DEFAULT 0
            )
        """)
        self.conn.commit()

    def _maybe_migrate(self):
        """Add missing columns if upgrading from earlier schema versions."""
        c = self.conn.cursor()
        # Check for severity column in alerts
        try:
            c.execute("PRAGMA table_info(alerts)")
            cols = [r[1] for r in c.fetchall()]
            if 'severity' not in cols:
                c.execute("ALTER TABLE alerts ADD COLUMN severity INTEGER DEFAULT 0")
            if 'read' not in cols:
                c.execute("ALTER TABLE alerts ADD COLUMN read INTEGER DEFAULT 0")
                self.conn.commit()
        except Exception:
            pass

    def add_memory(self, content, summary, embedding):
        mid = str(uuid.uuid4())
        ts = datetime.datetime.utcnow().isoformat()
        emb_json = json.dumps(embedding)
        c = self.conn.cursor()
        c.execute(
            "INSERT INTO memories VALUES (?,?,?,?,?)",
            (mid, ts, content, summary, emb_json)
        )
        self.conn.commit()
        return mid

    def list_memories(self, limit=50):
        c = self.conn.cursor()
        c.execute(
            "SELECT id, timestamp, summary, content FROM memories ORDER BY timestamp DESC LIMIT ?",
            (limit,)
        )
        rows = c.fetchall()
        return [
            {"id": r[0], "timestamp": r[1], "summary": r[2], "content": r[3]}
            for r in rows
        ]

    def memories_for_date(self, date_str: str):
        """Return all memories whose UTC date (YYYY-MM-DD) matches date_str."""
        c = self.conn.cursor()
        like_prefix = f"{date_str}"
        c.execute(
            "SELECT id, timestamp, summary, content FROM memories WHERE substr(timestamp,1,10)=? ORDER BY timestamp ASC",
            (like_prefix,)
        )
        rows = c.fetchall()
        return [
            {"id": r[0], "timestamp": r[1], "summary": r[2], "content": r[3]}
            for r in rows
        ]

    def add_alert(self, msg, alert_type="possible_distress", severity: int = 0):
        aid = str(uuid.uuid4())
        ts = datetime.datetime.utcnow().isoformat()
        self.conn.execute(
            "INSERT INTO alerts (id, timestamp, alert_type, message, severity, read) VALUES (?,?,?,?,?,0)",
            (aid, ts, alert_type, msg, severity)
        )
        self.conn.commit()

    def list_alerts(self, unread_only=False):
        c = self.conn.cursor()
        if unread_only:
            c.execute(
                "SELECT id, timestamp, alert_type, message, severity, read FROM alerts WHERE read=0 ORDER BY timestamp DESC"
            )
        else:
            c.execute(
                "SELECT id, timestamp, alert_type, message, severity, read FROM alerts ORDER BY timestamp DESC"
            )
        rows = c.fetchall()
        alerts = []
        for r in rows:
            # r indices: 0 id,1 timestamp,2 type,3 message,4 severity,5 read
            sev = 0
            read_flag = 0
            if len(r) >= 5:
                sev = r[4] if r[4] is not None else 0
            if len(r) >= 6:
                read_flag = r[5]
            alerts.append({
                "id": r[0],
                "timestamp": r[1],
                "type": r[2],
                "message": r[3],
                "severity": sev,
                "read": read_flag
            })
        return alerts

    def mark_alert_read(self, alert_id: str) -> bool:
        c = self.conn.cursor()
        c.execute("UPDATE alerts SET read=1 WHERE id=?", (alert_id,))
        self.conn.commit()
        return c.rowcount > 0

    def delete_alert(self, alert_id: str) -> bool:
        c = self.conn.cursor()
        c.execute("DELETE FROM alerts WHERE id=?", (alert_id,))
        self.conn.commit()
        return c.rowcount > 0
