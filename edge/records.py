"""Durable inspection history. Sending a result never blocks the next cycle."""
from contextlib import closing
import json
import logging
import sqlite3
import threading
import time

import requests


class RecordStore:
    def __init__(self, path):
        self.path = path
        self.wakeup = threading.Event()
        with closing(self.connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""CREATE TABLE IF NOT EXISTS inspections (
                local_id TEXT PRIMARY KEY, station_id TEXT NOT NULL, overall TEXT NOT NULL,
                record TEXT NOT NULL, payload TEXT, result_id INTEGER,
                fp_pushed INTEGER DEFAULT 0, retry_after REAL DEFAULT 0
            )""")
            conn.execute("CREATE INDEX IF NOT EXISTS unsent ON inspections(retry_after) WHERE result_id IS NULL")

    def connect(self):
        conn = sqlite3.connect(self.path, timeout=5)
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, record, payload):
        with closing(self.connect()) as conn, conn:
            conn.execute("""INSERT INTO inspections(local_id,station_id,overall,record,payload)
                            VALUES (?,?,?,?,?)""",
                         (record["local_id"], record["station_id"], record["overall"],
                          json.dumps(record, ensure_ascii=False), json.dumps(payload, ensure_ascii=False)))
        self.wakeup.set()

    def list(self, station_id="", overall="", local_id="", limit=100):
        query = "SELECT record,result_id,fp_pushed FROM inspections WHERE 1=1"
        args = []
        for key, value in (("station_id", station_id), ("overall", overall), ("local_id", local_id)):
            if value:
                query += f" AND {key}=?"
                args.append(value)
        with closing(self.connect()) as conn:
            rows = conn.execute(query + " ORDER BY rowid DESC LIMIT ?", [*args, limit]).fetchall()
        return [dict(json.loads(r["record"]), result_id=r["result_id"],
                     hub_reported=r["result_id"] is not None, fp_pushed=bool(r["fp_pushed"])) for r in rows]

    def mark_sent(self, local_id):
        with closing(self.connect()) as conn, conn:
            conn.execute("UPDATE inspections SET fp_pushed=1 WHERE local_id=?", (local_id,))

    def send_one(self, url):
        with closing(self.connect()) as conn:
            row = conn.execute("""SELECT local_id,payload FROM inspections
                                  WHERE result_id IS NULL AND retry_after<=?
                                  ORDER BY retry_after,rowid LIMIT 1""", (time.time(),)).fetchone()
        if row is None:
            return False
        try:
            reply = requests.post(url, json=json.loads(row["payload"]), timeout=5)
            reply.raise_for_status()
            result_id = int(reply.json()["result_id"])
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            with closing(self.connect()) as conn, conn:
                conn.execute("UPDATE inspections SET retry_after=? WHERE local_id=?",
                             (time.time() + 10, row["local_id"]))
            logging.warning("检测记录 %s 等待补传: %s", row["local_id"], exc)
            return bool(getattr(exc, "response", None) is not None and 400 <= exc.response.status_code < 500)
        with closing(self.connect()) as conn, conn:
            conn.execute("UPDATE inspections SET result_id=?,payload=NULL WHERE local_id=?",
                         (result_id, row["local_id"]))
        return True

    def sync(self, url, stop):
        while not stop.is_set():
            self.wakeup.clear()
            try:
                if self.send_one(url):
                    continue
            except sqlite3.Error:
                logging.exception("读取本地补传队列失败")
            self.wakeup.wait(3)
