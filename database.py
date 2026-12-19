"""SQLite persistence for learning progress and local road observations."""
import sqlite3
from contextlib import contextmanager
from config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS quiz_attempts (
 id INTEGER PRIMARY KEY AUTOINCREMENT, score INTEGER NOT NULL,
 total INTEGER NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS checklist_items (
 id INTEGER PRIMARY KEY AUTOINCREMENT, item_key TEXT UNIQUE NOT NULL,
 label TEXT NOT NULL, completed INTEGER NOT NULL DEFAULT 0,
 updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS observations (
 id INTEGER PRIMARY KEY AUTOINCREMENT, category TEXT NOT NULL,
 severity TEXT NOT NULL, area TEXT NOT NULL DEFAULT '',
 description TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""
@contextmanager
def connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()
def init_db():
    with connection() as c:
        c.executescript(SCHEMA)
        defaults = [
            ("tyres","Check tyres for visible damage and suitable inflation"),
            ("lights","Check headlights, brake lights and indicators"),
            ("brakes","Check brake operation before a journey"),
            ("mirrors","Adjust mirrors and clear windows"),
            ("helmet","Wear a correctly fitted and fastened helmet on a two-wheeler"),
            ("belt","Use available seat belts for every journey"),
            ("phone","Set navigation before moving; do not handle a phone while driving"),
            ("documents","Check required vehicle documents using current local guidance"),
        ]
        c.executemany("INSERT OR IGNORE INTO checklist_items(item_key,label) VALUES(?,?)", defaults)
def dashboard():
    with connection() as c:
        attempts = c.execute("SELECT COUNT(*) n, COALESCE(MAX(score),0) best FROM quiz_attempts").fetchone()
        obs = c.execute("SELECT COUNT(*) n FROM observations").fetchone()["n"]
        checklist = c.execute("SELECT COUNT(*) n, SUM(completed) done FROM checklist_items").fetchone()
    return {"quiz_attempts":attempts["n"],"best_quiz_score":attempts["best"],
            "observations_logged":obs,"checklist_total":checklist["n"],
            "checklist_completed":checklist["done"] or 0}
def get_checklist():
    with connection() as c:
        return [dict(x) for x in c.execute("SELECT * FROM checklist_items ORDER BY id")]
def set_checklist(item_key, completed):
    with connection() as c:
        cur = c.execute("UPDATE checklist_items SET completed=?, updated_at=CURRENT_TIMESTAMP WHERE item_key=?",
                        (1 if completed else 0,item_key))
        return cur.rowcount
def add_attempt(score,total):
    with connection() as c:
        c.execute("INSERT INTO quiz_attempts(score,total) VALUES(?,?)",(score,total))
def get_attempts():
    with connection() as c:
        return [dict(x) for x in c.execute("SELECT * FROM quiz_attempts ORDER BY id DESC LIMIT 10")]
def add_observation(category,severity,area,description):
    with connection() as c:
        cur=c.execute("INSERT INTO observations(category,severity,area,description) VALUES(?,?,?,?)",
                      (category,severity,area,description))
        return cur.lastrowid
def get_observations():
    with connection() as c:
        return [dict(x) for x in c.execute("SELECT * FROM observations ORDER BY id DESC LIMIT 50")]
def delete_observation(record_id):
    with connection() as c:
        cur=c.execute("DELETE FROM observations WHERE id=?",(record_id,))
        return cur.rowcount
