import os, sqlite3
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = os.getenv("DATABASE_PATH", "data/banglaguard.db")

def connect():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)

def init_db():
    with connect() as con:
        con.execute("CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, text_preview TEXT, label TEXT, confidence REAL, model TEXT, created_at TEXT)")

def save_prediction(text, label, confidence, model):
    with connect() as con:
        con.execute("INSERT INTO predictions(text_preview,label,confidence,model,created_at) VALUES(?,?,?,?,?)",
                    (text[:240], label, float(confidence), model, datetime.now(timezone.utc).isoformat()))

def get_history(limit=30):
    with connect() as con:
        rows = con.execute("SELECT id,text_preview,label,confidence,model,created_at FROM predictions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    names = ["id","text","label","confidence","model","created_at"]
    return [dict(zip(names, row)) for row in rows]
