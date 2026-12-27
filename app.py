"""Local, single-process learning app. Only reviewed examples are stored."""
from contextlib import closing
from pathlib import Path
import sqlite3
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from evaluate import report
from model import TEAMS, examples, predict, train

app = FastAPI(title="Guest Intent")
db = "reviews.sqlite"
lock = Lock()
model = train()
baseline = report(model)
reserved = {t.casefold() for t, _ in examples("holdout.tsv")}


class Message(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=500)


class Review(Message):
    label: str


@app.get("/")
def homepage():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/baseline")
def metrics():
    return baseline


@app.post("/predict")
def classify(item: Message):
    return predict(model, item.text)


def feedback(text=None, label=None):
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS reviews "
                     "(key TEXT PRIMARY KEY, text TEXT, label TEXT)")
        if text:
            conn.execute("INSERT OR REPLACE INTO reviews VALUES (?, ?, ?)",
                         (text.casefold(), text, label))
        return conn.execute("SELECT text, label FROM reviews ORDER BY key").fetchall()


@app.post("/review")
def save(item: Review):
    if item.label not in TEAMS:
        raise HTTPException(422, "Unknown intent")
    if item.text.casefold() in reserved:
        raise HTTPException(409, "Reserved test message. Try your own wording.")
    with lock:
        return {"saved": len(feedback(item.text, item.label))}


@app.post("/retrain")
def retrain():
    global model
    with lock:
        rows = feedback()
        candidate = train(rows)
        comparison = report(candidate)
        model = candidate
        return dict(examples=len(rows), candidate=comparison)
