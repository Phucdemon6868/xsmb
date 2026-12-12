"""uvicorn api:app --app-dir src"""
import json
from fastapi import FastAPI, HTTPException
from data import ROOT

app = FastAPI(title="XSMB research API")


def latest():
    files = sorted((ROOT / "reports").glob("prediction_*.json"))
    if not files:
        raise HTTPException(404, "run main.py first")
    return json.loads(files[-1].read_text(encoding="utf-8"))


@app.get("/prediction")
def prediction():
    return latest()


@app.get("/prediction/{number}")
def one(number: str):
    for r in latest()["numbers"]:
        if r["number"] == number.zfill(2):
            return r
    raise HTTPException(404, "number must be 00..99")
