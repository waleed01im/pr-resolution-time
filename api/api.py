"""Run: python -m api.api"""
import logging

import os
from fastapi.middleware.cors import CORSMiddleware

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api import db

import joblib
import pandas as pd
import torch
import uvicorn

from fastapi import HTTPException

from api.schemas import PredictionRequest, PredictionResponse
from ml.features import add_features
from ml.p2_features import FEATURE_COLUMNS
from ml.predict_features import prepare_features
from ml.train import FEATURES, MODELS


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

app = FastAPI(title="PR Resolution Time Predictor API")

origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    log.exception("Unexpected error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"error": "Something went wrong on our side."})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/repos")
def get_repositories():
    return db.get_repos()


@app.get("/authors")
def get_authors(repo: str):
    return db.get_repo_authors(repo)


@app.get("/titles")
def get_titles(repo: str, author: str):
    return db.get_author_titles(repo, author)


model = None
project2_model = None


def get_model():
    global model

    if model is None:
        model = joblib.load(MODELS / "final_model.joblib")
        model["model"].eval()

    return model


def get_project2_model():
    global project2_model

    if project2_model is None:
        project2_model = joblib.load(MODELS / "project2_model.joblib")

    return project2_model


def prepare_time_features(title, created_at, repo, author):
    new = pd.DataFrame([{"id": -1, "title": title, "user_login": author,
                         "full_name": repo["full_name"], "language": db.languages[repo["full_name"]],
                         "created_at": created_at, "merged": False}])
    old = db.get_past_prs(repo["full_name"], author)
    return add_features(pd.concat([old, new], ignore_index=True)).tail(1)


def time_ranges(probabilities):
    names = ["within_1_day", "1_to_7_days", "7_to_30_days", "not_within_30_days"]
    return {name: round(float(p), 4) for name, p in zip(names, probabilities)}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    title = request.title.strip()
    author = request.author.strip()

    # 1. Get repository information
    repo = db.get_repo(request.repo)

    if repo is None:
        raise HTTPException(status_code=404, detail="Repository not found.")

    if not title or not author:
        raise HTTPException(status_code=400, detail="Title and author are required.")

    # 2. Get previous PR history
    now = pd.Timestamp.now("UTC")
    history = db.get_resolved_history(repo["id"], author, now)

    # 3. Prepare model features
    features = prepare_features(title, now, repo, history, author)
    time_features = prepare_time_features(title, now, repo, author)

    # 4. Predict merge probability (Project 2 model)
    probability = get_project2_model().predict_proba(features[FEATURE_COLUMNS])[0][1]

    # 5. Predict time to merge and time to close (PyTorch model)
    saved = get_model()
    x = saved["prep"].transform(time_features[FEATURES]).astype("float32")

    with torch.no_grad():
        merge_out, close_out = saved["model"](torch.tensor(x))

    merge_calibrator, close_calibrator = saved["calibrators"]

    return {
        "project2_merge_probability": round(float(probability), 4),
        "merge": time_ranges(merge_calibrator.predict_proba(merge_out.numpy())[0]),
        "close": time_ranges(close_calibrator.predict_proba(close_out.numpy())[0]),
    }


if __name__ == "__main__":
    uvicorn.run(app, port=5000)