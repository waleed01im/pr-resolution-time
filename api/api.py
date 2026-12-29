"""Backend for the web page. Run: python -m api.api"""
import joblib
import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS

from ml.features import add_features, clean, load
from ml.p2_features import FEATURE_COLUMNS
from ml.predict_features import prepare_features
from ml.train import FEATURES, MODELS, TARGETS

RANGES = ["within_1_day", "1_to_7_days", "7_to_30_days", "not_within_30_days"]

app = Flask(__name__)
CORS(app)  # lets the React page call this server
saved = joblib.load(MODELS / "final_model.joblib")
saved["model"].eval()
past = clean(load())
languages = past.groupby("full_name")["language"].first().to_dict()

# Project 2: its model, and the snapshot prepared the way its features expect
project2 = joblib.load(MODELS / "project2_model.joblib")
raw = load()
raw["merged"] = raw["merged_at"].notna()
raw["resolved_at"] = raw["closed_at"].fillna(raw["merged_at"])
resolved = raw[(raw["merged"] | (raw["state"] == "closed")) & raw["resolved_at"].notna()]
repo_info = {
    row["full_name"]: {"id": row["repo_id"], "full_name": row["full_name"],
                       "language": row["language"], "stars": row["stars"],
                       "forks": row["forks"]}
    for row in raw.drop_duplicates("full_name").to_dict("records")}


def features_for(title, author, repo):
    # same feature code as training, on this author's and repository's old PRs
    new = pd.DataFrame([{"id": -1, "title": title, "user_login": author,
                         "full_name": repo, "language": languages[repo],
                         "created_at": pd.Timestamp.now("UTC"), "merged": False}])
    old = past[(past["user_login"] == author) | (past["full_name"] == repo)]
    return add_features(pd.concat([old, new], ignore_index=True)).tail(1)


def project2_probability(title, author, repo):
    info = repo_info[repo]
    now = pd.Timestamp.now("UTC")
    old = resolved[((resolved["repo_id"] == info["id"]) | (resolved["user_login"] == author))
                   & (resolved["resolved_at"] < now)]
    # Project 2's code counts a PR as merged when merged_at is not None
    history = [{"repo_id": r, "user_login": u, "merged_at": True if m else None}
               for r, u, m in zip(old["repo_id"], old["user_login"], old["merged"])]
    x = prepare_features(title, now, info, history, author)
    return round(float(project2.predict_proba(x[FEATURE_COLUMNS])[0, 1]), 4)

@app.get("/")
def index():
    return jsonify({"message": "Hello from the PR prediction API!"})

@app.get("/repos")
def repos():
    return jsonify(sorted(languages))


@app.get("/authors")
def authors():
    repo = request.args.get("repo", "")
    names = past.loc[past["full_name"] == repo, "user_login"].unique()
    # "unknown_..." is the filler for PRs with no author
    return jsonify(sorted((n for n in names if not n.startswith("unknown_")), key=str.lower))


@app.get("/titles")
def titles():
    repo = request.args.get("repo", "")
    author = request.args.get("author", "")
    prs = past[(past["full_name"] == repo) & (past["user_login"] == author)]
    newest = prs.sort_values("created_at", ascending=False)["title"].str.strip()
    return jsonify(newest[newest != ""].drop_duplicates().tolist())


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object."), 400
    title, author, repo = (str(data.get(k) or "").strip() for k in ["title", "author", "repo"])
    if not title or not author or repo not in languages:
        return jsonify(error="Give a title, an author and a repo from /repos."), 400

    x = saved["prep"].transform(features_for(title, author, repo)[FEATURES])
    with torch.no_grad():
        outputs = saved["model"](torch.tensor(x.astype(np.float32)))

    result = {"project2_merge_probability": project2_probability(title, author, repo)}
    for target, out, calibrator in zip(TARGETS, outputs, saved["calibrators"]):
        probs = calibrator.predict_proba(out.numpy())[0]
        result[target.removesuffix("_class")] = {
            name: round(float(p), 4) for name, p in zip(RANGES, probs)}
    return jsonify(result)


if __name__ == "__main__":
    app.run(port=5000)