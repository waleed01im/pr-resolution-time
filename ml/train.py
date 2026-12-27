import logging
import sys
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "model_data.parquet"
MODELS = ROOT / "models"
TARGETS = ["merge_class", "close_class"]
LABELS = [0, 1, 2, 3]

HISTORY = [f"{who}_{what}" for who in ["author", "repo"]
           for what in ["count", "merge_rate", "merge_days", "close_days"]]
NUMERIC = HISTORY + ["title_length", "has_fix", "has_docs", "has_bump", "has_wip"]
CATEGORICAL = ["full_name", "language", "hour", "weekday"]
FEATURES = NUMERIC + CATEGORICAL + ["title"]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def split(df):
    df = df.sort_values(["created_at", "id"]).reset_index(drop=True)
    a, b = int(len(df) * 0.7), int(len(df) * 0.8)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def preprocessor():
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                            StandardScaler())
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("title", TfidfVectorizer(max_features=2000, min_df=3), "title"),
    ], sparse_threshold=0)


def models():
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "gradient_boosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, class_weight="balanced",
            n_jobs=-1, random_state=42),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=200, min_samples_leaf=5, class_weight="balanced",
            n_jobs=-1, random_state=42),
    }


def run(name, model, target, train, val):
    with mlflow.start_run(run_name=f"{name}_{target}"):
        pipeline = make_pipeline(preprocessor(), model)
        pipeline.fit(train[FEATURES], train[target])
        predicted = pipeline.predict(val[FEATURES])

        report = classification_report(val[target], predicted, labels=LABELS,
                                       output_dict=True, zero_division=0)
        mlflow.log_params({"model": name, "target": target,
                           "train_rows": len(train), "val_rows": len(val)})
        mlflow.log_metric("val_macro_f1", report["macro avg"]["f1-score"])
        for label in LABELS:
            for metric in ["precision", "recall"]:
                mlflow.log_metric(f"val_{metric}_{label}", report[str(label)][metric])
        matrix = confusion_matrix(val[target], predicted, labels=LABELS)
        mlflow.log_dict({"confusion_matrix": matrix.tolist()}, "confusion_matrix.json")
        logging.info("%s | %s | macro F1 = %.3f",
                     target, name, report["macro avg"]["f1-score"])


def main():
    try:
        df = pd.read_parquet(DATA)
        needed = FEATURES + TARGETS + ["id", "created_at"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        train, val, _ = split(df)  # test set stays untouched
        
        MODELS.mkdir(exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{(MODELS / 'mlflow.db').as_posix()}")
        if mlflow.get_experiment_by_name("pr-resolution-time") is None:
            mlflow.create_experiment("pr-resolution-time",
                                     artifact_location=(MODELS / "mlruns").as_uri())
        mlflow.set_experiment("pr-resolution-time")
    except FileNotFoundError:
        logging.error("Run ml/features.py first. Missing: %s", DATA)
        sys.exit(1)
    except Exception:
        logging.exception("Setup failed")
        sys.exit(1)

    failed = []
    for target in TARGETS:
        for name, model in models().items():
            try:
                run(name, model, target, train, val)
            except Exception:
                logging.exception("%s failed for %s", name, target)
                failed.append(f"{name}_{target}")

    if failed:
        logging.error("Failed runs: %s", failed)
        sys.exit(1)
    logging.info("All runs finished")


if __name__ == "__main__":
    main()