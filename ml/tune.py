import json
import logging
import sys

import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score

from ml.train import DATA, FEATURES, LABELS, MODELS, TARGETS, preprocessor, split
from ml.train_torch import PARAMS, fit, predict

TRIALS = {"pytorch": 30, "gradient_boosting": 15, "random_forest": 15}
DEFAULTS = {
    "pytorch": {k: PARAMS[k] for k in
                ["hidden", "dropout", "lr", "weight_decay", "batch_size"]},
    "gradient_boosting": {"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31,
                          "min_samples_leaf": 20, "l2_regularization": 0.001},
    "random_forest": {"n_estimators": 200, "min_samples_leaf": 5,
                      "max_features": "sqrt", "max_depth": 40},
}


def suggest(name, t):
    if name == "pytorch":
        return {"hidden": t.suggest_categorical("hidden", [64, 128, 256]),
                "dropout": t.suggest_float("dropout", 0.1, 0.6),
                "lr": t.suggest_float("lr", 1e-4, 3e-3, log=True),
                "weight_decay": t.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                "batch_size": t.suggest_categorical("batch_size", [128, 256, 512])}
    if name == "gradient_boosting":
        return {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_iter": t.suggest_int("max_iter", 50, 300),
                "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 63),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 20, 200),
                "l2_regularization": t.suggest_float("l2_regularization", 1e-3, 10, log=True)}
    return {"n_estimators": t.suggest_int("n_estimators", 100, 300),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 2, 50, log=True),
            "max_features": t.suggest_categorical("max_features", ["sqrt", 0.1, 0.3]),
            "max_depth": t.suggest_int("max_depth", 8, 40)}


def score(name, params, x_train, y_train, x_val, y_val):
    if name == "pytorch":
        tensors = [torch.tensor(x_train), torch.tensor(y_train),
                   torch.tensor(x_val), torch.tensor(y_val)]
        model = fit(*tensors, {**PARAMS, **params})
        predictions = predict(model, tensors[2])
    else:
        predictions = []
        for i in range(len(TARGETS)):
            if name == "gradient_boosting":
                model = HistGradientBoostingClassifier(
                    class_weight="balanced", random_state=42, **params)
            else:
                model = RandomForestClassifier(
                    class_weight="balanced", random_state=42, n_jobs=-1, **params)
            predictions.append(model.fit(x_train, y_train[:, i]).predict(x_val))
    return [f1_score(y_val[:, i], p, labels=LABELS, average="macro", zero_division=0)
            for i, p in enumerate(predictions)]


def tune(name, data):
    def objective(trial):
        params = suggest(name, trial)
        with mlflow.start_run(run_name=f"{name}_trial_{trial.number}"):
            mlflow.log_params({"model": name, **params})
            merge, close = score(name, params, *data)
            mlflow.log_metrics({"val_macro_f1_merge": merge,
                                "val_macro_f1_close": close,
                                "val_macro_f1_mean": (merge + close) / 2})
        trial.set_user_attr("scores", [merge, close])
        return (merge + close) / 2

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial(DEFAULTS[name])
    study.optimize(objective, n_trials=TRIALS[name], catch=(Exception,))
    return study.best_trial  # raises ValueError if every trial failed


def main():
    try:
        train, val, _ = split(pd.read_parquet(DATA))  # test set stays untouched
        prep = preprocessor()
        data = (prep.fit_transform(train[FEATURES]).astype(np.float32),
                train[TARGETS].to_numpy(dtype=np.int64),
                prep.transform(val[FEATURES]).astype(np.float32),
                val[TARGETS].to_numpy(dtype=np.int64))
        mlflow.set_tracking_uri(f"sqlite:///{(MODELS / 'mlflow.db').as_posix()}")
        mlflow.set_experiment("pr-resolution-time")
    except FileNotFoundError:
        logging.error("Run ml/features.py first. Missing: %s", DATA)
        sys.exit(1)
    except Exception:
        logging.exception("Setup failed")
        sys.exit(1)

    best, failed = {}, []
    for name in TRIALS:
        try:
            trial = tune(name, data)
            best[name] = {"params": trial.params, "scores": trial.user_attrs["scores"]}
            (MODELS / "best_params.json").write_text(json.dumps(best, indent=2))
        except Exception:
            logging.exception("Tuning failed for %s", name)
            failed.append(name)

    for name, result in best.items():
        logging.info("%s | merge %.3f | close %.3f", name, *result["scores"])
    if failed:
        logging.error("Failed: %s", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()