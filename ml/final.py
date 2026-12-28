"""Train the final model, check it once on the test set, and save it for the API."""
import json
import logging

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

from ml.train import DATA, FEATURES, LABELS, MODELS, TARGETS, models, preprocessor, split
from ml.train_torch import PARAMS, fit, predict

FINAL = MODELS / "final_model.joblib"


def evaluate(name, target, truth, predicted):
    report = classification_report(truth, predicted, labels=LABELS,
                                   output_dict=True, zero_division=0)
    with mlflow.start_run(run_name=f"test_{name}_{target}"):
        mlflow.log_params({"model": name, "target": target})
        mlflow.log_metric("test_macro_f1", report["macro avg"]["f1-score"])
        for label in LABELS:
            for metric in ["precision", "recall"]:
                mlflow.log_metric(f"test_{metric}_{label}", report[str(label)][metric])
        matrix = confusion_matrix(truth, predicted, labels=LABELS)
        mlflow.log_dict({"confusion_matrix": matrix.tolist()}, "confusion_matrix.json")
    logging.info("TEST | %s | %s | macro F1 = %.3f",
                 target, name, report["macro avg"]["f1-score"])


def main():
    MODELS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(MODELS / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("pr-resolution-time")

    # use the tuned settings if ml/tune.py has been run, else the defaults
    path = MODELS / "best_params.json"
    best = json.loads(path.read_text()) if path.exists() else {}
    params = {**PARAMS, **best.get("pytorch", {}).get("params", {})}

    train, val, test = split(pd.read_parquet(DATA))
    prep = preprocessor()
    x_train = prep.fit_transform(train[FEATURES]).astype(np.float32)
    x_val = torch.tensor(prep.transform(val[FEATURES]).astype(np.float32))
    x_test = prep.transform(test[FEATURES]).astype(np.float32)

    model = fit(torch.tensor(x_train), torch.tensor(train[TARGETS].to_numpy()),
                x_val, torch.tensor(val[TARGETS].to_numpy()), params)
    predictions = predict(model, torch.tensor(x_test))

    # training used class weights, which distorts probabilities; correct them on validation
    with torch.no_grad():
        val_out = model(x_val)
        test_out = model(torch.tensor(x_test))
    calibrators = [LogisticRegression(max_iter=1000).fit(out.numpy(), val[target])
                   for out, target in zip(val_out, TARGETS)]

    for i, target in enumerate(TARGETS):
        evaluate("pytorch", target, test[target], predictions[i])
        for name in ["majority", "logistic", "gradient_boosting"]:
            baseline = models()[name]
            if name in best:
                baseline.set_params(**best[name]["params"])
            baseline.fit(x_train, train[target])
            evaluate(name, target, test[target], baseline.predict(x_test))

    joblib.dump({"prep": prep, "model": model, "calibrators": calibrators}, FINAL)
    with mlflow.start_run(run_name="final_model"):
        mlflow.log_params(params)
        mlflow.log_artifact(str(FINAL))
    logging.info("Saved %s", FINAL)

    # how good are the probabilities? lower log loss is better
    for target, calibrator, out in zip(TARGETS, calibrators, test_out):
        rows = np.arange(len(test))
        probs = calibrator.predict_proba(out.numpy())[rows, test[target]]
        usual = train[target].value_counts(normalize=True).reindex(LABELS).to_numpy()
        logging.info("%s | log loss: model %.3f, training frequencies %.3f", target,
                     -np.log(probs).mean(), -np.log(usual[test[target]]).mean())


if __name__ == "__main__":
    main()
