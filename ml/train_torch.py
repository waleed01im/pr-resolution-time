import copy
import logging
import sys

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn

from ml.train import DATA, FEATURES, LABELS, MODELS, TARGETS, preprocessor, split

PARAMS = {"hidden": 128, "dropout": 0.3, "lr": 0.001, "weight_decay": 0.0001,
          "batch_size": 256, "epochs": 50, "patience": 5, "seed": 42}


class Net(nn.Module):
    def __init__(self, inputs, hidden, dropout):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout))
        self.heads = nn.ModuleList(
            [nn.Linear(hidden // 2, len(LABELS)) for _ in TARGETS])

    def forward(self, x):
        x = self.shared(x)
        return [head(x) for head in self.heads]


def class_weights(y):
    counts = np.bincount(y, minlength=len(LABELS))
    weights = len(y) / (len(LABELS) * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return [out.argmax(dim=1).numpy() for out in model(x)]


def fit(x_train, y_train, x_val, y_val, p):
    torch.manual_seed(p["seed"])
    model = Net(x_train.shape[1], p["hidden"], p["dropout"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"],
                                  weight_decay=p["weight_decay"])
    losses = [nn.CrossEntropyLoss(weight=class_weights(y_train[:, i].numpy()))
              for i in range(len(TARGETS))]
    best_score, best_state, waited = -1.0, None, 0

    for epoch in range(p["epochs"]):
        model.train()
        for batch in torch.randperm(len(x_train)).split(p["batch_size"]):
            optimizer.zero_grad()
            outputs = model(x_train[batch])
            loss = sum(fn(out, y_train[batch, i])
                       for i, (fn, out) in enumerate(zip(losses, outputs)))
            if not torch.isfinite(loss):
                raise ValueError("Loss became NaN or infinite. Lower the learning rate.")
            loss.backward()
            optimizer.step()

        scores = [classification_report(y_val[:, i].numpy(), pred, labels=LABELS,
                                        output_dict=True, zero_division=0)
                  ["macro avg"]["f1-score"]
                  for i, pred in enumerate(predict(model, x_val))]
        score = float(np.mean(scores))
        logging.info("Epoch %d | merge %.3f | close %.3f", epoch + 1, *scores)

        if score > best_score:
            best_score, best_state, waited = score, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= p["patience"]:
                break

    model.load_state_dict(best_state)
    return model


def log_results(model, x_val, y_val):
    for i, (target, pred) in enumerate(zip(TARGETS, predict(model, x_val))):
        truth = y_val[:, i].numpy()
        report = classification_report(truth, pred, labels=LABELS,
                                       output_dict=True, zero_division=0)
        with mlflow.start_run(run_name=f"pytorch_{target}"):
            mlflow.log_params({"model": "pytorch", "target": target, **PARAMS})
            mlflow.log_metric("val_macro_f1", report["macro avg"]["f1-score"])
            for label in LABELS:
                for metric in ["precision", "recall"]:
                    mlflow.log_metric(f"val_{metric}_{label}", report[str(label)][metric])
            matrix = confusion_matrix(truth, pred, labels=LABELS)
            mlflow.log_dict({"confusion_matrix": matrix.tolist()}, "confusion_matrix.json")
        logging.info("%s | pytorch | macro F1 = %.3f",
                     target, report["macro avg"]["f1-score"])


def main():
    try:
        train, val, _ = split(pd.read_parquet(DATA))  # test set stays untouched
        prep = preprocessor()
        x_train = torch.tensor(prep.fit_transform(train[FEATURES]), dtype=torch.float32)
        x_val = torch.tensor(prep.transform(val[FEATURES]), dtype=torch.float32)
        y_train = torch.tensor(train[TARGETS].to_numpy(), dtype=torch.long)
        y_val = torch.tensor(val[TARGETS].to_numpy(), dtype=torch.long)

        model = fit(x_train, y_train, x_val, y_val, PARAMS)
        mlflow.set_tracking_uri(f"sqlite:///{(MODELS / 'mlflow.db').as_posix()}")
        mlflow.set_experiment("pr-resolution-time")
        log_results(model, x_val, y_val)
    except FileNotFoundError:
        logging.error("Run ml/features.py first. Missing: %s", DATA)
        sys.exit(1)
    except (KeyError, ValueError) as error:
        logging.error("Data or training problem: %s", error)
        sys.exit(1)
    except Exception:
        logging.exception("Unexpected error")
        sys.exit(1)


if __name__ == "__main__":
    main()