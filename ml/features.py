import logging
import sys
from bisect import insort
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "prs_snapshot.parquet"
OUTPUT = ROOT / "data" / "model_data.parquet"
START = pd.Timestamp("2026-01-01", tz="UTC")
NEEDED = ["id", "title", "user_login", "created_at", "closed_at",
          "merged_at", "full_name", "language", "snapshot_at"]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def load():
    df = pd.read_parquet(INPUT)
    missing = [c for c in NEEDED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df


def clean(df):
    total = len(df)
    bad = pd.Series(False, index=df.index)
    for col in ["created_at", "closed_at", "merged_at", "snapshot_at"]:
        parsed = pd.to_datetime(df[col], utc=True, errors="coerce", format="ISO8601")
        bad |= df[col].notna() & parsed.isna()  # unreadable date
        df[col] = parsed
    bad |= df["created_at"].isna() | df["full_name"].isna()
    bad |= (df["merged_at"].fillna(df["closed_at"]) < df["created_at"])
    df = df[~bad].drop_duplicates("id").reset_index(drop=True)

    dropped = total - len(df)
    logging.info("Dropped %d of %d rows", dropped, total)
    if dropped > 0.05 * total:
        raise ValueError("More than 5% of rows are bad. Check the snapshot.")

    df["title"] = df["title"].fillna("")
    df["language"] = df["language"].fillna("unknown")
    df["user_login"] = df["user_login"].fillna("unknown_" + df["id"].astype(str))
    df["merged"] = df["merged_at"].notna()
    df["resolved_at"] = df["merged_at"].fillna(df["closed_at"])
    df["days"] = (df["resolved_at"] - df["created_at"]).dt.total_seconds() / 86400
    return df


def median(values):  # values are already sorted
    n = len(values)
    return (values[(n - 1) // 2] + values[n // 2]) / 2 if n else float("nan")


def history(df, key, prefix):
    rows = {}
    for _, group in df.groupby(key):
        done = group.dropna(subset=["resolved_at"]).sort_values("resolved_at")
        events = list(zip(done["resolved_at"], done["merged"], done["days"]))
        merge_days, close_days, i = [], [], 0
        for row in group.sort_values("created_at").itertuples():
            # use only outcomes known before this PR was opened
            while i < len(events) and events[i][0] < row.created_at:
                _, merged, days = events[i]
                insort(merge_days if merged else close_days, days)
                i += 1
            count = len(merge_days) + len(close_days)
            rows[row.Index] = {
                f"{prefix}_count": count,
                f"{prefix}_merge_rate": len(merge_days) / count if count else float("nan"),
                f"{prefix}_merge_days": median(merge_days),
                f"{prefix}_close_days": median(close_days),
            }
    return pd.DataFrame.from_dict(rows, orient="index")


def add_features(df):
    df = df.join(history(df, "user_login", "author"))
    df = df.join(history(df, "full_name", "repo"))
    df["title_length"] = df["title"].str.len()
    patterns = {"fix": r"\bfix", "docs": r"\bdocs?\b", "bump": r"\bbump", "wip": r"\bwip\b"}
    for name, pattern in patterns.items():
        df[f"has_{name}"] = df["title"].str.contains(pattern, case=False, regex=True).astype(int)
    df["hour"] = df["created_at"].dt.hour
    df["weekday"] = df["created_at"].dt.day_of_week
    return df


def add_labels(df):
    # 0: <=1 day, 1: 1-7 days, 2: 7-30 days, 3: not within 30 days
    for name, mask in [("merge", df["merged"]), ("close", ~df["merged"])]:
        classes = pd.cut(df["days"].where(mask), [float("-inf"), 1, 7, 30, float("inf")], labels=False)
        df[f"{name}_class"] = classes.fillna(3).astype(int)
    return df


def main():
    try:
        df = add_features(clean(load()))  # history uses all years
        cutoff = df["snapshot_at"].max() - pd.Timedelta(days=30)
        df = df[(df["created_at"] >= START) & (df["created_at"] <= cutoff)]
        if df.empty:
            raise ValueError("No rows left after the date filter.")
        df = add_labels(df.copy()).sort_values("created_at")

        temp = OUTPUT.with_suffix(".tmp")
        df.to_parquet(temp, index=False)
        temp.replace(OUTPUT)  # no half-written output file
        logging.info("Saved %d rows to %s", len(df), OUTPUT)
        for col in ["merge_class", "close_class"]:
            logging.info("%s: %s", col, df[col].value_counts().sort_index().to_dict())
    except FileNotFoundError:
        logging.error("Snapshot not found: %s", INPUT)
        sys.exit(1)
    except PermissionError:
        logging.error("Cannot write the file. Close any program using it.")
        sys.exit(1)
    except ValueError as error:
        logging.error("Data problem: %s", error)
        sys.exit(1)
    except Exception:
        logging.exception("Unexpected error")
        sys.exit(1)


if __name__ == "__main__":
    main()