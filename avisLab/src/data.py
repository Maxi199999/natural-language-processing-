"""Shared data helpers: load the fixed split and save scores.

The split is stored as indices in data/split_ids.json (created by notebooks/projectnotebook.ipynb):
70 / 15 / 15 %, stratified on the 3-class label, seed 42. Every model reads it through
load_splits(), so all models use exactly the same test set.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPLIT_FILE = ROOT / "data" / "split_ids.json"
SCORES_FILE = ROOT / "results" / "scores.csv"
SEED = 42

LABELS = [-1, 0, 1]
NAMES = ["negative", "neutral", "positive"]


def rating_to_label(rating: float) -> int:
    """rating <= 2 -> negative (-1); 2.5 to 3.5 -> neutral (0); >= 4 -> positive (1)."""
    if rating <= 2:
        return -1
    if 2.5 <= rating <= 3.5:
        return 0
    if rating >= 4:
        return 1
    raise ValueError(f"Rating {rating} doesn't fit any class")


def load_splits(drop_empty: bool = True) -> dict[str, pd.DataFrame]:
    """{'train', 'validation', 'test'} -> DataFrame with idx, book_title, author,
    reader_review, rating, label. Empty reviews (13 in total) are dropped by default,
    with the same rule for every split and every model."""
    from datasets import load_dataset

    df = load_dataset("Abirate/french_book_reviews")["train"].to_pandas()
    df.insert(0, "idx", range(len(df)))
    df["label"] = df["rating"].map(rating_to_label)
    ids = json.loads(SPLIT_FILE.read_text())["indices"]
    out = {}
    for name, rows in ids.items():
        d = df.iloc[rows].reset_index(drop=True)
        if drop_empty:
            d = d[d["reader_review"].fillna("").str.strip() != ""].reset_index(drop=True)
        out[name] = d
    return out


def save_scores(row: dict) -> pd.DataFrame:
    """Add or replace one model's row in results/scores.csv (one row per model)."""
    SCORES_FILE.parent.mkdir(exist_ok=True)
    scores = pd.read_csv(SCORES_FILE) if SCORES_FILE.exists() else pd.DataFrame()
    if len(scores):
        scores = scores[scores["model"] != row["model"]]
    scores = pd.concat([scores, pd.DataFrame([row])], ignore_index=True)
    scores.to_csv(SCORES_FILE, index=False)
    return scores


def score_row(model: str, y_true, y_pred, **extra) -> dict:
    """macro-F1, per-class F1 and accuracy, plus any extra columns (times...)."""
    from sklearn.metrics import accuracy_score, f1_score

    f1 = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    row = {"model": model, "macro_f1": f1_score(y_true, y_pred, average="macro"),
           "accuracy": accuracy_score(y_true, y_pred)}
    row.update({f"f1_{n}": v for n, v in zip(NAMES, f1)})
    row.update(extra)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
