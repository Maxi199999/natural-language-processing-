"""Mission 2 — Baseline: TF-IDF + logistic regression.

- Hyperparameter search with 5-fold stratified cross-validation on the train split (macro-F1).
- Class imbalance: class_weight="balanced" (compared with None in the search).
- The validation split is reported; the test split is used once, at the end.

Run (from avisLab/):
    python src/baseline.py            # full grid, ~3 min
    python src/baseline.py --quick    # small grid, to check that everything runs

Writes results/baseline_test_predictions.csv and the "TF-IDF + LogReg" row of results/scores.csv.
"""
import argparse
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from data import LABELS, NAMES, ROOT, SEED, load_splits, save_scores, score_row
from preprocess import preprocess_batch

GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],   # bigrams keep "ne pas", "pas aimer" together
    "tfidf__min_df": [1, 2, 3],
    "tfidf__max_df": [0.9, 1.0],
    "clf__C": [0.1, 0.3, 1, 3, 10],
    "clf__class_weight": ["balanced", None],
}
QUICK_GRID = {"tfidf__ngram_range": [(1, 2)], "clf__C": [0.3, 1], "clf__class_weight": ["balanced"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small grid")
    args = ap.parse_args()

    splits = load_splits()
    for name, d in splits.items():
        t0 = time.time()
        d["text_tfidf"], _, _ = preprocess_batch(d["reader_review"].tolist())
        print(f"{name}: {len(d)} reviews preprocessed in {time.time() - t0:.0f} s")
    tr, va, te = splits["train"], splits["validation"], splits["test"]

    pipe = Pipeline([("tfidf", TfidfVectorizer(sublinear_tf=True)),
                     ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))])
    search = GridSearchCV(pipe, QUICK_GRID if args.quick else GRID, scoring="f1_macro", n_jobs=-1,
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED), verbose=1)
    t0 = time.time()
    search.fit(tr["text_tfidf"], tr["label"])
    grid_s = time.time() - t0
    best = search.best_estimator_
    print(f"Grid search: {grid_s:.0f} s | best {search.best_params_} | CV macro-F1 {search.best_score_:.3f}")

    t0 = time.time(); best.fit(tr["text_tfidf"], tr["label"]); train_s = time.time() - t0
    val_f1 = f1_score(va["label"], best.predict(va["text_tfidf"]), average="macro")
    print(f"Validation macro-F1: {val_f1:.3f}")

    # Test: used once. Inference time for 1,000 reviews from raw text (spaCy + TF-IDF + LogReg)
    sample = te.sample(1000, random_state=SEED)
    t0 = time.time(); best.predict(preprocess_batch(sample["reader_review"].tolist())[0])
    infer_s = time.time() - t0
    pred = best.predict(te["text_tfidf"])
    print(classification_report(te["label"], pred, labels=LABELS, target_names=NAMES, digits=3))

    if args.quick:
        print("Quick run: results are not saved.")
        return
    te[["idx", "label"]].assign(pred=pred).to_csv(ROOT / "results" / "baseline_test_predictions.csv", index=False)
    scores = save_scores(score_row("TF-IDF + LogReg", te["label"], pred, val_macro_f1=val_f1,
                                   train_time_s=train_s, selection_time_s=grid_s,
                                   inference_1000_s=infer_s, hardware="laptop CPU"))
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
