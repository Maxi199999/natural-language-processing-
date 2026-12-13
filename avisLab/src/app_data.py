"""Mission 4 — prepare the reviews shown in the app (run once, ~2 min on CPU).

Most books in the dataset have a single review (7,452 books for 9,658 reviews), so a summary
sheet only makes sense for books with several reviews: we keep books with >= MIN_REVIEWS reviews.

For these reviews it computes:
- sentiment_tfidf: prediction of the TF-IDF + logistic regression baseline (best Mission 2
  hyperparameters, trained on the train split). Used by the app if the CamemBERT predictions
  (results/app_sentiment_camembert.csv, from notebooks/app_colab.ipynb) are not available;
- centrality: cosine similarity of the review to its book's TF-IDF centroid, used to pick
  the 3 most representative reviews.

Run (from avisLab/):  python src/app_data.py
Writes data/app_reviews.csv (the input of notebooks/app_colab.ipynb and of app/app.py).
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from data import ROOT, load_splits
from preprocess import preprocess_batch

MIN_REVIEWS = 6
OUT = ROOT / "data" / "app_reviews.csv"

# Best hyperparameters found by the Mission 2 grid search (5-fold CV, macro-F1)
BEST = dict(ngram_range=(1, 2), min_df=1, max_df=0.9, C=0.3)


def main():
    splits = load_splits()
    allrev = pd.concat([d.assign(split=name) for name, d in splits.items()], ignore_index=True)
    counts = allrev.groupby(["book_title", "author"])["idx"].transform("size")
    app = allrev[counts >= MIN_REVIEWS].copy()
    print(f"{app.groupby(['book_title', 'author']).ngroups} books with >= {MIN_REVIEWS} reviews, {len(app)} reviews")

    train = splits["train"]
    train_tfidf, _, _ = preprocess_batch(train["reader_review"].tolist())
    app["text_tfidf"], _, _ = preprocess_batch(app["reader_review"].tolist())

    model = Pipeline([
        ("tfidf", TfidfVectorizer(sublinear_tf=True, ngram_range=BEST["ngram_range"],
                                  min_df=BEST["min_df"], max_df=BEST["max_df"])),
        ("clf", LogisticRegression(C=BEST["C"], class_weight="balanced", max_iter=3000)),
    ])
    model.fit(train_tfidf, train["label"])
    app["sentiment_tfidf"] = model.predict(app["text_tfidf"])

    # Representativeness: similarity to the book centroid in TF-IDF space
    X = model.named_steps["tfidf"].transform(app["text_tfidf"])
    app["centrality"] = 0.0
    for _, pos in app.reset_index().groupby(["book_title", "author"])["index"]:
        rows = app.index.get_indexer(pos)
        sub = X[rows]
        centroid = np.asarray(sub.mean(axis=0))
        norms = np.sqrt(sub.multiply(sub).sum(axis=1)).A1 * np.linalg.norm(centroid)
        app.iloc[rows, app.columns.get_loc("centrality")] = (sub @ centroid.T).ravel() / np.where(norms > 0, norms, 1)
    app["n_words"] = app["reader_review"].str.split().str.len()

    cols = ["idx", "book_title", "author", "reader_review", "rating", "label", "split",
            "sentiment_tfidf", "centrality", "n_words"]
    app[cols].to_csv(OUT, index=False)
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
