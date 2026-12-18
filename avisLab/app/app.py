"""Mission 4 — AvisLab: one-minute summary sheet for a book (Gradio).

The user chooses a book and gets:
- the sentiment distribution of its reviews (CamemBERT predictions; TF-IDF baseline as fallback),
- the most frequently cited aspects and their dominant polarity (few-shot LLM, Mission 3),
- 3 representative review excerpts, with personal names pseudonymized (CamemBERT NER).

Everything shown is precomputed (the LLM needs ~50 s per review on a laptop CPU):
    python src/app_data.py                     -> data/app_reviews.csv
    notebooks/app_colab.ipynb on a Colab GPU   -> results/app_sentiment_camembert.csv, results/app_aspects.jsonl
Only the pseudonymization runs live (NER, ~0.1 s per excerpt).

Run (from avisLab/):  python app/app.py     then open http://127.0.0.1:7860
"""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import gradio as gr
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import aspects_llm as al  # noqa: E402
from pseudonymize import Pseudonymizer  # noqa: E402

SENT_FR = {1: "positif", 0: "neutre", -1: "négatif"}
SENT_COLOR = {1: "#2e7d5b", 0: "#9e9e9e", -1: "#c0504d"}
ASPECT_FR = {"intrigue": "Intrigue", "personnages": "Personnages", "style": "Style d'écriture", "rythme": "Rythme"}
POL_FR = {"positif": "positive", "negatif": "négative", "mitige": "mitigée"}
EXCERPT_CHARS = 350
MIN_WORDS_EXCERPT = 12


# ---------------------------------------------------------------- data
def load_data():
    reviews_file = ROOT / "data" / "app_reviews.csv"
    if not reviews_file.exists():  # first run: build it (downloads the dataset, ~1 min on CPU)
        print("data/app_reviews.csv not found, building it with src/app_data.py ...")
        import app_data
        app_data.main()
    reviews = pd.read_csv(reviews_file)
    sent_file = ROOT / "results" / "app_sentiment_camembert.csv"
    if sent_file.exists():
        reviews = reviews.merge(pd.read_csv(sent_file), on="idx", how="left")
        reviews["sentiment"] = reviews["sentiment_camembert"].fillna(reviews["sentiment_tfidf"]).astype(int)
        model = "CamemBERT fine-tuné (macro-F1 0,56 sur le test)"
    else:
        reviews["sentiment"] = reviews["sentiment_tfidf"]
        model = "TF-IDF + régression logistique (macro-F1 0,44 sur le test) — prédictions CamemBERT absentes"

    aspects: dict[int, dict[str, str]] = {}
    asp_file = ROOT / "results" / "app_aspects.jsonl"
    if asp_file.exists():
        for line in asp_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out = al.parse(r["raw"])
            if out is not None:          # invalid LLM outputs are ignored
                aspects[int(r["id"])] = al.to_labels(out)
    return reviews, aspects, model


REVIEWS, ASPECTS, SENT_MODEL = load_data()
BOOKS = (REVIEWS.groupby(["book_title", "author"]).size().sort_values(ascending=False).reset_index(name="n"))
BOOK_LABELS = [f"{r.book_title} — {r.author} ({r.n} avis)" for r in BOOKS.itertuples()]
PSEUDO = Pseudonymizer()


@lru_cache(maxsize=2048)
def pseudonymized(text: str, author: str, title: str) -> str:
    return PSEUDO(text, author=author, title=title)


# ---------------------------------------------------------------- sheet
def sentiment_plot(d: pd.DataFrame):
    counts = d["sentiment"].value_counts().reindex([1, 0, -1], fill_value=0)
    pct = counts / counts.sum() * 100
    fig, ax = plt.subplots(figsize=(6, 2.2))
    bars = ax.barh([SENT_FR[s] for s in counts.index], pct.values, color=[SENT_COLOR[s] for s in counts.index])
    for b, c, p in zip(bars, counts.values, pct.values):
        ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f"{p:.0f} % ({c})", va="center", fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xlabel("% des avis")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def aspect_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    analysed = [i for i in d["idx"] if i in ASPECTS]
    for a in al.ASPECTS:
        pols = [ASPECTS[i][a] for i in analysed if a in ASPECTS[i]]
        if not pols:
            continue
        counts = {p: pols.count(p) for p in al.POLARITES}
        top = max(counts.values())
        dominant = [p for p, c in counts.items() if c == top]
        rows.append({
            "Aspect": ASPECT_FR[a],
            "Avis qui en parlent": len(pols),
            "% des avis analysés": f"{len(pols) / len(analysed) * 100:.0f} %",
            "Polarité dominante": POL_FR[dominant[0]] if len(dominant) == 1 else "mitigée",
            "positif / négatif / mitigé": f"{counts['positif']} / {counts['negatif']} / {counts['mitige']}",
        })
    cols = ["Aspect", "Avis qui en parlent", "% des avis analysés", "Polarité dominante", "positif / négatif / mitigé"]
    return pd.DataFrame(rows, columns=cols).sort_values("Avis qui en parlent", ascending=False)


def shorten(text: str, n: int = EXCERPT_CHARS) -> str:
    text = " ".join(str(text).split())
    if len(text) <= n:
        return text
    cut = text[:n]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return cut[:end + 1] if end > n * 0.5 else cut[:cut.rfind(" ")] + " …"


BOILERPLATE = re.compile(r"merci|remerci|masse critique|service presse|netgalley|babelio|pour l.envoi|"
                         r"chronique complète|instagram|blog", re.I)


def without_boilerplate(text: str) -> str:
    """Drop sentences that thank the publisher / platform: they say nothing about the book."""
    sentences = re.split(r"(?<=[.!?…])\s+", " ".join(str(text).split()))
    return " ".join(s for s in sentences if not BOILERPLATE.search(s))


def pick_representative(d: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """k representative reviews:
    1. score = similarity to the book's TF-IDF centroid, + a bonus if the LLM found an aspect (opinion-bearing);
    2. reviews with < MIN_WORDS_EXCERPT words once thank-you sentences are removed are skipped;
    3. the excerpts follow the sentiment mix: if a second sentiment has >= 25 % of the reviews,
       one of the k excerpts comes from it."""
    d = d.assign(text=d["reader_review"].map(without_boilerplate))
    d = d[d["text"].str.split().str.len() >= MIN_WORDS_EXCERPT]
    if d.empty:
        return d
    d = d.assign(score=d["centrality"] + 0.15 * d["idx"].map(lambda i: bool(ASPECTS.get(i)))) \
         .sort_values("score", ascending=False)
    chosen = d.head(k)
    share = d["sentiment"].value_counts(normalize=True)
    for s, p in share.items():
        if p >= 0.25 and s not in set(chosen["sentiment"]) and len(chosen) == k:
            chosen = pd.concat([chosen.head(k - 1), d[d["sentiment"] == s].head(1)])
            break
    return chosen


def excerpts(d: pd.DataFrame, author: str, title: str) -> str:
    chosen = pick_representative(d)
    if chosen.empty:
        return "*Aucun avis assez long pour un extrait.*"
    blocks = []
    for r in chosen.itertuples():
        stars = "★" * int(round(r.rating)) + "☆" * (5 - int(round(r.rating)))
        text = pseudonymized(shorten(r.text), author, title)
        blocks.append(f"> {text}\n>\n> {stars} · sentiment prédit : **{SENT_FR[int(r.sentiment)]}**")
    return "\n\n".join(blocks)


def summary(d: pd.DataFrame, table: pd.DataFrame, title: str, author: str) -> str:
    n = len(d)
    pct = d["sentiment"].value_counts(normalize=True).reindex([1, 0, -1], fill_value=0) * 100
    main = pct.idxmax()
    verdict = {1: "Les lecteurs ont majoritairement aimé ce livre",
               0: "Les lecteurs sont plutôt partagés",
               -1: "Les lecteurs ont majoritairement été déçus"}[main]
    lines = [f"## {title}", f"*{author}* · {n} avis · note moyenne {d['rating'].mean():.1f} / 5", "",
             f"**{verdict}** : {pct[1]:.0f} % d'avis positifs, {pct[0]:.0f} % neutres, {pct[-1]:.0f} % négatifs."]
    if len(table):
        top = [f"{r['Aspect'].lower()} ({r['Polarité dominante']})" for _, r in table.head(2).iterrows()]
        lines.append(f"**Points les plus cités :** {', '.join(top)}.")
    return "\n".join(lines)


def build_sheet(book_label: str):
    b = BOOKS.iloc[BOOK_LABELS.index(book_label)]
    d = REVIEWS[(REVIEWS["book_title"] == b.book_title) & (REVIEWS["author"] == b.author)]
    table = aspect_table(d)
    n_analysed = sum(i in ASPECTS for i in d["idx"])
    if not ASPECTS:
        aspect_note = "*Aspects non disponibles : lancer `notebooks/app_colab.ipynb` puis placer `app_aspects.jsonl` dans `results/`.*"
    elif table.empty:
        aspect_note = f"*Aucun aspect détecté dans les {n_analysed} avis analysés.*"
    else:
        aspect_note = f"*{n_analysed} avis sur {len(d)} analysés par le LLM (les sorties invalides sont ignorées).*"
    return (summary(d, table, b.book_title, b.author), sentiment_plot(d), table, aspect_note,
            excerpts(d, b.author, b.book_title))


# ---------------------------------------------------------------- interface
with gr.Blocks(title="AvisLab — fiche de synthèse") as demo:
    gr.Markdown("# AvisLab — fiche de synthèse d'un livre\n"
                "Les Pages Libres · ce que les lecteurs pensent d'un livre, en une minute.")
    book = gr.Dropdown(BOOK_LABELS, value=BOOK_LABELS[0], label="Choisir un livre", filterable=True)
    head = gr.Markdown()
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Répartition du sentiment")
            plot = gr.Plot(show_label=False)
        with gr.Column():
            gr.Markdown("### Aspects les plus cités")
            table = gr.Dataframe(interactive=False, wrap=True)
            note = gr.Markdown()
    gr.Markdown("### 3 extraits représentatifs")
    ex = gr.Markdown()
    gr.Markdown(
        "---\n"
        f"**Méthodes.** Sentiment : {SENT_MODEL}. "
        "Aspects : Qwen2.5-1.5B-Instruct en few-shot (F1 de détection 0,40 sur 100 avis annotés à la main : "
        "certains aspects peuvent être inventés ou manqués). "
        "Extraits : avis les plus proches du profil TF-IDF moyen du livre, qui reflètent la répartition du "
        "sentiment (phrases de remerciement retirées) ; noms de personnes pseudonymisés "
        "par un modèle NER (CamemBERT-NER). Seuls les livres avec au moins 6 avis sont proposés.")

    outputs = [head, plot, table, note, ex]
    book.change(build_sheet, book, outputs)
    demo.load(build_sheet, book, outputs)


if __name__ == "__main__":
    demo.launch()
