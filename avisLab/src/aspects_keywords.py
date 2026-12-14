"""Mission 3 — non-LLM keyword baseline for aspect extraction (the step before the LLM).

Same task, same 100 gold test reviews, same metrics and same bootstrap as src/aspects_llm.py,
so the three systems (keywords -> LLM zero-shot -> LLM few-shot) are directly comparable.

How it works
------------
1. Text: spaCy fr_core_news_sm (the project's tokenizer/lemmatizer since Lab 1) splits the review
   into sentences and tokens. Every token is lowercased and accent-stripped, once as written and once
   as its lemma, so "personnages", "rebondissements", "rythmée", "dévoré" match "personnage",
   "rebondissement", "rythme", "devorer". Hyphens and apostrophes become spaces ("page-turner").
2. Detection: an aspect is present if one of its keywords (a word or a multi-word expression,
   matched as whole tokens on the written forms OR on the lemmas) occurs in the review.
   There is no opinion filter: a plot summary that says "l'histoire de ..." is detected as plot.
   That is the honest weakness of a keyword baseline and it is measured, not hidden.
3. Polarity: a small sentiment lexicon (POSITIVE / NEGATIVE below) is counted in the sentence(s)
   that contain the aspect keyword. A negator (ne, n', pas, jamais, plus, rien, aucun, sans, ni, guère)
   in the 3 tokens before a cue flips it ("je n'ai pas aimé" -> negative, "pas ennuyeux" -> positive).
   positive cues only -> positif, negative cues only -> negatif, both -> mitige.
   No cue in those sentences -> same rule on the whole review; still none -> positif
   (the majority polarity: 69 % of training reviews are positive).
   An aspect keyword that is itself evaluative (lent, longueurs, prévisible, captivant...) also
   counts as a cue.

How the lexicon was built (no leakage)
---------------------------------------
The 100 gold reviews were NOT read to build or tune anything here. The keyword lists were written
from general knowledge of how French readers talk about books, following the aspect definitions of
the annotation guidelines / LLM prompt (intrigue = story, suspense, twists, ending; personnages =
characters; style = writing, narration, humour; rythme = pace, longueurs, page-turner).
They were then checked ONCE on the TRAIN split only (`--inspect-train`: hit count and random example
sentences per keyword, train reviews whose text is also in the gold set excluded), and keywords whose
train examples were mostly not about the aspect were removed (see DROPPED_AFTER_TRAIN_CHECK).
The sentiment lexicon and the negation rule were written once and not tuned.

Usage (from avisLab/):
    python src/aspects_keywords.py                    # run + evaluate, writes results/
    python src/aspects_keywords.py --inspect-train    # lexicon check on the TRAIN split, writes nothing
"""
from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aspects_llm as al  # noqa: E402  (same schema, gold loader, metrics and bootstrap as the LLM)

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
N_BOOT = 1000

# ---------------------------------------------------------------- Lexicon (normalized: lowercase, no accents)
# Each entry is matched as a token sequence, on written forms or lemmas. Aspect keys = al.ASPECTS.
LEXICON: dict[str, list[str]] = {
    "intrigue": [
        "intrigue", "histoire", "scenario", "trame", "recit", "suspense", "rebondissement",
        "retournement", "coup de theatre", "twist", "denouement", "la fin", "fin ouverte", "le final",
        "previsible", "imprevisible", "fil conducteur", "intrigant", "palpitant",
    ],
    "personnages": [
        "personnage", "heros", "heroine", "protagoniste", "antagoniste", "narrateur", "narratrice",
        "attachant", "psychologie",
    ],
    "style": [
        "style", "ecriture", "plume", "bien ecrit", "mal ecrit", "tres bien ecrit", "ecrit avec",
        "narration", "vocabulaire", "phrase", "dialogue", "humour", "poetique",
        "lyrique", "fluide", "description", "metaphore", "facile a lire",
    ],
    "rythme": [
        "rythme", "rythmer", "longueur", "lent", "lente", "lenteur", "longuet",
        "haletant", "page turner", "ai devore", "se devore", "se devorer", "d une traite",
        "se lit vite", "se lire vite", "se lit rapidement", "se lire rapidement", "se lit tout seul",
        "se lire tout seul", "se lit facilement", "se lire facilement", "tourner les pages",
        "lacher", "addictif", "essouffler", "temps mort",
    ],
}
# Contexts that cancel a match (time expressions, not opinions on the ending / length).
EXCLUDE = {"la fin": ["a la fin", "jusqu a la fin", "la fin de semaine"],
           "longueur": ["a longueur de"]}
# Changed after the ONE check on the TRAIN split (`--inspect-train`, 1,500 sampled train reviews):
# keywords whose sampled train sentences were mostly not opinions on the aspect.
DROPPED_AFTER_TRAIN_CHECK: dict[str, list[str]] = {
    "intrigue": ["chute (waterfalls, fall of a regime)", "enquete / enigme / mystere (plot summaries, titles)"],
    "personnages": ["personnalite (public figures)"],
    "style": ["langue / langage (languages)", "le ton (colour tones, 'donner le ton')",
              "poesie (poetry as a genre)"],
    "rythme": ["trainer (book 'traîné dans ma PAL / wish-list')", "trop long (long sentences, long review)",
               "dynamique (people)", "devorer -> only 'ai dévoré' / 'se dévore' (wolves, zombies)",
               "impossible a lacher / pas lacher -> 'lacher' ('Impossible de lâcher' was missed)"],
}

# ---------------------------------------------------------------- Sentiment lexicon (lemmas, normalized)
POSITIVE = {
    "bien", "beau", "bel", "belle", "excellent", "superbe", "magnifique", "genial", "agreable", "adorer",
    "aimer", "plaire", "apprecier", "passionnant", "captivant", "prenant", "haletant", "palpitant", "fluide",
    "attachant", "reussi", "original", "interessant", "efficace", "touchant", "emouvant", "drole",
    "intelligent", "juste", "riche", "parfait", "formidable", "merveilleux", "sublime", "maitrise",
    "accrocher", "surprenant", "bon", "incroyable", "addictif", "devorer", "poetique", "envoutant",
    "delicieux", "savoureux", "brillant", "fort", "puissant", "rythmer", "dynamique", "intrigant",
    "imprevisible", "remarquable", "fascinant", "subtil", "precis", "vivant", "attachant", "credible",
    "page turner", "coup de coeur", "tenir en haleine", "se lit vite", "se lit tout seul",
    "se lit facilement", "d une traite",
}
NEGATIVE = {
    "ennuyeux", "ennui", "ennuyer", "lent", "lente", "lenteur", "longueur", "longuet", "decevoir", "decu",
    "decevant", "deception", "previsible", "plat", "fade", "mauvais", "nul", "mediocre", "lourd", "confus",
    "simpliste", "cliche", "invraisemblable", "agacer", "agacant", "enerver", "superficiel", "creux",
    "pauvre", "faible", "trainer", "regretter", "dommage", "manquer", "bof", "moyen", "banal", "insipide",
    "horrible", "penible", "redondant", "repetitif", "caricatural", "decousu", "essouffler", "difficile",
    "complique", "laborieux", "indigeste", "inutile", "trop long", "temps mort", "mal ecrit", "pire",
    "perdre", "peiner", "lasser", "lassant", "abandonner", "survoler", "incoherent", "froid",
}
NEGATORS = {"ne", "n", "pas", "jamais", "rien", "aucun", "aucune", "sans", "ni", "guere"}
NEG_WINDOW = 3


# ---------------------------------------------------------------- Normalization + matching
def norm(s: str) -> str:
    """lowercase, accents removed, apostrophes / hyphens -> spaces."""
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[’'`\-]", " ", s)


def load_nlp():
    import spacy
    return spacy.load("fr_core_news_sm", disable=["ner"])


def sent_tokens(sent) -> tuple[list[str], list[str]]:
    """Normalized written forms and lemmas of a spaCy sentence (punctuation and spaces removed).
    A token can split into several after normalization (e.g. 'page-turner' -> 'page turner')."""
    forms, lemmas = [], []
    for t in sent:
        if t.is_punct or t.is_space:
            continue
        f, l = norm(t.text).split(), norm(t.lemma_).split()
        if len(l) != len(f):          # keep both lists aligned
            l = f
        forms += f; lemmas += l
    return forms, lemmas


def find(seq: list[str], phrase: list[str]) -> list[int]:
    """Start positions of `phrase` (list of tokens) in `seq`."""
    n = len(phrase)
    return [i for i in range(len(seq) - n + 1) if seq[i:i + n] == phrase]


def match_positions(forms, lemmas, phrase: str) -> list[int]:
    """Positions where `phrase` matches on written forms or on lemmas, minus EXCLUDE contexts."""
    p = phrase.split()
    pos = set(find(forms, p)) | set(find(lemmas, p))
    for ex in EXCLUDE.get(phrase, []):
        e = ex.split()
        off = e.index(p[0]) if p[0] in e else 0
        bad = {i + off for i in set(find(forms, e)) | set(find(lemmas, e))}
        pos -= bad
    return sorted(pos)


def negated(forms, i: int) -> bool:
    return any(w in NEGATORS for w in forms[max(0, i - NEG_WINDOW):i])


def polarity_cues(forms, lemmas) -> tuple[int, int, list[str]]:
    """(# positive cues, # negative cues, cues found) in one sentence, with negation flipping."""
    pos = neg = 0
    found = []
    for lex, sign in ((POSITIVE, 1), (NEGATIVE, -1)):
        for phrase in lex:
            for i in match_positions(forms, lemmas, phrase):
                s = -sign if negated(forms, i) else sign
                pos += s > 0; neg += s < 0
                found.append(("NOT " if s != sign else "") + phrase)
    return pos, neg, found


def polarity(pos: int, neg: int) -> str | None:
    if pos and neg:
        return "mitige"
    if pos:
        return "positif"
    if neg:
        return "negatif"
    return None


# ---------------------------------------------------------------- Prediction
def analyse(doc) -> dict:
    """spaCy Doc -> {"aspects": [{aspect, polarite, extrait}], "matches": {aspect: [keywords]},
    "cues": {aspect: [sentiment cues]}}. Output follows the Appendix C schema (validated)."""
    sents = [(s, *sent_tokens(s)) for s in doc.sents]
    review_cues = [polarity_cues(f, l) for _, f, l in sents]
    review_pol = polarity(sum(c[0] for c in review_cues), sum(c[1] for c in review_cues))

    aspects, matches, cues = [], {}, {}
    for a in al.ASPECTS:
        hit_sents, kws = [], []
        for k, (s, f, l) in enumerate(sents):
            hits = [kw for kw in LEXICON[a] if match_positions(f, l, kw)]
            if hits:
                hit_sents.append(k); kws += hits
        if not hit_sents:
            continue
        p = sum(review_cues[k][0] for k in hit_sents)
        n = sum(review_cues[k][1] for k in hit_sents)
        pol = polarity(p, n) or review_pol or "positif"
        extrait = sents[hit_sents[0]][0].text.strip()
        aspects.append({"aspect": a, "polarite": pol, "extrait": extrait})
        matches[a] = sorted(set(kws))
        cues[a] = [c for k in hit_sents for c in review_cues[k][2]]
    al.AspectsOutput.model_validate({"aspects": aspects})   # same schema as the LLM output
    return {"aspects": aspects, "matches": matches, "cues": cues}


def run(nlp, gold: pd.DataFrame) -> pd.DataFrame:
    """One record per gold review, in the same format as results/llm_*.jsonl (id, mode, raw, time_s,
    prompt_tokens, output_tokens, device) plus the matched keywords and sentiment cues.
    time_s = spaCy parsing + matching for that review, model loading excluded."""
    nlp("Échauffement.")                   # first call is slower: not counted
    rows = []
    for _, row in gold.iterrows():
        t0 = time.perf_counter()
        out = analyse(nlp(str(row["reader_review"])))
        dt = time.perf_counter() - t0
        rows.append({"id": int(row["id"]), "mode": "keywords",
                     "raw": json.dumps({"aspects": out["aspects"]}, ensure_ascii=False),
                     "time_s": dt, "prompt_tokens": 0, "output_tokens": 0, "device": "CPU",
                     "matches": out["matches"], "cues": out["cues"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Evaluation + bootstrap
def preds_from_jsonl(path: Path) -> dict[int, dict[str, str]]:
    raw = pd.read_json(path, lines=True)
    return {int(r.id): al.to_labels(al.parse(r.raw)) for r in raw.itertuples()}


def bootstrap(gold_l: dict, kw_pred: dict, results: Path) -> pd.DataFrame:
    """Keyword detection macro-F1 95 % interval, and paired bootstrap LLM minus keywords
    (seed 42, 1,000 resamples of the 100 reviews, same function as report/check_numbers.py)."""
    kw = al.detection_counts(gold_l, kw_pred)
    rows = []
    for name, file in [("zero-shot", "llm_zero_shot.jsonl"), ("few-shot", "llm_few_shot.jsonl")]:
        other = al.detection_counts(gold_l, preds_from_jsonl(results / file))
        b = al.paired_bootstrap(kw, other, np.random.default_rng(SEED), n_boot=N_BOOT)
        rows.append({"comparison": f"{name} - keywords", "F1_keywords": al.detection_macro_f1(*kw),
                     f"F1_other": al.detection_macro_f1(*other), "diff": b["diff"],
                     "diff_ci_low": b["diff_lo"], "diff_ci_high": b["diff_hi"],
                     "share_other_better": b["p_b_better"]})
    rng = np.random.default_rng(SEED)
    boot = [al.detection_macro_f1(*(m[i] for m in kw))
            for i in (rng.integers(0, len(gold_l), len(gold_l)) for _ in range(N_BOOT))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    df = pd.DataFrame(rows)
    df["keywords_ci_low"], df["keywords_ci_high"] = lo, hi
    return df


def update_llm_scores(summary: dict, per_aspect: pd.DataFrame, ci: tuple[float, float], results: Path,
                      gold: pd.DataFrame):
    """Add / replace the 'keywords' row of results/llm_scores.csv. Existing values of the LLM rows are
    not changed; their new per-aspect F1 columns are filled from their own outputs (llm_*.jsonl, same
    evaluate()). Their CI columns stay empty: the LLM intervals are printed by report/check_numbers.py."""
    path = results / "llm_scores.csv"
    scores = pd.read_csv(path, index_col=0)
    for name, file in [("zero-shot", "llm_zero_shot.jsonl"), ("few-shot", "llm_few_shot.jsonl")]:
        if name in scores.index and (results / file).exists():
            pa = al.evaluate(gold, pd.read_json(results / file, lines=True))["per_aspect"]
            for a in al.ASPECTS:
                scores.loc[name, f"F1_{a}"] = pa.loc[a, "F1"]
    row = {k: summary[k] for k in scores.columns if k in summary}
    row.update({"hardware": "laptop CPU (spaCy)", "cost_per_review": "0 € (no model API, no GPU)",
                "prompt_tokens_mean": 0, "output_tokens_mean": 0})
    row.update({f"F1_{a}": per_aspect.loc[a, "F1"] for a in al.ASPECTS})
    row["detection_macro_F1_ci_low"], row["detection_macro_F1_ci_high"] = ci
    scores = scores.drop(index="keywords", errors="ignore")
    scores = pd.concat([scores, pd.DataFrame([row], index=["keywords"])])
    scores.to_csv(path)
    return scores


# ---------------------------------------------------------------- Lexicon check on TRAIN only
def inspect_train(nlp, n_examples: int = 4) -> None:
    """Hit counts and random example sentences per keyword on the TRAIN split (gold texts excluded).
    Used once to drop keywords that are mostly off-aspect. Writes nothing."""
    path = ROOT / "data" / "splits" / "train.csv"
    if path.exists():
        train = pd.read_csv(path)
    else:
        from data import load_splits
        train = load_splits()["train"]
    gold_texts = set(pd.read_excel(ROOT / "data" / "annotation_mission3.xlsx")["reader_review"])
    train = train[~train["reader_review"].isin(gold_texts)]
    texts = train["reader_review"].dropna().astype(str).sample(1500, random_state=SEED).tolist()
    hits: dict[tuple[str, str], list[str]] = {}
    for doc in nlp.pipe(texts, batch_size=64):
        for s in doc.sents:
            f, l = sent_tokens(s)
            for a in al.ASPECTS:
                for kw in LEXICON[a]:
                    if match_positions(f, l, kw):
                        hits.setdefault((a, kw), []).append(s.text.strip())
    rng = np.random.default_rng(SEED)
    print(f"{len(texts)} train reviews sampled")
    for a in al.ASPECTS:
        print(f"\n=== {a}")
        for kw in LEXICON[a]:
            ex = hits.get((a, kw), [])
            print(f"- {kw!r}: {len(ex)} sentences")
            for j in rng.permutation(len(ex))[:n_examples]:
                print("     ", ex[j][:160])


# ---------------------------------------------------------------- Command line
if __name__ == "__main__":
    import argparse

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Keyword baseline for aspect extraction (Mission 3).")
    ap.add_argument("--inspect-train", action="store_true", help="check the lexicon on the train split only")
    ap.add_argument("--gold", default=ROOT / "data" / "annotation_mission3.xlsx", type=Path)
    ap.add_argument("--out", default=ROOT / "results", type=Path)
    args = ap.parse_args()

    np.random.seed(SEED)
    nlp = load_nlp()
    if args.inspect_train:
        inspect_train(nlp)
        sys.exit()

    gold = pd.read_excel(args.gold)
    assert len(gold) == 100
    raw = run(nlp, gold)
    with (args.out / "aspects_keywords.jsonl").open("w", encoding="utf-8") as f:
        for r in raw.to_dict("records"):
            r["time_s"] = round(r["time_s"], 5)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ev = al.evaluate(gold, raw)
    s, pa = ev["summary"], ev["per_aspect"]
    bs = bootstrap(al.gold_labels(gold), {int(r.id): al.to_labels(al.parse(r.raw)) for r in raw.itertuples()},
                   args.out)
    bs.to_csv(args.out / "aspects_keywords_bootstrap.csv", index=False)
    ci = (bs["keywords_ci_low"].iloc[0], bs["keywords_ci_high"].iloc[0])
    update_llm_scores(s, pa, ci, args.out, gold)

    print(pa.round(3).to_string())
    print(f"\ndetection macro-F1 {s['detection_macro_F1']:.3f}  (95 % CI [{ci[0]:.3f}, {ci[1]:.3f}]), "
          f"micro-F1 {s['detection_micro_F1']:.3f}, polarity acc. on detected {s['polarity_acc_on_detected']:.3f}, "
          f"invalid {s['invalid_rate']:.0%}, exact review match {s['exact_review_match']:.2f}, "
          f"{s['time_per_review_s'] * 1000:.1f} ms / review (CPU)")
    print(bs.round(3).to_string(index=False))
