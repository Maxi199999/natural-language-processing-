"""Mission 3 — aspect and polarity extraction with a local LLM.

Model: Qwen2.5-1.5B-Instruct, run locally with transformers (CPU is enough, no API key).
Output: JSON following Appendix C, validated by a Pydantic schema.

    {"aspects": [{"aspect": "intrigue", "polarite": "positif", "extrait": "une histoire haletante"}]}

Usage from the command line (from avisLab/):
    python src/aspects_llm.py --mode both

Usage from the notebook:
    import aspects_llm as al
    llm = al.load_llm()
    raw = al.run(llm, gold, mode="zero_shot", out_file=Path("../results/llm_zero_shot.jsonl"))
    scores = al.evaluate(gold, raw)
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
ASPECTS = ["intrigue", "personnages", "style", "rythme"]
POLARITES = ["positif", "negatif", "mitige"]

# Gold file (annotation_mission3.xlsx) uses English column names and 1 / 0 / -1
GOLD_COLS = {"plot": "intrigue", "characters": "personnages", "style": "style", "pacing": "rythme"}
GOLD_POL = {1: "positif", 0: "mitige", -1: "negatif"}


# ---------------------------------------------------------------- Pydantic schema (Appendix C)
class AspectMention(BaseModel):
    aspect: Literal["intrigue", "personnages", "style", "rythme"]
    polarite: Literal["positif", "negatif", "mitige"]
    extrait: str = Field(min_length=1)


class AspectsOutput(BaseModel):
    aspects: list[AspectMention]


# ---------------------------------------------------------------- Prompts
SYSTEM_PROMPT = """Tu es un annotateur. On te donne un avis de lecteur sur un livre, en français.
Identifie les aspects du livre sur lesquels le lecteur donne une opinion, parmi quatre :
- "intrigue" : l'histoire, le scénario, le suspense, les rebondissements, la fin
- "personnages" : les personnages, le héros ou l'héroïne, leur psychologie
- "style" : l'écriture, la plume, la langue, la narration, l'humour
- "rythme" : le rythme, les longueurs, la lenteur, un livre qu'on ne peut pas lâcher

Pour chaque aspect mentionné, donne sa polarité :
- "positif" : opinion positive
- "negatif" : opinion négative
- "mitige" : à la fois positif et négatif sur ce même aspect

Règles :
- N'inclus un aspect que si le lecteur exprime une opinion sur cet aspect.
- Un simple résumé de l'histoire ne compte pas. Un avis général sur le livre entier ("coup de cœur", "j'ai adoré ce livre") ne compte pas.
- Chaque aspect apparaît au plus une fois.
- "extrait" : un court passage copié mot pour mot de l'avis, qui justifie l'aspect.
- Si aucun aspect n'est mentionné, réponds {"aspects": []}.

Réponds uniquement avec un objet JSON, sans texte autour, de la forme :
{"aspects": [{"aspect": "...", "polarite": "...", "extrait": "..."}]}"""

# Few-shot examples: taken from the TRAIN split (data/splits/train.csv, column idx),
# never from the 100 annotated test reviews. Annotated by hand with the same guidelines.
FEW_SHOT = [
    {"idx": 8521,
     "review": "Ormeshadow est une belle histoire portée par une plume poétique qui brouille la frontière entre la réalité et l'imaginaire. Les aspects onirique et de chronique sociale m'ont plu. J'ai en revanche moyennement accroché aux personnages auxquels je n'ai pas réussi à m'attacher.",
     "output": {"aspects": [
         {"aspect": "intrigue", "polarite": "positif", "extrait": "une belle histoire"},
         {"aspect": "style", "polarite": "positif", "extrait": "une plume poétique"},
         {"aspect": "personnages", "polarite": "negatif", "extrait": "je n'ai pas réussi à m'attacher"}]}},
    {"idx": 1769,
     "review": "Notre chère Lady Rose est de retour! Elle a réussi à échapper aux Indes en se fiançant (mais des fiançailles de façade) avec le capitaine Harry Cathcart! Ou mais voilà, celui-ci, occupé ailleurs, délaisse sa jeune fiancée et nous le savons désormais tous très bien, Lady Rose doit être étroitement surveillée car elle a un talent inné pour se retrouver dans des situations dangereuses...",
     "output": {"aspects": []}},
    {"idx": 4169,
     "review": "Une histoire qui ne m'a pas spécialement embarquée. C'est sympa mais j'ai trouvé que tout était hyper prévisible, j'ai été déçue de ne pas avoir été surprise.",
     "output": {"aspects": [
         {"aspect": "intrigue", "polarite": "mitige", "extrait": "C'est sympa mais j'ai trouvé que tout était hyper prévisible"}]}},
    {"idx": 4776,
     "review": "Je ne suis pas rentrée dedans. Le résumé était très tentant mais je suis restée hermétique à toute cette mythologie scandinave. Non pas que je n'aime pas mais la manière dont elle était amenée était très fastidieuse. Elle a complètement ralenti la mise ne place du livre et après tout le rythme du récit.",
     "output": {"aspects": [
         {"aspect": "rythme", "polarite": "negatif", "extrait": "Elle a complètement ralenti la mise ne place du livre et après tout le rythme du récit"}]}},
    {"idx": 6466,
     "review": "Ce premier tome a été un véritable plaisir à lire ! Tout m'a conquise : le décor historique, le scénario, la plume fluide et les personnages bien construits, même si j'ai trouvé l'héroïne un chouïa trop parfaite.",
     "output": {"aspects": [
         {"aspect": "intrigue", "polarite": "positif", "extrait": "le scénario"},
         {"aspect": "style", "polarite": "positif", "extrait": "la plume fluide"},
         {"aspect": "personnages", "polarite": "mitige", "extrait": "les personnages bien construits, même si j'ai trouvé l'héroïne un chouïa trop parfaite"}]}},
]


def build_messages(review: str, mode: str) -> list[dict]:
    """Chat messages for one review. mode = 'zero_shot' or 'few_shot'."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if mode == "few_shot":
        for ex in FEW_SHOT:
            msgs.append({"role": "user", "content": f"Avis :\n{ex['review']}"})
            msgs.append({"role": "assistant", "content": json.dumps(ex["output"], ensure_ascii=False)})
    elif mode != "zero_shot":
        raise ValueError(f"unknown mode {mode!r}")
    msgs.append({"role": "user", "content": f"Avis :\n{review}"})
    return msgs


# ---------------------------------------------------------------- Model
def load_llm(model_name: str = MODEL_NAME):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import os
    torch.manual_seed(42)
    if torch.cuda.is_available():               # GPU (e.g. Colab T4): float16, ~3 s per review
        device, dtype = "cuda", torch.float16
    else:                                        # CPU: float32, ~50 s per review on a laptop
        device, dtype = "cpu", torch.float32
        torch.set_num_threads(os.cpu_count())   # measured: 8 threads ≈ 3.2 tok/s vs 2.5 with the default 4
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    model.eval()
    return tok, model


def generate(llm, messages: list[dict], max_new_tokens: int = 300) -> tuple[str, int, int]:
    """Greedy decoding (deterministic). Returns (text, prompt tokens, generated tokens)."""
    import torch

    tok, model = llm
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    new = out[0, enc["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True), enc["input_ids"].shape[1], len(new)


def device_name(llm) -> str:
    import torch
    dev = llm[1].device
    return torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"


def run(llm, gold: pd.DataFrame, mode: str, out_file: Path) -> pd.DataFrame:
    """Run the LLM on every review in `gold` (columns id, reader_review).
    Raw outputs are cached in a JSONL file: an interrupted run continues where it stopped."""
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["id"]] = r
    todo = gold[~gold["id"].isin(done)]
    with out_file.open("a", encoding="utf-8") as f:
        for k, (_, row) in enumerate(todo.iterrows(), 1):
            t0 = time.time()
            text, n_in, n_out = generate(llm, build_messages(str(row["reader_review"]), mode))
            r = {"id": int(row["id"]), "mode": mode, "raw": text, "time_s": round(time.time() - t0, 2),
                 "prompt_tokens": n_in, "output_tokens": n_out, "device": device_name(llm)}
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            done[r["id"]] = r
            print(f"\r{mode}: {len(done)}/{len(gold)}  ({r['time_s']:.0f} s for the last review)", end="", flush=True)
    print()
    return pd.DataFrame([done[i] for i in gold["id"] if i in done])


# ---------------------------------------------------------------- Parsing + validation
def parse(raw: str) -> AspectsOutput | None:
    """Raw model text -> validated AspectsOutput, or None if the output is invalid.
    Tolerated: a ```json code fence or text around the JSON object. Not tolerated:
    invalid JSON, unknown aspect / polarity, missing field."""
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return AspectsOutput.model_validate(json.loads(text[start:end + 1]))
    except (json.JSONDecodeError, ValidationError):
        return None


def to_labels(output: AspectsOutput | None) -> dict[str, str]:
    """{aspect: polarity}. If the model lists the same aspect twice with different
    polarities, it is counted once as 'mitige'."""
    labels: dict[str, str] = {}
    if output is None:
        return labels
    for m in output.aspects:
        labels[m.aspect] = m.polarite if labels.get(m.aspect, m.polarite) == m.polarite else "mitige"
    return labels


def gold_labels(gold: pd.DataFrame) -> dict[int, dict[str, str]]:
    """Gold annotations -> {review id: {aspect: polarity}}."""
    out = {}
    for _, row in gold.iterrows():
        out[int(row["id"])] = {GOLD_COLS[c]: GOLD_POL[int(row[c])] for c in GOLD_COLS if pd.notna(row[c])}
    return out


def export_gold_jsonl(gold: pd.DataFrame, path: Path) -> None:
    """Write the 100 gold annotations in the Appendix C format (data/annotations_100.jsonl)."""
    g = gold_labels(gold)
    with Path(path).open("w", encoding="utf-8") as f:
        for _, row in gold.iterrows():
            rec = {"id": int(row["id"]), "review": row["reader_review"],
                   "aspects": [{"aspect": a, "polarite": p} for a, p in g[int(row["id"])].items()]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- Evaluation
def evaluate(gold: pd.DataFrame, raw: pd.DataFrame) -> dict:
    """Metrics required by the brief:
    - detection F1 per aspect (is the aspect mentioned or not),
    - polarity accuracy on correctly detected aspects,
    - rate of invalid outputs (an invalid output counts as 'no aspect' for detection),
    - time per review."""
    g = gold_labels(gold)
    reviews = dict(zip(gold["id"], gold["reader_review"]))
    parsed = {int(r.id): parse(r.raw) for r in raw.itertuples()}
    pred = {i: to_labels(p) for i, p in parsed.items()}

    rows, pol_ok, pol_n = [], 0, 0
    for a in ASPECTS:
        tp = sum(a in g[i] and a in pred[i] for i in pred)
        fp = sum(a not in g[i] and a in pred[i] for i in pred)
        fn = sum(a in g[i] and a not in pred[i] for i in pred)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        ok = sum(a in g[i] and a in pred[i] and g[i][a] == pred[i][a] for i in pred)
        pol_ok += ok; pol_n += tp
        rows.append({"aspect": a, "gold": tp + fn, "predicted": tp + fp, "TP": tp,
                     "precision": p, "recall": r, "F1": 2 * p * r / (p + r) if p + r else 0.0,
                     "polarity_acc": ok / tp if tp else float("nan")})
    per_aspect = pd.DataFrame(rows).set_index("aspect")

    tp, fp, fn = per_aspect["TP"].sum(), (per_aspect["predicted"] - per_aspect["TP"]).sum(), \
                 (per_aspect["gold"] - per_aspect["TP"]).sum()
    micro_p, micro_r = tp / (tp + fp) if tp + fp else 0, tp / (tp + fn) if tp + fn else 0
    valid = [p for p in parsed.values() if p is not None]
    extracts = [(i, m.extrait) for i, p in parsed.items() if p for m in p.aspects]
    verbatim = sum(e.lower() in str(reviews[i]).lower() for i, e in extracts)

    summary = {
        "n_reviews": len(parsed),
        "invalid_rate": 1 - len(valid) / len(parsed),
        "detection_macro_F1": per_aspect["F1"].mean(),
        "detection_micro_F1": 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0,
        "polarity_acc_on_detected": pol_ok / pol_n if pol_n else float("nan"),
        "exact_review_match": sum(pred[i] == g[i] for i in pred) / len(pred),
        "extract_verbatim_rate": verbatim / len(extracts) if extracts else float("nan"),
        "time_per_review_s": raw["time_s"].mean(),
        "hardware": ", ".join(sorted(raw["device"].unique())) if "device" in raw else "CPU",
        "prompt_tokens_mean": raw["prompt_tokens"].mean(),
        "output_tokens_mean": raw["output_tokens"].mean(),
    }
    details = pd.DataFrame([{"id": i, "gold": g[i], "pred": pred[i], "valid": parsed[i] is not None,
                             "correct": pred[i] == g[i], "raw": raw.set_index("id").loc[i, "raw"]}
                            for i in pred])
    return {"summary": summary, "per_aspect": per_aspect, "details": details}


# ---------------------------------------------------------------- Bootstrap (shared with report/check_numbers.py)
def detection_counts(gold: dict[int, dict[str, str]], pred: dict[int, dict[str, str]]):
    """Per review (sorted gold ids) and aspect: (tp, fp, fn) 0/1 arrays of shape (n_reviews, 4).
    A review missing from `pred` counts as 'no aspect'."""
    import numpy as np

    ids = sorted(gold)
    p = {i: pred.get(i, {}) for i in ids}
    t = np.array([[a in gold[i] and a in p[i] for a in ASPECTS] for i in ids], dtype=int)
    f = np.array([[a not in gold[i] and a in p[i] for a in ASPECTS] for i in ids], dtype=int)
    n = np.array([[a in gold[i] and a not in p[i] for a in ASPECTS] for i in ids], dtype=int)
    return t, f, n


def detection_macro_f1(t, f, n) -> float:
    """Detection macro-F1 over the 4 aspects from (tp, fp, fn) arrays (same value as evaluate())."""
    import numpy as np

    tp, fp, fn = t.sum(0), f.sum(0), n.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pr = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rc = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(pr + rc > 0, 2 * pr * rc / (pr + rc), 0.0)
    return float(f1.mean())


def paired_bootstrap(a, b, rng, n_boot: int = 1000) -> dict:
    """Paired bootstrap of detection macro-F1, b minus a: the same resampled reviews for both systems.
    a, b = detection_counts(...) tuples. Returns the 95 % interval of the difference,
    the share of resamples where b > a, and the 95 % interval of b alone."""
    import numpy as np

    n = a[0].shape[0]
    diffs, bs = [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        fa, fb = detection_macro_f1(*(m[i] for m in a)), detection_macro_f1(*(m[i] for m in b))
        diffs.append(fb - fa); bs.append(fb)
    diffs, bs = np.array(diffs), np.array(bs)
    return {"diff": detection_macro_f1(*b) - detection_macro_f1(*a),
            "diff_lo": np.percentile(diffs, 2.5), "diff_hi": np.percentile(diffs, 97.5),
            "p_b_better": float(np.mean(diffs > 0)),
            "b_lo": np.percentile(bs, 2.5), "b_hi": np.percentile(bs, 97.5)}


# ---------------------------------------------------------------- Command line
if __name__ == "__main__":
    import argparse

    ROOT = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Run the LLM aspect extraction on the 100 annotated reviews.")
    ap.add_argument("--mode", choices=["zero_shot", "few_shot", "both"], default="both")
    ap.add_argument("--gold", default=ROOT / "data" / "annotation_mission3.xlsx", type=Path)
    ap.add_argument("--out", default=ROOT / "results", type=Path)
    args = ap.parse_args()

    gold = pd.read_excel(args.gold)
    export_gold_jsonl(gold, ROOT / "data" / "annotations_100.jsonl")
    llm = load_llm()
    modes = ["zero_shot", "few_shot"] if args.mode == "both" else [args.mode]
    rows = {}
    for mode in modes:
        raw = run(llm, gold, mode=mode, out_file=args.out / f"llm_{mode}.jsonl")
        rows[mode] = evaluate(gold, raw)["summary"]
    print(pd.DataFrame(rows).T.round(3).to_string())
