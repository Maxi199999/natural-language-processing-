"""Add an English translation of each review to annotation_mission3.xlsx.

Uses Helsinki-NLP/opus-mt-fr-en, a small French->English translation model
(not an LLM), running locally on CPU. Only the `review_en` column is added or
updated; your annotations in the aspect columns are kept.

Run once (from avisLab/):  python src/translate_reviews.py
"""
import re
from pathlib import Path

import pandas as pd
from transformers import MarianMTModel, MarianTokenizer

FILE = Path(__file__).resolve().parent.parent / "data" / "annotation_mission3.xlsx"
MODEL = "Helsinki-NLP/opus-mt-fr-en"


def translate(text: str, tokenizer, model) -> str:
    # Translate sentence by sentence so long reviews are not cut off.
    sentences = [s for s in re.split(r"(?<=[.!?…])\s+", str(text).strip()) if s]
    if not sentences:
        return ""
    batch = tokenizer(sentences, return_tensors="pt", padding=True,
                      truncation=True, max_length=512)
    out = model.generate(**batch, max_new_tokens=512)
    return " ".join(tokenizer.batch_decode(out, skip_special_tokens=True))


def main():
    tokenizer = MarianTokenizer.from_pretrained(MODEL)
    model = MarianMTModel.from_pretrained(MODEL)
    df = pd.read_excel(FILE)
    english = []
    for i, text in enumerate(df["reader_review"], 1):
        english.append(translate(text, tokenizer, model))
        print(f"\rTranslated {i}/{len(df)}", end="", flush=True)

    df["review_en"] = english
    # Put the English text right after the French one.
    cols = [c for c in df.columns if c != "review_en"]
    cols.insert(cols.index("reader_review") + 1, "review_en")
    df[cols].to_excel(FILE, index=False)
    print(f"\nSaved {FILE.name} with a review_en column.")


if __name__ == "__main__":
    main()
