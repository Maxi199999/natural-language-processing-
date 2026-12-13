"""Mission 4 — pseudonymize personal names in the excerpts shown in the app.

NER model: Jean-Baptiste/camembert-ner (CamemBERT fine-tuned for French NER, entities PER / LOC / ORG / MISC).
Every PER entity is replaced by a pseudonym, consistent within one text: "Personne A", "Personne B", ...
The book's author (known from the metadata) is also replaced, even if the model misses it.
Fictional characters are often tagged MISC (e.g. "Bud", "Adela", "Charlotte"), so a MISC entity that is a
single capitalized word and not a word of the book title is treated as a name too. This can hide a few
non-names (a fictional place or series name), which is the safer side for privacy.

Compared with spaCy fr_core_news_sm, the CamemBERT model is far more reliable on our reviews
(spaCy tagged "Clarisse Sabard" as a place and "rejeton" as a person). Known limit: fictional
characters with a single first name are often tagged MISC instead of PER; the MISC rule above catches most of them.

Usage:
    from pseudonymize import Pseudonymizer
    p = Pseudonymizer()
    p("J'ai adoré le dernier Guillaume Musso, Clara est attachante.", author="Guillaume Musso")
"""
from __future__ import annotations

import re
import string

NER_MODEL = "Jean-Baptiste/camembert-ner"


class Pseudonymizer:
    def __init__(self, model_name: str = NER_MODEL, min_score: float = 0.5):
        from transformers import pipeline

        self.ner = pipeline("token-classification", model=model_name, aggregation_strategy="simple")
        self.min_score = min_score

    def find_names(self, text: str, author: str | None = None, title: str | None = None) -> list[tuple[int, int]]:
        """Character spans (start, end) of personal names in text."""
        title_words = {w.lower() for w in re.findall(r"\w+", title or "")}
        spans = []
        for e in self.ner(text):
            if e["score"] < self.min_score:
                continue
            word = text[e["start"]:e["end"]].strip()
            single_name = (e["entity_group"] == "MISC" and re.fullmatch(r"[A-ZÀ-Ý][a-zà-ÿ'-]+", word)
                           and word.lower() not in title_words)
            if e["entity_group"] == "PER" or single_name:
                spans.append((e["start"], e["end"]))
        if author:   # the author's full name and last name, wherever they appear
            for name in {author.strip(), author.strip().split()[-1]}:
                if len(name) > 2:
                    spans += [(m.start(), m.end()) for m in re.finditer(re.escape(name), text)]
        # merge overlapping spans
        merged: list[tuple[int, int]] = []
        for s, e in sorted(spans):
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
            else:
                merged.append((s, e))
        return merged

    def __call__(self, text: str, author: str | None = None, title: str | None = None) -> str:
        spans = self.find_names(text, author, title)
        pseudo: dict[str, str] = {}
        out, last = [], 0
        for s, e in spans:
            key = text[s:e].strip().lower()
            if key not in pseudo:
                # "Sabard" after "Clarisse Sabard" (or the reverse) is the same person
                same = [k for k in pseudo if set(key.split()) <= set(k.split()) or set(k.split()) <= set(key.split())]
                pseudo[key] = pseudo[same[0]] if same else \
                    f"Personne {string.ascii_uppercase[len(set(pseudo.values())) % 26]}"
            out += [text[last:s], f"[{pseudo[key]}]"]
            last = e
        out.append(text[last:])
        return "".join(out)
