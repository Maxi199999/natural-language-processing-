"""Text preprocessing for French sentiment analysis (Lab 1, extended for AvisLab).

Usage:
    from preprocess import clean_text, preprocess_text, preprocess_batch

Changes from Lab 1 (1.0.0 -> 1.1.0):
- more negation words are protected from stop-word removal (personne, ni, guère, aucune, nul, nulle);
- tfidf_tokens(): negation words keep their surface form, because the small spaCy
  model mislemmatizes some of them (personne -> "personn");
- preprocess_batch(): one spaCy pass, three outputs (TF-IDF / word embeddings / CamemBERT).
"""
import re
import unicodedata

import spacy

__version__ = "1.1.0"

# Keep the parser and NER off: we only need tokenizer, tagger and lemmatizer.
nlp = spacy.load("fr_core_news_sm", disable=["parser", "ner"])

# Negation words are useful for sentiment: never treat them as stop words.
NEGATIONS = {"ne", "n'", "pas", "plus", "jamais", "rien", "sans", "aucun",
             "personne", "ni", "guère", "aucune", "nul", "nulle"}
STOP = nlp.Defaults.stop_words - NEGATIONS


def clean_text(text: str) -> str:
    """Remove noise (URLs, HTML, mentions, repeated chars, extra spaces)."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"<[^>]+>", " ", text)                  # HTML tags
    text = re.sub(r"[@#]\w+", " ", text)                  # mentions / hashtags
    text = re.sub(r"([^\d\s])\1{2,}", r"\1", text)        # 3+ repeats -> 1
    text = re.sub(r"\s+", " ", text)                      # multiple spaces
    return text.strip()


def tokens_from_doc(doc, lemmas: bool = True, stop: bool = True) -> list[str]:
    """Turn an already-parsed spaCy Doc into a list of tokens."""
    out = []
    for tok in doc:
        if not (tok.is_alpha or tok.text == "n'"):
            continue
        w = tok.lemma_ if lemmas else tok.text
        if stop and (tok.text in STOP or w in STOP):
            continue
        out.append(w)
    return out


def tfidf_tokens(doc) -> list[str]:
    """Lemmas without stop words, but negation words keep their surface form
    (n' and ne become the same feature "ne")."""
    out = []
    for tok in doc:
        if not (tok.is_alpha or tok.text == "n'"):
            continue
        if tok.text in NEGATIONS:
            out.append("ne" if tok.text == "n'" else tok.text)
            continue
        if tok.text in STOP or tok.lemma_ in STOP:
            continue
        out.append(tok.lemma_)
    return out


def normalize(text: str) -> str:
    """Clean, lowercase and use straight apostrophes (n’ -> n')."""
    return clean_text(text).lower().replace("’", "'")


def preprocess_text(text: str, lemmas: bool = True, stop: bool = True) -> list[str]:
    """Full pipeline for one text. For many texts use preprocess_batch."""
    return tokens_from_doc(nlp(normalize(text)), lemmas, stop)


def preprocess_batch(texts: list[str]) -> tuple[list[str], list[list[str]], list[str]]:
    """One spaCy pass per text, three outputs:
    - tfidf : lemmas, stop words removed, negations kept   -> TF-IDF + logistic regression
    - words : word forms, nothing removed                  -> word embeddings / BiLSTM
    - bert  : only cleaned (case, punctuation, n' kept)     -> CamemBERT
    """
    tfidf, words = [], []
    for doc in nlp.pipe((normalize(t) for t in texts), batch_size=256):
        tfidf.append(" ".join(tfidf_tokens(doc)))
        words.append(tokens_from_doc(doc, lemmas=False, stop=False))
    return tfidf, words, [clean_text(t) for t in texts]
