# AvisLab — automatic analysis of French reader reviews

NLP mini-project (ECE Paris, Master Data Science & AI). For the fictional bookstore *Les Pages Libres*, AvisLab:

1. classifies the sentiment of a review into 3 classes (negative / neutral / positive), comparing a TF-IDF + logistic regression baseline with a fine-tuned CamemBERT;
2. extracts the aspects a reader comments on (plot, characters, style, pacing) and their polarity with a local LLM (Qwen2.5-1.5B-Instruct);
3. shows a one-minute summary sheet per book in a Gradio app: sentiment distribution, most cited aspects with their dominant polarity, and 3 representative excerpts with personal names pseudonymized.

Data: [`Abirate/french_book_reviews`](https://huggingface.co/datasets/Abirate/french_book_reviews) (9,658 reviews). Labels from the rating: ≤ 2 negative, 2.5–3.5 neutral, ≥ 4 positive.

## Repository structure

```
avisLab/
├── README.md
├── requirements.txt
├── data/
│   ├── split_ids.json             # train / validation / test indices (70/15/15, stratified, seed 42)
│   ├── annotations_100.jsonl      # 100 hand-annotated test reviews (aspects + polarity), Appendix C format
│   └── annotation_mission3.xlsx   # the same annotations, as edited by hand
├── src/
│   ├── preprocess.py              # Lab 1 preprocessing, extended (negations kept)
│   ├── data.py                    # loads the fixed split, writes results/scores.csv
│   ├── baseline.py                # TF-IDF + logistic regression
│   ├── finetune.py                # CamemBERT fine-tuning
│   ├── aspects_llm.py             # Mission 3: LLM aspect extraction + Pydantic schema + metrics
│   ├── app_data.py                # Mission 4: selects the books shown in the app, baseline sentiment, representativeness
│   ├── pseudonymize.py            # Mission 4: NER pseudonymization of personal names (CamemBERT-NER)
│   ├── annotate.py                # terminal tool used for the manual annotation
│   └── translate_reviews.py       # adds an English reading aid to the annotation file
├── notebooks/
│   ├── projectnotebook.ipynb      # main notebook: exploration, models, evaluation, analyses
│   ├── camembert_colab.ipynb      # CamemBERT training on a Colab GPU (Mission 2)
│   ├── llm_colab.ipynb            # LLM run on the 100 annotated reviews, Colab GPU (Mission 3)
│   └── app_colab.ipynb            # CamemBERT sentiment + LLM aspects for the app reviews, Colab GPU (Mission 4)
├── results/                       # scores.csv, predictions, LLM outputs
├── app/app.py                     # Mission 4: Gradio summary-sheet app
└── rapport/                       # report (PDF)
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

No API key is needed: the LLM runs locally.

## Reproducing the results

Run everything from the `avisLab/` folder. The split is fixed (`data/split_ids.json`) and every script uses seed 42.

| Step | Command | Time |
|---|---|---|
| Exploration, preprocessing, split, all analyses | open `notebooks/projectnotebook.ipynb` and *Run All* | ~15 min (CPU) |
| Baseline TF-IDF + LogReg | `python src/baseline.py` | ~3 min (CPU) |
| CamemBERT | `notebooks/camembert_colab.ipynb` on Colab (T4 GPU), or `python src/finetune.py` on a GPU | ~25 min (T4) / many hours (CPU) |
| LLM aspects, zero-shot + few-shot | `notebooks/llm_colab.ipynb` on Colab, or `python src/aspects_llm.py --mode both` | ~15 min (T4) / ~2.5 h (CPU), outputs cached |
| App data (books with ≥ 6 reviews) | `python src/app_data.py`, then `notebooks/app_colab.ipynb` on Colab | ~1 min (CPU) + ~40 min (T4) |
| **Demo app** | `python app/app.py`, then open http://127.0.0.1:7860 | starts in ~15 s |

Quick checks: `python src/baseline.py --quick` and `python src/finetune.py --debug` (results are not saved).

The notebook reads the CamemBERT and LLM outputs from `results/`, so it does not need a GPU or a new LLM run.

## Main results (test set, 1,445 reviews)

| Model | macro-F1 | F1 neutral | Inference, 1,000 reviews (CPU) |
|---|---|---|---|
| TF-IDF + LogReg | 0.44 | 0.37 | a few seconds |
| CamemBERT (fine-tuned) | 0.56 | 0.47 | ≈ 3 min |

Full table: `results/scores.csv`. LLM aspect metrics: `results/llm_scores.csv`.

## Notes

- The 13 empty reviews of the dataset are removed in the same way for every model.
- The test set is used once per model, for the final evaluation. Model selection uses cross-validation (baseline) or the validation set (CamemBERT).
- Few-shot examples for the LLM come from the training set, never from the 100 annotated test reviews.
- App: everything is precomputed except the pseudonymization (NER, ~0.1 s per excerpt). Only books with ≥ 6 reviews are offered (most books have a single review). The app's CamemBERT also predicts reviews it was trained on (≈ 70 % of the app reviews are in the train split), so its sentiment distribution is slightly optimistic compared with the test scores. Pseudonymization: PER entities, the book's author, and single capitalized MISC words (fictional first names are often tagged MISC) are replaced; this can occasionally hide a non-name.
- Use of generative AI tools is declared in an appendix of the report.
