# AvisLab — automatic analysis of French reader reviews

NLP mini-project (ECE Paris, Master Data Science & AI). For the fictional bookstore *Les Pages Libres*, AvisLab:

1. classifies the sentiment of a review into 3 classes (negative / neutral / positive), comparing a TF-IDF + logistic regression baseline with a fine-tuned CamemBERT;
2. extracts the aspects a reader comments on (plot, characters, style, pacing) and their polarity with a keyword baseline and a local LLM (Qwen2.5-1.5B-Instruct), compared on 100 hand-annotated reviews;
3. shows a one-minute summary sheet per book in a Gradio app: sentiment distribution, most cited aspects with their dominant polarity, and 3 representative excerpts with personal names pseudonymized;
4. ends with a critical analysis (errors, biases, AI Act / GDPR) and a deployment recommendation.

Data: [`Abirate/french_book_reviews`](https://huggingface.co/datasets/Abirate/french_book_reviews) (9,658 reviews). Labels from the rating: ≤ 2 negative, 2.5–3.5 neutral, ≥ 4 positive. Split 70 / 15 / 15, stratified on the label, seed 42.

## Deliverables

| Deliverable | Where |
|---|---|
| Code + results | this repository and the **main notebook** is `notebooks/projectnotebook.ipynb` also other files located in ( `src/`, `app/`, `notebooks/`, `results/` ) |
| Report (10 pages max, PDF) | (`report/report.pdf`) |
| Slides (12 max) | submitted on the course platform (`report/slides.pdf`) |
| 2-minute demo video of the app | `demo/demo.mp4` |
| Code walkthrough video | `demo/code_demo.mp4` |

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
│   ├── baseline.py                # Mission 2: TF-IDF + logistic regression
│   ├── finetune.py                # Mission 2: CamemBERT fine-tuning
│   ├── aspects_llm.py             # Mission 3: LLM aspect extraction + Pydantic schema + metrics
│   ├── aspects_keywords.py        # Mission 3: keyword baseline (spaCy lemmas + lexicon), same metrics
│   ├── app_data.py                # Mission 4: books shown in the app, baseline sentiment, representativeness
│   ├── pseudonymize.py            # Mission 4: NER pseudonymization of personal names (CamemBERT-NER)
│   ├── annotate.py                # terminal tool used for the manual annotation
│   └── translate_reviews.py       # adds an English reading aid to the annotation file
├── notebooks/
│   ├── projectnotebook.ipynb      # main notebook: Missions 1-5 (exploration, models, evaluation, analyses)
│   ├── camembert_colab.ipynb      # CamemBERT training on a Colab GPU (Mission 2)
│   ├── llm_colab.ipynb            # LLM run on the 100 annotated reviews, Colab GPU (Mission 3)
│   └── app_colab.ipynb            # CamemBERT sentiment + LLM aspects for the app reviews, Colab GPU (Mission 4)
├── results/                       # scores.csv (one row per model), predictions, LLM outputs and scores
├── app/app.py                     # Mission 4: Gradio summary-sheet app
└── demo/
    ├── demo.mp4                   # backup video of the app (1 min 40)
    └── code_demo.mp4              # walkthrough of the code
```

## Installation

Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

No API key is needed: every model (CamemBERT, Qwen2.5, CamemBERT-NER) runs locally and is downloaded from the Hugging Face Hub on first use.

**Quick start (demo app only):** after the installation, from the `avisLab/` folder with the virtual environment activated:

```bash
python app/app.py                 # then open http://127.0.0.1:7860
```

If you get `ModuleNotFoundError` (e.g. `No module named 'gradio'`), the script is running with a Python that is not the virtual environment: activate `.venv` first, or in VS Code choose *Python: Select Interpreter* and select `.venv`.

## Reproducing the results

Run everything from the `avisLab/` folder. The split is fixed (`data/split_ids.json`) and every script uses seed 42.

| Mission | Step | Command | Time |
|---|---|---|---|
| 1–5 | Exploration, preprocessing, split, evaluation, error analysis, biases | open `notebooks/projectnotebook.ipynb` and *Run All* | ~15 min (CPU) |
| 2 | Baseline TF-IDF + LogReg | `python src/baseline.py` | ~3 min (CPU) |
| 2 | CamemBERT | `notebooks/camembert_colab.ipynb` on Colab (T4 GPU), or `python src/finetune.py` on a GPU | ~25 min (T4) / ≈ 4 h estimated (CPU) |
| 3 | Keyword baseline for aspects (no LLM) | `python src/aspects_keywords.py` (writes `results/aspects_keywords.jsonl`, `results/aspects_keywords_bootstrap.csv`, row `keywords` of `results/llm_scores.csv`) | ~10 s (CPU) |
| 3 | LLM aspects, zero-shot + few-shot | `notebooks/llm_colab.ipynb` on Colab, or `python src/aspects_llm.py --mode both` | ~15 min (T4) / ~2.5 h (CPU), outputs cached |
| 4 | App data (books with ≥ 6 reviews) | `python src/app_data.py`, then `notebooks/app_colab.ipynb` on Colab | ~1 min (CPU) + ~40 min (T4) |
| 4 | **Demo app** | `python app/app.py` and open http://127.0.0.1:7860 (on the first run it builds `data/app_reviews.csv` itself, not committed) | ~1 min the first time, then ~15 s |

Quick checks (nothing is saved): `python src/baseline.py --quick` (~1.5 min) and `python src/finetune.py --debug` (300 training reviews, 1 epoch, ~5 min on CPU).

The notebook reads the CamemBERT and LLM outputs from `results/`, so it needs neither a GPU nor a new LLM run. The app reads `results/app_sentiment_camembert.csv` and `results/app_aspects.jsonl` (committed); without them it falls back to the baseline sentiment.

## Main results

**Sentiment (Mission 2, test set, 1,445 reviews)** — `results/scores.csv`

| Model | macro-F1 | F1 neg. | F1 neutral | F1 pos. | Inference, 1,000 reviews (laptop CPU) |
|---|---|---|---|---|---|
| TF-IDF + LogReg (5-fold CV grid, `class_weight="balanced"`) | 0.44 | 0.22 | 0.37 | 0.73 | ≈ 2 s |
| CamemBERT fine-tuned (lr 5e-5, 4 epochs, selected on validation) | **0.56** | 0.44 | 0.47 | 0.78 | ≈ 165 s |

**Aspects (Mission 3, 100 hand-annotated test reviews: keyword baseline, then Qwen2.5-1.5B-Instruct)** — `results/llm_scores.csv`

| Prompt | Detection macro-F1 | Polarity acc. on detected aspects | Invalid outputs | Time / review |
|---|---|---|---|---|
| keywords (spaCy lemmas + lexicon, no LLM) | **0.66** | 0.77 | 0 % | 11 ms (laptop CPU) |
| zero-shot | 0.25 | 0.75 | 26 % | 4.7 s (T4) |
| few-shot (5 examples from the train split) | 0.40 | 0.77 | 23 % | 3.3 s (T4) |

**Critical analysis (Mission 5, `projectnotebook.ipynb` section 5)**

- CamemBERT makes 465 errors on 1,445 test reviews; 85 % of them (395) are positive ↔ neutral confusions, and only 29 (6 %) are positive ↔ negative. About a third are plot summaries with no explicit opinion.
- LLM few-shot: 64 % of the errors are invented aspects (on plot summaries, from character names, or a general "j'ai adoré" split into several aspects); 23 outputs fail the Pydantic validation; 27 of 116 extracts are not verbatim.
- Biases (CamemBERT): lower macro-F1 for thrillers (0.42) and for authors not seen in training (0.54 vs 0.58); no clear effect of review length.
- AI Act: minimal risk (not Annex III, not emotion recognition on biometric data), with the Art. 50 transparency duty if the sheets are published. GDPR: legitimate interest, minimisation, NER pseudonymisation of names, local processing (no transfer), retention limits, raw data not committed.
- **Recommendation:** deploy CamemBERT for sentiment. For aspects, use the keyword baseline as the default (detection F1 0.66 vs 0.40 for the few-shot LLM); the LLM can help with implicit mentions, but its output must be checked by a human. Aspect polarity stays indicative. (The app prototype still shows the precomputed LLM aspects.)

## Notes

- The 13 empty reviews of the dataset are removed in the same way for every model.
- The test set is used once per model, for the final evaluation. Model selection uses cross-validation (baseline) or the validation set (CamemBERT).
- Few-shot examples for the LLM come from the training set, never from the 100 annotated test reviews.
- App: everything is precomputed except the pseudonymization (NER, ~0.1 s per excerpt). Only books with ≥ 6 reviews are offered (73 books, 637 reviews; most books have a single review). About 70 % of the app reviews are in the train split, so the app's sentiment distribution is slightly optimistic compared with the test scores. Pseudonymization replaces PER entities, the book's author, and single capitalized MISC words (fictional first names are often tagged MISC); this can occasionally hide a non-name.
- Use of generative AI tools is declared in an appendix of the report.
