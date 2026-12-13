"""Mission 2 — Transformer: fine-tune camembert-base (or distilcamembert-base).

Same method as notebooks/camembert_colab.ipynb (which produced the reported results on a Colab T4 GPU):
- input: cleaned text only (clean_text from preprocess.py: case, punctuation and negation kept);
- class imbalance: class-weighted cross-entropy;
- model selection on the VALIDATION set only: learning rate x epoch, by macro-F1;
- the test set is predicted once, with the selected model.

Run (from avisLab/):
    python src/finetune.py                         # camembert-base, 3 learning rates x 4 epochs (GPU recommended)
    python src/finetune.py --model cmarkea/distilcamembert-base --lrs 5e-5 --epochs 3 --max-len 128   # lighter, CPU
    python src/finetune.py --debug                 # 300 train / 100 val / 100 test reviews, 1 lr x 1 epoch: checks that everything runs

Writes results/camembert_history.csv, results/camembert_test_predictions.csv and a row of results/scores.csv.
"""
import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from data import LABELS, NAMES, ROOT, SEED, load_splits, save_scores, score_row
from preprocess import clean_text

LAB2ID = {-1: 0, 0: 1, 1: 2}
ID2LAB = {v: k for k, v in LAB2ID.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="camembert-base")
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-5, 2e-5, 5e-5])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    print(f"Device: {device} | model: {args.model}")

    splits = load_splits()
    for d in splits.values():
        d["text_bert"] = d["reader_review"].map(clean_text)
    if args.debug:   # tiny run to check the code path end to end (~5 min on CPU); nothing is saved
        splits["train"] = splits["train"].sample(300, random_state=SEED)
        splits["validation"] = splits["validation"].sample(100, random_state=SEED)
        splits["test"] = splits["test"].sample(100, random_state=SEED)
        args.lrs, args.epochs = args.lrs[-1:], 1

    # distilcamembert uses the camembert-base vocabulary; this tokenizer needs no extra package
    tok = AutoTokenizer.from_pretrained("camembert-base")

    def loader(d, shuffle):
        data = list(zip(d["text_bert"], d["label"].map(LAB2ID)))

        def collate(batch):   # dynamic padding
            texts, ys = zip(*batch)
            enc = tok(list(texts), truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
            enc["labels"] = torch.tensor(ys)
            return enc
        return DataLoader(data, batch_size=args.batch, shuffle=shuffle, collate_fn=collate,
                          generator=torch.Generator().manual_seed(SEED))

    train_dl, val_dl, test_dl = (loader(splits["train"], True), loader(splits["validation"], False),
                                 loader(splits["test"], False))
    w = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=splits["train"]["label"].map(LAB2ID))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float, device=device))

    @torch.inference_mode()
    def predict(model, dl):
        model.eval(); out = []
        for b in dl:
            b = {k: v.to(device) for k, v in b.items() if k != "labels"}
            with torch.autocast(device, enabled=amp, dtype=torch.float16):
                out += model(**b).logits.argmax(-1).tolist()
        return np.array([ID2LAB[p] for p in out])

    history, best = [], {"f1": -1}
    t_start = time.time()
    for lr in args.lrs:
        torch.manual_seed(SEED); np.random.seed(SEED)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=3).to(device)
        optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        steps = args.epochs * len(train_dl)
        sched = get_linear_schedule_with_warmup(optim, int(0.1 * steps), steps)
        scaler = torch.amp.GradScaler(enabled=amp)
        for epoch in range(1, args.epochs + 1):
            model.train(); t0 = time.time(); total = 0
            for b in train_dl:
                b = {k: v.to(device) for k, v in b.items()}
                labels = b.pop("labels")
                with torch.autocast(device, enabled=amp, dtype=torch.float16):
                    loss = loss_fn(model(**b).logits.float(), labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim); scaler.update(); sched.step(); optim.zero_grad()
                total += loss.item()
            vp = predict(model, val_dl)
            f1 = f1_score(splits["validation"]["label"], vp, average="macro")
            history.append({"lr": lr, "epoch": epoch, "epoch_s": time.time() - t0,
                            "train_loss": total / len(train_dl), "val_macro_f1": f1,
                            "val_acc": accuracy_score(splits["validation"]["label"], vp)})
            print(f"lr={lr:g} epoch {epoch}: loss {total / len(train_dl):.3f} | val macro-F1 {f1:.3f} | {time.time() - t0:.0f} s")
            if f1 > best["f1"]:   # keep the best weights (selection on validation only)
                best = {"f1": f1, "lr": lr, "epoch": epoch,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        del model, optim
        if device == "cuda":
            torch.cuda.empty_cache()
    selection_s = time.time() - t_start

    print(f"\nSelected on validation: lr={best['lr']:g}, epoch {best['epoch']}, macro-F1 {best['f1']:.3f}")
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=3)
    model.load_state_dict(best["state"]); model.to(device)

    sample = splits["validation"].sample(min(1000, len(splits["validation"])), random_state=SEED)   # timing only: the test set is not touched again
    t0 = time.time(); predict(model, loader(sample, False)); infer_s = time.time() - t0
    pred = predict(model, test_dl)                      # test: used once
    y = splits["test"]["label"]
    print(classification_report(y, pred, labels=LABELS, target_names=NAMES, digits=3))

    if args.debug:
        print("Debug run: results are not saved.")
        return
    res = ROOT / "results"
    hist = pd.DataFrame(history)
    hist.to_csv(res / "camembert_history.csv", index=False)
    splits["test"][["idx", "label"]].assign(pred=pred).to_csv(res / "camembert_test_predictions.csv", index=False)
    name = "CamemBERT (fine-tuned)" if args.model == "camembert-base" else f"{args.model} (fine-tuned)"
    train_s = hist.loc[hist["lr"] == best["lr"], "epoch_s"].sum()   # training time of the selected run
    print(save_scores(score_row(name, y, pred, val_macro_f1=best["f1"], train_time_s=train_s,
                                selection_time_s=selection_s, inference_1000_s=infer_s,
                                hardware=torch.cuda.get_device_name(0) if amp else "CPU")).to_string(index=False))


if __name__ == "__main__":
    main()
