"""Annotate aspects and polarity in annotation_mission3.xlsx from the terminal.

Run:  python annotate.py --name Max --start 6 --end 50

For each review, type one line of codes, then press Enter:
    letter = aspect     p plot (incl. ending)   c characters   s writing style   r pacing (rhythm)
    sign   = polarity   +  positive (1)    -  negative (-1)    0  mixed (0)
    Example:  p+ s+ r-      (plot positive, style positive, pacing negative)
    Just Enter = no aspect mentioned.
Commands:  b = go back one review   q = save and quit   ? = help

The file is saved after every review, so you can quit and resume at any time.
Close the file in Excel while annotating, or saving will fail.
"""
import argparse
import sys
import textwrap
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

FILE = Path(__file__).resolve().parent.parent / "data" / "annotation_mission3.xlsx"
ASPECTS = {"p": "plot", "c": "characters", "s": "style", "r": "pacing"}
SIGNS = {"+": 1, "-": -1, "0": 0}
HELP = __doc__.split("For each review,")[1].split("The file is saved")[0]


def parse(line: str):
    """'p+ s+ r-' -> {'plot': 1, 'style': 1, 'pacing': -1}. Raises ValueError if invalid."""
    labels = {}
    for code in line.lower().split():
        if len(code) != 2 or code[0] not in ASPECTS or code[1] not in SIGNS:
            raise ValueError(f"'{code}' is not a valid code (e.g. p+, c-, s0)")
        aspect = ASPECTS[code[0]]
        if aspect in labels:
            raise ValueError(f"{aspect} given twice: use 0 for a mixed opinion")
        labels[aspect] = SIGNS[code[1]]
    return labels


def show(row, pos, total):
    print("\n" + "=" * 80)
    print(f"Review id {row['id']}   ({pos}/{total})")
    print("-" * 80)
    print("FR:", textwrap.fill(str(row["reader_review"]), 78, subsequent_indent="    "))
    if "review_en" in row and pd.notna(row["review_en"]):
        print("\nEN:", textwrap.fill(str(row["review_en"]), 78, subsequent_indent="    "))
    current = {a: int(row[a]) for a in ASPECTS.values() if pd.notna(row[a])}
    if pd.notna(row.get("annotator", pd.NA)):
        print(f"\n(already annotated by {row['annotator']}: {current or 'no aspects'})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="your name, stored in the 'annotator' column")
    ap.add_argument("--start", type=int, default=1, help="first review id")
    ap.add_argument("--end", type=int, default=100, help="last review id")
    ap.add_argument("--redo", action="store_true", help="also show reviews already annotated")
    args = ap.parse_args()

    df = pd.read_excel(FILE)
    if "annotator" not in df.columns:
        df["annotator"] = pd.NA
    df["annotator"] = df["annotator"].astype("object")
    for a in ASPECTS.values():
        df[a] = df[a].astype("object")

    todo = df.index[(df["id"] >= args.start) & (df["id"] <= args.end)].tolist()
    if not args.redo:
        todo = [i for i in todo if pd.isna(df.at[i, "annotator"])]
    if not todo:
        print("Nothing left to annotate in this range (use --redo to revise).")
        return

    print(HELP)
    k = 0
    while k < len(todo):
        i = todo[k]
        show(df.loc[i], k + 1, len(todo))
        line = input("\nCodes > ").strip()
        if line == "q":
            break
        if line == "?":
            print(HELP)
            continue
        if line == "b":
            k = max(k - 1, 0)
            continue
        try:
            labels = parse(line)
        except ValueError as err:
            print("  !!", err)
            continue
        for a in ASPECTS.values():
            df.at[i, a] = labels.get(a, pd.NA)
        df.at[i, "annotator"] = args.name
        df.to_excel(FILE, index=False)
        print("  saved:", labels or "no aspects")
        k += 1

    done = df["annotator"].notna().sum()
    print(f"\nSaved. {done}/{len(df)} reviews annotated in total.")


if __name__ == "__main__":
    main()
