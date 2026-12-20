"""Score MILIM-Bench predictions exactly like the official `src/evaluate.py`.

The scoring logic (phoneme normalisation, label parsing, target extraction, jiwer WER/CER, exact match)
is the same as `src/evaluate.py` in https://huggingface.co/datasets/renikud/MILIM-Bench . The only
differences:
  * a prediction row whose first cell starts with `#meta` is skipped (the current `data/predictions.tsv`
    on MILIM-Bench `main` has such a row, which makes the official script stop with
    "got 1654, expected 1653");
  * it reads any TSV with one or more prediction columns (header = column names).

Usage:
    python score_milim.py PREDICTIONS.tsv --gold gold.tsv [--prediction-column NAME ...] [--rank]

Requires: jiwer, tabulate.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import jiwer
from tabulate import tabulate

PHONEME_CHARS = set("abdefhijklmnopstuvwzɡʁʃʒʔˈχ")
PHONEME_TRANSLATION = str.maketrans({"x": "χ", "r": "ʁ", "g": "ɡ"})


def normalize_phonemes(text):
    text = text.translate(PHONEME_TRANSLATION)
    return "".join(char for char in text if char in PHONEME_CHARS)


def read_tsv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def parse_label(label):
    targets = {}
    for part in label.split():
        if "=" not in part:
            continue
        index, ipa = part.split("=", 1)
        targets[int(index)] = normalize_phonemes(ipa)
    return targets


def prediction_targets(prediction):
    if all("=" in part for part in prediction.split() if part):
        return parse_label(prediction)
    return None


def target_prediction(row, pred_text):
    targets = parse_label(row["Label"])
    indexed_pred = prediction_targets(pred_text)
    if indexed_pred is not None:
        return " ".join(indexed_pred.get(i, "") for i in targets)
    pred_tokens = pred_text.split()
    return " ".join(normalize_phonemes(pred_tokens[i]) if i < len(pred_tokens) else "" for i in targets)


def score_column(gold_rows, pred_rows, col):
    by_cat = defaultdict(lambda: {"refs": [], "hyps": [], "exact": []})
    refs, hyps, exact = [], [], []
    for gold, pred in zip(gold_rows, pred_rows):
        ref = " ".join(parse_label(gold["Label"]).values())
        hyp = target_prediction(gold, pred.get(col) or "")
        e = int(ref == hyp)
        refs.append(ref); hyps.append(hyp); exact.append(e)
        b = by_cat[gold["Category"]]
        b["refs"].append(ref); b["hyps"].append(hyp); b["exact"].append(e)
    return refs, hyps, exact, by_cat


def summary(name, refs, hyps, exact):
    return [name, len(refs), f"{1 - jiwer.wer(refs, hyps):.4f}", f"{1 - jiwer.cer(refs, hyps):.4f}",
            f"{sum(exact) / len(exact):.4f}", sum(exact)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("predictions")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--prediction-column", action="append")
    ap.add_argument("--rank", action="store_true", help="only print the ALL row of each column, ranked by Exact")
    a = ap.parse_args()

    gold = read_tsv(a.gold)
    with open(a.predictions, encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f, delimiter="\t"))
    preds = read_tsv(a.predictions)
    first = header[0]
    preds = [r for r in preds if not (r.get(first) or "").startswith("#meta")]
    if len(preds) != len(gold):
        raise SystemExit(f"Predictions must have the same number of rows as gold: got {len(preds)}, expected {len(gold)}.")

    cols = a.prediction_column or [c for c in header if c.strip()]
    table = []
    for col in cols:
        refs, hyps, exact, by_cat = score_column(gold, preds, col)
        table.append([col] + summary("ALL", refs, hyps, exact))
        if not a.rank:
            for cat, d in sorted(by_cat.items()):
                table.append([col] + summary(cat, d["refs"], d["hyps"], d["exact"]))
    if a.rank:
        table.sort(key=lambda r: -float(r[5]))
        table = [[i + 1] + r for i, r in enumerate(table)]
        headers = ["rank", "model", "category", "items", "1-WER", "1-CER", "Exact", "n_exact"]
    else:
        headers = ["model", "category", "items", "1-WER", "1-CER", "Exact", "n_exact"]
    print(tabulate(table, headers=headers))


if __name__ == "__main__":
    main()
