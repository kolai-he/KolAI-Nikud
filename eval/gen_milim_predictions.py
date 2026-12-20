"""Run KolAI-Nikud on every MILIM-Bench sentence and write one phonemized sentence per line.

Exactly what produced `results/milim/kolai_nikud_milim_sentences.txt`: the full `Text` with any niqqud
removed -> `G2P.phonemize()` -> one output line per gold row. No prompt, no lexicon, no manual edits.

Usage:
    python gen_milim_predictions.py MODEL.onnx gold.tsv OUT.txt [--cuda]

`renikud_onnx.py` (in ../inference) must be importable.
"""
import argparse
import csv
import os
import re
import sys
import time

import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "inference"))
from renikud_onnx import G2P  # noqa: E402

NIQQUD = re.compile(r"[\u0591-\u05C7]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("gold")
    ap.add_argument("out")
    ap.add_argument("--cuda", action="store_true", help="use CUDAExecutionProvider (default: CPU)")
    a = ap.parse_args()

    g2p = G2P(a.model)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if a.cuda else ["CPUExecutionProvider"]
    g2p._session = ort.InferenceSession(a.model, providers=providers)
    print("providers", g2p._session.get_providers(), flush=True)

    with open(a.gold, encoding="utf-8-sig", newline="") as f:
        gold = list(csv.DictReader(f, delimiter="\t"))
    t0 = time.time()
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        for i, row in enumerate(gold):
            out = g2p.phonemize(NIQQUD.sub("", row["Text"]), on_hebrew_leak="ignore")
            f.write(out.replace("\t", " ").replace("\n", " ") + "\n")
            if i % 200 == 0:
                print(i, round(time.time() - t0, 1), flush=True)
    print("done", len(gold), "sentences in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
