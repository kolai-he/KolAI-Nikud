"""Turn one phonemized sentence per line into a MILIM-Bench prediction column (`index=IPA` cells).

For each gold row, the sentence output is split on spaces and only the `Label` indexes are kept, written as
`i=IPA` (normalised to the MILIM phoneme set), as described in MILIM-Bench CONTRIBUTING.md. A target index
past the end of the sentence output is left empty (`i=`); on MILIM-Bench v5 this happens for 2 rows.

Usage:
    python make_milim_column.py gold.tsv SENTENCES.txt OUT.tsv [--name KolAI-Nikud]
"""
import argparse
import csv

PH = set("abdefhijklmnopstuvwzɡʁʃʒʔˈχ")
TR = str.maketrans({"x": "χ", "r": "ʁ", "g": "ɡ"})


def norm(t):
    return "".join(c for c in t.translate(TR) if c in PH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold")
    ap.add_argument("sentences")
    ap.add_argument("out")
    ap.add_argument("--name", default="KolAI-Nikud")
    a = ap.parse_args()

    with open(a.gold, encoding="utf-8-sig", newline="") as f:
        gold = list(csv.DictReader(f, delimiter="\t"))
    lines = open(a.sentences, encoding="utf-8").read().split("\n")[: len(gold)]
    assert len(lines) == len(gold), (len(lines), len(gold))

    cells, short = [], 0
    for g, s in zip(gold, lines):
        toks = s.split()
        idx = [int(p.split("=", 1)[0]) for p in g["Label"].split() if "=" in p]
        short += any(i >= len(toks) for i in idx)
        cells.append(" ".join(f"{i}={norm(toks[i]) if i < len(toks) else ''}" for i in idx))
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join([a.name] + cells) + "\n")
    print("ok", len(cells), "rows;", short, "rows with a target past the end of the sentence")


if __name__ == "__main__":
    main()
