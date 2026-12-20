# Reproducing the MILIM-Bench score

Everything here runs on CPU. The run that produced `results/milim/` used onnxruntime 1.32 on CPU
(2 threads; about 16 minutes for the 1,653 sentences on a small ARM board).

```bash
pip install onnxruntime numpy huggingface_hub jiwer tabulate

# 1. Model (FP16, SHA-256 4fedaef64c5c41cc528da93858ae5940eb2c5bb089d29e8a44f93c57204a42e2)
python -c "from huggingface_hub import hf_hub_download as d; print(d('kolai-he/KolAI-Nikud','kolai-nikud-v10c-fp16.onnx', local_dir='.'))"

# 2. MILIM-Bench gold file (MIT, renikud/MILIM-Bench)
python -c "from huggingface_hub import hf_hub_download as d; print(d('renikud/MILIM-Bench','data/gold.tsv', repo_type='dataset', local_dir='milim'))"

# 3. One phonemized sentence per gold row (full Text, niqqud stripped, no prompt, no lexicon)
python eval/gen_milim_predictions.py kolai-nikud-v10c-fp16.onnx milim/data/gold.tsv sentences.txt   # add --cuda on a GPU

# 4. Target words only, as `index=IPA` cells
python eval/make_milim_column.py milim/data/gold.tsv sentences.txt column.tsv

# 5. Score (same logic as MILIM-Bench src/evaluate.py)
python eval/score_milim.py column.tsv --gold milim/data/gold.tsv
```

Expected: `ALL 1653 1-WER 0.8418 1-CER 0.9611 Exact 0.7314` (1,209 exact), per category as in
`results/milim/scores_kolai_nikud_cpu.txt`. Steps 4 and 5 on our published `results/milim/kolai_nikud_milim_sentences.txt`
give back `results/milim/kolai_nikud_milim_column.tsv` byte for byte.

## Notes

- **CPU vs CUDA.** The same FP16 weights on CUDA give 1,208 / 1,653 (73.08%): one sentence differs between the two runs.
  The model card and our internal tables use the CUDA figure.
- **Two rows with a target past the end of the output** (zero-based rows 940 and 1129): the sentence output has fewer
  space-separated tokens than the gold index, so those targets are left empty and count as wrong.
- **`#meta` row in MILIM-Bench `data/predictions.tsv`.** On the current `main`, the official `src/evaluate.py` stops with
  `Predictions must have the same number of rows as gold: got 1654, expected 1653`, because it reads the `#meta` row as a
  data row. `score_milim.py` skips a row whose first cell starts with `#meta`; with that row removed, the official script
  and `score_milim.py` give the same numbers (for example `renikud` 54.51%, `gemini-4-neon@p3` 80.34%, and KolAI-Nikud
  73.14%). `results/milim/milim_all_columns_rescored.txt` is all 12 published columns plus KolAI-Nikud, scored this way.
- **Scorer check.** `score_milim.py` and the official `src/evaluate.py` were both run on the same files: identical to
  the fourth decimal on every category.

## Internal benchmarks (not reproducible from this repo)

`results/internal_benchmarks_aggregate.json` also reports three private sets (telephony + halakha 200 sentences,
48 ear-trap homograph sentences, 10 critical phrases). Their sentences are not released; only the totals are.
The public `gt.tsv` (250 sentences, https://github.com/thewh1teagle/heb-g2p-benchmark) figures in the same file
can be reproduced with `inference/renikud_onnx.py` and a PER/WER scorer of your choice (our numbers use
Levenshtein over characters for PER and over words for WER, punctuation stripped).
