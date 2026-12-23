# KolAI-Nikud

Open-weights Hebrew grapheme-to-phoneme model (nikud + lexical stress, IPA output), Apache-2.0.

- **Weights**: https://huggingface.co/kolai-he/KolAI-Nikud (`kolai-nikud-v10c-fp16.onnx`, `kolai-nikud-v10c-int8.onnx`)
- **This repository**: the inference wrapper, the MILIM-Bench evaluation scripts, our MILIM-Bench predictions and
  detailed scores, and aggregate figures of our internal benchmarks. No model file is stored here.

KolAI-Nikud (internal name *HebNikud v10c*) is fine-tuned from the weights of
[`notmax123/RenikudPlus`](https://huggingface.co/notmax123/RenikudPlus) and keeps its exact ONNX format: 4 inputs
(`input_ids`, `attention_mask`, `speaker`, `target_speaker`), same outputs. Anything that loads RenikudPlus loads
KolAI-Nikud. It is the model behind the Hebrew phone voice of ICALL in production; there is no private variant.

SHA-256: FP16 `4fedaef64c5c41cc528da93858ae5940eb2c5bb089d29e8a44f93c57204a42e2`,
INT8 `55438b808b41f4105ed36e5f53b6923e7a95bbd09647f20faaa3e5e74e36923b`.

> **Credit: KolAI-Nikud is a fine-tuning of [RenikudPlus](https://huggingface.co/notmax123/RenikudPlus), created by [Maxim Melichov](https://github.com/maxmelichov), author of [BlueTTS](https://github.com/maxmelichov/BlueTTS).**

## Quick start

```bash
pip install onnxruntime numpy huggingface_hub     # or onnxruntime-gpu
```

```python
from huggingface_hub import hf_hub_download
from renikud_onnx import G2P            # inference/renikud_onnx.py

g2p = G2P(hf_hub_download("kolai-he/KolAI-Nikud", "kolai-nikud-v10c-fp16.onnx"))
print(g2p.phonemize("הלכתי לספר וקראתי ספר חדש ומרתק בזמן שחיכיתי."))
```

`inference/renikud_onnx.py` is the RenikudPlus wrapper (`notmax123/RenikudPlus`, Apache-2.0) with one line changed:
the ONNX session asks for `CUDAExecutionProvider` first, then CPU.

## Use it in BlueTTS

BlueTTS (https://github.com/maxmelichov/BlueTTS) uses RenikudPlus for Hebrew. KolAI-Nikud replaces it without any
code change, in either of two ways.

1. Pass the file to `blue_onnx` with `renikud_path=` (see `inference/bluetts_example.py`):

```python
from huggingface_hub import hf_hub_download
from blue_onnx import BlueTTS

nikud = hf_hub_download("kolai-he/KolAI-Nikud", "kolai-nikud-v10c-fp16.onnx")
tts = BlueTTS(onnx_dir="bluev3_onnx/onnx", style_json="voices/noa.json", renikud_path=nikud)
samples, sr = tts.synthesize("הלכתי לספר וקראתי ספר חדש ומרתק בזמן שחיכיתי.", lang="he")
```

   The same argument exists on `load_text_to_speech(onnx_dir, renikud_path=...)`.

2. Or replace the bundle's `frontend/renikud/model.onnx` with `kolai-nikud-v10c-fp16.onnx` (renamed `model.onnx`):
   when no `renikud_path` is given, BlueTTS loads that file.

## Results

### MILIM-Bench (public, 1,653 items, official scoring)

Exact match on the target words, logic of MILIM-Bench `src/evaluate.py` (see `eval/` for the full procedure and a
note on the `#meta` row).

| Run | Exact | 1-WER | 1-CER |
|---|---:|---:|---:|
| KolAI-Nikud FP16, CPU (`results/milim/`) | **73.14%** (1,209) | 84.18% | 96.11% |
| KolAI-Nikud FP16, CUDA | 73.08% (1,208) | 84.18% | |
| `notmax123/RenikudPlus`, same runtime and scorer (CUDA) | 71.63% (1,184) | 83.50% | |

Per category (CPU run, `results/milim/scores_kolai_nikud_cpu.txt`):

| Category | Exact |
|---|---:|
| acronyms | 76.7% (115/150) |
| colloquial | 40.7% (61/150) |
| foreign | 78.7% (118/150) |
| gender | 84.8% (128/151) |
| homographs | 87.4% (132/151) |
| ilspeech-v2 | 41.3% (62/150) |
| minimal stress pairs | 84.7% (127/150) |
| names | 87.3% (131/150) |
| penultimate stress | 91.3% (137/150) |
| rare phonemes | 60.0% (90/150) |
| slang | 71.5% (108/151) |

Next to the 12 columns published in MILIM-Bench `data/predictions.tsv` (rescored with the same script,
`results/milim/milim_all_columns_rescored.txt`), KolAI-Nikud ranks **6th of 13**. Five systems score higher:
`gemini-4-neon@p3` 80.34%, `gemini-4-argon@p3` 77.31%, `claude-fable-5.2@p3` 76.65%, `gemini-4-hydrogen@p3` 76.53%
and `conikud (preview)` 73.93%. It is ahead of `gemini-3.1-pro@p1` 72.05%, `gpt-6-astra-medium@p4` 71.20%,
`renikud` 54.51% and `phonikud` 43.32%, among others.

### Internal benchmarks (aggregate figures only)

Same runtime (`inference/renikud_onnx.py`) and scorers for every row; RenikudPlus and hebnikud-v9 measured on an
RTX 3090, KolAI-Nikud on an RTX 4090 (`results/internal_benchmarks_aggregate.json`).

| Model | MILIM exact ↑ | gt.tsv (250) PER / WER ↓ | Telephony + halakha (200) WER ↓ | Ear-trap homographs (48) WER ↓ | Critical phrases (10) ↑ |
|---|---:|---:|---:|---:|---:|
| `notmax123/RenikudPlus` | 71.63% | 2.14 / 10.20 | 18.16% | 12.92% | 3 / 10 |
| `showf/hebnikud-v9` | 73.38% | 2.09 / 9.97 | 12.45% | 7.43% | 10 / 10 |
| **KolAI-Nikud FP16** | 73.08% | 2.19 / 10.51 | **9.22%** | **4.42%** | 9 / 10 |
| KolAI-Nikud INT8 (CPU) | 73.08% | 2.25 / 10.63 | 9.10% | 4.60% | 9 / 10 |

`gt.tsv` is the public set of https://github.com/thewh1teagle/heb-g2p-benchmark. **The telephony + halakha set, the
ear-trap set and the critical phrases are private** (they come from our own phone service and test lists): their
sentences are not released, only these totals.

How to read it: KolAI-Nikud is about the same as hebnikud-v9 on MILIM-Bench (73.08% vs 73.38%, CUDA), cuts the word
error rate on telephony-style Hebrew (menus, numbers, instructions, halakha) by about a quarter against hebnikud-v9 and
by half against RenikudPlus, and is slightly worse than hebnikud-v9 on gt.tsv (10.51% vs 9.97% WER).

## Limits

- One critical phrase is still wrong: a sentence where `ספר` appears both as "barber" and as "book"; the last
  `ספר` ("a great book") is read `sapˈaʁ` (barber) instead of `sˈefeʁ`.
- MILIM-Bench `colloquial` (40.7%) and `ilspeech-v2` (41.3%) are the weakest categories.
- INT8 is a CPU option and is slightly less accurate than FP16 overall (see the table); use FP16 when you can.
- FP16 ONNX vs the PyTorch checkpoint: 2 differing outputs out of 2,161 test sentences.

## Training data

- Public Hebrew text: Sefaria, Hebrew Wikipedia, public spoken-Hebrew corpora, HeDC4 web text, and public sentences
  selected for homographs. Their labels come from RenikudPlus and our earlier models; on the homograph sentences each
  target word was also checked by an LLM, and a disputed reading was kept only when two independent LLM answers agreed.
- **Plus private telephony sentences** written for our IVR service. **This private data is not released.**
- Every benchmark sentence was excluded from training: MILIM-Bench, gt.tsv and our private sets, by exact match and
  by a word-overlap (Jaccard) near-duplicate filter.

Recipe in short: start from all weights of `notmax123/RenikudPlus`, fine-tune in stages (public text, then telephony +
homographs with a doubled loss on homograph tokens, then a short pass that adds public sentences with several homographs).
Earlier stages averaged checkpoints (including a blend with RenikudPlus); the final model is one checkpoint, chosen by
a selection rule written before the measurements.

## Repository layout

```
inference/renikud_onnx.py         ONNX wrapper (G2P class), same file as on the Hugging Face model page
inference/example.py              minimal example
inference/bluetts_example.py      KolAI-Nikud inside BlueTTS
eval/README.md                    how to reproduce the MILIM-Bench score
eval/gen_milim_predictions.py     model -> one phonemized sentence per MILIM row
eval/make_milim_column.py         sentences -> MILIM `index=IPA` column
eval/score_milim.py               scorer, same logic as MILIM-Bench src/evaluate.py
results/milim/kolai_nikud_milim_sentences.txt   raw model output, 1,653 lines (CPU run)
results/milim/kolai_nikud_milim_column.tsv      MILIM prediction column
results/milim/scores_kolai_nikud_cpu.txt        scores, all categories
results/milim/milim_all_columns_rescored.txt    13 systems ranked with the same scorer
results/internal_benchmarks_aggregate.json      aggregate figures (public and private sets)
```

## License

Apache-2.0 (code, wrapper and weights). MILIM-Bench itself is MIT (`renikud/MILIM-Bench`) and is not redistributed
here: download `data/gold.tsv` from its page.

## Related

- [`kolai-he/KolAI-STT`](https://huggingface.co/kolai-he/KolAI-STT): Hebrew telephone speech-to-text.
- [`kolai-he/KolAI-Voice`](https://huggingface.co/kolai-he/KolAI-Voice): Hebrew voice style for BlueV3.
- Portal: https://showf68.github.io/
