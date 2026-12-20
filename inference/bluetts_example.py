"""Use KolAI-Nikud as the Hebrew G2P of BlueTTS (https://github.com/maxmelichov/BlueTTS), ONNX runtime.

KolAI-Nikud has the same 4-input ONNX graph as RenikudPlus (input_ids, attention_mask, speaker,
target_speaker), so BlueTTS loads it with its own `renikud_onnx.G2P`; nothing else changes.

Run from a BlueTTS checkout (after `uv sync` and downloading the BlueV3 bundle as in its README).
"""
import soundfile as sf
from huggingface_hub import hf_hub_download

from blue_onnx import BlueTTS

nikud = hf_hub_download("kolai-he/KolAI-Nikud", "kolai-nikud-v10c-fp16.onnx")

tts = BlueTTS(
    onnx_dir="bluev3_onnx/onnx",
    style_json="voices/noa.json",
    renikud_path=nikud,  # instead of the bundle's frontend/renikud/model.onnx (RenikudPlus)
)
samples, sr = tts.synthesize("הלכתי לספר וקראתי ספר חדש ומרתק בזמן שחיכיתי.", lang="he")
sf.write("kolai_nikud_bluetts.wav", samples, sr)
