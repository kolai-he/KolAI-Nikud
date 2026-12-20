"""Minimal KolAI-Nikud example: unvocalized Hebrew text -> IPA with lexical stress.

    pip install onnxruntime huggingface_hub numpy      # or onnxruntime-gpu
    python example.py
"""
from huggingface_hub import hf_hub_download

from renikud_onnx import G2P

# FP16 (~619 MB, recommended, GPU or CPU). INT8 (~312 MB, CPU, slightly less accurate):
# "kolai-nikud-v10c-int8.onnx"
path = hf_hub_download("kolai-he/KolAI-Nikud", "kolai-nikud-v10c-fp16.onnx")
g2p = G2P(path)

for text in [
    "הלכתי לספר וקראתי ספר חדש ומרתק בזמן שחיכיתי.",
    "הספרייה העירונית פתוחה מחר בין השעות שמונה לשתיים.",
]:
    print(text)
    print(g2p.phonemize(text))
