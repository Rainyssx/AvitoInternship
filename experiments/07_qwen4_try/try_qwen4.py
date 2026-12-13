"""Пробный запуск Qwen4-35B-A3B (LookAtMyQuant 14.7GB) на Kaggle GPU.

Порядок: проверка GPU/диска -> установка LookAtMyQuant -> загрузка модели -> генерация.
"""
import os
import shutil
import subprocess
import sys

import torch

print("=== GPU ===", flush=True)
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available(), flush=True)
n = torch.cuda.device_count()
print("devices:", n, flush=True)
for i in range(n):
    p = torch.cuda.get_device_properties(i)
    print(i, p.name, round(p.total_memory / 1e9, 1), "GB", flush=True)

print("=== диск ===", flush=True)
for path in ["/root", "/kaggle/working"]:
    if os.path.exists(path):
        u = shutil.disk_usage(path)
        print(path, "free GB:", round(u.free / 1e9, 1), flush=True)

print("=== установка LookAtMyQuant ===", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "git+https://github.com/ShinMegamiBoson/lookatmyquant.git"], check=True)

print("=== загрузка модели (14.7GB в памяти, ~21.7GB на диске) ===", flush=True)
from runtime_cuda import eos_ids, open_model, stream_tokens  # noqa: E402

MODEL = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB"
with open_model(MODEL, device="cuda") as (model, tok):
    print("модель загружена", flush=True)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "What is 17 times 23? Show the steps."}],
        tokenize=False, add_generation_prompt=True)
    ids = tok.encode(prompt, add_special_tokens=False)
    out = list(stream_tokens(model, ids, max_tokens=256, eos_ids=eos_ids(model, tok)))
    print("ANSWER:", tok.decode(out, skip_special_tokens=True), flush=True)
