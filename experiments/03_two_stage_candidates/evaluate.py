"""Оценка двухстадийной модели на val (режимы argmax и max_accepted).

Запуск из корня проекта:
    .venv\\Scripts\\python.exe experiments/03_two_stage_candidates/evaluate.py
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train import DEFAULT_MODEL, WEIGHTS, evaluate, load_rows

DATA = ROOT / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--max-len", type=int, default=384)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device).eval()

    rows = load_rows(DATA / "val.csv")
    for mode in ("argmax", "max_accepted"):
        macro, f1s, stats = evaluate(model, tokenizer, rows, device, args.max_len, mode)
        print(f"=== mode={mode} ===")
        for v, f in f1s.items():
            s = stats[v]
            print(f"  {v:10s} F1={f:.4f}  P={s['P']} T={s['T']} C={s['C']}")
        print(f"  macro-F1 = {macro:.4f}")


if __name__ == "__main__":
    main()
