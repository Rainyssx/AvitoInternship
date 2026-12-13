"""Генерация answer.csv двухстадийной моделью.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe experiments/03_two_stage_candidates/predict.py --mode argmax
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train import DEFAULT_MODEL, WEIGHTS, load_rows, predict_all, select

DATA = ROOT / "data"
OUT = ROOT / "answer.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--mode", default="argmax", choices=["argmax", "max_accepted"])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device).eval()

    rows = load_rows(DATA / "test.csv")
    results = predict_all(model, tokenizer, rows, device, args.max_len)
    with open(OUT, "w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["chat_id", "target_price"])
        for row, (cands, probs) in zip(rows, results):
            writer.writerow([row["chat_id"], select(cands, probs, args.mode)])
    print(f"written {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
