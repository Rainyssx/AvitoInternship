"""Генерация answer.csv обученной span-моделью.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe experiments/02_rubert_span_extraction/predict.py \
        --model DeepPavlov/rubert-base-cased
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from train import PriceDataset, decode_span, DEFAULT_MODEL

DATA = ROOT / "data"
OUT = ROOT / "answer.csv"
WEIGHTS = Path(__file__).resolve().parent / "model_price.pt"

# Пороги, подобранные на val по вертикалям
TAU = {"Goods": 0.40, "Transport": 0.50, "Realty": 0.60, "Services": 0.75}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--max-len", type=int, default=256)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(args.model, num_labels=2)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device).eval()

    rows = list(csv.DictReader(open(DATA / "test.csv", encoding="utf-8", newline="")))
    ds = PriceDataset(rows, tokenizer, args.max_len)
    with open(OUT, "w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["chat_id", "target_price"])
        with torch.no_grad():
            for b in ds:
                ids = torch.tensor([b["ids"]]).to(device)
                mask = torch.tensor([[1] * len(b["ids"])]).to(device)
                logits = model(ids, attention_mask=mask).logits[0]
                tau = TAU.get(b["vertical"], 0.5)
                writer.writerow([b["chat_id"], decode_span(b["offs"], logits, b["text"], tau)])
    print(f"written {len(ds)} rows to {OUT}")


if __name__ == "__main__":
    main()
