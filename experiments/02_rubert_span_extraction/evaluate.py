"""Оценка обученной span-модели на val.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe experiments/02_rubert_span_extraction/evaluate.py \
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
from common.metric import exact_macro_f1

DATA = ROOT / "data"
WEIGHTS = Path(__file__).resolve().parent / "model_price.pt"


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

    rows = list(csv.DictReader(open(DATA / "val.csv", encoding="utf-8", newline="")))
    ds = PriceDataset(rows, tokenizer, args.max_len)
    records = []
    with torch.no_grad():
        for b in ds:
            ids = torch.tensor([b["ids"]]).to(device)
            mask = torch.tensor([[1] * len(b["ids"])]).to(device)
            logits = model(ids, attention_mask=mask).logits[0]
            records.append({
                "vertical": b["vertical"],
                "pred": decode_span(b["offs"], logits, b["text"]),
                "true": b["target"],
            })
    macro, f1s, stats = exact_macro_f1(records)
    print("=== span model on val ===")
    for v, f in f1s.items():
        s = stats[v]
        print(f"  {v:10s} F1={f:.4f}  P={s['P']} T={s['T']} C={s['C']}")
    print(f"  macro-F1 = {macro:.4f}")


if __name__ == "__main__":
    main()
