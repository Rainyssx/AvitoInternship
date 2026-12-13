"""Эксперимент 1: rule-based извлечение цены (базлайн).

Запуск из корня проекта:
    .venv\\Scripts\\python.exe experiments/01_rules_baseline/run.py

Печатает macro-F1 на val и пишет answer.csv для test в корень проекта.
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.metric import exact_macro_f1
from extractor import extract_target

DATA = ROOT / "data"
OUT = ROOT / "answer.csv"


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def validate():
    rows = read_rows(DATA / "val.csv")
    records = [
        {"vertical": r["vertical"], "pred": extract_target(r["payload"]), "true": r["target"]}
        for r in rows
    ]
    macro, f1s, stats = exact_macro_f1(records)
    print("=== rules baseline on val ===")
    for v, f in f1s.items():
        s = stats[v]
        print(f"  {v:10s} F1={f:.4f}  P={s['P']} T={s['T']} C={s['C']}")
    print(f"  macro-F1 = {macro:.4f}")
    return macro


def predict():
    rows = read_rows(DATA / "test.csv")
    with open(OUT, "w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["chat_id", "target_price"])
        for r in rows:
            writer.writerow([r["chat_id"], extract_target(r["payload"])])
    print(f"written {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    validate()
    predict()
