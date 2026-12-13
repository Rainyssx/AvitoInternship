"""Оценка LLM-разметки: exact-match macro-F1 по вертикалям.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe experiments/05_llm_labeling/evaluate_llm.py [llm_labels.csv]
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.metric import exact_macro_f1


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "llm_labels.csv"
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    records = [{"vertical": r["vertical"], "pred": r["llm_pred"], "true": r["target"]} for r in rows]
    macro, f1s, stats = exact_macro_f1(records)

    print(f"LLM zero-shot на {len(rows)} диалогах:")
    for v in f1s:
        s = stats[v]
        print(f"  {v:10s} F1={f1s[v]:.4f}  P={s['P']} T={s['T']} C={s['C']}")
    print(f"  macro-F1 = {macro:.4f}")

    subs = sum(1 for r in rows if str(r.get("is_substring")).lower() == "true")
    print(f"\nцена найдена дословно в диалоге: {subs}/{len(rows)} (низкое = сигнал галлюцинаций)")

    print("\n=== ошибки ===")
    for r in rows:
        if r["llm_pred"] != r["target"]:
            print(f"  [{r['vertical']}] true={r['target']!r} llm={r['llm_pred']!r}")


if __name__ == "__main__":
    main()
