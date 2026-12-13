"""Метрика задачи: точное посимвольное совпадение, macro-F1 по 4 вертикалям.

Правила из Задание.txt:
- P — число диалогов, где решение вернуло цену (не NONE);
- T — число диалогов с ценой в эталоне (не NONE);
- C — число диалогов, где решение вернуло цену и её текст посимвольно совпал;
- F1 = 2*C/(P+T); если цена с обеих сторон NONE — счётчики не меняются.
"""
from collections import defaultdict

VERTICALS = ["Goods", "Transport", "Realty", "Services"]


def exact_macro_f1(records):
    """records: iterable of dicts with 'vertical', 'pred', 'true'."""
    stats = defaultdict(lambda: {"P": 0, "T": 0, "C": 0})
    for r in records:
        v = r["vertical"]
        t = r["true"]
        p = r["pred"]
        if p != "NONE":
            stats[v]["P"] += 1
        if t != "NONE":
            stats[v]["T"] += 1
        if p != "NONE" and p == t:
            stats[v]["C"] += 1

    f1s = {}
    for v in VERTICALS:
        s = stats[v]
        denom = s["P"] + s["T"]
        f1s[v] = (2 * s["C"] / denom) if denom else 0.0

    macro = sum(f1s.values()) / len(f1s) if f1s else 0.0
    return macro, f1s, stats
