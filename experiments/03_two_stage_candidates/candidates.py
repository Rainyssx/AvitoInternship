"""Стадия 1 двухстадийной схемы: извлечение ценовых кандидатов из диалога.

Кандидат — ценовой спан (строка) в любом сообщении диалога (покупатель/продавец).
К каждому кандидату прилагается числовая нормализация (value) для сравнения цен.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.prices import clean, is_money_span, iter_price_spans, to_number


def dialog_text(msgs):
    """Полный диалог с ролевыми маркерами: B — покупатель, S — продавец."""
    parts = []
    for m in msgs:
        tag = "S" if m["side"] else "B"
        parts.append(f"{tag}: {clean(m['text'])}")
    return " | ".join(parts)


def extract_candidates(msgs):
    """[{msg_idx, side, text, value}] по всем ценовым спанам диалога."""
    out = []
    for i, m in enumerate(msgs):
        text = clean(m["text"])
        for span, has_suffix, s, e in iter_price_spans(text):
            if is_money_span(text, s, e, has_suffix):
                out.append({
                    "msg_idx": i,
                    "side": bool(m["side"]),
                    "text": span.strip(),
                    "value": to_number(span),
                })
    return out


def candidates_for_payload(payload):
    """(msgs, candidates, dialog_text) для payload-строки."""
    msgs = json.loads(payload)
    return msgs, extract_candidates(msgs), dialog_text(msgs)
