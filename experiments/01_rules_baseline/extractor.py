"""Rule-based извлечение целевой цены из диалога (базлайн).

Целевая цена — последнее «ценовое» число в сообщениях покупателя (side=False);
редкий fallback на продавца — только при явном вопросе о последней/крайней цене.
"""
import json
import re

from common.prices import clean, is_money_span, iter_price_spans

FINAL_PRICE_Q = re.compile(
    r"последн\w+\s*цен\w*|крайн\w+\s*цен\w*|окончательн\w+\s*цен\w*|финальн\w+\s*цен\w*",
    re.IGNORECASE,
)


def _buyer_price(msgs):
    best = None
    for m in msgs:
        if m["side"]:
            continue
        text = clean(m["text"])
        for span, has_suffix, start, end in iter_price_spans(text):
            if is_money_span(text, start, end, has_suffix):
                best = span.strip()
    return best


def _seller_price_if_asked(msgs):
    buyer_asked = any(not m["side"] and FINAL_PRICE_Q.search(m["text"]) for m in msgs)
    if not buyer_asked:
        return None
    best = None
    for m in msgs:
        if not m["side"]:
            continue
        text = clean(m["text"])
        for span, has_suffix, start, end in iter_price_spans(text):
            if is_money_span(text, start, end, has_suffix):
                best = span.strip()
    return best


def extract_target(payload):
    msgs = json.loads(payload)
    p = _buyer_price(msgs)
    if p is not None:
        return p
    s = _seller_price_if_asked(msgs)
    return s if s is not None else "NONE"
