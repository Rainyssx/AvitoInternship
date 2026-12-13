"""Разметка диалогов LLM (zero-shot): извлечение максимальной цены покупателя.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe experiments/05_llm_labeling/label_llm.py \
        --model Qwen/Qwen2.5-1.5B-Instruct --split train --per-vertical 10

Пишет llm_labels.csv: chat_id, vertical, target, llm_pred, is_substring, raw.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm.auto import tqdm

from common.prices import clean

DATA = ROOT / "data"
OUT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM = (
    "Ты извлекаешь из переписки на Авито максимальную цену, которую покупатель "
    "готов заплатить — названную им самим или принятую от продавца. "
    "Верни только цену дословно или NONE. Ничего больше."
)

PROMPT = """Правила:
- нужна цена, которую покупатель САМ предложил или ЯВНО принял;
- если покупатель предложил свою цену — берём её (из нескольких — самую высокую);
- если покупатель согласился на цену продавца («да», «беру», «договорились», «устраивает») — это его приемлемая цена, берём её дословно;
- если покупатель только спросил «сколько?» и сам цену не назвал и не принял — NONE;
- если покупатель отверг цену продавца («дорого», «не готов») — цену продавца не берём;
- для диапазона — верхнюю границу;
- скидка, доставка, доплата при обмене — не цена покупки;
- верни цену ДОСЛОВНО как в сообщении (регистр, пробелы, валюта), без «за», «до», «максимум» и без «?»;
- если подходящей цены нет — NONE.

Диалог:
{dialog}

Ответ (только цена или NONE):"""


def dialog_text(msgs, max_chars=4000):
    parts = []
    for m in msgs:
        tag = "S" if m["side"] else "B"
        parts.append(f"{tag}: {clean(m['text'])}")
    return "\n".join(parts)[-max_chars:]


def parse_answer(text):
    s = text.strip()
    if not s:
        return "NONE"
    line = s.splitlines()[0].strip().strip('"').strip("'").strip()
    return "NONE" if line.upper() == "NONE" else line


def balanced_subset(rows, per_vertical):
    by_v = defaultdict(list)
    for r in rows:
        by_v[r["vertical"]].append(r)
    out = []
    for v in ("Goods", "Transport", "Realty", "Services"):
        out.extend(by_v[v][:per_vertical])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--per-vertical", type=int, default=10)
    ap.add_argument("--load-4bit", action="store_true", help="4-bit квантование (bitsandbytes)")
    ap.add_argument("--load-8bit", action="store_true", help="8-bit квантование (bitsandbytes)")
    ap.add_argument("--out", default=str(OUT_DIR / "llm_labels.csv"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tok = AutoTokenizer.from_pretrained(args.model)
    if args.load_4bit or args.load_8bit:
        from transformers import BitsAndBytesConfig
        if args.load_4bit:
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_compute_dtype=torch.float16,
                                     bnb_4bit_use_double_quant=True)
        else:
            bnb = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb,
                                                     device_map="auto")
    else:
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.eval()

    with open(DATA / f"{args.split}.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    rows = balanced_subset(rows, args.per_vertical)
    print(f"диалогов к разметке: {len(rows)}")

    results = []
    for row in tqdm(rows, desc="LLM", unit="dlg"):
        msgs = json.loads(row["payload"])
        dialog = dialog_text(msgs)
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": PROMPT.format(dialog=dialog)}]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=32, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        answer = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = parse_answer(answer)
        is_sub = (pred != "NONE" and pred.lower() in dialog.lower())
        results.append({"chat_id": row["chat_id"], "vertical": row["vertical"],
                        "target": row["target"], "llm_pred": pred,
                        "is_substring": is_sub, "raw": answer.strip().replace("\n", " ")[:200]})

    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["chat_id", "vertical", "target", "llm_pred",
                                          "is_substring", "raw"])
        w.writeheader()
        w.writerows(results)
    print(f"written {len(results)} rows to {args.out}")


if __name__ == "__main__":
    main()
