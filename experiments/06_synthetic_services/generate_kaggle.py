"""Генерация синтетических Services-диалогов на Kaggle.

Порядок: проверка данных и модели -> загрузка модели -> генерация -> проверка меток.
"""
import argparse
import csv
import json
import re
import uuid
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from tqdm.auto import tqdm

DEFAULT_MODEL = "Qwen/Qwen2.5-14B-Instruct"

SYSTEM = (
    "Ты создаёшь реалистичные диалоги на Авито на русском языке: живо, коротко, "
    "без канцелярита. Строго соблюдай формат и цену."
)

PROMPT = """Ниже реальный диалог на Авито (услуги). Покупатель назвал цену: {price}.

Перепиши диалог по-другому (другие формулировки, другой порядок реплик), НО:
- сохрани ту же цену покупателя ДОСЛОВНО: {price};
- цена должна быть в реплике покупателя или покупатель должен явно согласиться на неё;
- верни ТОЛЬКО диалог строками «B: ...» (покупатель) и «S: ...» (продавец), 3–8 реплик.

Реальный диалог:
{dialog}

Новый диалог:"""


def _here():
    try:
        return Path(__file__).resolve().parent
    except NameError:  # Jupyter
        return Path.cwd()


def find_data(path_arg):
    candidates = []
    if path_arg:
        candidates.append(Path(path_arg))
    candidates.append(_here() / "seeds.csv")
    candidates.append(Path("/kaggle/input/avito-services-seeds/seeds.csv"))
    candidates.append(Path("/kaggle/input/avito-services-seeds/dataset/seeds.csv"))
    candidates.append(Path("seeds.csv"))
    for c in candidates:
        if c.exists():
            return c
    base = Path("/kaggle/input")
    if base.exists():
        try:
            print("/kaggle/input:", [p.name for p in base.iterdir()], flush=True)
        except Exception as e:  # noqa: BLE001
            print("listdir err:", e, flush=True)
        found = list(base.rglob("seeds.csv"))
        print("найдено seeds.csv:", [str(p) for p in found[:10]], flush=True)
        if found:
            return found[0]
    raise FileNotFoundError(f"seeds.csv не найден; проверено: {candidates}")


def find_model(arg):
    if arg and Path(arg).exists():
        return arg
    base = Path("/kaggle/input")
    if base.exists():
        for p in [
            "/kaggle/input/qwen2.5/transformers/14b-instruct/1",
            "/kaggle/input/qwen2.5/transformers/14b-instruct",
        ]:
            if Path(p).exists():
                return p
        found = [str(cfg.parent) for cfg in base.rglob("config.json")]
        print("config.json в /kaggle/input:", found[:10], flush=True)
        for p in found:
            s = p.lower()
            if "14b" in s and "instruct" in s and "awq" not in s and "gptq" not in s:
                return p
        if found:
            return found[0]
    return arg


def dialog_text(msgs, max_chars=3000):
    parts = []
    for m in msgs:
        tag = "S" if m["side"] else "B"
        parts.append(f"{tag}: {m['text']}")
    return "\n".join(parts)[-max_chars:]


def parse_dialog(text):
    msgs = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^([BS])\s*[:：]\s*(.+)$", line)
        if m:
            msgs.append({"side": m.group(1) == "S", "text": m.group(2).strip()})
    return msgs


FIELDS = ["chat_id", "vertical", "payload", "target", "price_ok", "price_in_buyer", "seed_chat_id"]


def save_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default=None)
    ap.add_argument("--per-seed", type=int, default=2)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default="/kaggle/working/synthetic_services.csv")
    args, _ = ap.parse_known_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # --- ПРОВЕРКИ ДО ЗАГРУЗКИ МОДЕЛИ ---
    print("=== проверка данных и модели (до загрузки) ===", flush=True)
    try:
        data_path = find_data(args.data)
    except FileNotFoundError as e:
        print("ОШИБКА данных:", e, flush=True)
        return
    with open(data_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    print("data:", data_path, "| сидов:", len(rows), flush=True)
    if not rows:
        print("ОШИБКА: сидов нет", flush=True)
        return
    rows = [r for r in rows if r.get("target") and r["target"] != "NONE"]
    print("положительных сидов:", len(rows), flush=True)
    if args.limit:
        rows = rows[:args.limit]
    print("диалогов к генерации:", len(rows) * args.per_seed, flush=True)

    model_name = find_model(args.model)
    print("model:", model_name, flush=True)
    print("=== проверки пройдены, загружаю модель ===", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb,
                                                 device_map="auto")
    model.eval()
    print("модель загружена, начинаю генерацию", flush=True)

    out_rows = []
    tasks = [(r, k) for r in rows for k in range(args.per_seed)]
    pbar = tqdm(tasks, desc="генерация", unit="dlg")
    for seed, k in pbar:
        price = seed["target"]
        msgs = json.loads(seed["payload"])
        dialog = dialog_text(msgs)
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": PROMPT.format(price=price, dialog=dialog)}]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=320, do_sample=True,
                                 temperature=0.9, top_p=0.95,
                                 pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        new_msgs = parse_dialog(gen)
        if len(new_msgs) < 2:
            pbar.set_postfix_str("skip: пусто")
            continue
        text = " ".join(m["text"] for m in new_msgs)
        price_ok = price.lower() in text.lower()
        price_in_buyer = any(price.lower() in m["text"].lower() for m in new_msgs if not m["side"])
        pbar.set_postfix_str(f"price_ok={price_ok}")
        out_rows.append({
            "chat_id": f"synth_{uuid.uuid4().hex[:12]}",
            "vertical": "Services",
            "payload": json.dumps(new_msgs, ensure_ascii=False),
            "target": price,
            "price_ok": price_ok,
            "price_in_buyer": price_in_buyer,
            "seed_chat_id": seed["chat_id"],
        })
        if len(out_rows) % 25 == 0:
            save_csv(out_path, out_rows)
            print(f"[checkpoint] {len(out_rows)} строк -> {out_path}", flush=True)

    save_csv(out_path, out_rows)
    ok = sum(1 for r in out_rows if r["price_ok"])
    print(f"written {len(out_rows)} rows to {out_path}; price_ok={ok}/{len(out_rows)}", flush=True)


if __name__ == "__main__":
    main()
