"""Kaggle-версия разметки 500 диалогов LLM (модель грузится на GPU Kaggle T4).

Порядок: сначала проверка данных и модели, затем загрузка модели, затем разметка.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from tqdm.auto import tqdm

DEFAULT_MODEL = "Qwen/Qwen2.5-14B-Instruct"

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


def clean(text):
    text = re.sub(r"\\u00a0", " ", text)
    text = re.sub(r"\\u[0-9a-fA-F]{4}", " ", text)
    text = re.sub(r"<[A-Z][^>]*>", " ", text)
    return text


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


def _here():
    try:
        return Path(__file__).resolve().parent
    except NameError:  # Jupyter
        return Path.cwd()


def find_data(path_arg):
    candidates = []
    if path_arg:
        candidates.append(Path(path_arg))
    candidates.append(_here() / "train_500.csv")
    candidates.append(Path("/kaggle/input/avito-train-500/train_500.csv"))
    candidates.append(Path("train_500.csv"))
    for c in candidates:
        if c.exists():
            return c
    base = Path("/kaggle/input")
    if base.exists():
        try:
            top = [p.name for p in base.iterdir()]
        except Exception as e:  # noqa: BLE001
            top = [f"err: {e}"]
        print("/kaggle/input:", top, flush=True)
        found = list(base.rglob("train_500.csv")) or list(base.rglob("*.csv"))
        print("найдено csv:", [str(p) for p in found[:10]], flush=True)
        if found:
            return found[0]
    raise FileNotFoundError(f"train_500.csv не найден; проверено: {candidates}")


def find_model(arg):
    if arg and Path(arg).exists():
        return arg
    base = Path("/kaggle/input")
    if base.exists():
        for p in [
            "/kaggle/input/qwen2.5/transformers/14b-instruct/1",
            "/kaggle/input/qwen2.5/transformers/14b-instruct",
            "/kaggle/input/qwen-lm/qwen2.5/transformers/14b-instruct/1",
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="/kaggle/working/llm_labels_500.csv")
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
    print("data:", data_path, "| строк:", len(rows), flush=True)
    if not rows:
        print("ОШИБКА: данных нет", flush=True)
        return

    model_name = find_model(args.model)
    print("model:", model_name, flush=True)
    model_on_disk = Path(model_name).exists()
    if not model_on_disk:
        print("ВНИМАНИЕ: модель не примонтирована, будет попытка скачать с HF (нужен интернет)", flush=True)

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
    print("модель загружена, начинаю разметку", flush=True)

    results = []
    pbar = tqdm(rows, desc="разметка", unit="dlg")
    for row in pbar:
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
        pbar.set_postfix_str(f"pred={pred[:20]}")

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["chat_id", "vertical", "target", "llm_pred",
                                          "is_substring", "raw"])
        w.writeheader()
        w.writerows(results)
    print(f"written {len(results)} rows to {out_path}")


if __name__ == "__main__":
    main()
