"""Обучение span-модели (ruRoberta-large) на Kaggle + предсказание answer.csv.

Порядок: проверка данных и модели -> загрузка -> обучение -> eval на val -> predict на test.
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup
from tqdm.auto import tqdm

DEFAULT_MODEL = "s-nlp/ruRoberta-large-RuCoLa-v1"
SEP = "\n"


def clean(text):
    text = re.sub(r"\\u00a0", " ", text)
    text = re.sub(r"\\u[0-9a-fA-F]{4}", " ", text)
    text = re.sub(r"<[A-Z][^>]*>", " ", text)
    return text


def _here():
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


def find_input(name, path_arg=None):
    candidates = []
    if path_arg:
        candidates.append(Path(path_arg))
    candidates.append(_here() / name)
    candidates.append(Path(f"/kaggle/input/avito-internship-data/{name}"))
    candidates.append(Path(name))
    for c in candidates:
        if c.exists():
            return c
    base = Path("/kaggle/input")
    if base.exists():
        found = list(base.rglob(name))
        if found:
            return found[0]
    raise FileNotFoundError(f"{name} не найден")


def find_model(arg):
    if arg and Path(arg).exists():
        return arg
    base = Path("/kaggle/input")
    if base.exists():
        for p in base.rglob("config.json"):
            s = str(p).lower()
            if "ruroberta" in s:
                return str(p.parent)
    return arg


def find_last_span(buyer, target):
    for i in range(len(buyer) - 1, -1, -1):
        idx = buyer[i].rfind(target)
        if idx != -1:
            base = sum(len(b) + len(SEP) for b in buyer[:i])
            return base + idx, base + idx + len(target)
    return None


def encode(tokenizer, text, t_start, t_end, max_len):
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    max_content = max_len - 2
    if len(ids) > max_content:
        ids = ids[-max_content:]
        offs = offs[-max_content:]
    ids = [tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id]
    offs = [(0, 0)] + offs + [(0, 0)]
    labels = []
    has_span = t_start is not None and t_end > t_start
    for (s, e) in offs:
        if s == 0 and e == 0:
            labels.append(-100)
        elif has_span and e > t_start and s < t_end:
            labels.append(1)
        else:
            labels.append(0)
    return ids, offs, labels


def decode_span(offs, logits, text):
    probs = torch.softmax(logits, dim=-1)[:, 1]
    preds = (probs > 0.5).tolist()
    runs, cur = [], []
    for i in range(len(preds)):
        if preds[i] and offs[i] != (0, 0):
            cur.append(i)
        else:
            if cur:
                runs.append(cur)
                cur = []
    if cur:
        runs.append(cur)
    if not runs:
        return "NONE"
    best = max(runs, key=lambda r: sum(probs[i] for i in r))
    s = offs[best[0]][0]
    e = offs[best[-1]][1]
    return text[s:e].strip()


class PriceDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len):
        self.items = []
        for row in rows:
            msgs = json.loads(row["payload"])
            buyer = [clean(m["text"]) for m in msgs if not m["side"]]
            text = SEP.join(buyer) if buyer else ""
            target = row.get("target")
            span = find_last_span(buyer, target) if (buyer and target and target != "NONE") else None
            ids, offs, labels = encode(tokenizer, text, span[0] if span else None,
                                       span[1] if span else None, max_len)
            self.items.append({"ids": ids, "offs": offs, "labels": labels, "text": text,
                               "vertical": row["vertical"], "chat_id": row["chat_id"],
                               "target": target})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    maxlen = max(len(b["ids"]) for b in batch)
    ids = torch.zeros(len(batch), maxlen, dtype=torch.long)
    mask = torch.zeros(len(batch), maxlen, dtype=torch.long)
    labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["ids"])
        ids[i, :L] = torch.tensor(b["ids"])
        mask[i, :L] = 1
        labels[i, :L] = torch.tensor(b["labels"])
    return ids, mask, labels, batch


def exact_macro_f1(records):
    stat = defaultdict(lambda: {"P": 0, "T": 0, "C": 0})
    for r in records:
        s = stat[r["vertical"]]
        if r["pred"] != "NONE":
            s["P"] += 1
        if r["true"] != "NONE":
            s["T"] += 1
        if r["true"] != "NONE" and r["pred"] == r["true"]:
            s["C"] += 1
    f1s = {v: (2 * s["C"] / (s["P"] + s["T"])) if (s["P"] + s["T"]) else 0.0 for v, s in stat.items()}
    macro = sum(f1s.values()) / len(f1s)
    return macro, f1s, dict(stat)


class Logger:
    def __init__(self, out_dir, params, dataset):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.result = {"params": params, "dataset": dataset, "history": [], "best": None}
        self.write()

    def write(self):
        (self.out / "result.json").write_text(json.dumps(self.result, ensure_ascii=False, indent=2),
                                              encoding="utf-8")

    def log_epoch(self, epoch, loss, macro, f1s):
        self.result["history"].append({"epoch": epoch, "loss": loss, "macro_f1": macro, "f1": f1s})
        self.write()

    def set_best(self, epoch, macro, f1s):
        self.result["best"] = {"epoch": epoch, "macro_f1": macro, "f1": f1s}
        self.write()


def evaluate(model, dataset, device):
    model.eval()
    records = []
    with torch.no_grad():
        for b in tqdm(dataset, desc="eval", leave=False):
            ids = torch.tensor([b["ids"]]).to(device)
            mask = torch.tensor([[1] * len(b["ids"])]).to(device)
            logits = model(ids, attention_mask=mask).logits[0]
            records.append({"vertical": b["vertical"],
                            "pred": decode_span(b["offs"], logits, b["text"]),
                            "true": b["target"]})
    return exact_macro_f1(records), records


def predict(model, dataset, device):
    model.eval()
    rows = []
    with torch.no_grad():
        for b in tqdm(dataset, desc="predict", leave=False):
            ids = torch.tensor([b["ids"]]).to(device)
            mask = torch.tensor([[1] * len(b["ids"])]).to(device)
            logits = model(ids, attention_mask=mask).logits[0]
            rows.append({"chat_id": b["chat_id"], "target_price": decode_span(b["offs"], logits, b["text"])})
    return rows


def load_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--out-dir", default="/kaggle/working")
    args, _ = ap.parse_known_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- ПРОВЕРКИ ДО ЗАГРУЗКИ МОДЕЛИ ---
    print("=== проверка данных и модели ===", flush=True)
    train_path = find_input("train.csv")
    val_path = find_input("val.csv")
    test_path = find_input("test.csv")
    train_rows = load_rows(train_path)
    val_rows = load_rows(val_path)
    test_rows = load_rows(test_path)
    print(f"train: {train_path} | {len(train_rows)}", flush=True)
    print(f"val:   {val_path} | {len(val_rows)}", flush=True)
    print(f"test:  {test_path} | {len(test_rows)}", flush=True)

    model_name = find_model(args.model)
    print("model:", model_name, flush=True)
    print("=== проверки пройдены, загружаю модель ===", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=2)
    model.gradient_checkpointing_enable()
    model.to(device)

    train_ds = PriceDataset(train_rows, tokenizer, args.max_len)
    val_ds = PriceDataset(val_rows, tokenizer, args.max_len)
    test_ds = PriceDataset(test_rows, tokenizer, args.max_len)
    print(f"train examples: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}", flush=True)

    logger = Logger(out_dir, {"model": model_name, "epochs": args.epochs, "batch": args.batch,
                              "lr": args.lr, "max_len": args.max_len},
                    {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)})

    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * 0.1), total_steps)

    best_macro = 0.0
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        use_amp = device.type == "cuda"
        opt.zero_grad()
        for step, (ids, mask, labels, _) in enumerate(tqdm(loader, desc=f"эпоха {epoch + 1}/{args.epochs}", leave=False)):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(ids, attention_mask=mask, labels=labels)
                loss = out.loss / args.grad_accum
            loss.backward()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            total_loss += loss.item() * args.grad_accum
        (macro, f1s, _), _ = evaluate(model, val_ds, device)
        logger.log_epoch(epoch + 1, total_loss / len(loader), macro, f1s)
        print(f"epoch {epoch + 1}: loss={total_loss / len(loader):.4f}  macro-F1={macro:.4f}  {f1s}", flush=True)
        if macro > best_macro:
            best_macro = macro
            logger.set_best(epoch + 1, macro, f1s)
            torch.save(model.state_dict(), out_dir / "model_price.pt")

    print("BEST macro-F1:", best_macro, flush=True)

    # --- ПРЕДСКАЗАНИЕ НА TEST ---
    print("=== predict on test ===", flush=True)
    test_preds = predict(model, test_ds, device)
    ans_path = out_dir / "answer.csv"
    with open(ans_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["chat_id", "target_price"])
        w.writeheader()
        w.writerows(test_preds)
    print(f"written {len(test_preds)} rows to {ans_path}", flush=True)


if __name__ == "__main__":
    main()
