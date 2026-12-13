"""Эксперимент 2: извлечение цены как span-extraction (token classification).

Модель размечает токены целевой цены в сообщениях покупателя, точный текст
восстанавливается по char-оффсетам (посимвольное совпадение сохраняется).
NONE — если span не найден.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe experiments/02_rubert_span_extraction/train.py \
        --model DeepPavlov/rubert-base-cased --epochs 3
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup

from common.metric import exact_macro_f1
from common.tracking import ExperimentLogger

DATA = ROOT / "data"
MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "DeepPavlov/rubert-base-cased"

SEP = "\n"


def clean(text):
    text = re.sub(r"\\u00a0", " ", text)
    text = re.sub(r"\\u[0-9a-fA-F]{4}", " ", text)
    text = re.sub(r"<[A-Z][^>]*>", " ", text)
    return text


def find_last_span(buyer, target):
    """Последнее вхождение target в сообщениях покупателя (последнее сообщение -> последнее вхождение)."""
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


def decode_span(offs, logits, text, tau=0.5):
    probs = torch.softmax(logits, dim=-1)[:, 1]
    preds = (probs > tau).tolist()
    runs = []
    cur = []
    for i in range(len(preds)):
        if preds[i] and offs[i] != (0, 0):
            if cur:
                prev_end = offs[cur[-1]][1]
                if "\n" in text[prev_end:offs[i][0]]:
                    runs.append(cur)
                    cur = []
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
            self.items.append({
                "ids": ids, "offs": offs, "labels": labels,
                "text": text, "vertical": row["vertical"],
                "chat_id": row["chat_id"], "target": target,
            })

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


def evaluate(model, dataset, device):
    model.eval()
    records = []
    with torch.no_grad():
        for b in dataset:
            ids = torch.tensor([b["ids"]]).to(device)
            mask = torch.tensor([[1] * len(b["ids"])]).to(device)
            logits = model(ids, attention_mask=mask).logits[0]
            records.append({
                "vertical": b["vertical"],
                "pred": decode_span(b["offs"], logits, b["text"]),
                "true": b["target"],
            })
    return exact_macro_f1(records)


def load_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=384)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(args.model, num_labels=2)
    model.to(device)

    train_rows = load_rows(DATA / "train.csv")
    val_rows = load_rows(DATA / "val.csv")
    train_ds = PriceDataset(train_rows, tokenizer, args.max_len)
    val_ds = PriceDataset(val_rows, tokenizer, args.max_len)
    print(f"train examples: {len(train_ds)}, val: {len(val_ds)}")

    logger = ExperimentLogger(
        experiment="span_extraction",
        run_name=args.model.split("/")[-1],
        params={"model": args.model, "epochs": args.epochs, "batch": args.batch,
                "lr": args.lr, "max_len": args.max_len},
        output_dir=MODEL_DIR,
        dataset={"train_examples": len(train_ds), "val_examples": len(val_ds)},
    )

    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * 0.1), total_steps)

    best_macro = 0.0
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        use_amp = device.type == "cuda"
        for ids, mask, labels, _ in loader:
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(ids, attention_mask=mask, labels=labels)
                loss = out.loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += loss.item()
        macro, f1s, _ = evaluate(model, val_ds, device)
        logger.log_epoch(epoch + 1, total_loss / len(loader), macro, f1s)
        print(f"epoch {epoch + 1}: loss={total_loss / len(loader):.4f}  macro-F1={macro:.4f}  {f1s}", flush=True)
        if macro > best_macro:
            best_macro = macro
            logger.set_best(epoch + 1, macro, f1s)
            torch.save(model.state_dict(), MODEL_DIR / "model_price.pt")

    logger.finish()
    print("BEST macro-F1:", best_macro)


if __name__ == "__main__":
    main()
