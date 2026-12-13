"""Стадия 2: cross-encoder-классификатор «подходит ли кандидат покупателю».

Вход: (полный диалог с ролями, цена-кандидат) -> P(это цена, которую покупатель
сам назвал/принял). Обучение на кандидатах из train, оценка на val.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe experiments/03_two_stage_candidates/train.py \
        --model DeepPavlov/rubert-base-cased --epochs 3 --mode argmax
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)
from tqdm.auto import tqdm

import time

from common.metric import exact_macro_f1
from common.tracking import ExperimentLogger
from candidates import candidates_for_payload

DATA = ROOT / "data"
MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "DeepPavlov/rubert-base-cased"
WEIGHTS = MODEL_DIR / "model_two_stage.pt"
THRESHOLD = 0.5


def norm(s):
    return " ".join(s.split())


class CandidateDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len):
        self.items = []
        for row in tqdm(rows, desc="кандидаты", unit="row"):
            target = row.get("target")
            _, cands, dialog = candidates_for_payload(row["payload"])
            if not cands:
                continue
            tgt = norm(target) if target and target != "NONE" else None
            for c in cands:
                label = 1 if (tgt is not None and norm(c["text"]) == tgt) else 0
                enc = tokenizer(dialog, c["text"], truncation="only_first",
                                max_length=max_len, padding=False)
                self.items.append({
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "labels": label,
                })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def load_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def predict_all(model, tokenizer, rows, device, max_len, batch_size=128):
    """Батчевый прогон: [(cands, probs), ...] для набора строк."""
    model.eval()
    row_cands = []
    pair_row, pair_dialog, pair_text = [], [], []
    for ri, row in enumerate(rows):
        _, cands, dialog = candidates_for_payload(row["payload"])
        row_cands.append(cands)
        for c in cands:
            pair_row.append(ri)
            pair_dialog.append(dialog)
            pair_text.append(c["text"])
    probs_by_row = [[] for _ in rows]
    with torch.no_grad():
        for start in range(0, len(pair_row), batch_size):
            enc = tokenizer(pair_dialog[start:start + batch_size],
                            pair_text[start:start + batch_size],
                            truncation="only_first", max_length=max_len, padding=True,
                            return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=(device.type == "cuda")):
                logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[:, 1].tolist()
            for ri, p in zip(pair_row[start:start + batch_size], probs):
                probs_by_row[ri].append(p)
    return [(row_cands[i], probs_by_row[i]) for i in range(len(rows))]


def select(cands, probs, mode, threshold=THRESHOLD):
    """Режимы выбора ответа из кандидатов."""
    if not cands:
        return "NONE"
    if mode == "argmax":
        best = max(range(len(cands)), key=lambda i: probs[i])
        return cands[best]["text"] if probs[best] >= threshold else "NONE"
    # max_accepted: среди «принятых» — максимальная по числовому значению
    accepted = [c for c, p in zip(cands, probs) if p >= threshold]
    if not accepted:
        return "NONE"
    return max(accepted, key=lambda c: c["value"] if c["value"] is not None else float("-inf"))["text"]


def evaluate(model, tokenizer, rows, device, max_len, mode):
    results = predict_all(model, tokenizer, rows, device, max_len)
    records = [
        {"vertical": row["vertical"], "pred": select(cands, probs, mode), "true": row["target"]}
        for row, (cands, probs) in zip(rows, results)
    ]
    return exact_macro_f1(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--mode", default="argmax", choices=["argmax", "max_accepted"])
    ap.add_argument("--limit", type=int, default=None, help="ограничить число train-строк (для smoke-теста)")
    ap.add_argument("--workers", type=int, default=4, help="число процессов DataLoader")
    ap.add_argument("--resume", action="store_true", help="продолжить с сохранённых весов model_two_stage.pt")
    ap.add_argument("--start-epoch", type=int, default=1, help="с какой эпохи продолжить (1-based)")
    args = ap.parse_args()

    device = torch.device("cuda")
    print("device:", device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    model.to(device)

    best_macro = 0.0
    if args.resume and WEIGHTS.exists():
        model.load_state_dict(torch.load(WEIGHTS, map_location=device))
        print(f"[resume] загружены веса: {WEIGHTS}")
        rj = MODEL_DIR / "result.json"
        if rj.exists():
            try:
                prev = json.loads(rj.read_text(encoding="utf-8"))
                if prev.get("best"):
                    best_macro = prev["best"]["macro_f1"]
                elif prev.get("history"):
                    best_macro = prev["history"][-1]["macro_f1"]
                if best_macro:
                    print(f"[resume] best macro-F1 прошлого запуска: {best_macro:.4f}")
            except Exception:  # noqa: BLE001
                pass

    train_rows = load_rows(DATA / "train.csv")
    val_rows = load_rows(DATA / "val.csv")
    if args.limit:
        train_rows = train_rows[:args.limit]
    train_ds = CandidateDataset(train_rows, tokenizer, args.max_len)
    print(f"candidate examples: {len(train_ds)}")

    logger = ExperimentLogger(
        experiment="two_stage",
        run_name=f"{args.model.split('/')[-1]}_{args.mode}",
        params={"model": args.model, "epochs": args.epochs, "batch": args.batch,
                "lr": args.lr, "max_len": args.max_len, "mode": args.mode,
                "threshold": THRESHOLD},
        output_dir=MODEL_DIR,
        dataset={"train_examples": len(train_ds), "val_rows": len(val_rows)},
    )

    loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        collate_fn=DataCollatorWithPadding(tokenizer),
        num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    remaining_epochs = max(1, args.epochs - (args.start_epoch - 1))
    total_steps = len(loader) * remaining_epochs
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * 0.1), total_steps)

    for epoch in range(args.start_epoch - 1, args.epochs):
        model.train()
        total_loss = 0.0
        use_amp = device.type == "cuda"
        epoch_start = time.time()
        for batch in tqdm(loader, desc=f"эпоха {epoch + 1}/{args.epochs}", leave=False):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(**batch)
                loss = out.loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += loss.item()
        macro, f1s, _ = evaluate(model, tokenizer, val_rows, device, args.max_len, args.mode)
        logger.log_epoch(epoch + 1, total_loss / len(loader), macro, f1s)
        print(f"epoch {epoch + 1}: loss={total_loss / len(loader):.4f}  macro-F1={macro:.4f}  "
              f"({time.time() - epoch_start:.0f}с)  {f1s}", flush=True)
        if macro > best_macro:
            best_macro = macro
            logger.set_best(epoch + 1, macro, f1s)
            torch.save(model.state_dict(), WEIGHTS)

    logger.finish()
    print("BEST macro-F1:", best_macro)


if __name__ == "__main__":
    main()
