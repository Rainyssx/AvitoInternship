# 02 · Span-extraction (ruBERT-base-cased)

ML-модель извлечения цены как **span-extraction** (бинарная токен-классификация):

- вход — сообщения покупателя (`side=false`), склеенные через `\n`, после очистки;
- разметка — `1` для токенов внутри эталонного спана, `0` иначе (`NONE` → все нули);
- модель — `DeepPavlov/rubert-base-cased`, голова токен-классификации (2 класса);
- декодирование — softmax-вероятность «цена» > 0.5, затем **лучший связный прогон**
  токенов; по char-оффсетам вырезается исходная строка (посимвольное совпадение).

Файлы:
- `train.py` — обучение, сохраняет `model_price.pt` рядом с собой;
- `predict.py` — генерация `answer.csv` для test;
- `evaluate.py` — оценка на val;
- `model_price.pt` — веса (генерируются обучением).

Запуск из корня проекта:
```powershell
.venv\Scripts\python.exe experiments/02_rubert_span_extraction/train.py --model DeepPavlov/rubert-base-cased --epochs 3 --max-len 256
.venv\Scripts\python.exe experiments/02_rubert_span_extraction/evaluate.py
.venv\Scripts\python.exe experiments/02_rubert_span_extraction/predict.py
```

Результат на val: **macro-F1 ≈ 0.836** (Goods 0.913, Transport 0.922, Realty 0.833, Services 0.674).
