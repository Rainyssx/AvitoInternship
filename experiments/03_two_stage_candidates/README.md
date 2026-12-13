# 03 · Двухстадийная схема: кандидаты → классификатор

Альтернатива однопроходной span-модели (02). Идея — развести две подзадачи:

1. **Стадия 1 (`candidates.py`)** — регулярки/эвристики из `common/prices.py`
   находят **все** ценовые спаны в диалоге (покупатель + продавец) и считают
   числовое значение каждого (`to_number`).
2. **Стадия 2 (`train.py`)** — cross-encoder на `ruBERT-base-cased` получает
   пару `(диалог с ролями B/S, кандидат)` и предсказывает, подходит ли эта цена
   покупателю (он её сам назвал/принял).
3. **Выбор ответа** (`select`):
   - `argmax` — кандидат с максимальной вероятностью (если < порога → `NONE`);
   - `max_accepted` — среди кандидатов с вероятностью ≥ порога берём **максимальную
     по числовому значению** (как в задании: «самая высокая из подходящих»).

Файлы:
- `candidates.py` — извлечение кандидатов и текст диалога;
- `train.py` — обучение + выбор лучшей эпохи по val;
- `evaluate.py` — оценка на val в обоих режимах выбора;
- `predict.py` — генерация `answer.csv`;
- `model_two_stage.pt` — веса (генерируются обучением).

Запуск из корня проекта:
```powershell
# обучение (пишет model_two_stage.pt, result.json, metrics.csv, логирует в MLflow)
.venv\Scripts\python.exe experiments/03_two_stage_candidates/train.py --model DeepPavlov/rubert-base-cased --epochs 3 --max-len 256 --mode argmax

# быстрый smoke-прогон: добавить --limit 500

# оценка на val (оба режима выбора)
.venv\Scripts\python.exe experiments/03_two_stage_candidates/evaluate.py

# предсказание
.venv\Scripts\python.exe experiments/03_two_stage_candidates/predict.py --mode argmax
```

Результаты после обучения:
- `experiments/03_two_stage_candidates/result.json` — история по эпохам, лучшая эпоха;
- `experiments/03_two_stage_candidates/metrics.csv`;
- `mlflow/mlflow.db` — для `mlflow ui` (см. корневой README).
