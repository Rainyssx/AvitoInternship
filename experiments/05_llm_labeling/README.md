# 05 · LLM-разметка (zero-shot)

Проверка «голой» LLM на задаче: на сбалансированной подвыборке диалогов модель
извлекает максимальную цену покупателя, затем считается наша метрика.

Файлы:
- `label_llm.py` — разметка: `--model`, `--split`, `--per-vertical`; пишет `llm_labels.csv`;
- `evaluate_llm.py` — читает `llm_labels.csv`, считает exact-match macro-F1 по вертикалям и показывает ошибки.

Запуск из корня проекта:
```powershell
.venv\Scripts\python.exe experiments/05_llm_labeling/label_llm.py --model Qwen/Qwen2.5-1.5B-Instruct --split train --per-vertical 10
.venv\Scripts\python.exe experiments/05_llm_labeling/evaluate_llm.py
```

Подвыборка: по 10 диалогов из каждой вертикали (40 всего). Для оценки на val — `--split val`.
