# Извлечение максимальной цены покупателя из диалогов Авито

Задача соревнования: для каждого диалога на Авито вернуть **максимальную цену, за
которую покупатель готов купить** товар или услугу — **дословно, как она написана**
в сообщении, либо `NONE`, если подходящей цены нет.

## Постановка

- Учитывается только цена, которую **покупатель сам предложил** или **явно принял**
  (в том числе если он согласился на цену продавца).
- Из нескольких подходящих цен — **самая высокая**; для диапазона — **верхняя граница**.
- Не учитываются: цена продавца (если покупатель её не принял), отвергнутые суммы,
  скидка, доставка, доплата.
- Слова «за», «до», «максимум», пробелы по краям и `?` в ответ не включаются.

Метрика — **macro-F1 по 4 вертикалям** (`Goods`, `Transport`, `Realty`, `Services`),
сравнение ответа с эталоном **посимвольно**.

## Данные

| Файл | Строк |
|---|---|
| `data/train.csv` | 19 876 |
| `data/val.csv` | 3 621 |
| `data/test.csv` | 3 349 |

Колонки: `chat_id`, `vertical`, `payload` (JSON-список сообщений `{side, text}`,
`side=false` — покупатель, `side=true` — продавец), `target`.

Слабость данных: в `Services` всего **7.9% непустых ответов** (47 положительных в val),
в `Goods` — 34.7%, в `Transport` — 52.0%, в `Realty` — 22.9%. Поэтому метрика на
`Services` самая шумная и самая низкая.

## Результат

**Итоговый `answer.csv`** получен span-моделью (эксперимент 02) с подобранными по
вертикалям порогами:

| | val | test |
|---|---|---|
| macro-F1 | **0.8493** | **0.8351** |

Test по вертикалям: Goods 0.905, Transport 0.919, Realty 0.863, Services 0.653.

---

## Структура проекта

```
AvitoInternship/
├── data/                          # train.csv / val.csv / test.csv
├── Задание.txt                    # условие
├── answer.csv                     # итоговый ответ (test)
├── common/
│   ├── metric.py                  # exact-match macro-F1
│   ├── prices.py                  # регулярки цен + числовая нормализация
│   └── tracking.py                # result.json + metrics.csv + MLflow
├── experiments/
│   ├── 01_rules_baseline/         # регулярки/эвристики
│   ├── 02_rubert_span_extraction/ # span-extraction — ИТОГОВАЯ МОДЕЛЬ
│   ├── 03_two_stage_candidates/   # кандидаты → cross-encoder
│   ├── 04_kaggle_gpu/             # проверка GPU на Kaggle
│   ├── 05_llm_labeling/           # zero-shot LLM-разметка (Qwen2.5-14B)
│   ├── 06_synthetic_services/     # генерация синтетических Services
│   ├── 07_qwen4_try/              # проба Qwen4 (LookAtMyQuant)
│   └── 08_span_large_kaggle/      # span на ruRoberta-large (Kaggle)
├── requirements.txt
└── README.md
```

## Быстрый старт

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Модели кэшируются в `~/.cache/huggingface`; `DeepPavlov/rubert-base-cased` уже нужен
в кэше. Тренировочные скрипты пишут `result.json` + `metrics.csv` в свою папку и
дублируют прогон в MLflow (sqlite `mlflow/mlflow.db`).

---

## Эксперименты

### 01 · Rule-based baseline · val 0.617
`experiments/01_rules_baseline/`

Извлечение цены регулярками и эвристиками: очистка текста, поиск «ценовых» чисел в
сообщениях покупателя (цифры + разделители + суффиксы `тыс/к/млн/руб/₽/…`), отсев дат,
времени, размеров и количеств, выбор последнего подходящего числа.

```powershell
.venv\Scripts\python.exe experiments/01_rules_baseline/run.py
```

val macro-F1 **0.6165** (Goods 0.723, Transport 0.778, Realty 0.642, Services 0.324).
Слабый baseline, но даёт кандидатов для двухстадийной схемы.

### 02 · Span-extraction (ruBERT-base) · val 0.836 → 0.849 · test 0.835
`experiments/02_rubert_span_extraction/`

Модель размечает **токены** целевой цены в сообщениях покупателя (token classification,
2 класса), а точный текст восстанавливается по **char-оффсетам** — поэтому посимвольное
совпадение гарантировано, и модель не может «выдумать» цену, которой нет в тексте.

```powershell
.venv\Scripts\python.exe experiments/02_rubert_span_extraction/train.py --model DeepPavlov/rubert-base-cased --epochs 3 --max-len 256
.venv\Scripts\python.exe experiments/02_rubert_span_extraction/evaluate.py
.venv\Scripts\python.exe experiments/02_rubert_span_extraction/predict.py
```

val macro-F1 **0.8357** (Goods 0.913, Transport 0.922, Realty 0.833, Services 0.674).

**Улучшение — порог по вертикалям.** Порог `probs > τ` подобран на val отдельно для
каждой вертикали: Goods 0.40, Transport 0.50, Realty 0.60, Services 0.75.

| | val | test |
|---|---|---|
| τ = 0.5 | 0.8357 | ~0.82 |
| **per-vertical τ** | **0.8493** | **0.8351** |

Ошибки на val (185 из 3621): **FP «цена вместо NONE» — 68**, FN «NONE вместо цены» — 47,
«другая цена» — 35, «частичная разметка» — 35.

### 03 · Двухстадийная схема · val 0.757
`experiments/03_two_stage_candidates/`

Стадия 1 — регулярки вытягивают **все** кандидатов-цены из диалога (покупатель + продавец).
Стадия 2 — cross-encoder `(диалог, кандидат)` предсказывает, подходит ли цена покупателю;
выбор `argmax` или `max_accepted` (самая высокая из принятых).

val macro-F1 **0.7566** (лучшая эпоха 2: Goods 0.854, Transport 0.850, Realty 0.763,
Services 0.560). Хуже span-модели: узкое место — recall регулярки (словесные цены,
диапазоны, опечатки) — если кандидат не извлечён, модель его уже не увидит.

### 04 · Kaggle GPU · проверка окружения
`experiments/04_kaggle_gpu/`

Проверка доступного GPU на Kaggle: **Tesla T4, 15.6 ГБ, CUDA True, compute 7.5**.

### 05 · Zero-shot LLM-разметка (Qwen2.5-14B) · macro-F1 0.348
`experiments/05_llm_labeling/`

LLM по промпту извлекает цену покупателя (500 диалогов, по 125 на вертикаль), затем
считается метрика и проверяется, что ответ дословно есть в тексте.

val macro-F1 **0.3482** (Goods 0.369, Transport 0.404, Realty 0.278, Services 0.342);
только **80/500** ответов дословно есть в тексте. Проблемы: низкий recall (`NONE` там,
где цена есть), нормализация (`5 тыс` → `5000`), галлюцинации. Zero-shot LLM как
экстрактор не подходит.

### 06 · Синтетические Services-диалоги
`experiments/06_synthetic_services/`

Генерация вариантов Services-диалогов из реальных сидов (560 положительных) на
Qwen2.5-14B (4-bit, Kaggle T4) с сохранением цены и автопроверкой (`price_ok`,
`price_in_buyer`), инкрементальным сохранением.

Пробный прогон на 200 диалогах: `price_ok` 182/200, `price_in_buyer` 180/200, но
**строгий фильтр** (нет китайского + ровно одна цена + цена у покупателя) проходят лишь
**30/200**. Сырая синтетика шумная: модель иногда уходит в китайский, добавляет лишние
цены. Для обучения пока не готова — нужны жёсткий промпт, фильтры и дедупликация.

### 07 · Проба Qwen4 (LookAtMyQuant)
`experiments/07_qwen4_try/`

`shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB` — кастомный рантайм
**LookAtMyQuant**, **14.7 ГБ в памяти**, ~21.7 ГБ на диске, влезает в одну T4. Модель
англоязычная (`language: en`) и требует кастомных CUDA-ядер. Практического вклада в
задачу не дала.

### 08 · Span на ruRoberta-large (Kaggle) · val 0.828 · test 0.797
`experiments/08_span_large_kaggle/`

Та же схема, что 02, но базовая модель крупнее — `s-nlp/ruRoberta-large-RuCoLa-v1`
(355M). Данные и модель залиты на Kaggle, обучение на T4 с micro-batch 8 + накоплением
градиента 4 + gradient checkpointing (иначе OOM).

val macro-F1 **0.8282** (эпоха 3), test **0.7968**. **Крупная модель не побила base**,
поэтому как основную не используется.

---

## Сводная таблица

| # | Эксперимент | val macro-F1 | test macro-F1 |
|---|---|---|---|
| 01 | Rules baseline | 0.6165 | — |
| **02** | **Span (ruBERT-base)** | 0.8357 | ~0.82 |
| **02** | **Span + per-vertical τ** | **0.8493** | **0.8351** |
| 03 | Two-stage (кандидаты + cross-encoder) | 0.7566 | — |
| 04 | Kaggle GPU check | — | — |
| 05 | LLM zero-shot (Qwen2.5-14B) | 0.3482 | — |
| 06 | Синтетические Services | — | — |
| 07 | Qwen4 LookAtMyQuant (проба) | — | — |
| 08 | Span ruRoberta-large | 0.8282 | 0.7968 |

## Что сработало, а что нет

**Сработало:**
- **span-extraction** — вырезание точного фрагмента по оффсетам: посимвольное совпадение
  гарантировано, модель не «выдумывает» цены;
- **порог по вертикалям** — +0.014 val и +0.015 test **без переобучения**;
- фикс «переносов» — спан не пересекает границы сообщений.

**Не сработало / отброшено:**
- **snap к регулярке** (расширение спана до кандидата) — 0.796, портит спаны;
- **zero-shot LLM** — 0.348 (`NONE`, нормализация, галлюцинации);
- **крупная модель** (ruRoberta-large) — хуже base;
- **сырая синтетика** — строгий фильтр проходят 15%.

**Резерв на будущее:**
- `Services` (test 0.653) — мало положительных, 92% `NONE`;
- FP «цена вместо NONE» (68 на val) — порог помог, но резерв остаётся;
- class weights / oversample `Services`, ансамбль base + large, CRF, правило
  «цена только у продавца → NONE».

---

## Итоговая модель и ответ

- **Модель**: `experiments/02_rubert_span_extraction/model_price.pt`
  (ruBERT-base + token-classification голова).
  Веса **не коммитятся** (`.gitignore`, `*.pt`) — воспроизводятся обучением:
  `experiments/02_rubert_span_extraction/train.py`.
- **Ответ**: `answer.csv` в корне — генерируется `predict.py` с per-vertical порогами.
- **Метрика на test**: macro-F1 **0.8351** (Goods 0.905, Transport 0.919, Realty 0.863,
  Services 0.653).

## Воспроизведение ответа

```powershell
# обучить модель (сохранит model_price.pt)
.venv\Scripts\python.exe experiments/02_rubert_span_extraction/train.py --model DeepPavlov/rubert-base-cased --epochs 3 --max-len 256

# сгенерировать answer.csv с per-vertical порогами
.venv\Scripts\python.exe experiments/02_rubert_span_extraction/predict.py
```

## Окружение

- Python 3.12, PyTorch (CUDA), transformers, accelerate, mlflow, tqdm.
- MLflow 3.x требует sqlite-backend — используется `mlflow/mlflow.db`
  (`mlflow ui --backend-store-uri sqlite:///.../mlflow.db`).
- Все тренировочные скрипты пишут `result.json` и `metrics.csv` в свою папку.
