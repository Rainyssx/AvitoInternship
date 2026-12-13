"""Общие утилиты для работы с ценами в тексте диалога.

Регулярки/эвристики, которые используются и в rules-базлайне, и в двухстадийном
эксперименте: очистка текста, поиск ценовых спанов и числовая нормализация
(чтобы сравнивать цены и выбирать максимальную).
"""
import re

# --- поиск ценовых спанов ---------------------------------------------------

# Число: цифры с разделителями, без хвостовых пробелов/знаков.
DIGITS = r"\d(?:[\d\s\u00a0.,’']*\d)?"

# Один денежный/масштабный «токен» (масштаб, валюта или буквенное сокращение).
SCALE = (
    r"тыс(?:яч[аи]?)?|тыщ|млн|мил(?:лион(?:[аов]?)?)?|лям(?:[аов]?)?"
    r"|сот(?:ен|ни|ня)?|ку|[тк]"
)
CURR = r"руб(?:лей|ля|ль)?|₽|р"

# Хвост после числа: [масштаб] [валюта], необязательно «/мес».
SUFFIX = rf"(?:\s*(?:{SCALE})\.?(?:\s*(?:{CURR})\.?)?|\s*(?:{CURR})\.?)(?:/[мМ]ес(?:яц)?)?"

PRICE_RE = re.compile(rf"({DIGITS})({SUFFIX})?(?=[\s\W]|$)", re.IGNORECASE)

# Контекстные слова «цена».
PRICE_CTX = (
    r"за\b|цен[ауые]|стоит|стоимост|бюджет|отда\w*|предлож\w*|предлаг\w*"
    r"|скидк\w*|сумм\w*|прайс\b|торг\b|руб|тыс|млн|лям|₽|забер\w*"
    r"|крайн\w*|договоримс\w*|рассмотр\w*"
)
PRICE_CTX_RE = re.compile(PRICE_CTX, re.IGNORECASE)

# Единицы измерения/количества — признак «не цена».
UNITS = (
    r"раз[а]?\b|шт\b|штук\w*|класс\w*|см\b|мм\b|кг\b|гр\b|мл\b|л\b"
    r"|метр\w*|этаж\w*|эт\b|комн\w*|год\w*|лет\b|недел\w*|ден[ьйя]\w*"
    r"|сутк\w*|час\w*|месяц\w*|л/с|кв\.?\s?м|м2|м²|пробег\w*|литр\w*"
    r"|человек\w*|чел\b|спальн\w*|кпп\b|гост\w*|мест\w*|фот\w*|эт\b"
)
UNITS_RE = re.compile(UNITS, re.IGNORECASE)

# Месяцы/даты.
MONTHS = (
    r"январ\w*|феврал\w*|март\w*|апрел\w*|мая\b|май\b|мае\b|июн\w*|июл\w*"
    r"|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*|числ\w*"
)
MONTHS_RE = re.compile(MONTHS, re.IGNORECASE)

# Контекст «год» (для отсева 19xx/20xx как года выпуска).
YEAR_CTX = r"\b(?:год|года|году|годом|г\b|г\.в|лет|выпуск\w*)"
YEAR_CTX_RE = re.compile(YEAR_CTX, re.IGNORECASE)

# Время вида 12:00 / 17.30 / 17 30.
TIME_RE = re.compile(r"\b\d{1,2}[:.\s]\d{2}\b")

WINDOW = 40


def clean(text):
    text = re.sub(r"\\u00a0", " ", text)          # NBSP-escape -> пробел
    text = re.sub(r"\\u[0-9a-fA-F]{4}", " ", text)  # эмодзи/прочие escapes
    text = re.sub(r"<[A-Z][^>]*>", " ", text)      # плейсхолдеры <URL-#0> и т.п.
    return text


def is_money_span(text, start, end, has_suffix):
    """Похоже ли число на цену (а не на дату/размер/количество)."""
    if has_suffix:
        return True
    before = text[max(0, start - WINDOW):start]
    after = text[end:end + WINDOW]
    near = text[max(0, start - 6):end + 6]
    # размеры: 50х70, 50 на 50, 120x90 (обе части)
    if re.match(r"\s*[xх×*]\s*\d", after):
        return False
    if before and before[-1] in "xх×*":
        return False
    if re.match(r"\s*на\s+\d", after):
        return False
    # диапазон с не-денежной единицей: 30-35кг, 40-42 человека
    if re.match(r"\s*[-–]\s*\d[\d.,]*\s*(?:%s)" % UNITS, after):
        return False
    # время
    if TIME_RE.search(near):
        return False
    # даты/год выпуска
    if MONTHS_RE.search(before) or MONTHS_RE.search(after):
        return False
    if YEAR_CTX_RE.search(after) and re.fullmatch(r"(?:19|20)\d{2}", text[start:end]):
        return False
    # единицы измерения сразу после числа
    m = UNITS_RE.match(after.lstrip())
    if m and m.start() == 0:
        return False
    # контекст цены рядом
    if PRICE_CTX_RE.search(before) or PRICE_CTX_RE.search(after):
        return True
    # короткое сообщение-оффер (голое число)
    if len(text.strip()) <= 45:
        return True
    return False


def iter_price_spans(text):
    """Генерирует (span, has_suffix, start, end) по всем ценовым спанам в тексте."""
    for match in PRICE_RE.finditer(text):
        span = match.group(0)
        has_suffix = bool(match.group(2))
        start, end = match.span()
        # отрезать хвостовые разделители от голого числа
        if not has_suffix:
            span = span.rstrip("., \u00a0")
        yield span, has_suffix, start, end


# --- числовая нормализация --------------------------------------------------

# Масштабные слова (длинные раньше коротких), множитель.
SCALE_WORDS = [
    ("миллионов", 1e6), ("миллиона", 1e6), ("миллион", 1e6),
    ("млн", 1e6), ("мил", 1e6), ("лямов", 1e6), ("ляма", 1e6), ("лям", 1e6), ("мл", 1e6),
    ("тысяч", 1e3), ("тысячи", 1e3), ("тысяча", 1e3), ("тыщ", 1e3), ("тыс", 1e3),
    ("ку", 1e3), ("тр", 1e3), ("к", 1e3), ("т", 1e3),
]
CURRENCY_RE = re.compile(r"\s*(?:рублей|рубля|рубль|руб|₽|р\.?)\s*$", re.IGNORECASE)


def to_number(span):
    """Приблизительно приводит текстовый фрагмент цены к float (для сравнения цен).

    Возвращает None, если число извлечь не удалось (например, цена словами).
    """
    s = span.strip().lower()
    if not s:
        return None
    s = CURRENCY_RE.sub("", s).strip()
    factor = 1.0
    for word, mult in SCALE_WORDS:
        if s.endswith(word):
            s = s[:-len(word)].rstrip(" .,")
            factor = mult
            break
    m = re.search(r"\d[\d\s\u00a0.,’']*", s)
    if not m:
        return None
    num = m.group(0).replace("\u00a0", " ").replace("’", "").replace("'", "")
    if re.search(r",\d{1,2}$", num):
        num = num.replace(" ", "").replace(".", "").replace(",", ".")
    elif re.search(r"\.\d{1,2}$", num):
        num = num.replace(" ", "").replace(",", "")
    else:
        num = re.sub(r"[\s.,]", "", num)
    try:
        return float(num) * factor
    except ValueError:
        return None
