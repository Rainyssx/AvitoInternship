"""Общие модули проекта."""
import logging

# Песочница DSH не даёт писать в ~/.cache/huggingface, поэтому библиотека
# `kernels` (интеграция transformers v5 с оптимизированными ядрами) на каждом
# шаге предупреждает о неудачной записи ревизии в кэш (WinError 5). На обучение
# это не влияет — приглушаем шум в логах.
logging.getLogger("kernels._internals._versions").setLevel(logging.ERROR)
