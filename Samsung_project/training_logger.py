"""
training_logger.py
Сохраняет пары (входной промпт по индикаторам -> комментарий ИИ) в локальный
JSONL-файл. Это сырьё для последующего экспорта в обучающий датасет —
см. export_training_data.py.

ВАЖНО про приватность: сюда НЕ попадают никакие данные о пользователе
(имя, username, chat_id, текст вопроса пользователя). Сохраняются только
тикер, технические индикаторы и сгенерированный текст комментария — то есть
ровно то, что нужно для обучения модели, и ничего лишнего.

Логирование сделано "best effort": если запись по какой-то причине не
удалась (диск занят, нет прав на запись и т.д.), это не должно ронять бота —
ошибка просто попадёт в лог приложения.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from analysis import IndicatorSnapshot

logger = logging.getLogger(__name__)

LOG_DIR = Path(__file__).parent / "data"
LOG_PATH = LOG_DIR / "interactions.jsonl"

# threading.Lock — на случай, если несколько обновлений Telegram обрабатываются
# параллельно и пишут в файл одновременно
_lock = threading.Lock()


def log_interaction(snapshot: IndicatorSnapshot, engine: str, commentary: str) -> None:
    """
    Добавляет одну запись в лог взаимодействий.

    snapshot   — технические индикаторы, на основе которых был дан комментарий
    engine     — какой движок сгенерировал комментарий ("claude" или "local")
    commentary — сам текст комментария
    """
    if not commentary or not commentary.strip():
        return

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "engine": engine,
            "indicators": asdict(snapshot),
            "commentary": commentary.strip(),
        }
        with _lock:
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        logger.warning("Не удалось записать запись в training-лог", exc_info=True)
