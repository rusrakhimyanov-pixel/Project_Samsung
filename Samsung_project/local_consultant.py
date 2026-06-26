"""
local_consultant.py
Локальный движок аналитики. Использует модель, запущенную через Ollama
(https://ollama.com) на этой же машине или в локальной сети — без отправки
данных во внешние API. Подходит для приватности и работы без интернета.

Перед использованием:
    1. Установить Ollama: https://ollama.com/download
    2. Скачать модель:    ollama pull llama3.1:8b
    3. Убедиться, что сервер Ollama запущен (он стартует автоматически после
       установки, слушает http://localhost:11434).

Промпт и правила поведения модели берутся из общего модуля prompt_templates.py,
чтобы результаты были полностью сравнимы с облачным движком и подходили для
последующего экспорта в обучающий датасет.
"""
from __future__ import annotations

import requests

from analysis import IndicatorSnapshot
from config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT_SECONDS
from prompt_templates import SYSTEM_PROMPT, build_user_prompt


class LocalLLMError(Exception):
    """Не удалось получить ответ от локальной модели (Ollama не запущен/модель не скачана и т.д.)."""


def get_local_commentary(snapshot: IndicatorSnapshot) -> str:
    """
    Отправляет снимок индикаторов в локальную модель через Ollama Chat API
    и возвращает текстовый комментарий.
    """
    user_prompt = build_user_prompt(snapshot)

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.4,
        },
    }

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=OLLAMA_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError as exc:
        raise LocalLLMError(
            "Не удалось подключиться к Ollama по адресу "
            f"{OLLAMA_BASE_URL}. Убедитесь, что Ollama установлен и запущен "
            "(команда `ollama serve` или фоновый сервис после установки)."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise LocalLLMError(
            f"Локальная модель не ответила за {OLLAMA_TIMEOUT_SECONDS} секунд. "
            "Возможно, модель слишком большая для этого железа — попробуйте "
            "модель полегче (например, phi3:mini) или увеличьте OLLAMA_TIMEOUT_SECONDS."
        ) from exc
    except requests.exceptions.HTTPError as exc:
        body = exc.response.text if exc.response is not None else ""
        if exc.response is not None and exc.response.status_code == 404:
            raise LocalLLMError(
                f"Модель «{OLLAMA_MODEL}» не найдена в Ollama. Скачайте её: "
                f"`ollama pull {OLLAMA_MODEL}`."
            ) from exc
        raise LocalLLMError(f"Ollama вернул ошибку: {body}") from exc

    data = response.json()
    message = data.get("message", {})
    text = message.get("content", "").strip()

    if not text:
        raise LocalLLMError("Локальная модель вернула пустой ответ.")

    return text
