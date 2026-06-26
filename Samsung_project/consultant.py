"""
consultant.py
Единая точка входа для получения ИИ-комментария — прячет за собой выбор
конкретного движка (облачный Claude или локальная модель через Ollama).
"""
from __future__ import annotations

from dataclasses import dataclass

from analysis import IndicatorSnapshot
from claude_consultant import get_claude_commentary
from local_consultant import LocalLLMError, get_local_commentary

VALID_ENGINES = ("claude", "local", "both")


@dataclass
class EngineResult:
    engine: str          # какой движок реально отработал: claude / local / both / error
    text: str            # итоговый текст для показа пользователю
    error: str | None = None  # сообщение об ошибке, если что-то не получилось


def get_commentary(snapshot: IndicatorSnapshot, engine: str) -> EngineResult:
    """
    Возвращает аналитический комментарий, выбирая движок по параметру engine.

    engine:
        "claude" — только облачный Claude API
        "local"  — только локальная модель (Ollama)
        "both"   — запросить оба движка и вернуть сравнение
    """
    engine = (engine or "claude").lower()
    if engine not in VALID_ENGINES:
        engine = "claude"

    if engine == "claude":
        text = get_claude_commentary(snapshot)
        return EngineResult(engine="claude", text=text)

    if engine == "local":
        try:
            text = get_local_commentary(snapshot)
            return EngineResult(engine="local", text=text)
        except LocalLLMError as exc:
            return EngineResult(engine="local", text="", error=str(exc))

    # engine == "both"
    parts = []

    try:
        claude_text = get_claude_commentary(snapshot)
        parts.append(f"☁️ <b>Claude (облако)</b>\n{claude_text}")
    except Exception as exc:  # noqa: BLE001 — показываем пользователю любую причину сбоя
        parts.append(f"☁️ <b>Claude (облако)</b>\n⚠️ Ошибка: {exc}")

    try:
        local_text = get_local_commentary(snapshot)
        parts.append(f"💻 <b>Локальная модель</b>\n{local_text}")
    except LocalLLMError as exc:
        parts.append(f"💻 <b>Локальная модель</b>\n⚠️ {exc}")

    return EngineResult(engine="both", text="\n\n".join(parts))
