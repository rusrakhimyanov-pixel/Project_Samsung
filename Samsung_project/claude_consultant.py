"""
claude_consultant.py
Облачный движок аналитики. Просит Claude (Anthropic API) дать взвешенный
аналитический комментарий по техническим индикаторам — БЕЗ конкретных
гарантированных прогнозов цены и БЕЗ прямых инвестиционных рекомендаций
"купить/продать". Промпт берётся из общего модуля prompt_templates.py.
"""
from __future__ import annotations

from anthropic import Anthropic

from analysis import IndicatorSnapshot
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL
from prompt_templates import SYSTEM_PROMPT, build_user_prompt

_client = Anthropic(api_key=ANTHROPIC_API_KEY) if ANTHROPIC_API_KEY else None


def get_claude_commentary(snapshot: IndicatorSnapshot) -> str:
    """Отправляет снимок индикаторов в Claude и возвращает текстовый комментарий."""
    if _client is None:
        raise RuntimeError(
            "ANTHROPIC_API_KEY не задан — облачный движок Claude недоступен."
        )

    user_prompt = build_user_prompt(snapshot)

    response = _client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=300,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    parts = [block.text for block in response.content if block.type == "text"]
    return "\n".join(parts).strip()
