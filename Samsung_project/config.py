"""
Конфигурация бота.
Все секреты и настройки берутся из переменных окружения (или файла .env).
"""
import os
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# Модель Claude (облачный движок), которой поручаем аналитический комментарий
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")

# --- Локальная LLM (через Ollama) ---
# Адрес локального сервера Ollama (по умолчанию ставится на localhost:11434)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# Модель, заранее загруженная в Ollama: ollama pull llama3.1:8b
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
# Таймаут ожидания ответа локальной модели (сек) — на CPU генерация может быть медленной
OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))

# Какой движок аналитики использовать по умолчанию:
#   "claude" — только облачный Claude API
#   "local"  — только локальная модель через Ollama
#   "both"   — запросить оба и показать сравнение
AI_ENGINE = os.getenv("AI_ENGINE", "claude").lower()
if AI_ENGINE not in ("claude", "local", "both"):
    AI_ENGINE = "claude"

# Сколько месяцев истории цены подгружать по умолчанию
DEFAULT_PERIOD = "6mo"

if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError(
        "Не задан TELEGRAM_BOT_TOKEN. Создайте файл .env (см. .env.example) "
        "или экспортируйте переменную окружения."
    )

# Anthropic-ключ нужен только если хоть где-то может понадобиться облачный движок
if AI_ENGINE in ("claude", "both") and not ANTHROPIC_API_KEY:
    raise RuntimeError(
        "AI_ENGINE='%s' требует ANTHROPIC_API_KEY, но он не задан. "
        "Либо добавьте ключ в .env, либо переключитесь на AI_ENGINE=local "
        "(только локальная модель через Ollama)." % AI_ENGINE
    )
