"""
bot.py
Telegram-бот: пользователь присылает тикер акции, бот считает технические
индикаторы, строит график и просит ИИ (Claude в облаке и/или локальную модель
через Ollama) дать аналитический комментарий.

Запуск:
    python bot.py
"""
from __future__ import annotations

import logging
import re

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from analysis import TickerNotFoundError, compute_indicators, fetch_history, render_chart
from consultant import get_commentary
from config import AI_ENGINE, DEFAULT_PERIOD, OLLAMA_MODEL, TELEGRAM_BOT_TOKEN
from training_logger import log_interaction

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TICKER_PATTERN = re.compile(r"^[A-Za-z0-9]{1,8}(\.[A-Za-z]{1,3})?$")

ENGINE_LABELS = {
    "claude": "☁️ Claude (облако)",
    "local": f"💻 Локальная модель ({OLLAMA_MODEL})",
    "both": "🔀 Оба движка (сравнение)",
}

DISCLAIMER = (
    "\n\n⚠️ <i>Это образовательный технический разбор на основе индикаторов, "
    "а не индивидуальная инвестиционная рекомендация и не гарантированный прогноз. "
    "Любые решения на рынке вы принимаете самостоятельно и на свой риск.</i>"
)

WELCOME_TEXT = (
    "👋 Привет! Я — ИИ-консультант по фондовому рынку.\n\n"
    "Пришлите мне тикер акции (например: <b>AAPL</b>, <b>TSLA</b>, <b>SBER.ME</b>, "
    "<b>GAZP.ME</b>), и я:\n"
    "1️⃣ Подгружу историю цены за последние месяцы\n"
    "2️⃣ Рассчитаю технические индикаторы (SMA, RSI, MACD, волатильность)\n"
    "3️⃣ Построю график\n"
    "4️⃣ Попрошу ИИ дать взвешенный аналитический комментарий\n\n"
    "Команды:\n"
    "/engine — выбрать движок аналитики (облачный Claude / локальная модель / оба)\n"
    "/help — справка"
)

HELP_TEXT = (
    "ℹ️ <b>Как пользоваться</b>\n\n"
    "Просто отправьте тикер акции одним словом, например:\n"
    "• <code>AAPL</code> — Apple\n"
    "• <code>TSLA</code> — Tesla\n"
    "• <code>SBER.ME</code> — Сбербанк (Московская биржа)\n"
    "• <code>GAZP.ME</code> — Газпром (Московская биржа)\n\n"
    "Бот не предсказывает точную будущую цену — он объясняет текущую техническую "
    "картину (тренд, перекупленность/перепроданность, волатильность) и помогает "
    "лучше понимать происходящее на графике.\n\n"
    "Команда /engine позволяет выбрать, кто будет комментировать индикаторы:\n"
    "☁️ Claude — облачная модель Anthropic (нужен интернет и API-ключ)\n"
    "💻 Локальная модель — работает через Ollama прямо на вашем сервере, "
    "без отправки данных куда-либо\n"
    "🔀 Оба — показывает комментарии обоих движков для сравнения"
)


def _engine_keyboard(current: str) -> InlineKeyboardMarkup:
    rows = []
    for key, label in ENGINE_LABELS.items():
        prefix = "✅ " if key == current else ""
        rows.append([InlineKeyboardButton(prefix + label, callback_data=f"engine:{key}")])
    return InlineKeyboardMarkup(rows)


def _get_engine(context: ContextTypes.DEFAULT_TYPE) -> str:
    return context.user_data.get("engine", AI_ENGINE)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(WELCOME_TEXT, parse_mode=ParseMode.HTML)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(HELP_TEXT, parse_mode=ParseMode.HTML)


async def engine_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    current = _get_engine(context)
    await update.message.reply_text(
        f"Текущий движок аналитики: <b>{ENGINE_LABELS[current]}</b>\n\nВыберите другой:",
        parse_mode=ParseMode.HTML,
        reply_markup=_engine_keyboard(current),
    )


async def engine_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()

    _, engine = query.data.split(":", 1)
    if engine not in ENGINE_LABELS:
        return

    context.user_data["engine"] = engine
    await query.edit_message_text(
        f"Готово! Движок аналитики переключён на: <b>{ENGINE_LABELS[engine]}</b>",
        parse_mode=ParseMode.HTML,
    )


async def handle_ticker_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    raw_text = (update.message.text or "").strip()
    ticker = raw_text.upper()

    if not TICKER_PATTERN.match(ticker):
        await update.message.reply_text(
            "Не похоже на тикер 🤔 Пришлите что-то вроде <code>AAPL</code> или "
            "<code>SBER.ME</code>.",
            parse_mode=ParseMode.HTML,
        )
        return

    status_message = await update.message.reply_text(f"🔎 Загружаю данные по {ticker}…")

    try:
        df = fetch_history(ticker, period=DEFAULT_PERIOD)
        df, snapshot = compute_indicators(df, ticker)
    except TickerNotFoundError as exc:
        await status_message.edit_text(str(exc))
        return
    except Exception:
        logger.exception("Ошибка при получении/расчёте данных для %s", ticker)
        await status_message.edit_text(
            "Произошла ошибка при загрузке данных. Попробуйте позже или другой тикер."
        )
        return

    await status_message.edit_text(f"🧮 Считаю индикаторы и строю график для {ticker}…")

    try:
        chart_buf = render_chart(df, snapshot)
    except Exception:
        logger.exception("Ошибка при построении графика для %s", ticker)
        chart_buf = None

    indicator_text = (
        f"📊 <b>{snapshot.ticker}</b>\n"
        f"Цена: <b>{snapshot.last_price:.2f}</b> ({snapshot.change_pct_1d:+.2f}% за день)\n"
        f"SMA20 / SMA50: {snapshot.sma20:.2f} / {snapshot.sma50:.2f}\n"
        f"RSI14: {snapshot.rsi14:.1f}\n"
        f"MACD / сигнал: {snapshot.macd:.3f} / {snapshot.macd_signal:.3f}\n"
        f"Волатильность (годовая, 30д): {snapshot.volatility_30d_pct:.1f}%\n"
        f"Наивная проекция тренда (~5 дней): {snapshot.trend_5d_projection_pct:+.2f}% "
        f"<i>(иллюстрация, не прогноз)</i>"
    )

    if chart_buf is not None:
        await update.message.reply_photo(photo=chart_buf, caption=indicator_text, parse_mode=ParseMode.HTML)
    else:
        await update.message.reply_text(indicator_text, parse_mode=ParseMode.HTML)

    engine = _get_engine(context)
    await status_message.edit_text(
        f"🤖 Прошу {ENGINE_LABELS[engine]} прокомментировать картину… "
        + ("(локальная генерация может занять до пары минут)" if engine in ("local", "both") else "")
    )

    result = get_commentary(snapshot, engine)

    if result.error:
        await status_message.edit_text(f"⚠️ {result.error}")
        return

    # Сохраняем пару (индикаторы -> комментарий) для возможного дообучения локальной
    # модели в будущем. Логируется только при одном чистом движке (claude/local),
    # т.к. в режиме "both" текст — это склейка двух разных ответов.
    if result.engine in ("claude", "local"):
        log_interaction(snapshot, result.engine, result.text)

    await status_message.delete()
    await update.message.reply_text(
        f"🧠 <b>Комментарий ИИ-консультанта</b> ({ENGINE_LABELS[result.engine]})\n\n"
        f"{result.text}{DISCLAIMER}",
        parse_mode=ParseMode.HTML,
    )


def main() -> None:
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("engine", engine_command))
    application.add_handler(CallbackQueryHandler(engine_callback, pattern=r"^engine:"))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_ticker_message))

    logger.info("Бот запущен. Движок по умолчанию: %s. Ожидаю сообщения…", AI_ENGINE)
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
