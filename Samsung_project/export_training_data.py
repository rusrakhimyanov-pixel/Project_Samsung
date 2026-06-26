"""
export_training_data.py
Превращает накопленный лог взаимодействий (data/interactions.jsonl, см.
training_logger.py) в датасет, готовый для дообучения через Unsloth.

Формат вывода — ChatML-style "conversations" (этот формат напрямую понимают
современные ноутбуки/скрипты Unsloth и SFTTrainer): каждая строка — JSON с
ключом "conversations", содержащим системное, пользовательское сообщение и
ответ модели-учителя.

Пример строки в выходном файле:
{
  "conversations": [
    {"role": "system", "content": "Ты — аналитик фондового рынка..."},
    {"role": "user", "content": "Вот технические данные по тикеру AAPL: ..."},
    {"role": "assistant", "content": "Индикаторы указывают..."}
  ]
}

Использование:
    python export_training_data.py
    python export_training_data.py --engine claude --min-length 200
    python export_training_data.py --input data/interactions.jsonl --output training_data/dataset.jsonl

По умолчанию берутся только записи от движка "claude" — он используется как
"учитель" (teacher model), чьи ответы обычно качественнее, и именно их стиль
имеет смысл "прививать" локальной модели через дообучение.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from prompt_templates import SYSTEM_PROMPT, build_user_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Экспорт логов бота в обучающий датасет для Unsloth."
    )
    parser.add_argument(
        "--input",
        default="data/interactions.jsonl",
        help="Путь к JSONL-логу взаимодействий (по умолчанию: data/interactions.jsonl)",
    )
    parser.add_argument(
        "--output",
        default="training_data/dataset.jsonl",
        help="Куда сохранить готовый датасет (по умолчанию: training_data/dataset.jsonl)",
    )
    parser.add_argument(
        "--engine",
        choices=["claude", "local", "all"],
        default="claude",
        help=(
            "Какие записи включать: 'claude' (рекомендуется — учитель), "
            "'local' или 'all' (всё подряд). По умолчанию: claude."
        ),
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=80,
        help="Минимальная длина комментария в символах — отсекает обрезанные/пустые ответы (по умолчанию: 80)",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Не убирать дубликаты (по умолчанию дубликаты по тексту комментария убираются)",
    )
    return parser.parse_args()


def load_records(input_path: Path) -> list[dict]:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Файл {input_path} не найден. Сначала накопите данные — бот пишет в "
            f"него автоматически при каждой успешной консультации (см. training_logger.py)."
        )

    records = []
    with input_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"⚠️ Пропускаю повреждённую строку {line_no} в {input_path}")
    return records


def build_conversation(record: dict) -> dict:
    """Собирает один пример в формате 'conversations' из записи лога."""
    # Индикаторы хранятся как dict (dataclass IndicatorSnapshot, сериализованный
    # через asdict в training_logger.py) — пересобираем точный текст промпта,
    # который видела модель, через тот же build_user_prompt(), что и в боте.
    snapshot = _DictSnapshot(record["indicators"])
    user_prompt = build_user_prompt(snapshot)

    return {
        "conversations": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": record["commentary"]},
        ]
    }


class _DictSnapshot:
    """
    Лёгкая обёртка над dict с индикаторами, дающая доступ через атрибуты
    (snapshot.ticker, snapshot.last_price, ...), как у настоящего
    IndicatorSnapshot — нужна, чтобы build_user_prompt() работала без изменений.
    """

    def __init__(self, data: dict):
        self.__dict__.update(data)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    records = load_records(input_path)
    print(f"📥 Загружено записей: {len(records)}")

    engine_counter = Counter(r.get("engine", "?") for r in records)
    print(f"   По движкам: {dict(engine_counter)}")

    if args.engine != "all":
        records = [r for r in records if r.get("engine") == args.engine]
        print(f"🔍 После фильтра по движку '{args.engine}': {len(records)}")

    records = [r for r in records if len(r.get("commentary", "")) >= args.min_length]
    print(f"📏 После фильтра по минимальной длине ({args.min_length} симв.): {len(records)}")

    if not args.no_dedup:
        seen_hashes = set()
        deduped = []
        for r in records:
            h = hashlib.sha256(r["commentary"].encode("utf-8")).hexdigest()
            if h not in seen_hashes:
                seen_hashes.add(h)
                deduped.append(r)
        removed = len(records) - len(deduped)
        records = deduped
        if removed:
            print(f"🧹 Убрано дубликатов: {removed}")

    if not records:
        print("❌ После всех фильтров не осталось ни одной записи. Датасет не создан.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            conversation = build_conversation(record)
            f.write(json.dumps(conversation, ensure_ascii=False) + "\n")

    ticker_counter = Counter(r["indicators"].get("ticker", "?") for r in records)
    top_tickers = ", ".join(f"{t}×{c}" for t, c in ticker_counter.most_common(5))

    print(f"\n✅ Готово! Датасет сохранён: {output_path}")
    print(f"   Всего примеров: {len(records)}")
    print(f"   Самые частые тикеры: {top_tickers}")
    print(
        "\nДальше: загрузите файл в Colab/Unsloth Studio как кастомный JSONL-датасет "
        "с форматом 'conversations' и запустите LoRA-обучение поверх вашей базовой модели."
    )


if __name__ == "__main__":
    main()
