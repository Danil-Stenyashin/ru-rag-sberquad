"""Шаг 1: скачать SberQuAD и подготовить данные для RAG.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe src\\prepare_data.py

Что получаем в data/processed/:
- chunks.jsonl            — база знаний: уникальные фрагменты текста (абзацы).
- questions.jsonl         — тестовые вопросы из validation с правильным
                            ответом и id фрагмента, где этот ответ лежит.
- questions_sample.jsonl  — фиксированная случайная выборка из них.
"""

import hashlib
import json
import os
import random
import re
import sys
import time

from config import (
    CHUNKS_PATH,
    HF_DATASET_ID,
    PROCESSED_DIR,
    QUESTIONS_PATH,
    QUESTIONS_SAMPLE_PATH,
    RANDOM_SEED,
    RAW_DIR,
    SAMPLE_SIZE,
)

# Кэш Hugging Face кладём внутрь проекта (data/raw), а не в профиль пользователя.
# Переменную нужно выставить ДО импорта datasets — библиотека читает её при импорте.
os.environ.setdefault("HF_HOME", str(RAW_DIR / "hf_home"))
# На Windows без режима разработчика нет симлинков — HF об этом предупреждает.
# Кэш всё равно работает, просто копирует файлы, поэтому предупреждение глушим.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from datasets import DownloadConfig, load_dataset  # noqa: E402

# Консоль Windows по умолчанию может быть не в UTF-8 — русский текст ломается.
sys.stdout.reconfigure(encoding="utf-8")


def load_with_retries(attempts: int = 5):
    """Скачивает датасет, повторяя попытку при сетевых сбоях.

    Уже скачанные файлы лежат в кэше, поэтому повтор докачивает только недостающее.
    """
    for attempt in range(1, attempts + 1):
        try:
            return load_dataset(HF_DATASET_ID, download_config=DownloadConfig(max_retries=5))
        except Exception as exc:  # сеть падает по-разному: SSL, таймаут, обрыв
            if attempt == attempts:
                raise
            wait = 10 * attempt
            print(f"Попытка {attempt} не удалась ({type(exc).__name__}), повтор через {wait} с...")
            time.sleep(wait)


def normalize(text: str) -> str:
    """Схлопывает пробелы/переносы и обрезает края.

    Один и тот же абзац в датасете повторяется у каждого вопроса к нему,
    иногда с разницей только в пробелах. Нормализация делает такие копии равными.
    """
    return re.sub(r"\s+", " ", text).strip()


def chunk_id(text: str) -> str:
    """Стабильный id фрагмента — первые 12 символов SHA-1 от текста.

    Хэш (а не порядковый номер) не меняется при перезапуске или другом порядке
    строк, поэтому ссылки вопросов на фрагменты не «съедут».
    """
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def write_jsonl(path, rows) -> None:
    # ensure_ascii=False — чтобы в файле был читаемый русский, а не \u0410...
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ds = load_with_retries()
    print(ds)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. База знаний: уникальные абзацы из ВСЕХ сплитов.
    #    Чем больше «чужих» абзацев в базе, тем честнее проверка поиска:
    #    ретриверу нужно найти нужный абзац среди тысяч похожих.
    chunks: dict[str, dict] = {}
    for split in ds:
        for row in ds[split]:
            text = normalize(row["context"])
            cid = chunk_id(text)
            if cid not in chunks:
                chunks[cid] = {"chunk_id": cid, "text": text, "source_split": split}

    # 2. Тестовые вопросы — из validation: у него есть эталонные ответы,
    #    и модели (эмбеддеры, LLM) на нём обычно не дообучались.
    questions = []
    for row in ds["validation"]:
        answers = [a for a in row["answers"]["text"] if a.strip()]
        if not answers:  # вопрос без ответа нам бесполезен для оценки
            continue
        questions.append(
            {
                "question_id": str(row["id"]),
                "question": normalize(row["question"]),
                "answers": answers,
                "chunk_id": chunk_id(normalize(row["context"])),  # «правильный» фрагмент
            }
        )

    # Проверка целостности: каждый вопрос ссылается на существующий фрагмент.
    missing = [q for q in questions if q["chunk_id"] not in chunks]
    assert not missing, f"{len(missing)} вопросов ссылаются на отсутствующие фрагменты"

    random.seed(RANDOM_SEED)
    sample = random.sample(questions, min(SAMPLE_SIZE, len(questions)))

    write_jsonl(CHUNKS_PATH, chunks.values())
    write_jsonl(QUESTIONS_PATH, questions)
    write_jsonl(QUESTIONS_SAMPLE_PATH, sample)

    total_rows = sum(len(ds[s]) for s in ds)
    lengths = sorted(len(c["text"]) for c in chunks.values())
    print(f"\nСтрок в датасете (вопрос+абзац): {total_rows}")
    print(f"Уникальных фрагментов в базе:     {len(chunks)}")
    print(f"Длина фрагмента, символов: мин {lengths[0]}, медиана {lengths[len(lengths) // 2]}, макс {lengths[-1]}")
    print(f"Тестовых вопросов: {len(questions)} (выборка: {len(sample)})")
    print(f"\nПример вопроса: {json.dumps(sample[0], ensure_ascii=False)}")
    print(f"Его фрагмент: {chunks[sample[0]['chunk_id']]['text'][:300]}...")


if __name__ == "__main__":
    main()
