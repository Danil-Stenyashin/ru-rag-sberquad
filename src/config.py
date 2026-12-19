"""Общие пути и параметры проекта.

Держим их в одном месте, чтобы следующие шаги (эмбеддинги, поиск, оценка)
брали файлы из тех же путей и не дублировали строки по коду.
"""

from pathlib import Path

# Корень проекта = папка на уровень выше src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # кэш Hugging Face (скачанные parquet-файлы)
PROCESSED_DIR = DATA_DIR / "processed"  # наши подготовленные файлы

HF_DATASET_ID = "kuznetsoffandrey/sberquad"

CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"                    # база знаний
QUESTIONS_PATH = PROCESSED_DIR / "questions.jsonl"              # все тестовые вопросы
QUESTIONS_SAMPLE_PATH = PROCESSED_DIR / "questions_sample.jsonl"  # маленькая выборка

RESULTS_DIR = PROJECT_ROOT / "results"  # метрики экспериментов (храним в git)

SAMPLE_SIZE = 300  # столько вопросов удобно гонять через LLM при отладке
RANDOM_SEED = 42   # фиксируем, чтобы выборка была одинаковой при каждом запуске
