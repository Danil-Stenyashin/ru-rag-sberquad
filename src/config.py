"""Общие пути и параметры проекта.

Держим их в одном месте, чтобы следующие шаги (эмбеддинги, поиск, оценка)
брали файлы из тех же путей и не дублировали строки по коду.
"""

import os
from pathlib import Path

# Корень проекта = папка на уровень выше src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # кэш Hugging Face (датасет и модели)
PROCESSED_DIR = DATA_DIR / "processed"  # наши подготовленные файлы
EMBEDDINGS_DIR = PROCESSED_DIR / "embeddings"  # посчитанные векторы фрагментов

# Кэш Hugging Face (датасеты и модели) кладём внутрь проекта, а не в профиль
# пользователя. Переменные должны стоять ДО импорта datasets/transformers —
# поэтому они здесь: каждый скрипт импортирует config первым.
os.environ.setdefault("HF_HOME", str(RAW_DIR / "hf_home"))
# На Windows без режима разработчика нет симлинков — HF об этом предупреждает.
# Кэш всё равно работает, просто копирует файлы, поэтому предупреждение глушим.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

HF_DATASET_ID = "kuznetsoffandrey/sberquad"

CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"                    # база знаний
QUESTIONS_PATH = PROCESSED_DIR / "questions.jsonl"              # все тестовые вопросы
QUESTIONS_SAMPLE_PATH = PROCESSED_DIR / "questions_sample.jsonl"  # маленькая выборка

RESULTS_DIR = PROJECT_ROOT / "results"  # метрики экспериментов (храним в git)

PREDICTIONS_DIR = RESULTS_DIR / "predictions"  # ответы LLM по каждому вопросу

# LLM через OpenRouter. Ключ и модель читаются из файла .env в корне проекта
# (он в .gitignore — секреты в git не попадают). Образец — .env.example.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL = "prime-intellect/intellect-4:free"
ENV_PATH = PROJECT_ROOT / ".env"

SAMPLE_SIZE = 300  # столько вопросов удобно гонять через LLM при отладке
RANDOM_SEED = 42   # фиксируем, чтобы выборка была одинаковой при каждом запуске
