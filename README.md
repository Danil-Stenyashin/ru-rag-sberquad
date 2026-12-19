# ru-rag-sberquad

Учебный RAG (Retrieval-Augmented Generation) на русском языке по датасету
[SberQuAD](https://huggingface.co/datasets/kuznetsoffandrey/sberquad).

## Структура

```
ru-rag-sberquad/
├── src/
│   ├── config.py         # пути и параметры (общие для всех шагов)
│   ├── prepare_data.py   # шаг 1: загрузка и подготовка данных
│   ├── text_utils.py     # шаг 2: токенизация, стемминг, лемматизация
│   ├── bm25.py           # шаг 2: BM25 с нуля на разреженных матрицах
│   ├── metrics.py        # recall@k, MRR
│   └── evaluate_bm25.py  # шаг 2: сравнение вариантов BM25
├── results/              # метрики экспериментов (в git)
├── data/                 # не хранится в git, создаётся скриптом
│   ├── raw/              # кэш Hugging Face
│   └── processed/        # chunks.jsonl, questions.jsonl, questions_sample.jsonl
└── requirements.txt
```

## Установка (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Если PowerShell не даёт активировать venv, разрешите локальные скрипты для текущего пользователя:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Шаг 1. Данные

```powershell
python src\prepare_data.py
```

- **`chunks.jsonl`** — база знаний: уникальные абзацы из всех сплитов SberQuAD
  (`chunk_id`, `text`, `source_split`). В датасете один абзац повторяется у каждого
  вопроса к нему, поэтому дубли убираются.
- **`questions.jsonl`** — вопросы из `validation`: `question_id`, `question`,
  `answers` (эталонные ответы), `chunk_id` (фрагмент, в котором лежит ответ).
  По `chunk_id` потом считается качество поиска (recall@k).
- **`questions_sample.jsonl`** — 300 случайных вопросов (seed 42) для быстрых экспериментов.

## Шаг 2. Поиск BM25

```powershell
python src\evaluate_bm25.py
```

BM25 реализован с нуля (`src/bm25.py`) и проверен на всех 5 036 вопросах validation
в трёх вариантах нормализации слов: без неё (`raw`), стемминг Snowball (`stem`)
и лемматизация pymorphy3 (`lemma`).

| вариант | R@1 | R@3 | R@5 | R@10 | R@20 | MRR |
|---|---|---|---|---|---|---|
| raw | 0.817 | 0.880 | 0.901 | 0.920 | 0.934 | 0.854 |
| stem | 0.872 | 0.937 | 0.951 | 0.968 | 0.977 | 0.908 |
| lemma | 0.875 | 0.936 | 0.952 | 0.967 | 0.979 | 0.910 |

R@k — доля вопросов, у которых абзац с ответом попал в топ-k. Нормализация слов
даёт +5 пунктов; стемминг и лемматизация почти равны, но стемминг в 3 раза быстрее.
Полные метрики — в `results/bm25.json`.
