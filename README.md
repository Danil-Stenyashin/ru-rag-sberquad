# ru-rag-sberquad

Учебный RAG (Retrieval-Augmented Generation) на русском языке по датасету
[SberQuAD](https://huggingface.co/datasets/kuznetsoffandrey/sberquad).

## Структура

```
ru-rag-sberquad/
├── src/
│   ├── config.py         # пути и параметры (общие для всех шагов)
│   └── prepare_data.py   # шаг 1: загрузка и подготовка данных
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
