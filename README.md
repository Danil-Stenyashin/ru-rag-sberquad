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
│   ├── evaluate_bm25.py  # шаг 2: сравнение вариантов BM25
│   ├── dense.py          # шаг 3: плотный поиск на эмбеддингах (e5)
│   ├── hybrid.py         # шаг 3: гибрид через Reciprocal Rank Fusion
│   ├── evaluate_retrieval.py  # шаг 3: BM25 vs эмбеддинги vs гибрид
│   ├── retriever.py      # шаг 4: гибридный поиск одним классом
│   ├── rag.py            # шаг 4: промпт и очистка ответа
│   ├── llm.py            # шаг 4: клиент OpenRouter с учётом лимитов
│   ├── qa_metrics.py     # шаг 4: Exact Match и F1
│   └── evaluate_rag.py   # шаг 4: генерация и оценка ответов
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

## Шаг 3. Плотный поиск и гибрид

```powershell
python src\evaluate_retrieval.py
```

Модель `intfloat/multilingual-e5-base` (768-мерные векторы, окно 512 токенов) кодирует
все фрагменты на GPU за ~40 с; векторы кэшируются в `data/processed/embeddings/`.
Гибрид объединяет выдачи BM25 (lemma) и эмбеддингов через Reciprocal Rank Fusion.

| метод | R@1 | R@3 | R@5 | R@10 | R@20 | MRR |
|---|---|---|---|---|---|---|
| BM25 (lemma) | **0.875** | 0.936 | 0.952 | 0.967 | 0.979 | **0.910** |
| e5-base | 0.748 | 0.870 | 0.905 | 0.934 | 0.957 | 0.818 |
| гибрид (RRF) | 0.866 | **0.938** | **0.958** | **0.977** | **0.989** | 0.906 |

На SberQuAD эмбеддинги одни уступают BM25: вопросы составлены по тексту и повторяют
его слова. Но методы ошибаются на разных вопросах (144 нашли только эмбеддинги,
381 — только BM25), поэтому гибрид лучший начиная с топ-3.

## Шаг 4. Генерация ответов (OpenRouter)

Нужен ключ OpenRouter: скопируйте `.env.example` в `.env` и впишите `OPENROUTER_API_KEY`
(`.env` не попадает в git).

```powershell
python src\evaluate_rag.py --dry-run     # показать промпт без запросов
python src\evaluate_rag.py --limit 20    # первые 20 вопросов выборки
python src\evaluate_rag.py               # вся выборка; продолжает с места остановки
python src\evaluate_rag.py --context gold  # только правильный абзац: потолок генерации
```

Модель — `prime-intellect/intellect-4:free` (бесплатная, «рассуждающая»). LLM получает
топ-5 абзацев гибридного поиска и должна вернуть короткий дословный фрагмент или «нет ответа».
Ответы по каждому вопросу — в `results/predictions/`.

Промежуточный результат (45 из 300 вопросов выборки, дальше упёрлись в дневной лимит
бесплатного тарифа — около 50 запросов в сутки):

| модель | контекст | EM | F1 | правильный абзац в контексте |
|---|---|---|---|---|
| intellect-4:free | гибрид, топ-5 | 0.600 | 0.888 | 1.000 |

F1 заметно выше EM: модель находит правильное место в тексте, но часто захватывает
лишние слова («Британия начинает свою бурную экспансию…» вместо «Британия»).

### Ежедневный добор (бесплатный лимит)

Бесплатный тариф OpenRouter — около 50 запросов в сутки, поэтому выборка добирается
порциями. Скрипт `scripts/daily_rag.ps1` запускает `evaluate_rag.py` (тот продолжает
с места остановки) и пишет лог в `logs/`. Он ничего не коммитит.

Задача в Планировщике заданий Windows — «ru-rag-sberquad daily RAG», ежедневно в 10:00;
если компьютер был выключен, запустится при следующем включении.

```powershell
Start-ScheduledTask -TaskName "ru-rag-sberquad daily RAG"                       # запустить сейчас
Get-ScheduledTask -TaskName "ru-rag-sberquad daily RAG" | Get-ScheduledTaskInfo  # когда был/будет запуск
Unregister-ScheduledTask -TaskName "ru-rag-sberquad daily RAG" -Confirm:$false   # удалить задачу
```
