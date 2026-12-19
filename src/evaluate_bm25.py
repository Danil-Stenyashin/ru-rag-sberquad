"""Шаг 2: оценка BM25 с тремя вариантами нормализации слов.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe src\\evaluate_bm25.py

Оцениваем на ВСЕХ вопросах validation (а не на выборке): поиск дешёвый,
а чем больше вопросов, тем надёжнее цифры. Результат — results/bm25.json.
"""

import json
import sys
import time

import numpy as np

from bm25 import BM25
from config import CHUNKS_PATH, QUESTIONS_PATH, RESULTS_DIR
from metrics import gold_ranks, mrr, recall_at_k
from text_utils import NORMALIZERS

sys.stdout.reconfigure(encoding="utf-8")

KS = (1, 3, 5, 10, 20)
BATCH = 500  # запросов за раз: 500 × 13 500 оценок float32 ≈ 27 МБ памяти


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def evaluate(normalize, chunks, questions):
    t0 = time.perf_counter()
    index = BM25().fit([normalize(c["text"]) for c in chunks])
    index_sec = time.perf_counter() - t0

    pos = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    gold = np.array([pos[q["chunk_id"]] for q in questions])
    queries = [normalize(q["question"]) for q in questions]

    t0 = time.perf_counter()
    ranks = np.concatenate(
        [
            gold_ranks(index.score(queries[i : i + BATCH]), gold[i : i + BATCH])
            for i in range(0, len(queries), BATCH)
        ]
    )
    search_sec = time.perf_counter() - t0

    metrics = {f"recall@{k}": recall_at_k(ranks, k) for k in KS}
    metrics["mrr"] = mrr(ranks)
    metrics["vocab_size"] = len(index.vocab)
    metrics["index_sec"] = round(index_sec, 1)
    metrics["search_ms_per_query"] = round(1000 * search_sec / len(queries), 2)
    return metrics, ranks, index


def show_failures(name, normalize, index, ranks, chunks, questions, n=3):
    """Несколько вопросов, где правильный абзац не попал даже в топ-10.

    Смотреть глазами на ошибки — самый быстрый способ понять, что улучшать.
    """
    print(f"\n=== Промахи варианта «{name}» (правильный абзац не в топ-10) ===")
    misses = np.flatnonzero(ranks > 10)
    rng = np.random.default_rng(0)
    for qi in rng.choice(misses, size=min(n, len(misses)), replace=False):
        q = questions[qi]
        top_doc, top_score = index.search(normalize(q["question"]), k=1)[0]
        gold = next(c for c in chunks if c["chunk_id"] == q["chunk_id"])
        answer = q["answers"][0]
        print(f"\nВопрос: {q['question']}")
        print(f"Ответ: {answer}  |  место правильного абзаца: {ranks[qi]:.0f}")
        print(f"Нашли (score {top_score:.1f}): {chunks[top_doc]['text'][:200]}...")
        # Показываем кусок правильного абзаца вокруг ответа.
        start = max(gold["text"].find(answer) - 100, 0)
        print(f"Надо было: ...{gold['text'][start:start + 250]}...")


def main():
    chunks = read_jsonl(CHUNKS_PATH)
    questions = read_jsonl(QUESTIONS_PATH)
    print(f"Фрагментов: {len(chunks)}, вопросов: {len(questions)}\n")

    results, runs = {}, {}
    for name, normalize in NORMALIZERS.items():
        print(f"Считаю вариант «{name}»...")
        metrics, ranks, index = evaluate(normalize, chunks, questions)
        results[name] = metrics
        runs[name] = (ranks, index)

    header = "| вариант | " + " | ".join(f"R@{k}" for k in KS) + " | MRR | словарь | индекс, с | поиск, мс |"
    print("\n" + header)
    print("|" + "---|" * (len(KS) + 5))
    for name, m in results.items():
        cells = " | ".join(f"{m[f'recall@{k}']:.3f}" for k in KS)
        print(
            f"| {name} | {cells} | {m['mrr']:.3f} | {m['vocab_size']} "
            f"| {m['index_sec']} | {m['search_ms_per_query']} |"
        )

    best = max(results, key=lambda n: results[n]["recall@5"])
    show_failures(best, NORMALIZERS[best], runs[best][1], runs[best][0], chunks, questions)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "bm25.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nМетрики сохранены в {out}")


if __name__ == "__main__":
    main()
