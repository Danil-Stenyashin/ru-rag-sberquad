"""Шаг 3: сравнение BM25, плотного поиска и гибрида (RRF).

Запуск из корня проекта:
    .venv\\Scripts\\python.exe src\\evaluate_retrieval.py
    .venv\\Scripts\\python.exe src\\evaluate_retrieval.py --model intfloat/multilingual-e5-large

Первый запуск скачивает модель и кодирует все фрагменты (на GPU — минуты),
дальше векторы берутся из кэша data/processed/embeddings/.
"""

import argparse
import json
import re
import sys
import time

import numpy as np

from bm25 import BM25
from config import CHUNKS_PATH, QUESTIONS_PATH, RESULTS_DIR
from dense import MODELS, DenseRetriever
from hybrid import rrf
from metrics import gold_ranks, mrr, recall_at_k
from text_utils import NORMALIZERS

sys.stdout.reconfigure(encoding="utf-8")

KS = (1, 3, 5, 10, 20)
BATCH = 500
TOP = 5  # «нашёл» = правильный фрагмент в топ-5 (столько отдадим LLM)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def summarize(ranks):
    m = {f"recall@{k}": recall_at_k(ranks, k) for k in KS}
    m["mrr"] = mrr(ranks)
    return m


def show_examples(title, idx, ranks_a, ranks_b, names, questions, n=3):
    print(f"\n=== {title}: {len(idx)} вопросов ===")
    rng = np.random.default_rng(0)
    for qi in rng.choice(idx, size=min(n, len(idx)), replace=False):
        q = questions[qi]
        print(f"- {q['question']}  →  {q['answers'][0]}")
        print(f"  место: {names[0]} {ranks_a[qi]:.0f}, {names[1]} {ranks_b[qi]:.0f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="intfloat/multilingual-e5-base", choices=list(MODELS))
    args = parser.parse_args()

    chunks = read_jsonl(CHUNKS_PATH)
    questions = read_jsonl(QUESTIONS_PATH)
    texts = [c["text"] for c in chunks]
    pos = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    gold = np.array([pos[q["chunk_id"]] for q in questions])

    # --- BM25: лучший вариант с шага 2 (лемматизация) ---
    normalize = NORMALIZERS["lemma"]
    bm25 = BM25().fit([normalize(t) for t in texts])
    bm25_queries = [normalize(q["question"]) for q in questions]

    # --- Плотный поиск ---
    dense = DenseRetriever(args.model)
    print(f"Модель: {args.model}, устройство: {dense.device}, окно: {dense.model.max_seq_length} токенов")
    print(f"Фрагментов длиннее окна (хвост обрежется): {dense.count_truncated(texts)} из {len(texts)}")

    t0 = time.perf_counter()
    passage_vecs = dense.encode_passages(texts)
    print(f"Векторы фрагментов: {passage_vecs.shape}, {time.perf_counter() - t0:.1f} с")

    t0 = time.perf_counter()
    query_vecs = dense.encode_queries([q["question"] for q in questions])
    query_ms = 1000 * (time.perf_counter() - t0) / len(questions)

    # --- Оценка пачками ---
    ranks = {"bm25": [], "dense": [], "hybrid": []}
    for i in range(0, len(questions), BATCH):
        g = gold[i : i + BATCH]
        s_bm25 = bm25.score(bm25_queries[i : i + BATCH])
        s_dense = query_vecs[i : i + BATCH] @ passage_vecs.T  # косинусная близость
        ranks["bm25"].append(gold_ranks(s_bm25, g))
        ranks["dense"].append(gold_ranks(s_dense, g))
        ranks["hybrid"].append(gold_ranks(rrf(s_bm25, s_dense), g))
    ranks = {name: np.concatenate(r) for name, r in ranks.items()}
    results = {name: summarize(r) for name, r in ranks.items()}

    print(f"\nКодирование вопроса: {query_ms:.2f} мс")
    print("\n| метод | " + " | ".join(f"R@{k}" for k in KS) + " | MRR |")
    print("|" + "---|" * (len(KS) + 2))
    for name, m in results.items():
        cells = " | ".join(f"{m[f'recall@{k}']:.3f}" for k in KS)
        print(f"| {name} | {cells} | {m['mrr']:.3f} |")

    # --- Где методы расходятся ---
    b, d = ranks["bm25"], ranks["dense"]
    show_examples(
        f"Эмбеддинги нашли (топ-{TOP}), BM25 — нет",
        np.flatnonzero((d <= TOP) & (b > TOP)), b, d, ("bm25", "dense"), questions,
    )
    show_examples(
        f"BM25 нашёл (топ-{TOP}), эмбеддинги — нет",
        np.flatnonzero((b <= TOP) & (d > TOP)), b, d, ("bm25", "dense"), questions,
    )
    both = np.flatnonzero((b > TOP) & (d > TOP))
    print(f"\nОба промахнулись (топ-{TOP}): {len(both)} вопросов")

    RESULTS_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^\w.-]", "_", args.model.split("/")[-1])
    out = RESULTS_DIR / f"retrieval_{slug}.json"
    results["meta"] = {"model": args.model, "device": dense.device, "query_encode_ms": round(query_ms, 2)}
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nМетрики сохранены в {out}")


if __name__ == "__main__":
    main()
