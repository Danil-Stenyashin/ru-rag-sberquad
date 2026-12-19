"""Метрики качества поиска.

У каждого вопроса ровно один «правильный» фрагмент (chunk_id из questions.jsonl),
поэтому достаточно знать, на каком месте (rank) он оказался в выдаче.
"""

import numpy as np


def gold_ranks(scores: np.ndarray, gold_idx: np.ndarray) -> np.ndarray:
    """Место правильного документа для каждого запроса (1 = первый).

    Сортировать всю выдачу не нужно: место = 1 + сколько документов набрали
    строго больше, чем правильный. Если у правильного оценка 0 (ни одного общего
    слова), считаем, что поиск его не нашёл: место = бесконечность.
    """
    gold_scores = scores[np.arange(len(gold_idx)), gold_idx]
    ranks = (scores > gold_scores[:, None]).sum(axis=1) + 1
    return np.where(gold_scores > 0, ranks, np.inf)


def recall_at_k(ranks: np.ndarray, k: int) -> float:
    """Доля вопросов, у которых правильный фрагмент попал в топ-k.

    Для RAG это главная метрика: LLM увидит только топ-k фрагментов.
    """
    return float((ranks <= k).mean())


def mrr(ranks: np.ndarray) -> float:
    """Mean Reciprocal Rank: среднее 1/место. 1-е место → 1, 2-е → 0.5, не найден → 0.

    В отличие от recall@k, учитывает, насколько высоко стоит правильный ответ.
    """
    return float((1.0 / ranks).mean())
