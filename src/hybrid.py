"""Гибридный поиск: объединяем выдачи BM25 и плотного поиска.

BM25 силён на точных совпадениях (имена, числа, термины), эмбеддинги — на
перефразировках. Ошибаются они на разных вопросах, поэтому вместе лучше.

Сложить оценки напрямую нельзя: у BM25 они бывают 5…40, у косинуса 0.7…0.9 —
шкалы несравнимы. Reciprocal Rank Fusion (RRF) смотрит только на МЕСТА:

    rrf(d) = Σ  1 / (k + место документа d в выдаче метода m)
             m

k = 60 — стандартное значение из статьи про RRF: оно сглаживает разницу
между 1-м и 2-м местом, чтобы один метод не перетягивал всё на себя.
"""

import numpy as np


def scores_to_ranks(scores: np.ndarray) -> np.ndarray:
    """Оценки (запросы × документы) → места (1 = лучший) для каждого документа."""
    order = np.argsort(-scores, axis=1)
    ranks = np.empty_like(order)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores.shape[1] + 1)
    return ranks


def rrf(*score_matrices: np.ndarray, k: int = 60) -> np.ndarray:
    """Слияние нескольких выдач; результат — тоже оценки (больше = лучше)."""
    return sum(1.0 / (k + scores_to_ranks(s)) for s in score_matrices)
