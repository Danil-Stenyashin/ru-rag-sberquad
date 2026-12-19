"""Гибридный поиск для RAG: BM25 (лемматизация) + эмбеддинги e5 через RRF.

Это лучший вариант по итогам шага 3 (recall@5 = 0.958). Здесь он собран в один
класс, чтобы генерации было достаточно вызвать search().
"""

import numpy as np

from bm25 import BM25
from dense import DenseRetriever
from hybrid import rrf
from text_utils import NORMALIZERS


class HybridRetriever:
    def __init__(self, chunks: list[dict], model_name: str = "intfloat/multilingual-e5-base"):
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        self.normalize = NORMALIZERS["lemma"]
        self.bm25 = BM25().fit([self.normalize(t) for t in texts])
        self.dense = DenseRetriever(model_name)
        self.passage_vecs = self.dense.encode_passages(texts)  # из кэша, если уже считали

    def search(self, questions: list[str], k: int = 5) -> list[list[int]]:
        """Для каждого вопроса — номера k лучших фрагментов (по убыванию)."""
        s_bm25 = self.bm25.score([self.normalize(q) for q in questions])
        s_dense = self.dense.encode_queries(questions) @ self.passage_vecs.T
        fused = rrf(s_bm25, s_dense)
        return np.argsort(-fused, axis=1)[:, :k].tolist()
