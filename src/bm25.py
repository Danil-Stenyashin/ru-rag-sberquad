"""BM25, написанный с нуля на разреженных матрицах.

Библиотеки для BM25 есть (rank_bm25, bm25s), но формула короткая, и, написав её
сами, видно, как работает лексический поиск.

Оценка документа d для запроса q:

    score(q, d) = Σ  idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
                 t∈q

- tf(t,d) — сколько раз слово t встречается в документе d;
- idf(t)  — насколько слово редкое: «в», «и» есть почти везде и весят ~0,
            редкое «фотосинтез» весит много;
- k1      — насыщение: 10 повторов слова не в 10 раз лучше одного (обычно 1.2–2.0);
- b       — поправка на длину: длинный абзац содержит больше слов «случайно» (обычно 0.75);
- |d|/avgdl — длина документа относительно средней.

Хитрость: всё, кроме «есть ли слово в запросе», зависит только от документа.
Поэтому заранее считаем матрицу весов W (документы × слова), и тогда оценки
всех документов для пачки запросов — это одно умножение: Q · Wᵀ.
"""

import numpy as np
from scipy import sparse


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def fit(self, corpus_tokens: list[list[str]]) -> "BM25":
        # 1. Словарь: каждому слову — номер столбца.
        self.vocab: dict[str, int] = {}
        rows, cols = [], []
        for doc_idx, tokens in enumerate(corpus_tokens):
            for tok in tokens:
                rows.append(doc_idx)
                cols.append(self.vocab.setdefault(tok, len(self.vocab)))

        n_docs, n_terms = len(corpus_tokens), len(self.vocab)
        # 2. Матрица частот tf: повторяющиеся пары (doc, term) при сборке суммируются.
        tf = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_docs, n_terms)
        )
        tf.sum_duplicates()

        # 3. idf в варианте Lucene/Elasticsearch: +1 под логарифмом не даёт idf уйти в минус.
        df = np.bincount(tf.indices, minlength=n_terms)  # в скольких документах есть слово
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        # 4. Вес каждой ненулевой ячейки по формуле выше.
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * doc_len / doc_len.mean())
        # Для ячейки нужна нормировка её документа: повторяем norm по числу слов в строке.
        norm_per_cell = np.repeat(norm, np.diff(tf.indptr)).astype(np.float32)
        weights = tf.copy()
        weights.data = idf[tf.indices] * tf.data * (self.k1 + 1) / (tf.data + norm_per_cell)

        # Храним транспонированную (слова × документы): так быстрее умножать на запросы.
        self.weights_t = weights.T.tocsr()
        return self

    def _query_matrix(self, queries_tokens: list[list[str]]) -> sparse.csr_matrix:
        """Запросы → матрица (запросы × слова) с единицами там, где слово есть.

        Слова, которых нет в корпусе, пропускаем — ни с чем совпасть они не могут.
        Повтор слова в запросе учитываем один раз: вопросы короткие, повторы редки.
        """
        rows, cols = [], []
        for q_idx, tokens in enumerate(queries_tokens):
            for term_id in {self.vocab[t] for t in tokens if t in self.vocab}:
                rows.append(q_idx)
                cols.append(term_id)
        return sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(queries_tokens), len(self.vocab)),
        )

    def score(self, queries_tokens: list[list[str]]) -> np.ndarray:
        """Оценки всех документов: массив (запросы × документы).

        Плотный результат на 5000 запросов × 13 500 документов занял бы ~270 МБ,
        поэтому вызывайте пачками (см. evaluate_bm25.py).
        """
        return (self._query_matrix(queries_tokens) @ self.weights_t).toarray()

    def search(self, query_tokens: list[str], k: int = 5) -> list[tuple[int, float]]:
        """Топ-k документов для одного запроса: [(номер документа, оценка), ...]."""
        scores = self.score([query_tokens])[0]
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]
