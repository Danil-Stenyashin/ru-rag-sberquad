"""Плотный (dense) поиск на эмбеддингах.

Идея: нейросеть-энкодер превращает текст в вектор (у e5-base — 768 чисел) так,
что тексты, близкие по смыслу, получают близкие векторы — даже без общих слов.
«Открытое столкновение интересов» и «конфликт проявляется открыто» для BM25
почти не похожи, а для энкодера похожи.

Поиск: заранее кодируем все фрагменты (долго, но один раз), при запросе кодируем
только вопрос (быстро) и ищем ближайшие векторы по косинусной близости.
"""

import re

import numpy as np

import config  # noqa: F401  — выставляет путь к кэшу HF до импорта transformers
from config import EMBEDDINGS_DIR

# Модели, которые умеем использовать, и их «инструкции».
# Модели семейства e5 обучали с префиксами «query: » / «passage: »: они говорят
# модели, что перед ней — короткий вопрос или фрагмент-документ. Без префиксов
# качество заметно падает — это частая ошибка новичков.
MODELS = {
    "intfloat/multilingual-e5-small": {"query": "query: ", "passage": "passage: "},
    "intfloat/multilingual-e5-base": {"query": "query: ", "passage": "passage: "},
    "intfloat/multilingual-e5-large": {"query": "query: ", "passage": "passage: "},
}


class DenseRetriever:
    def __init__(self, model_name: str, batch_size: int = 64):
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.prefix = MODELS[model_name]
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # На видеокарте считаем в float16: вдвое меньше памяти и быстрее,
        # а на качество поиска это практически не влияет.
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = SentenceTransformer(
            model_name, device=self.device, model_kwargs={"torch_dtype": dtype}
        )

    def count_truncated(self, texts: list[str]) -> int:
        """Сколько фрагментов длиннее окна модели (max_seq_length токенов).

        Всё, что не влезает, модель просто не видит: если ответ в хвосте
        длинного абзаца, плотный поиск его не найдёт.
        """
        limit = self.model.max_seq_length
        lengths = [
            len(ids)
            for ids in self.model.tokenizer([self.prefix["passage"] + t for t in texts])["input_ids"]
        ]
        return sum(n > limit for n in lengths)

    def _encode(self, texts: list[str], show_progress: bool) -> np.ndarray:
        # normalize_embeddings=True делает длину каждого вектора равной 1.
        # Тогда косинусная близость = обычное скалярное произведение (быстро).
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        ).astype(np.float32)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """Векторы фрагментов с кэшем на диске: пересчитывать каждый раз незачем."""
        slug = re.sub(r"[^\w.-]", "_", self.model_name)
        cache = EMBEDDINGS_DIR / f"{slug}_{len(texts)}.npy"
        if cache.exists():
            return np.load(cache)
        # Сортировка по длине: в одном батче оказываются тексты похожей длины,
        # и на «добивку» коротких до длины самого длинного уходит меньше времени.
        order = np.argsort([len(t) for t in texts])
        vectors = self._encode([self.prefix["passage"] + texts[i] for i in order], True)
        result = np.empty_like(vectors)
        result[order] = vectors  # возвращаем исходный порядок
        EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache, result)
        return result

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.prefix["query"] + t for t in texts], len(texts) > 100)
