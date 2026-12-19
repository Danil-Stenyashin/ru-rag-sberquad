"""Разбивка текста на слова и нормализация слов для лексического поиска.

BM25 сравнивает слова вопроса и абзаца буквально. В русском у слова много форм
(«планета», «планеты», «планетой»), и без нормализации они не совпадут.
Здесь три варианта нормализации — их сравнивает src/evaluate_bm25.py.
"""

import re
from functools import lru_cache

import pymorphy3
import snowballstemmer

# \w в Python понимает Unicode, поэтому ловит и кириллицу, и латиницу, и цифры.
_WORD_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Нижний регистр, «ё» → «е», только слова и числа (пунктуация выбрасывается).

    «ё» заменяем, потому что в текстах её пишут непоследовательно:
    «её» и «ее» должны считаться одним словом.
    """
    return _WORD_RE.findall(text.lower().replace("ё", "е"))


_stemmer = snowballstemmer.stemmer("russian")
_morph = pymorphy3.MorphAnalyzer()


# lru_cache: в корпусе ~1.3 млн слов, но уникальных форм в разы меньше.
# Кэш считает каждую форму один раз — это ускоряет лемматизацию в десятки раз.
@lru_cache(maxsize=None)
def stem(word: str) -> str:
    """Стемминг: обрезает окончание по правилам (Snowball). Быстро, но грубо."""
    return _stemmer.stemWord(word)


@lru_cache(maxsize=None)
def lemma(word: str) -> str:
    """Лемматизация: начальная форма по словарю. Точнее стемминга, но медленнее.

    У слова может быть несколько разборов («стали» — глагол или металл);
    берём первый, самый вероятный — для поиска этого хватает.
    """
    return _morph.parse(word)[0].normal_form


# Варианты нормализации: имя → функция «текст → список токенов».
NORMALIZERS = {
    "raw": tokenize,
    "stem": lambda text: [stem(w) for w in tokenize(text)],
    "lemma": lambda text: [lemma(w) for w in tokenize(text)],
}
