"""Метрики качества ответа: Exact Match и F1 — как в официальной оценке SQuAD.

Сравниваем ответ модели с эталонными ответами из датасета. Перед сравнением
оба текста нормализуем, чтобы не штрафовать за регистр, пунктуацию и «ё».
"""

import re
from collections import Counter

_PUNCT_RE = re.compile(r"[^\w\s]")


def normalize_answer(text: str) -> str:
    """Нижний регистр, «ё» → «е», без пунктуации, пробелы схлопнуты.

    В английском SQuAD ещё выкидывают артикли a/an/the — в русском их нет.
    """
    text = text.lower().replace("ё", "е")
    text = _PUNCT_RE.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> float:
    """1, если после нормализации строки совпали полностью, иначе 0. Строгая метрика."""
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1(prediction: str, gold: str) -> float:
    """Пересечение слов ответа и эталона: гармоническое среднее точности и полноты.

    Ответ «в 1812 году» против эталона «1812» даёт EM = 0, но F1 = 0.5:
    смысл верный, просто лишние слова. F1 мягче и обычно информативнее EM.
    """
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def best_score(metric, prediction: str, golds: list[str]) -> float:
    """У вопроса может быть несколько эталонных ответов — берём лучший результат."""
    return max(metric(prediction, g) for g in golds)
