"""Шаг 4: генерация ответов LLM по найденным фрагментам и оценка EM / F1.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe src\\evaluate_rag.py --dry-run     # показать промпт, без запросов
    .venv\\Scripts\\python.exe src\\evaluate_rag.py --limit 20    # первые 20 вопросов
    .venv\\Scripts\\python.exe src\\evaluate_rag.py               # вся выборка (300)
    .venv\\Scripts\\python.exe src\\evaluate_rag.py --context gold  # «идеальный поиск»

Режимы контекста:
- hybrid — честный RAG: топ-k фрагментов гибридного поиска;
- gold   — только правильный абзац. Показывает потолок генерации: если и здесь
           ошибки, виноват не поиск, а модель или промпт.

Ответы пишутся построчно в results/predictions/*.jsonl. При повторном запуске
уже отвеченные вопросы пропускаются — можно продолжить после дневного лимита.
"""

import argparse
import json
import re
import sys

import numpy as np

from config import CHUNKS_PATH, PREDICTIONS_DIR, QUESTIONS_SAMPLE_PATH, RESULTS_DIR
from qa_metrics import best_score, exact_match, f1
from rag import NO_ANSWER, SYSTEM_PROMPT, build_user_message, clean_answer

sys.stdout.reconfigure(encoding="utf-8")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", choices=["hybrid", "gold"], default="hybrid")
    parser.add_argument("--k", type=int, default=5, help="сколько фрагментов давать модели")
    parser.add_argument("--limit", type=int, default=None, help="сколько вопросов из выборки взять")
    parser.add_argument("--dry-run", action="store_true", help="показать промпт и выйти")
    args = parser.parse_args()

    chunks = read_jsonl(CHUNKS_PATH)
    questions = read_jsonl(QUESTIONS_SAMPLE_PATH)[: args.limit]
    pos = {c["chunk_id"]: i for i, c in enumerate(chunks)}

    if not args.dry_run:
        from llm import LLM, DailyLimitError

        llm = LLM()  # проверяет ключ сразу, до долгой загрузки моделей поиска

    # 1. Поиск — сразу для всех вопросов, пачкой (быстро, без LLM).
    if args.context == "hybrid":
        from retriever import HybridRetriever

        retrieved = HybridRetriever(chunks).search([q["question"] for q in questions], k=args.k)
    else:
        retrieved = [[pos[q["chunk_id"]]] for q in questions]

    if args.dry_run:
        q, idx = questions[0], retrieved[0]
        print("=== SYSTEM ===\n" + SYSTEM_PROMPT)
        print("\n=== USER ===\n" + build_user_message(q["question"], [chunks[i]["text"] for i in idx]))
        print(f"\n=== Эталон: {q['answers']} | правильный абзац в контексте: {pos[q['chunk_id']] in idx}")
        return

    slug = re.sub(r"[^\w.-]", "_", llm.model)
    suffix = f"k{args.k}" if args.context == "hybrid" else ""
    pred_path = PREDICTIONS_DIR / f"{slug}_{args.context}{suffix}.jsonl"
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    # Пустые ответы (сбой сервиса) не считаем сделанными — переспросим их.
    done = {p["question_id"] for p in read_jsonl(pred_path) if p["prediction"]} if pred_path.exists() else set()
    todo = [(q, idx) for q, idx in zip(questions, retrieved) if q["question_id"] not in done]
    print(f"Модель: {llm.model}. Уже есть ответов: {len(done)}, осталось: {len(todo)}")

    # 2. Генерация — по одному вопросу, каждый ответ сразу дописываем в файл.
    with open(pred_path, "a", encoding="utf-8") as out:
        for n, (q, idx) in enumerate(todo, start=1):
            contexts = [chunks[i]["text"] for i in idx]
            try:
                raw = llm.ask(SYSTEM_PROMPT, build_user_message(q["question"], contexts))
            except DailyLimitError as exc:
                print(f"\n{exc}\nПрогресс сохранён в {pred_path}. Запустите скрипт позже — он продолжит.")
                break
            record = {
                "question_id": q["question_id"],
                "question": q["question"],
                "answers": q["answers"],
                "prediction": clean_answer(raw),
                "raw": raw,
                "gold_in_context": pos[q["chunk_id"]] in idx,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()  # чтобы при обрыве не потерять уже полученные ответы
            print(f"[{n}/{len(todo)}] {q['question'][:60]} → {record['prediction'][:60]}")

    # 3. Метрики — по всем накопленным ответам (только по вопросам текущей выборки).
    wanted = {q["question_id"] for q in questions}
    # Если вопрос переспрашивали, в файле несколько записей — берём последнюю.
    latest = {p["question_id"]: p for p in read_jsonl(pred_path) if p["question_id"] in wanted}
    preds = list(latest.values())
    if not preds:
        return
    em = np.array([best_score(exact_match, p["prediction"], p["answers"]) for p in preds])
    f = np.array([best_score(f1, p["prediction"], p["answers"]) for p in preds])
    hit = np.array([p["gold_in_context"] for p in preds])
    refused = np.array([p["prediction"].lower() == NO_ANSWER for p in preds])

    summary = {
        "model": llm.model,
        "context": args.context,
        "k": args.k if args.context == "hybrid" else 1,
        "n": len(preds),
        "exact_match": float(em.mean()),
        "f1": float(f.mean()),
        "gold_in_context": float(hit.mean()),
        "no_answer_rate": float(refused.mean()),
        # Разбивка ошибок: когда нужный абзац был в контексте и когда его не было.
        "f1_when_gold_in_context": float(f[hit].mean()) if hit.any() else None,
        "f1_when_gold_missing": float(f[~hit].mean()) if (~hit).any() else None,
    }
    print(f"\nОтветов: {summary['n']}  EM: {summary['exact_match']:.3f}  F1: {summary['f1']:.3f}")
    print(f"Правильный абзац в контексте: {summary['gold_in_context']:.3f}, «{NO_ANSWER}»: {summary['no_answer_rate']:.3f}")

    print("\n=== Примеры, где F1 < 0.5 ===")
    for i in np.flatnonzero(f < 0.5)[:8]:
        p = preds[i]
        print(f"- {p['question']}\n  модель: {p['prediction']}\n  эталон: {p['answers'][0]}  (абзац в контексте: {p['gold_in_context']})")

    out_path = RESULTS_DIR / f"rag_{pred_path.stem}.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nМетрики сохранены в {out_path}")


if __name__ == "__main__":
    main()
