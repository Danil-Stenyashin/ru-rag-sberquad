"""Клиент LLM через OpenRouter.

OpenRouter принимает запросы в формате OpenAI Chat Completions, поэтому берём
официальный пакет openai и просто меняем адрес сервера (base_url). Тот же код
подойдёт и для других совместимых сервисов (Groq, локальный vLLM и т. д.).

Бесплатные модели ограничены по частоте запросов (порядка 20 в минуту) и по
числу запросов в день. Поэтому здесь:
- пауза между запросами, чтобы не упираться в минутный лимит;
- при ошибке 429 (слишком много запросов) — ждём и повторяем;
- если лимит не отпускает, выбрасываем DailyLimitError: вызывающий код
  сохраняет прогресс и продолжит завтра.
"""

import os
import time

import openai
from dotenv import load_dotenv

from config import DEFAULT_LLM_MODEL, ENV_PATH, OPENROUTER_BASE_URL


class DailyLimitError(RuntimeError):
    """Лимит запросов исчерпан и за несколько минут ожидания не восстановился."""


class LLM:
    def __init__(self, min_interval: float = 3.5, max_wait_attempts: int = 5, empty_retries: int = 2):
        load_dotenv(ENV_PATH)
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise SystemExit(
                f"Нет OPENROUTER_API_KEY. Скопируйте .env.example в .env и впишите ключ "
                f"с https://openrouter.ai/keys (файл: {ENV_PATH})"
            )
        self.model = os.getenv("OPENROUTER_MODEL") or DEFAULT_LLM_MODEL
        # max_retries=2: SDK сам повторит запрос при сетевом сбое или 5xx.
        self.client = openai.OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key, timeout=120)
        self.min_interval = min_interval  # 3.5 с между запросами ≈ 17 запросов в минуту
        self.max_wait_attempts = max_wait_attempts
        self.empty_retries = empty_retries
        self._last_call = 0.0

    def ask(self, system: str, user: str, max_tokens: int = 2000) -> str:
        """max_tokens с запасом: многие бесплатные модели «рассуждающие» — до ответа
        они тратят сотни скрытых токенов на рассуждение. Тесный лимит обрезал бы
        рассуждение и давал пустой ответ.

        Бесплатные сервисы иногда возвращают пустой ответ без ошибки — тогда
        переспрашиваем: при повторе модель обычно отвечает нормально."""
        answer = ""
        for _ in range(1 + self.empty_retries):
            answer = self._ask_once(system, user, max_tokens)
            if answer:
                break
            print("  пустой ответ — переспрашиваю")
        return answer

    def _ask_once(self, system: str, user: str, max_tokens: int) -> str:
        for attempt in range(1, self.max_wait_attempts + 1):
            # Держим паузу с прошлого запроса.
            time.sleep(max(0.0, self.min_interval - (time.monotonic() - self._last_call)))
            self._last_call = time.monotonic()
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    # temperature=0 — модель выбирает самый вероятный ответ.
                    # Для оценки важна воспроизводимость, а не разнообразие.
                    temperature=0,
                    # Ответ — короткий фрагмент; лимит защищает от «простыни».
                    max_tokens=max_tokens,
                )
                return (response.choices[0].message.content or "").strip()
            except openai.RateLimitError as exc:
                # OpenRouter кладёт причину в metadata.raw. Бывает два случая:
                # исчерпан ваш лимит или общий пул бесплатной модели у поставщика
                # (limit_source: upstream_provider_shared_pool) — его тратят все
                # пользователи сразу, тогда поможет только другая модель.
                body = exc.body if isinstance(exc.body, dict) else {}
                reason = (body.get("metadata") or {}).get("raw") or body.get("message") or str(exc)
                if "per-day" in str(reason):
                    # Дневной лимит аккаунта: до завтра ждать бессмысленно.
                    raise DailyLimitError(f"Исчерпан дневной лимит: {str(reason)[:150]}") from exc
                wait = 30 * attempt
                print(f"  429: {str(reason)[:150]}")
                print(f"  жду {wait} с (попытка {attempt}/{self.max_wait_attempts})")
                time.sleep(wait)
        raise DailyLimitError(
            "Лимит запросов не восстанавливается (свой дневной или общий пул модели — см. причину выше). "
            "Попробуйте позже или другую модель (OPENROUTER_MODEL в .env)."
        )
