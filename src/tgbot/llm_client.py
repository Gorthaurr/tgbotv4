from __future__ import annotations

import base64
import json
import logging
from time import perf_counter
from typing import Any

import httpx

from .config import Settings
from .models import PageSnapshot

logger = logging.getLogger(__name__)


class LLMClientError(RuntimeError):
    """Raised when the LLM API fails."""


class _BaseLLMClient:
    """Single-model OpenAI-compatible client."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout_sec: int,
        temperature: float,
        max_tokens: int,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout_sec = timeout_sec
        self._temperature = temperature
        self._max_tokens = max_tokens

    @property
    def enabled(self) -> bool:
        return bool(self._api_key.strip())

    @property
    def model(self) -> str:
        return self._model

    def _is_zhipu(self) -> bool:
        return "bigmodel.cn" in self._base_url.lower()

    def _is_glm5(self) -> bool:
        return self._model.lower().startswith("glm-5")

    def _extra_payload(self) -> dict[str, Any]:
        """GLM-5 thinking disabled to keep responses concise."""
        if self._is_zhipu() and self._is_glm5():
            return {"thinking": {"type": "disabled"}}
        return {}

    async def call(
        self,
        system_prompt: str,
        user_text: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        if not self.enabled:
            raise LLMClientError(f"LLM {self._model!r} is disabled (empty api_key).")

        payload: dict[str, Any] = {
            "model": self._model,
            "temperature": temperature if temperature is not None else self._temperature,
            "max_tokens": max_tokens if max_tokens is not None else self._max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            **self._extra_payload(),
        }

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        endpoint = f"{self._base_url}/chat/completions"
        timeout = httpx.Timeout(timeout=self._timeout_sec)

        started = perf_counter()
        logger.debug("LLM call model=%s chars=%s", self._model, len(user_text))
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(endpoint, headers=headers, json=payload)
        logger.debug(
            "LLM response model=%s status=%s elapsed=%.2fs",
            self._model,
            response.status_code,
            perf_counter() - started,
        )

        if response.status_code >= 400:
            raise LLMClientError(f"LLM API {response.status_code}: {response.text[:400]}")

        body = response.json()
        text = _extract_content(body)
        if not text:
            raise LLMClientError("LLM returned empty content.")
        return text.strip()

    async def call_with_image(
        self,
        system_prompt: str,
        user_text: str,
        image_bytes: bytes,
        *,
        max_tokens: int | None = None,
    ) -> str:
        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        content: list[dict[str, Any]] = [
            {"type": "text", "text": user_text},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_b64}", "detail": "low"},
            },
        ]
        payload: dict[str, Any] = {
            "model": self._model,
            "temperature": self._temperature,
            "max_tokens": max_tokens if max_tokens is not None else self._max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            **self._extra_payload(),
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        timeout = httpx.Timeout(timeout=self._timeout_sec)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                f"{self._base_url}/chat/completions", headers=headers, json=payload
            )
        if response.status_code >= 400:
            raise LLMClientError(f"LLM API {response.status_code}: {response.text[:400]}")
        text = _extract_content(response.json())
        if not text:
            raise LLMClientError("LLM vision returned empty content.")
        return text.strip()


def _extract_content(body: dict[str, Any]) -> str:
    choices = body.get("choices", [])
    if not choices:
        return ""
    message = choices[0].get("message", {})
    content = message.get("content", "")
    if isinstance(content, str):
        if content.strip():
            return content
        return str(message.get("reasoning_content", ""))
    if isinstance(content, list):
        return "\n".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    return ""


class DualLLMClient:
    """
    Two-tier LLM client:
      _main (GLM-5)       — browser action planning (heavy reasoning)
      _fast (GLM-4-Flash) — intent routing, extraction, descriptions (cheap)
    """

    def __init__(self, settings: Settings) -> None:
        self._main = _BaseLLMClient(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            timeout_sec=settings.llm_timeout_sec,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        self._fast = _BaseLLMClient(
            api_key=settings.llm_fast_api_key,
            base_url=settings.llm_fast_base_url,
            model=settings.llm_fast_model,
            timeout_sec=settings.llm_fast_timeout_sec,
            temperature=0.1,
            max_tokens=800,
        )
        self._settings = settings

    @property
    def main_enabled(self) -> bool:
        return self._main.enabled

    @property
    def fast_enabled(self) -> bool:
        return self._fast.enabled

    def _fast_or_main(self) -> _BaseLLMClient:
        return self._fast if self._fast.enabled else self._main

    # ── Public API ────────────────────────────────────────────────────────────

    async def plan_action(self, system_prompt: str, user_text: str) -> str:
        """Browser automation step — GLM-5 (main)."""
        return await self._main.call(system_prompt, user_text, max_tokens=700, temperature=0.1)

    async def classify_intent(self, text: str) -> str:
        """Intent classification — GLM-4-Flash (fast, cheap)."""
        system = (
            "You are an intent classifier for a web-scraping Telegram bot. "
            "Return ONLY valid JSON: {\"intent\": \"PARSE|AUTOMATE|MONITOR|UNKNOWN\", "
            "\"url\": \"<url or null>\", \"goal\": \"<goal or null>\"}. No markdown."
        )
        user = (
            f"Classify this user message:\n{text}\n\n"
            "PARSE — extract/scrape data already visible on a SPECIFIC page URL.\n"
            "AUTOMATE — requires browser interaction: search, navigate, find items, "
            "click links, fill forms, use filters. Use when the user asks to FIND "
            "(найди/найти) something by searching or navigating through a site.\n"
            "MONITOR — periodically watch a URL for changes.\n"
            "UNKNOWN — none of the above or no URL present."
        )
        return await self._fast_or_main().call(system, user, max_tokens=150, temperature=0.0)

    async def describe(self, snapshot: PageSnapshot) -> str:
        """Natural-language page description — GLM-4-Flash (fast)."""
        system = (
            "Ты помощник, кратко описывающий веб-страницу на русском языке. "
            "Пиши просто, как человек. Без JSON, таблиц и технических заголовков."
        )
        payload = {
            "requested_url": snapshot.requested_url,
            "final_url": snapshot.final_url,
            "title": snapshot.title,
            "text_excerpt": snapshot.text_excerpt,
            "dom_stats": snapshot.dom_stats,
            "accessibility_summary": snapshot.accessibility_summary[:60],
            "interactive_index": [e.to_compact_line() for e in snapshot.interactive_elements[:60]],
            "listings_sample": [item.to_dict() for item in snapshot.listing_items[:40]],
        }
        user = (
            "Опиши в 3-6 предложениях, что видишь на странице. "
            "Начни с «Вижу ...». Укажи назначение и 2-4 доступных действия.\n\n"
            f"Снимок:\n{json.dumps(payload, ensure_ascii=False)}"
        )
        client = self._fast_or_main()
        try:
            return await client.call(system, user)
        except LLMClientError as exc:
            logger.warning("describe() fast LLM failed, trying main: %s", exc)
            if self._main.enabled and client is not self._main:
                return await self._main.call(system, user)
            raise

    async def explain_diff(self, url: str, old_text: str, new_text: str) -> str:
        """Explain what changed on a monitored page — GLM-4-Flash (fast)."""
        system = "Ты помощник, объясняющий изменения на веб-странице на русском. Коротко и ясно."
        user = (
            f"Страница: {url}\n\n"
            f"Было:\n{old_text[:1200]}\n\n"
            f"Стало:\n{new_text[:1200]}\n\n"
            "Что изменилось? Опиши в 2-4 предложениях."
        )
        return await self._fast_or_main().call(system, user, max_tokens=400)

    async def extract_structured(self, system_prompt: str, user_text: str) -> str:
        """Structured JSON extraction — GLM-4-Flash (fast)."""
        return await self._fast_or_main().call(
            system_prompt, user_text, max_tokens=1000, temperature=0.0
        )

    async def parse_property_filters(
        self, user_text: str, available_properties: list[str]
    ) -> str:
        """
        Ask GLM-4-Flash to extract property filters from natural language.

        Returns raw JSON string: [{"attr": "solommr", "op": "<=", "value": 1000}, ...]
        """
        system = (
            "You are a filter parser for a marketplace scraper bot.\n"
            "The user wants to filter items by their properties.\n"
            "Available data attributes on items: " + ", ".join(available_properties) + "\n\n"
            "Extract filter criteria from the user message.\n"
            "Return ONLY valid JSON array (no markdown, no explanation):\n"
            '[{"attr": "<attribute_name>", "op": "<operator>", "value": <number>}]\n\n'
            "Operators: <=, >=, <, >, ==, !=\n"
            'Russian hints: "до X" → <=, "от X" → >=, "больше X" → >, "меньше X" → <\n'
            "If no filters found, return: []"
        )
        return await self._fast_or_main().call(
            system, user_text, max_tokens=300, temperature=0.0
        )


# ── Backward-compat alias ─────────────────────────────────────────────────────
class OpenAICompatibleLLMClient(_BaseLLMClient):
    """Legacy class kept for any external references."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            timeout_sec=settings.llm_timeout_sec,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

    async def generate_report(self, snapshot: PageSnapshot) -> str:
        """Legacy: describe a snapshot."""
        payload = {
            "requested_url": snapshot.requested_url,
            "final_url": snapshot.final_url,
            "title": snapshot.title,
            "text_excerpt": snapshot.text_excerpt,
        }
        system = (
            "Ты помощник, кратко описывающий веб-страницу на русском языке. "
            "Пиши просто, без JSON и таблиц."
        )
        user = (
            "Опиши в 3-6 предложениях что видишь. Начни с «Вижу ...».\n\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        )
        return await self.call(system, user)
