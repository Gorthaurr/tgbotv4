from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from .llm_client import DualLLMClient, LLMClientError

logger = logging.getLogger(__name__)

URL_RE = re.compile(r"https?://[^\s)\]]+|www\.[^\s)\]]+", re.IGNORECASE)

_AUTOMATE_WORDS = (
    "пошаг", "шаг за шагом", "самому", "самостоятельно",
    "перейди", "пройти по сайту", "достигни", "используй поиск",
    "используй фильтр", "протык", "нажми", "кликни", "заполни",
    "авторизуйся", "войди", "step by step",
    "найди", "найти", "find", "поищи", "подбери",
    "введи", "ввести", "выбери", "выбрать",
)

_MONITOR_WORDS = (
    "следи", "мониторь", "мониторинг", "отслеживай", "уведомляй",
    "watch", "monitor", "track", "alert", "notify", "периодически",
    "каждые", "раз в",
)

_PARSE_WORDS = (
    "csv", "отчет", "отчёт", "собери", "выгруз", "парс",
    "таблиц", "список", "цен", "товар", "extract", "scrape",
)


@dataclass
class IntentResult:
    intent: str          # PARSE | AUTOMATE | MONITOR | UNKNOWN
    url: str | None
    goal: str | None

    @property
    def is_parse(self) -> bool:
        return self.intent == "PARSE"

    @property
    def is_automate(self) -> bool:
        return self.intent == "AUTOMATE"

    @property
    def is_monitor(self) -> bool:
        return self.intent == "MONITOR"

    @property
    def is_unknown(self) -> bool:
        return self.intent == "UNKNOWN"


def _extract_url(text: str) -> str | None:
    match = URL_RE.search(text)
    if not match:
        return None
    return match.group(0).rstrip(".,);]")


def _fallback_classify(text: str) -> IntentResult:
    """Rule-based classification when LLM is unavailable."""
    normalized = text.lower()
    url = _extract_url(text)
    goal = URL_RE.sub("", text, count=1).strip() or None

    if any(w in normalized for w in _MONITOR_WORDS):
        return IntentResult(intent="MONITOR", url=url, goal=goal)
    if any(w in normalized for w in _AUTOMATE_WORDS):
        return IntentResult(intent="AUTOMATE", url=url, goal=goal)
    if url and any(w in normalized for w in _PARSE_WORDS):
        return IntentResult(intent="PARSE", url=url, goal=goal)
    if url:
        return IntentResult(intent="PARSE", url=url, goal=goal)
    return IntentResult(intent="UNKNOWN", url=None, goal=None)


class IntentRouter:
    """
    Classifies user messages into one of:
      PARSE    — extract data from a URL
      AUTOMATE — browser automation (step-by-step actions)
      MONITOR  — periodic change detection
      UNKNOWN  — irrelevant message

    Uses GLM-4-Flash for classification (single cheap call).
    Falls back to regex heuristics when LLM is unavailable.
    """

    def __init__(self, llm: DualLLMClient) -> None:
        self._llm = llm

    async def classify(self, text: str) -> IntentResult:
        # Fast fallback if no LLM available
        if not self._llm.fast_enabled and not self._llm.main_enabled:
            logger.debug("IntentRouter: no LLM, using fallback")
            return _fallback_classify(text)

        try:
            raw = await self._llm.classify_intent(text)
            result = _parse_llm_response(raw, text)
            logger.debug(
                "IntentRouter LLM: intent=%s url=%s goal=%s",
                result.intent, result.url, result.goal,
            )
            return result
        except (LLMClientError, Exception) as exc:  # noqa: BLE001
            logger.warning("IntentRouter LLM failed, using fallback: %s", exc)
            return _fallback_classify(text)


def _parse_llm_response(raw: str, original_text: str) -> IntentResult:
    raw = raw.strip()

    # Strip markdown code blocks if present
    if raw.startswith("```"):
        raw = re.sub(r"```[a-z]*\n?", "", raw).strip().rstrip("`").strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Try extracting JSON object from text
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                return _fallback_classify(original_text)
        else:
            return _fallback_classify(original_text)

    intent = str(data.get("intent", "UNKNOWN")).upper()
    if intent not in {"PARSE", "AUTOMATE", "MONITOR", "UNKNOWN"}:
        intent = "UNKNOWN"

    url = data.get("url") or _extract_url(original_text)
    if url:
        url = str(url).strip()
        if not url.startswith(("http://", "https://")):
            url = "https://" + url

    goal_raw = data.get("goal")
    goal = str(goal_raw).strip() if goal_raw else None

    # If LLM said UNKNOWN but there's a URL → treat as PARSE
    if intent == "UNKNOWN" and url:
        intent = "PARSE"

    return IntentResult(intent=intent, url=url or None, goal=goal or None)
