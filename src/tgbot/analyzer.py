from __future__ import annotations

import logging
from time import perf_counter
from urllib.parse import urlparse

from .config import Settings
from .http_scraper import HTTPScraper
from .llm_client import DualLLMClient, LLMClientError
from .models import PageSnapshot
from .page_collector import PageCollector
from .pool import BrowserPool

logger = logging.getLogger(__name__)


def normalize_url(raw_url: str) -> str:
    candidate = raw_url.strip()
    if not candidate:
        raise ValueError("URL is empty.")
    if not candidate.startswith(("http://", "https://")):
        candidate = "https://" + candidate
    parsed = urlparse(candidate)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError("Invalid URL format.")
    return candidate


class HybridWebAnalyzer:
    """
    HTTP-first page analyzer:
      1. Try HTTPScraper (no browser, fast & cheap)
      2. If JS-rendered → BrowserPool + PageCollector
      3. Describe via DualLLMClient.describe() [GLM-4-Flash]
    """

    def __init__(self, settings: Settings, pool: BrowserPool, llm: DualLLMClient) -> None:
        self._settings = settings
        self._pool = pool
        self._llm = llm
        self._http_scraper = HTTPScraper(settings)
        self._collector = PageCollector(settings)

    async def collect_snapshot(self, raw_url: str) -> PageSnapshot:
        url = normalize_url(raw_url)
        started = perf_counter()
        logger.info("Analyzer.collect_snapshot url=%s", url)

        # Layer 1: HTTP-first (no browser)
        snapshot = await self._http_scraper.fetch(url)
        if snapshot is not None:
            logger.info(
                "Analyzer: HTTP path url=%s listings=%s elapsed=%.2fs",
                snapshot.final_url,
                len(snapshot.listing_items),
                perf_counter() - started,
            )
            return snapshot

        # Layer 2: Playwright via pool
        logger.info("Analyzer: browser path url=%s", url)
        async with self._pool.acquire() as context:
            snapshot = await self._collector.collect(url, context, take_screenshot=False)

        logger.info(
            "Analyzer: browser done url=%s listings=%s elapsed=%.2fs",
            snapshot.final_url,
            len(snapshot.listing_items),
            perf_counter() - started,
        )
        return snapshot

    async def describe_snapshot(self, snapshot: PageSnapshot) -> str:
        if self._llm.fast_enabled or self._llm.main_enabled:
            try:
                return await self._llm.describe(snapshot)
            except LLMClientError as exc:
                logger.warning("LLM describe failed url=%s: %s", snapshot.final_url, exc)

        return self._fallback_describe(snapshot)

    async def analyze_url(self, raw_url: str) -> str:
        snapshot = await self.collect_snapshot(raw_url)
        return await self.describe_snapshot(snapshot)

    @staticmethod
    def _fallback_describe(snapshot: PageSnapshot) -> str:
        title = (snapshot.title or "без названия").strip()
        excerpt = " ".join((snapshot.text_excerpt or "").split())
        if len(excerpt) > 360:
            excerpt = excerpt[:357].rstrip() + "..."

        actions: list[str] = []
        seen: set[str] = set()
        for element in snapshot.interactive_elements:
            label = (element.text or element.aria_label or element.placeholder or "").strip()
            if not label or len(label) < 2:
                continue
            if len(label) > 50:
                label = label[:47].rstrip() + "..."
            if element.tag in {"input", "textarea", "select"}:
                action = f'ввести данные в "{label}"'
            elif element.tag == "a":
                action = f'перейти по ссылке "{label}"'
            else:
                action = f'нажать "{label}"'
            if action in seen:
                continue
            seen.add(action)
            actions.append(action)
            if len(actions) >= 4:
                break

        action_text = (" Можно " + "; ".join(actions) + ".") if actions else ""
        listing_note = (
            f" Найдено карточек: {len(snapshot.listing_items)}."
            if snapshot.listing_items
            else ""
        )

        return (
            f'Вижу страницу "{title}". '
            f'{excerpt or "На странице есть контент и элементы интерфейса."}'
            f"{listing_note}{action_text}"
        )
