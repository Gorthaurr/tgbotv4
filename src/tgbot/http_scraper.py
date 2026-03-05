from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx
from bs4 import BeautifulSoup

from .config import Settings
from .models import PageSnapshot
from .page_collector import build_snapshot_from_raw

logger = logging.getLogger(__name__)

_SPA_THRESHOLD_CHARS = 150    # less meaningful text → likely JS-rendered
_MAX_SCRIPT_RATIO = 0.6       # if >60 % of content is in <script> tags → SPA
_HTTP_TIMEOUT = 15            # seconds

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
}


@dataclass
class HTTPResult:
    snapshot: PageSnapshot
    via_browser: bool = False


def _normalize_url(url: str) -> str:
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    return url


def _is_spa(html: str) -> bool:
    """
    Heuristic: decide whether the page needs a real browser.

    Returns True (needs browser) when:
    - Visible text is too short (JS renders content dynamically)
    - Content is dominated by <script> tags
    """
    soup = BeautifulSoup(html, "html.parser")

    # Remove script/style noise
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()

    visible_text = " ".join(soup.get_text(" ", strip=True).split())
    if len(visible_text) < _SPA_THRESHOLD_CHARS:
        logger.debug("is_spa=True: visible_text_len=%s < %s", len(visible_text), _SPA_THRESHOLD_CHARS)
        return True

    # Check script-to-total ratio in raw HTML
    total_len = max(len(html), 1)
    script_len = sum(len(str(s)) for s in BeautifulSoup(html, "html.parser").find_all("script"))
    ratio = script_len / total_len
    if ratio > _MAX_SCRIPT_RATIO:
        logger.debug("is_spa=True: script_ratio=%.2f > %.2f", ratio, _MAX_SCRIPT_RATIO)
        return True

    return False


class HTTPScraper:
    """
    Lightweight HTTP-first page fetcher.

    Tries plain HTTP (httpx + BeautifulSoup) before touching a browser.
    Falls back to None when the page appears JS-rendered.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def fetch(self, url: str) -> PageSnapshot | None:
        """
        Try to fetch the page via HTTP without launching a browser.

        Returns:
            PageSnapshot — if successful and content is sufficient
            None         — if the page requires a browser (JS-rendered / network error)
        """
        url = _normalize_url(url)
        logger.info("HTTPScraper fetch url=%s", url)

        try:
            async with httpx.AsyncClient(
                timeout=_HTTP_TIMEOUT,
                follow_redirects=True,
                headers=_BROWSER_HEADERS,
                verify=False,  # noqa: S501 — local scraping bot
            ) as client:
                response = await client.get(url)
        except Exception as exc:  # noqa: BLE001
            logger.info("HTTPScraper network error url=%s: %s", url, exc)
            return None

        content_type = response.headers.get("content-type", "").lower()
        if "text/html" not in content_type and "application/xhtml" not in content_type:
            logger.info("HTTPScraper non-HTML content_type=%s url=%s", content_type, url)
            return None

        html = response.text
        final_url = str(response.url)

        if _is_spa(html):
            logger.info("HTTPScraper detected SPA, browser required url=%s", url)
            return None

        soup = BeautifulSoup(html, "html.parser")
        title_tag = soup.find("title")
        title = title_tag.get_text(strip=True) if title_tag else ""

        snapshot = build_snapshot_from_raw(
            requested_url=url,
            final_url=final_url,
            status_code=response.status_code,
            title=title,
            html=html,
            a11y_snapshot=None,
            interactive_raw=None,
            screenshot_bytes=b"",
            max_interactive_elements=self._settings.max_interactive_elements,
            max_snippets=self._settings.max_snippets,
        )
        logger.info(
            "HTTPScraper success url=%s status=%s listings=%s text_len=%s",
            final_url,
            response.status_code,
            len(snapshot.listing_items),
            len(snapshot.text_excerpt),
        )
        return snapshot

    async def fetch_text(self, url: str) -> tuple[str, str] | None:
        """
        Lightweight fetch that returns (final_url, visible_text).
        Used by MonitorScheduler for hash-based change detection.
        """
        url = _normalize_url(url)
        try:
            async with httpx.AsyncClient(
                timeout=_HTTP_TIMEOUT,
                follow_redirects=True,
                headers=_BROWSER_HEADERS,
                verify=False,  # noqa: S501
            ) as client:
                response = await client.get(url)
        except Exception as exc:  # noqa: BLE001
            logger.debug("HTTPScraper.fetch_text error url=%s: %s", url, exc)
            return None

        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = " ".join(soup.get_text(" ", strip=True).split())
        return str(response.url), text
