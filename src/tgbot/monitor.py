from __future__ import annotations

import hashlib
import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from .config import Settings
from .http_scraper import HTTPScraper
from .llm_client import DualLLMClient, LLMClientError
from .storage import SQLiteStorage

logger = logging.getLogger(__name__)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


class MonitorScheduler:
    """
    Schedules periodic URL checks for all active monitors.

    Flow per check:
      1. Fetch page text via HTTPScraper (cheap, no browser)
      2. Compare SHA-256 hash of text with stored hash
      3. If changed → ask LLM to explain what changed (1 call, GLM-4-Flash)
      4. Send Telegram notification to the user
    """

    def __init__(
        self,
        settings: Settings,
        storage: SQLiteStorage,
        llm: DualLLMClient,
        scraper: HTTPScraper,
    ) -> None:
        self._settings = settings
        self._storage = storage
        self._llm = llm
        self._scraper = scraper
        self._scheduler = AsyncIOScheduler()
        self._bot = None  # set in start()

    async def start(self, bot) -> None:  # type: ignore[type-arg]
        """Load all active monitors and schedule their jobs."""
        self._bot = bot
        monitors = await self._storage.list_all_active()
        for monitor in monitors:
            self._add_job(monitor.id, monitor.interval_minutes)
        self._scheduler.start()
        logger.info(
            "MonitorScheduler started with %s active monitors", len(monitors)
        )

    async def stop(self) -> None:
        self._scheduler.shutdown(wait=False)
        logger.info("MonitorScheduler stopped")

    def add_job(self, monitor_id: int, interval_minutes: int) -> None:
        """Schedule a new monitor job (called after /monitor command)."""
        self._add_job(monitor_id, interval_minutes)
        logger.info(
            "MonitorScheduler: added job monitor_id=%s interval=%sm",
            monitor_id, interval_minutes,
        )

    def remove_job(self, monitor_id: int) -> None:
        """Remove a scheduled job (called after /stop command)."""
        job_id = f"monitor_{monitor_id}"
        if self._scheduler.get_job(job_id):
            self._scheduler.remove_job(job_id)
            logger.info("MonitorScheduler: removed job monitor_id=%s", monitor_id)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _add_job(self, monitor_id: int, interval_minutes: int) -> None:
        job_id = f"monitor_{monitor_id}"
        # Remove existing job first to avoid duplicates
        if self._scheduler.get_job(job_id):
            self._scheduler.remove_job(job_id)
        self._scheduler.add_job(
            self._check,
            "interval",
            minutes=max(1, interval_minutes),
            args=[monitor_id],
            id=job_id,
            replace_existing=True,
            misfire_grace_time=60,
        )

    async def _check(self, monitor_id: int) -> None:
        """Scheduled callback: fetch page, compare hash, notify if changed."""
        monitor = await self._storage.get_monitor(monitor_id)
        if not monitor or not monitor.active:
            self.remove_job(monitor_id)
            return

        logger.debug("MonitorScheduler check monitor_id=%s url=%s", monitor_id, monitor.url)

        result = await self._scraper.fetch_text(monitor.url)
        if result is None:
            logger.warning(
                "MonitorScheduler: fetch failed monitor_id=%s url=%s", monitor_id, monitor.url
            )
            return

        _, new_text = result
        new_hash = _text_hash(new_text)

        if monitor.last_hash is None:
            # First check — just store baseline
            await self._storage.update_monitor_check(monitor_id, new_hash, new_text)
            logger.info(
                "MonitorScheduler: baseline stored monitor_id=%s url=%s", monitor_id, monitor.url
            )
            return

        if new_hash == monitor.last_hash:
            logger.debug("MonitorScheduler: no change monitor_id=%s url=%s", monitor_id, monitor.url)
            return

        # Page changed — explain and notify
        logger.info(
            "MonitorScheduler: CHANGE detected monitor_id=%s url=%s", monitor_id, monitor.url
        )
        await self._storage.update_monitor_check(monitor_id, new_hash, new_text)

        explanation = await self._build_explanation(monitor.url, monitor.last_text or "", new_text)
        await self._notify(monitor.chat_id, monitor.url, monitor.description, explanation)

    async def _build_explanation(self, url: str, old_text: str, new_text: str) -> str:
        try:
            return await self._llm.explain_diff(url, old_text, new_text)
        except LLMClientError as exc:
            logger.warning("MonitorScheduler: LLM explain_diff failed: %s", exc)
            return "Содержимое страницы изменилось (подробности недоступны)."

    async def _notify(
        self,
        chat_id: int,
        url: str,
        description: str,
        explanation: str,
    ) -> None:
        if not self._bot:
            return
        label = description or url
        text = (
            f"🔔 *Изменение на странице*\n"
            f"[{label}]({url})\n\n"
            f"{explanation}"
        )
        try:
            await self._bot.send_message(
                chat_id,
                text,
                parse_mode="Markdown",
                disable_web_page_preview=True,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "MonitorScheduler: send_message failed chat_id=%s: %s", chat_id, exc
            )
