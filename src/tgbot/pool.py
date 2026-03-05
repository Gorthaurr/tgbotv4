from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from playwright.async_api import Browser, BrowserContext, async_playwright

from .config import Settings

logger = logging.getLogger(__name__)


class BrowserPool:
    """
    Pool of N persistent Chromium browsers.

    Instead of launching a new browser per request (expensive), callers
    acquire a fresh BrowserContext from a shared Browser instance and
    close it when done. The semaphore limits concurrency to pool_size.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._size = max(1, settings.browser_pool_size)
        self._sem: asyncio.Semaphore = asyncio.Semaphore(self._size)
        self._playwright = None
        self._browsers: list[Browser] = []
        self._browser_idx = 0
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        """Start playwright and launch browser instances."""
        logger.info("BrowserPool starting size=%s headless=%s", self._size, self._settings.browser_headless)
        self._playwright = await async_playwright().start()
        for i in range(self._size):
            browser = await self._playwright.chromium.launch(
                headless=self._settings.browser_headless,
            )
            self._browsers.append(browser)
            logger.debug("BrowserPool: browser[%s] started", i)
        logger.info("BrowserPool ready with %s browsers", len(self._browsers))

    async def stop(self) -> None:
        """Close all browsers and stop playwright."""
        logger.info("BrowserPool stopping %s browsers", len(self._browsers))
        for browser in self._browsers:
            try:
                await browser.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("BrowserPool browser.close() error: %s", exc)
        self._browsers.clear()
        if self._playwright:
            await self._playwright.stop()
            self._playwright = None
        logger.info("BrowserPool stopped")

    @asynccontextmanager
    async def acquire(self) -> AsyncGenerator[BrowserContext, None]:
        """
        Acquire a browser context from the pool.

        Usage:
            async with pool.acquire() as context:
                page = await context.new_page()
                ...
        """
        async with self._sem:
            # Round-robin browser selection
            async with self._lock:
                browser = self._browsers[self._browser_idx % len(self._browsers)]
                self._browser_idx += 1

            context = await browser.new_context(
                viewport={"width": 1440, "height": 900},
                java_script_enabled=True,
            )
            logger.debug("BrowserPool: context acquired")
            try:
                yield context
            finally:
                try:
                    await context.close()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("BrowserPool context.close() error: %s", exc)
                logger.debug("BrowserPool: context released")
