"""
HttpxSession — custom aiogram session that uses httpx instead of aiohttp.

Why: aiohttp has a known bug with SSL on Windows ProactorEventLoop (Python 3.14+)
     where all HTTPS connections fail with WinError 64 / connection reset.
     httpx uses a different async I/O stack and works correctly.

Usage:
    from tgbot.httpx_session import HttpxSession
    bot = Bot(token=TOKEN, session=HttpxSession())
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any, cast

import httpx

from aiogram.client.session.base import BaseSession
from aiogram.exceptions import TelegramNetworkError
from aiogram.methods.base import TelegramType

if TYPE_CHECKING:
    from aiogram.client.bot import Bot
    from aiogram.methods import TelegramMethod
    from aiogram.types import InputFile

logger = logging.getLogger(__name__)


class HttpxSession(BaseSession):
    """
    aiogram session backed by httpx instead of aiohttp.

    Supports:
    - All Telegram Bot API methods (text + file uploads)
    - SOCKS5 / HTTP proxy via `proxy` parameter
    - SSL verification control (verify=False for local scraping bots)
    - File streaming (get_file etc.)
    """

    def __init__(
        self,
        proxy: str | None = None,
        verify: bool | str = True,
        **kwargs: Any,
    ) -> None:
        """
        :param proxy: Optional proxy URL (socks5://... or http://...)
        :param verify: SSL verification. True = use certifi, False = skip, str = CA bundle path
        :param kwargs: Passed to BaseSession (api, json_loads, json_dumps, timeout)
        """
        super().__init__(**kwargs)
        self._proxy = proxy
        self._verify = verify
        self._client: httpx.AsyncClient | None = None

    def _build_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            proxy=self._proxy,
            verify=self._verify,
            timeout=None,           # per-request timeouts set in make_request
            follow_redirects=True,
            http2=False,            # Telegram API doesn't need HTTP/2
        )

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = self._build_client()
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    # ── Request building ──────────────────────────────────────────────────────

    async def _build_request_data(
        self,
        bot: "Bot",
        method: "TelegramMethod[TelegramType]",
    ) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
        """
        Returns (form_fields, file_fields) ready for httpx.post().

        form_fields: {key: str_value}   — regular multipart text fields
        file_fields: {key: (filename, bytes)}  — binary file fields
        """
        raw_files: dict[str, "InputFile"] = {}
        form_fields: dict[str, str] = {}

        for key, value in method.model_dump(warnings=False).items():
            prepared = self.prepare_value(value, bot=bot, files=raw_files)
            if not prepared:          # skip None and empty string
                continue
            form_fields[key] = prepared  # always a string after prepare_value

        # Read file contents (InputFile.read is an async generator)
        file_fields: dict[str, tuple[str, bytes]] = {}
        for file_key, inp_file in raw_files.items():
            chunks: list[bytes] = []
            async for chunk in inp_file.read(bot):
                chunks.append(chunk)
            file_fields[file_key] = (inp_file.filename or file_key, b"".join(chunks))

        return form_fields, file_fields

    # ── BaseSession interface ─────────────────────────────────────────────────

    async def make_request(
        self,
        bot: "Bot",
        method: "TelegramMethod[TelegramType]",
        timeout: int | None = None,
    ) -> TelegramType:
        client = await self._get_client()
        url = self.api.api_url(token=bot.token, method=method.__api_method__)

        form_fields, file_fields = await self._build_request_data(bot, method)

        req_timeout = httpx.Timeout(
            self.timeout if timeout is None else float(timeout)
        )

        try:
            if file_fields:
                # Multipart with files: pass files separately so httpx
                # includes both text fields and binary file parts
                httpx_files = {
                    key: (filename, content)
                    for key, (filename, content) in file_fields.items()
                }
                resp = await client.post(
                    url,
                    data=form_fields,
                    files=httpx_files,
                    timeout=req_timeout,
                )
            else:
                resp = await client.post(
                    url,
                    data=form_fields,
                    timeout=req_timeout,
                )
        except httpx.TimeoutException as exc:
            raise TelegramNetworkError(
                method=method, message="Request timeout error"
            ) from exc
        except httpx.HTTPError as exc:
            raise TelegramNetworkError(
                method=method, message=f"{type(exc).__name__}: {exc}"
            ) from exc

        logger.debug(
            "Telegram API %s → %s", method.__api_method__, resp.status_code
        )

        response = self.check_response(
            bot=bot,
            method=method,
            status_code=resp.status_code,
            content=resp.text,
        )
        return cast(TelegramType, response.result)

    async def stream_content(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        timeout: int = 30,
        chunk_size: int = 65536,
        raise_for_status: bool = True,
    ) -> AsyncGenerator[bytes, None]:
        client = await self._get_client()
        async with client.stream(
            "GET",
            url,
            headers=headers or {},
            timeout=httpx.Timeout(timeout),
        ) as resp:
            if raise_for_status:
                resp.raise_for_status()
            async for chunk in resp.aiter_bytes(chunk_size):
                yield chunk
