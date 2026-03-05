from __future__ import annotations

import os
from dataclasses import dataclass
from math import ceil

from dotenv import load_dotenv


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Unrecognised boolean value: {value!r}")


def _as_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _as_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    return float(value.strip())


@dataclass(frozen=True)
class Settings:
    # ── Telegram ──────────────────────────────────────────────────────────────
    telegram_bot_token: str
    telegram_chat_id: str

    # ── Main LLM (GLM-5) — browser planning, automation ──────────────────────
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    llm_timeout_sec: int
    llm_temperature: float
    llm_max_tokens: int

    # ── Fast LLM (GLM-4-Flash) — routing, extraction, monitoring ─────────────
    llm_fast_api_key: str
    llm_fast_base_url: str
    llm_fast_model: str
    llm_fast_timeout_sec: int

    # ── Browser ───────────────────────────────────────────────────────────────
    browser_headless: bool
    browser_stealth: bool
    request_timeout_sec: int
    page_wait_ms: int
    max_interactive_elements: int
    max_snippets: int

    # ── Browser pool ──────────────────────────────────────────────────────────
    browser_pool_size: int          # concurrent Playwright contexts

    # ── Task queue ────────────────────────────────────────────────────────────
    task_queue_workers: int         # parallel task workers

    # ── Agent ─────────────────────────────────────────────────────────────────
    max_iterations: int

    # ── Monitoring ────────────────────────────────────────────────────────────
    monitor_db_path: str
    monitor_default_interval: int   # minutes

    # ── Snapshot cache ────────────────────────────────────────────────────────
    snapshot_cache_ttl_sec: int

    # ── Proxy ─────────────────────────────────────────────────────────────────
    telegram_proxy: str             # e.g. socks5://host:port or http://host:port

    # ── Storage ───────────────────────────────────────────────────────────────
    data_dir: str
    log_level: str
    log_file: str

    # ── Derived ───────────────────────────────────────────────────────────────
    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key.strip())

    @property
    def llm_fast_enabled(self) -> bool:
        return bool(self.llm_fast_api_key.strip())

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()

        # Telegram
        telegram_bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if not telegram_bot_token:
            raise ValueError("TELEGRAM_BOT_TOKEN is required.")
        telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

        # Main LLM — GLM-5
        zhipu_key = os.getenv("ZHIPU_API_KEY", "").strip()
        llm_api_key = os.getenv("LLM_API_KEY", "").strip() or zhipu_key
        llm_model = os.getenv("LLM_MODEL", "").strip() or ("glm-5" if zhipu_key else "gpt-4.1-mini")
        llm_base_url = os.getenv("LLM_BASE_URL", "").strip()
        if not llm_base_url:
            llm_base_url = (
                "https://open.bigmodel.cn/api/paas/v4" if zhipu_key else "https://api.openai.com/v1"
            )

        # Fast LLM — GLM-4-Flash
        zhipu_flash_key = os.getenv("ZHIPU_API_KEY_FLASH", "").strip()
        llm_fast_api_key = os.getenv("LLM_FAST_API_KEY", "").strip() or zhipu_flash_key or llm_api_key
        llm_fast_model = os.getenv("LLM_MODEL_FAST", "").strip() or (
            "glm-4-flash" if zhipu_flash_key else llm_model
        )
        llm_fast_base_url = os.getenv("LLM_FAST_BASE_URL", "").strip()
        if not llm_fast_base_url:
            llm_fast_base_url = (
                "https://open.bigmodel.cn/api/paas/v4" if zhipu_flash_key else llm_base_url
            )

        # Browser timeout
        request_timeout_sec = _as_int(os.getenv("REQUEST_TIMEOUT_SEC"), 0)
        if request_timeout_sec <= 0:
            browser_timeout_ms = _as_int(os.getenv("BROWSER_TIMEOUT"), 30_000)
            request_timeout_sec = max(1, ceil(browser_timeout_ms / 1000))

        data_dir = os.getenv("DATA_DIR", "./data").strip()

        return cls(
            telegram_bot_token=telegram_bot_token,
            telegram_chat_id=telegram_chat_id,
            # Main LLM
            llm_api_key=llm_api_key,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            llm_timeout_sec=_as_int(os.getenv("LLM_TIMEOUT_SEC"), 90),
            llm_temperature=_as_float(os.getenv("LLM_TEMPERATURE"), 0.2),
            llm_max_tokens=_as_int(os.getenv("LLM_MAX_TOKENS"), 1200),
            # Fast LLM
            llm_fast_api_key=llm_fast_api_key,
            llm_fast_base_url=llm_fast_base_url,
            llm_fast_model=llm_fast_model,
            llm_fast_timeout_sec=_as_int(os.getenv("LLM_FAST_TIMEOUT_SEC"), 30),
            # Browser
            browser_headless=_as_bool(os.getenv("BROWSER_HEADLESS"), False),
            browser_stealth=_as_bool(os.getenv("BROWSER_STEALTH"), False),
            request_timeout_sec=request_timeout_sec,
            page_wait_ms=_as_int(os.getenv("PAGE_WAIT_MS"), 1500),
            max_interactive_elements=_as_int(
                os.getenv("MAX_INTERACTIVE_ELEMENTS") or os.getenv("SNAPSHOT_MAX_ELEMENTS"),
                120,
            ),
            max_snippets=_as_int(os.getenv("MAX_SNIPPETS"), 18),
            # Pool & queue
            browser_pool_size=_as_int(os.getenv("BROWSER_POOL_SIZE"), 1),
            task_queue_workers=_as_int(os.getenv("TASK_QUEUE_WORKERS"), 5),
            # Agent
            max_iterations=_as_int(os.getenv("MAX_ITERATIONS"), 20),
            # Monitoring
            monitor_db_path=os.getenv("MONITOR_DB", f"{data_dir}/monitors.db").strip(),
            monitor_default_interval=_as_int(os.getenv("MONITOR_DEFAULT_INTERVAL"), 30),
            # Cache
            snapshot_cache_ttl_sec=_as_int(os.getenv("SNAPSHOT_CACHE_TTL"), 300),
            # Proxy
            telegram_proxy=os.getenv("TELEGRAM_PROXY", "").strip(),
            # Storage
            data_dir=data_dir,
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
            log_file=os.getenv("LOG_FILE", "./logs/bot.log").strip(),
        )
