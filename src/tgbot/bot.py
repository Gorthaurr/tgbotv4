from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from time import perf_counter
from typing import Iterable

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import FSInputFile, Message

from .httpx_session import HttpxSession

from .analyzer import HybridWebAnalyzer, normalize_url
from .browser_agent import AgentRunResult, BrowserGoalAgent
from .config import Settings
from .intent import IntentResult, IntentRouter
from .llm_client import DualLLMClient
from .logging_setup import setup_logging
from .monitor import MonitorScheduler
from .pool import BrowserPool
from .queue import TaskQueue
from .reporting import build_csv_report, is_report_request, parse_report_filter_smart
from .storage import SQLiteStorage

logger = logging.getLogger(__name__)

URL_RE = re.compile(r"(https?://[^\s]+|www\.[^\s]+)", re.IGNORECASE)


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_first_url(text: str) -> str | None:
    match = URL_RE.search(text)
    if not match:
        return None
    return match.group(1).rstrip(".,);]")


def remove_first_url(text: str) -> str:
    return URL_RE.sub("", text, count=1).strip()


def chunk_text(text: str, max_size: int = 3900) -> Iterable[str]:
    cursor = 0
    while cursor < len(text):
        end = min(cursor + max_size, len(text))
        if end < len(text):
            split_at = text.rfind("\n", cursor, end)
            if split_at > cursor + 200:
                end = split_at
        yield text[cursor:end]
        cursor = end


def _chat_allowed(settings: Settings, message: Message) -> bool:
    configured = settings.telegram_chat_id.strip()
    if not configured or configured.lower() == "your_chat_id":
        return True
    return str(message.chat.id) == configured


# ── Dispatcher factory ────────────────────────────────────────────────────────

def create_dispatcher(
    analyzer: HybridWebAnalyzer,
    agent: BrowserGoalAgent,
    router: IntentRouter,
    storage: SQLiteStorage,
    monitor_scheduler: MonitorScheduler,
    task_queue: TaskQueue,
    settings: Settings,
) -> Dispatcher:
    dp = Dispatcher()

    # ── /start ────────────────────────────────────────────────────────────────

    @dp.message(CommandStart())
    async def handle_start(message: Message) -> None:
        if not _chat_allowed(settings, message):
            return
        await message.answer(
            "👋 Привет! Я веб-агент.\n\n"
            "📄 *Парсинг:* пришли URL — опишу страницу или соберу CSV\n"
            "🤖 *Автоматизация:* `/agent <URL> <цель>`\n"
            "👁 *Мониторинг:* `/monitor <URL> [интервал_мин] [описание]`\n"
            "📋 *Мои мониторы:* `/monitors`\n"
            "🛑 *Остановить монитор:* `/stop <id>`",
            parse_mode="Markdown",
        )

    # ── /help ─────────────────────────────────────────────────────────────────

    @dp.message(Command("help"))
    async def handle_help(message: Message) -> None:
        if not _chat_allowed(settings, message):
            return
        await message.answer(
            "*Команды:*\n"
            "• URL → описание страницы\n"
            "• URL + «собери csv» → CSV-отчёт\n"
            "• `/agent URL цель` → пошаговая автоматизация\n"
            "• `/monitor URL 30 описание` → следить за страницей\n"
            "• `/monitors` → список мониторов\n"
            "• `/stop ID` → остановить монитор\n\n"
            f"LLM main: `{settings.llm_model}`\n"
            f"LLM fast: `{settings.llm_fast_model}`",
            parse_mode="Markdown",
        )

    # ── /agent ────────────────────────────────────────────────────────────────

    @dp.message(Command("agent"))
    async def handle_agent_command(message: Message) -> None:
        if not _chat_allowed(settings, message):
            return
        text = (message.text or "").strip()
        parts = text.split(maxsplit=1)
        if len(parts) < 2:
            await message.answer("Формат: `/agent <URL> <цель>`", parse_mode="Markdown")
            return
        query = parts[1].strip()
        raw_url = extract_first_url(query)
        if not raw_url:
            await message.answer("Не вижу URL в команде /agent.")
            return
        goal_text = remove_first_url(query) or "достигни цели"
        await _enqueue_agent(message, raw_url, goal_text, query, task_queue, agent, analyzer, storage, settings)

    # ── /monitor ──────────────────────────────────────────────────────────────

    @dp.message(Command("monitor"))
    async def handle_monitor(message: Message) -> None:
        if not _chat_allowed(settings, message):
            return
        text = (message.text or "").strip()
        parts = text.split(maxsplit=3)  # /monitor URL [interval] [description]
        if len(parts) < 2:
            await message.answer(
                "Формат: `/monitor <URL> [интервал_мин] [описание]`\n"
                "Пример: `/monitor https://example.com 30 цены на iPhone`",
                parse_mode="Markdown",
            )
            return

        raw_url = parts[1].strip()
        try:
            url = normalize_url(raw_url)
        except ValueError as exc:
            await message.answer(f"Неверный URL: {exc}")
            return

        interval = settings.monitor_default_interval
        description = ""
        if len(parts) >= 3:
            try:
                interval = max(1, int(parts[2]))
            except ValueError:
                description = parts[2]
        if len(parts) >= 4:
            description = parts[3]

        monitor_id = await storage.add_monitor(
            chat_id=message.chat.id,
            url=url,
            interval_minutes=interval,
            description=description or url,
        )
        monitor_scheduler.add_job(monitor_id, interval)
        await message.answer(
            f"✅ Монитор #{monitor_id} добавлен\n"
            f"URL: {url}\n"
            f"Интервал: каждые {interval} мин\n"
            f"Описание: {description or '—'}",
        )

    # ── /monitors ─────────────────────────────────────────────────────────────

    @dp.message(Command("monitors"))
    async def handle_monitors(message: Message) -> None:
        if not _chat_allowed(settings, message):
            return
        monitors = await storage.list_monitors(message.chat.id)
        if not monitors:
            await message.answer("Нет активных мониторов. Создайте через `/monitor <URL>`.", parse_mode="Markdown")
            return
        lines = ["*Активные мониторы:*"]
        for m in monitors:
            lines.append(f"• #{m.id} | {m.interval_minutes}мин | {m.description or m.url}")
        await message.answer("\n".join(lines), parse_mode="Markdown")

    # ── /stop ─────────────────────────────────────────────────────────────────

    @dp.message(Command("stop"))
    async def handle_stop(message: Message) -> None:
        if not _chat_allowed(settings, message):
            return
        text = (message.text or "").strip()
        parts = text.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip().isdigit():
            await message.answer("Формат: `/stop <id>`", parse_mode="Markdown")
            return
        monitor_id = int(parts[1].strip())
        deleted = await storage.delete_monitor(monitor_id, message.chat.id)
        if deleted:
            monitor_scheduler.remove_job(monitor_id)
            await message.answer(f"🛑 Монитор #{monitor_id} остановлен.")
        else:
            await message.answer(f"Монитор #{monitor_id} не найден.")

    # ── Free-form text ────────────────────────────────────────────────────────

    @dp.message(F.text)
    async def handle_text(message: Message) -> None:
        if not _chat_allowed(settings, message):
            return
        text = (message.text or "").strip()
        if not text:
            return

        # Classify intent (GLM-4-Flash, cheap)
        intent: IntentResult = await router.classify(text)
        logger.info(
            "Intent chat_id=%s intent=%s url=%s",
            message.chat.id, intent.intent, intent.url,
        )

        if intent.is_monitor:
            # Redirect to /monitor handler logic inline
            url = intent.url
            if not url:
                await message.answer("Укажите URL для мониторинга.")
                return
            try:
                url = normalize_url(url)
            except ValueError as exc:
                await message.answer(f"Неверный URL: {exc}")
                return
            monitor_id = await storage.add_monitor(
                chat_id=message.chat.id,
                url=url,
                interval_minutes=settings.monitor_default_interval,
                description=intent.goal or url,
            )
            monitor_scheduler.add_job(monitor_id, settings.monitor_default_interval)
            await message.answer(
                f"✅ Монитор #{monitor_id} добавлен\n"
                f"URL: {url}\nИнтервал: {settings.monitor_default_interval} мин"
            )
            return

        if intent.is_automate and intent.url:
            # Use ORIGINAL user text (minus URL) as goal — LLM may rewrite/lose specifics
            goal = remove_first_url(text) or intent.goal or "достигни цели"
            await _enqueue_agent(
                message, intent.url, goal, text,
                task_queue, agent, analyzer, storage, settings,
            )
            return

        if intent.is_parse and intent.url:
            await _enqueue_parse(
                message, intent.url, text,
                task_queue, analyzer, storage, settings,
            )
            return

        # Fallback: check if cached snapshot available for CSV
        if is_report_request(text):
            cached = await storage.get_cached(f"last:{message.chat.id}")
            if cached:
                await message.answer("⏳ Формирую CSV...")
                try:
                    available_props = {k for item in cached.listing_items for k in item.properties}
                    report_filter = await parse_report_filter_smart(
                        text, available_props, analyzer._llm
                    )
                    reports_dir = Path(settings.data_dir) / "reports"
                    result = await build_csv_report(cached, report_filter, reports_dir)
                    await _send_csv_file(message, cached, result, report_filter)
                except Exception as exc:  # noqa: BLE001
                    logger.exception("CSV from cache failed: %s", exc)
                    await message.answer(f"Ошибка CSV: {exc}")
                return
            await message.answer("Сначала пришлите ссылку, потом запрос на CSV.")
            return

        await message.answer(
            "Не вижу ссылку или понятную команду.\n"
            "Пришлите URL страницы или используйте /help."
        )

    return dp


# ── Task helpers ──────────────────────────────────────────────────────────────

async def _enqueue_parse(
    message: Message,
    raw_url: str,
    original_text: str,
    task_queue: TaskQueue,
    analyzer: HybridWebAnalyzer,
    storage: SQLiteStorage,
    settings: Settings,
) -> None:
    await message.answer("⏳ Обрабатываю страницу...")

    async def _task() -> None:
        started = perf_counter()
        try:
            snapshot = await analyzer.collect_snapshot(raw_url)
        except Exception as exc:  # noqa: BLE001
            logger.exception("collect_snapshot failed url=%s: %s", raw_url, exc)
            await message.answer(f"Не удалось загрузить страницу: {exc}")
            return

        # Cache snapshot for CSV follow-up
        await storage.cache_snapshot(f"last:{message.chat.id}", snapshot)

        if is_report_request(original_text):
            try:
                available_props = {k for item in snapshot.listing_items for k in item.properties}
                report_filter = await parse_report_filter_smart(
                    original_text, available_props, analyzer._llm
                )
                reports_dir = Path(settings.data_dir) / "reports"
                result = await build_csv_report(snapshot, report_filter, reports_dir)
                await _send_csv_file(message, snapshot, result, report_filter)
            except Exception as exc:  # noqa: BLE001
                logger.exception("CSV report failed url=%s: %s", raw_url, exc)
                await message.answer(f"Ошибка CSV: {exc}")
            return

        try:
            description = await analyzer.describe_snapshot(snapshot)
        except Exception as exc:  # noqa: BLE001
            logger.exception("describe_snapshot failed url=%s: %s", raw_url, exc)
            await message.answer(f"Не удалось описать страницу: {exc}")
            return

        logger.info("Parse done url=%s elapsed=%.2fs", raw_url, perf_counter() - started)
        for chunk in chunk_text(description):
            await message.answer(chunk)

    await task_queue.put(_task)


async def _enqueue_agent(
    message: Message,
    raw_url: str,
    goal_text: str,
    original_text: str,
    task_queue: TaskQueue,
    agent: BrowserGoalAgent,
    analyzer: HybridWebAnalyzer,
    storage: SQLiteStorage,
    settings: Settings,
) -> None:
    await message.answer("🤖 Запускаю агент...")

    async def _task() -> None:
        started = perf_counter()
        try:
            result: AgentRunResult = await agent.run_goal(raw_url, goal_text)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Agent failed url=%s: %s", raw_url, exc)
            await message.answer(f"Ошибка агента: {exc}")
            return

        # Cache final snapshot
        await storage.cache_snapshot(f"last:{message.chat.id}", result.snapshot)

        # Send step trace
        header = (
            f"Агент завершён. Успех: {'✅' if result.completed else '❌'}\n"
            f"Причина: {result.stop_reason}\n"
        )
        step_lines = result.steps[:20]
        if len(result.steps) > 20:
            step_lines.append(f"... и ещё {len(result.steps) - 20} шагов")
        body = header + "\n".join(step_lines)
        for chunk in chunk_text(body):
            await message.answer(chunk)

        # CSV if requested
        if is_report_request(original_text):
            try:
                available_props = {k for item in result.snapshot.listing_items for k in item.properties}
                report_filter = await parse_report_filter_smart(
                    original_text, available_props, analyzer._llm
                )
                reports_dir = Path(settings.data_dir) / "reports"
                result_csv = await build_csv_report(result.snapshot, report_filter, reports_dir)
                await _send_csv_file(message, result.snapshot, result_csv, report_filter)
            except Exception as exc:  # noqa: BLE001
                logger.exception("CSV after agent failed: %s", exc)
                await message.answer(f"Не удалось сформировать CSV: {exc}")
            return

        # Otherwise describe final page
        try:
            description = await analyzer.describe_snapshot(result.snapshot)
            for chunk in chunk_text(description):
                await message.answer(chunk)
        except Exception as exc:  # noqa: BLE001
            logger.warning("describe after agent failed: %s", exc)

        logger.info("Agent task done url=%s elapsed=%.2fs", raw_url, perf_counter() - started)

    await task_queue.put(_task)


async def _send_csv_file(message: Message, snapshot, result, report_filter) -> None:
    from .reporting import ReportFilter, ReportResult  # avoid circular at module level
    caption = (
        f"📊 CSV готов\n"
        f"Источник: {snapshot.final_url}\n"
        f"Записей: {result.matched_items} из {result.total_items}"
    )
    if result.total_items == 0:
        caption += "\nКарточки с ценами не найдены."
    if report_filter.min_price is not None:
        op = ">" if report_filter.min_price_strict else ">="
        caption += f"\nФильтр цены: {op} {report_filter.min_price:.0f}"
    if report_filter.property_filters:
        pf_lines = []
        for pf in report_filter.property_filters:
            pf_lines.append(f"{pf.attr_name} {pf.operator} {pf.value:g}")
        caption += "\nФильтры свойств: " + ", ".join(pf_lines)
    await message.answer_document(FSInputFile(result.file_path), caption=caption)


# ── Entry point ───────────────────────────────────────────────────────────────

async def run_bot() -> None:
    settings = Settings.from_env()
    setup_logging(settings.log_level, settings.log_file)

    logger.info(
        "Bot startup llm_main=%s llm_fast=%s pool_size=%s workers=%s",
        settings.llm_model,
        settings.llm_fast_model,
        settings.browser_pool_size,
        settings.task_queue_workers,
    )

    # Build shared components
    llm = DualLLMClient(settings)
    pool = BrowserPool(settings)
    storage = SQLiteStorage(settings)
    task_queue = TaskQueue(workers=settings.task_queue_workers)

    analyzer = HybridWebAnalyzer(settings, pool, llm)
    agent = BrowserGoalAgent(settings, pool, llm)
    router = IntentRouter(llm)

    from .http_scraper import HTTPScraper
    http_scraper = HTTPScraper(settings)
    monitor_scheduler = MonitorScheduler(settings, storage, llm, http_scraper)

    # Use httpx session — aiohttp has SSL bugs on Windows Python 3.14+ (ProactorEventLoop)
    session = HttpxSession(
        proxy=settings.telegram_proxy or None,
        verify=False,   # noqa: S501 — internal bot, Telegram cert is always valid
    )
    if settings.telegram_proxy:
        logger.info("Bot using proxy: %s", settings.telegram_proxy)
    bot = Bot(token=settings.telegram_bot_token, session=session)

    dp = create_dispatcher(
        analyzer=analyzer,
        agent=agent,
        router=router,
        storage=storage,
        monitor_scheduler=monitor_scheduler,
        task_queue=task_queue,
        settings=settings,
    )

    # Start infrastructure
    await pool.start()
    await storage.start()
    await task_queue.start()
    await monitor_scheduler.start(bot)

    logger.info("All components started. Bot polling...")

    try:
        await dp.start_polling(bot)
    finally:
        logger.info("Shutting down...")
        await monitor_scheduler.stop()
        await task_queue.stop()
        await pool.stop()
        await storage.stop()
        await bot.session.close()


def main() -> None:
    asyncio.run(run_bot())
