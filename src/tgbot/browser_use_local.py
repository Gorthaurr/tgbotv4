from __future__ import annotations

import logging
import sys
from time import perf_counter
from typing import Any

from .browser_agent import AgentRunResult
from .config import Settings
from .page_collector import PageCollector

logger = logging.getLogger(__name__)


class BrowserUseLocalAgent:
    """Adapter over official browser-use local SDK with safe fallbacks."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._collector = PageCollector(settings)
        self._import_error = self._check_import_error()
        self._python_ok = sys.version_info < (3, 14)

    @property
    def enabled(self) -> bool:
        return self._import_error is None

    @property
    def python_supported(self) -> bool:
        return self._python_ok

    @property
    def availability_reason(self) -> str:
        if self._import_error is not None:
            return f"not installed: {self._import_error}"
        if not self._python_ok:
            return (
                "python>=3.14 detected; browser-use may be unstable in local mode, "
                "will fallback to playwright agent on failure"
            )
        return "ok"

    async def run_goal(self, start_url: str, goal_text: str) -> AgentRunResult:
        if self._import_error is not None:
            raise RuntimeError(f"browser-use SDK unavailable: {self._import_error}")

        Agent, BrowserSession, ChatOpenAI = self._imports()
        llm = ChatOpenAI(
            model=self._settings.llm_model,
            api_key=self._settings.llm_api_key,
            base_url=self._settings.llm_base_url,
            temperature=min(max(self._settings.llm_temperature, 0.0), 1.0),
            max_completion_tokens=min(max(self._settings.llm_max_tokens, 256), 1400),
            reasoning_effort="none",
            frequency_penalty=None,
            top_p=None,
            timeout=self._settings.llm_timeout_sec,
        )

        task = (
            f"Open {start_url}. "
            f"Goal: {goal_text}. "
            "Work step-by-step in browser and finish when goal is reached."
        )
        started = perf_counter()
        logger.info(
            "browser-use local run start url=%s goal=%s python_ok=%s",
            start_url,
            goal_text,
            self._python_ok,
        )

        browser_session = BrowserSession(
            headless=self._settings.browser_headless,
            viewport={"width": 1440, "height": 900},
            enable_default_extensions=False,
            wait_between_actions=max(0.2, self._settings.page_wait_ms / 1000),
        )

        history = None
        try:
            agent = Agent(
                task=task,
                llm=llm,
                browser_session=browser_session,
                use_vision=self._settings.llm_enable_vision,
                use_judge=False,
                enable_planning=True,
                max_actions_per_step=3,
                llm_timeout=self._settings.llm_timeout_sec,
            )
            history = await agent.run(max_steps=max(1, self._settings.max_iterations))
        finally:
            try:
                await browser_session.stop()
            except Exception:  # noqa: BLE001
                logger.warning("browser-use session stop failed", exc_info=True)

        if history is None:
            raise RuntimeError("browser-use returned empty history")

        urls = [url for url in history.urls() if url]
        final_url = urls[-1] if urls else start_url
        snapshot = await self._collector.collect(final_url)

        steps = self._history_to_steps(history)
        final_result = str(history.final_result() or "").strip()
        if final_result:
            steps.append(f"output: {final_result[:800]}")

        completed = bool(history.is_successful())
        errors = [err for err in history.errors() if err]
        stop_reason = "agent completed successfully" if completed else (errors[-1] if errors else "goal not completed")

        logger.info(
            "browser-use local run done completed=%s final_url=%s steps=%s elapsed=%.2fs",
            completed,
            final_url,
            len(steps),
            perf_counter() - started,
        )

        return AgentRunResult(
            snapshot=snapshot,
            steps=steps,
            completed=completed,
            stop_reason=stop_reason,
        )

    def _history_to_steps(self, history: Any) -> list[str]:
        step_lines: list[str] = []
        action_history = history.action_history()
        for idx, actions in enumerate(action_history, start=1):
            if not actions:
                continue
            action_summaries: list[str] = []
            for action in actions[:3]:
                if not isinstance(action, dict):
                    continue
                action_name = self._extract_action_name(action)
                interacted = str(action.get("interacted_element") or "").strip()
                result = str(action.get("result") or "").strip()

                summary = action_name
                if interacted:
                    summary += f" [{interacted[:90]}]"
                if result:
                    summary += f" -> {result[:160]}"
                action_summaries.append(summary)

            if action_summaries:
                step_lines.append(f"{idx}. {'; '.join(action_summaries)}")

        if not step_lines:
            thoughts = history.model_thoughts()
            for idx, thought in enumerate(thoughts[:20], start=1):
                text = str(thought or "").strip()
                if text:
                    step_lines.append(f"{idx}. thought: {text[:180]}")

        return step_lines

    def _extract_action_name(self, action: dict[str, Any]) -> str:
        for key in action:
            if key not in {"interacted_element", "result"}:
                return key
        return "action"

    def _check_import_error(self) -> str | None:
        try:
            self._imports()
            return None
        except Exception as exc:  # noqa: BLE001
            return str(exc)

    def _imports(self) -> tuple[Any, Any, Any]:
        from browser_use import Agent
        from browser_use.browser.session import BrowserSession
        from browser_use.llm.openai.chat import ChatOpenAI

        return Agent, BrowserSession, ChatOpenAI
