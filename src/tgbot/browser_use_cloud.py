from __future__ import annotations

import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import httpx

from .config import Settings

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CloudTaskResult:
    task_id: str
    session_id: str
    status: str
    output: str
    is_success: bool
    cost: str
    final_url: str
    steps: list[str]


class BrowserUseCloudClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def enabled(self) -> bool:
        return bool(self._settings.browser_use_api_key.strip())

    async def run_task(self, task_text: str, start_url: str) -> CloudTaskResult:
        if not self.enabled:
            raise RuntimeError("BROWSER_USE_API_KEY is empty.")

        logger.info(
            "Cloud task start start_url=%s llm=%s max_steps=%s",
            start_url,
            self._settings.browser_use_llm,
            self._settings.max_iterations,
        )
        started = perf_counter()

        create_payload = {
            "task": task_text,
            "startUrl": start_url,
            "maxSteps": self._settings.max_iterations,
            "llm": self._settings.browser_use_llm,
            "vision": True,
            "thinking": False,
        }
        create_response = await self._request("POST", "/tasks", json_payload=create_payload)
        task_id = str(create_response.get("id", ""))
        session_id = str(create_response.get("sessionId", ""))
        if not task_id:
            raise RuntimeError("Cloud API returned empty task id.")

        status = "created"
        detail: dict[str, Any] = {}
        for _ in range(max(1, self._settings.browser_use_max_wait_sec // self._settings.browser_use_poll_sec)):
            detail = await self._request("GET", f"/tasks/{task_id}")
            status = str(detail.get("status", ""))
            if status in {"finished", "stopped"}:
                break
            await self._sleep_poll()

        if not detail:
            detail = await self._request("GET", f"/tasks/{task_id}")
        steps, final_url = self._extract_steps(detail)
        output = str(detail.get("output", "") or "")
        is_success = bool(detail.get("isSuccess", False))
        cost = str(detail.get("cost", "") or "")

        logger.info(
            "Cloud task done task_id=%s session_id=%s status=%s success=%s final_url=%s elapsed=%.2fs",
            task_id,
            session_id,
            status,
            is_success,
            final_url,
            perf_counter() - started,
        )
        return CloudTaskResult(
            task_id=task_id,
            session_id=session_id,
            status=status,
            output=output,
            is_success=is_success,
            cost=cost,
            final_url=final_url,
            steps=steps,
        )

    async def _sleep_poll(self) -> None:
        import asyncio

        await asyncio.sleep(self._settings.browser_use_poll_sec)

    async def _request(
        self,
        method: str,
        path: str,
        json_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        base = self._settings.browser_use_base_url.rstrip("/")
        url = f"{base}{path}"
        headers = {
            "X-Browser-Use-API-Key": self._settings.browser_use_api_key,
            "Content-Type": "application/json",
        }
        timeout = httpx.Timeout(timeout=self._settings.llm_timeout_sec)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.request(method, url, headers=headers, json=json_payload)
        if response.status_code >= 400:
            raise RuntimeError(f"Browser Use Cloud API error {response.status_code}: {response.text[:500]}")
        body = response.json()
        if isinstance(body, dict):
            return body
        raise RuntimeError("Browser Use Cloud API returned invalid JSON.")

    def _extract_steps(self, detail: dict[str, Any]) -> tuple[list[str], str]:
        steps_raw = detail.get("steps", [])
        steps: list[str] = []
        final_url = ""
        if isinstance(steps_raw, list):
            for index, step in enumerate(steps_raw, start=1):
                if not isinstance(step, dict):
                    continue
                number = step.get("number", index)
                url = str(step.get("url", "") or "")
                if url:
                    final_url = url
                actions = step.get("actions", [])
                if isinstance(actions, list):
                    actions_text = ", ".join(str(item) for item in actions[:4])
                else:
                    actions_text = str(actions)
                next_goal = str(step.get("nextGoal", "") or "")
                line = f"{number}. url={url or '-'} | actions={actions_text or '-'} | next={next_goal or '-'}"
                steps.append(line)
        if not final_url:
            final_url = str(detail.get("startUrl", "") or "")
        return steps, final_url
