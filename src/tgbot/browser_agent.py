from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from time import perf_counter
from typing import Any
from urllib.parse import urlparse

from playwright.async_api import Page

from .config import Settings
from .llm_client import DualLLMClient
from .models import PageSnapshot
from .page_collector import INTERACTIVE_INDEX_SCRIPT, build_snapshot_from_raw
from .pool import BrowserPool
from .reporting import (
    _parse_property_filters_regex,
    is_report_request,
    parse_report_filter,
)

logger = logging.getLogger(__name__)

URL_RE = re.compile(r"https?://[^\s)\]]+", flags=re.IGNORECASE)


@dataclass(slots=True)
class ActionPlan:
    action: str
    element_id: str = ""
    text: str = ""
    url: str = ""
    scroll_y: int = 700
    wait_ms: int = 1200
    press_enter: bool = False
    reason: str = ""
    css_path: str = ""  # Direct CSS selector — bypasses element_id lookup


@dataclass(slots=True)
class AgentRunResult:
    snapshot: PageSnapshot
    steps: list[str]
    completed: bool
    stop_reason: str


class BrowserGoalAgent:
    """
    Step-by-step browser automation agent.

    Uses BrowserPool for browser contexts (no new Chromium per request).
    Uses DualLLMClient.plan_action() (GLM-5) for LLM planning steps.
    Heuristics handle ~70 % of cases without LLM.
    """

    def __init__(self, settings: Settings, pool: BrowserPool, llm: DualLLMClient) -> None:
        self._settings = settings
        self._pool = pool
        self._llm = llm

    async def run_goal(self, start_url: str, goal_text: str) -> AgentRunResult:
        logger.info("BrowserGoalAgent start url=%s goal=%s", start_url, goal_text)
        started = perf_counter()
        steps: list[str] = []
        completed = False
        stop_reason = "max steps reached"
        used_click_ids: set[str] = set()
        used_type_ids: set[str] = set()

        extracted_urls = self._extract_urls(goal_text)
        target_urls = [u for u in extracted_urls if not self._same_destination(start_url, u)]
        if not target_urls and extracted_urls:
            target_urls = [extracted_urls[-1]]

        async with self._pool.acquire() as context:
            page = await context.new_page()
            try:
                response = await page.goto(
                    start_url,
                    wait_until="domcontentloaded",
                    timeout=self._settings.request_timeout_sec * 1000,
                )
                await page.wait_for_timeout(self._settings.page_wait_ms)

                for step_num in range(1, self._settings.max_iterations + 1):
                    state = await self._capture_state(
                        page, start_url, response.status if response else None
                    )
                    snapshot: PageSnapshot = state["snapshot"]
                    interactive_raw: list[dict[str, Any]] = state["interactive_raw"]
                    interactive_map = {
                        elem["element_id"]: elem
                        for elem in interactive_raw
                        if isinstance(elem, dict) and elem.get("element_id")
                    }

                    if self._goal_reached(snapshot, goal_text, target_urls):
                        completed = True
                        stop_reason = "goal reached"
                        steps.append(f"{step_num}. finish: goal reached at {snapshot.final_url}")
                        break

                    plan = await self._plan_next_action(
                        goal_text=goal_text,
                        step_num=step_num,
                        current_url=snapshot.final_url,
                        title=snapshot.title,
                        text_excerpt=snapshot.text_excerpt,
                        interactive_raw=interactive_raw,
                        has_listings=bool(snapshot.listing_items),
                        target_urls=target_urls,
                        used_click_ids=used_click_ids,
                        used_type_ids=used_type_ids,
                        history=steps[-8:],
                    )

                    executed, info = await self._execute_action(page, plan, interactive_map)
                    steps.append(f"{step_num}. {plan.action}: {info}")
                    if plan.action == "click" and plan.element_id:
                        used_click_ids.add(plan.element_id)
                    if plan.action == "type" and plan.element_id:
                        used_type_ids.add(plan.element_id)
                    if plan.action == "type" and plan.css_path:
                        used_type_ids.add(plan.css_path)

                    logger.info(
                        "Agent step=%s action=%s executed=%s url=%s",
                        step_num, plan.action, executed, page.url,
                    )

                    if plan.action == "finish":
                        completed = True
                        stop_reason = plan.reason or "planner finished"
                        break

                    await page.wait_for_timeout(self._settings.page_wait_ms)

                final_state = await self._capture_state(
                    page, start_url, response.status if response else None
                )
                snapshot = final_state["snapshot"]
            finally:
                await page.close()

        logger.info(
            "BrowserGoalAgent done completed=%s reason=%s url=%s elapsed=%.2fs",
            completed, stop_reason, snapshot.final_url, perf_counter() - started,
        )
        return AgentRunResult(
            snapshot=snapshot,
            steps=steps,
            completed=completed,
            stop_reason=stop_reason,
        )

    _SEARCH_GOAL_WORDS = ("найди", "найти", "find", "search", "поиск", "поищи", "подбери")
    # Words that indicate explicit page interaction — agent must NOT finish early
    _INTERACTION_WORDS = (
        "введи", "ввести", "ввод", "заполни", "заполнить",
        "в фильтре", "фильтр", "нажми", "нажать", "кликни", "кликнуть",
        "выбери", "выбрать", "переключи", "включи",
    )

    def _has_explicit_interaction(self, goal_text: str) -> bool:
        """Check if the goal contains explicit UI interaction instructions."""
        goal_lower = goal_text.lower()
        return any(w in goal_lower for w in self._INTERACTION_WORDS)

    def _filter_fill_plan(
        self,
        goal_text: str,
        used_css_paths: set[str],
    ) -> ActionPlan | None:
        """
        Build a direct CSS-targeted plan for filling page filter inputs.

        Parses goal_text for property filter expressions (e.g. "MMR до 1"),
        maps each to an exact CSS selector like:
            div[data-id="solommr"] input.range-max
        and returns one ActionPlan per call (one filter at a time).

        When all filter inputs have been filled, returns a "finish" action.
        Returns None if no filter-fill actions are applicable.
        """
        filters = _parse_property_filters_regex(goal_text)
        if not filters:
            return None

        for pf in filters:
            if pf.operator in ("<=", "<"):
                input_class = "range-max"
            elif pf.operator in (">=", ">"):
                input_class = "range-min"
            elif pf.operator == "==":
                # Exact match: fill both min and max
                value_str = str(int(pf.value)) if pf.value == int(pf.value) else f"{pf.value:.2f}"
                for cls in ("range-min", "range-max"):
                    css = f'div[data-id="{pf.attr_name}"] input.{cls}'
                    if css not in used_css_paths:
                        return ActionPlan(
                            action="type", css_path=css, text=value_str,
                            reason=f"fill filter {pf.attr_name} {cls.split('-')[1]} = {pf.value:g}",
                        )
                continue
            else:
                continue

            css = f'div[data-id="{pf.attr_name}"] input.{input_class}'
            if css in used_css_paths:
                continue

            value_str = str(int(pf.value)) if pf.value == int(pf.value) else f"{pf.value:.2f}"
            return ActionPlan(
                action="type",
                css_path=css,
                text=value_str,
                press_enter=False,
                reason=f"fill filter {pf.attr_name} {pf.operator} {pf.value:g}",
            )

        # All filter inputs have been filled → finish
        return ActionPlan(action="finish", reason="all filter inputs filled, collecting results")

    def _goal_reached(self, snapshot: PageSnapshot, goal_text: str, target_urls: list[str]) -> bool:
        # Case 1: explicit target URL reached
        if target_urls and any(self._same_destination(snapshot.final_url, t) for t in target_urls):
            if not is_report_request(goal_text):
                return True
            return bool(snapshot.listing_items)

        # Case 2: no target URLs, search goal, listings found
        # BUT only if user didn't give explicit interaction instructions
        if not target_urls and snapshot.listing_items:
            goal_lower = goal_text.lower()
            if any(w in goal_lower for w in self._SEARCH_GOAL_WORDS):
                if not self._has_explicit_interaction(goal_text):
                    return True

        return False

    async def _capture_state(
        self, page: Page, requested_url: str, status_code: int | None
    ) -> dict[str, Any]:
        await page.evaluate("window.scrollTo(0, 0)")
        title = await page.title()
        final_url = page.url
        html = await page.content()
        try:
            a11y_snapshot = await page.locator("body").aria_snapshot()
        except Exception:  # noqa: BLE001
            a11y_snapshot = ""
        interactive_raw = await page.evaluate(INTERACTIVE_INDEX_SCRIPT)

        snapshot = build_snapshot_from_raw(
            requested_url=requested_url,
            final_url=final_url,
            status_code=status_code,
            title=title,
            html=html,
            a11y_snapshot=a11y_snapshot,
            interactive_raw=interactive_raw,
            screenshot_bytes=b"",
            max_interactive_elements=self._settings.max_interactive_elements,
            max_snippets=self._settings.max_snippets,
        )
        return {"snapshot": snapshot, "interactive_raw": interactive_raw or []}

    async def _plan_next_action(
        self,
        goal_text: str,
        step_num: int,
        current_url: str,
        title: str,
        text_excerpt: str,
        interactive_raw: list[dict[str, Any]],
        has_listings: bool,
        target_urls: list[str],
        used_click_ids: set[str],
        used_type_ids: set[str],
        history: list[str],
    ) -> ActionPlan:
        # ── Priority 0: direct CSS filter-fill (bypasses both heuristic and LLM) ──
        if self._has_explicit_interaction(goal_text):
            filter_plan = self._filter_fill_plan(goal_text, used_type_ids)
            if filter_plan is not None:
                logger.debug(
                    "filter_fill_plan: action=%s css=%s text=%s reason=%s",
                    filter_plan.action, filter_plan.css_path,
                    filter_plan.text, filter_plan.reason,
                )
                return filter_plan

        heuristic = self._heuristic_plan(
            goal_text=goal_text,
            step_num=step_num,
            current_url=current_url,
            interactive_raw=interactive_raw,
            has_listings=has_listings,
            target_urls=target_urls,
            used_click_ids=used_click_ids,
            used_type_ids=used_type_ids,
            history=history,
        )
        if not self._llm.main_enabled:
            return heuristic

        interactive_compact = [
            (
                f"{elem.get('element_id')} | tag={elem.get('tag')} "
                f"role={elem.get('role','')} text={str(elem.get('text',''))[:80]} "
                f"placeholder={str(elem.get('placeholder',''))[:60]} "
                f"href={str(elem.get('href',''))[:140]}"
            )
            for elem in interactive_raw[:120]
            if isinstance(elem, dict)
        ]

        system_prompt = (
            "You are a generic browser-control planner for any website. "
            "Return ONLY valid JSON object, no markdown. "
            "Allowed actions: click, type, goto, scroll, wait, finish. "
            "For click/type use only provided element_id."
        )
        user_payload = {
            "goal": goal_text,
            "step": step_num,
            "current_url": current_url,
            "target_urls": target_urls,
            "title": title,
            "text_excerpt": text_excerpt[:900],
            "recent_history": history,
            "already_clicked_ids": sorted(used_click_ids)[:60],
            "already_typed_ids": sorted(used_type_ids)[:60],
            "interactive_elements": interactive_compact[:120],
            "json_schema": {
                "action": "click|type|goto|scroll|wait|finish",
                "element_id": "optional string",
                "text": "for type action",
                "url": "for goto action",
                "scroll_y": "integer for scroll",
                "wait_ms": "integer for wait",
                "press_enter": "boolean for type",
                "reason": "short reason",
            },
        }

        try:
            response_text = await self._llm.plan_action(
                system_prompt=system_prompt,
                user_text=json.dumps(user_payload, ensure_ascii=False),
            )
            parsed = self._parse_action_json(response_text)
            if parsed is None:
                return heuristic
            return self._sanitize_plan(parsed, interactive_raw, heuristic)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Planner LLM failed, fallback to heuristic: %s", exc)
            return heuristic

    def _parse_action_json(self, raw_text: str) -> dict[str, Any] | None:
        text = raw_text.strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    def _sanitize_plan(
        self,
        raw_plan: dict[str, Any],
        interactive_raw: list[dict[str, Any]],
        fallback: ActionPlan,
    ) -> ActionPlan:
        allowed_actions = {"click", "type", "goto", "scroll", "wait", "finish"}
        action = str(raw_plan.get("action", "")).strip().lower()
        if action not in allowed_actions:
            return fallback

        element_id = str(raw_plan.get("element_id", "")).strip()
        valid_ids = {
            str(item.get("element_id", "")).strip()
            for item in interactive_raw
            if isinstance(item, dict)
        }
        if action in {"click", "type"} and element_id not in valid_ids:
            return fallback

        plan = ActionPlan(
            action=action,
            element_id=element_id,
            text=str(raw_plan.get("text", "")).strip(),
            url=str(raw_plan.get("url", "")).strip(),
            scroll_y=max(100, min(int(raw_plan.get("scroll_y", 700) or 700), 4000)),
            wait_ms=max(200, min(int(raw_plan.get("wait_ms", 1200) or 1200), 5000)),
            press_enter=bool(raw_plan.get("press_enter", False)),
            reason=str(raw_plan.get("reason", "")).strip()[:220],
        )
        if plan.action == "goto" and not plan.url:
            return fallback
        return plan

    async def _execute_action(
        self,
        page: Page,
        plan: ActionPlan,
        interactive_map: dict[str, dict[str, Any]],
    ) -> tuple[bool, str]:
        timeout_ms = self._settings.request_timeout_sec * 1000

        if plan.action == "finish":
            return True, plan.reason or "goal reached by planner"
        if plan.action == "goto":
            await page.goto(plan.url, wait_until="domcontentloaded", timeout=timeout_ms)
            return True, f"navigated to {plan.url}"
        if plan.action == "wait":
            await page.wait_for_timeout(plan.wait_ms)
            return True, f"waited {plan.wait_ms} ms"
        if plan.action == "scroll":
            await page.mouse.wheel(0, plan.scroll_y)
            return True, f"scrolled by {plan.scroll_y}px"

        # Direct CSS path — bypass element_id lookup entirely
        if plan.css_path:
            locator = page.locator(plan.css_path).first
            try:
                if plan.action == "click":
                    await locator.click(timeout=timeout_ms)
                    return True, f"clicked {plan.css_path}"
                if plan.action == "type":
                    await locator.click(timeout=timeout_ms)
                    await locator.fill(plan.text)
                    # Dispatch events to trigger JS filters
                    await locator.dispatch_event("input")
                    await locator.dispatch_event("change")
                    if plan.press_enter:
                        await locator.press("Enter")
                    return True, f"typed '{plan.text}' into {plan.css_path}"
            except Exception as exc:  # noqa: BLE001
                return False, f"{plan.action} via css_path failed: {exc}"
            return False, f"unsupported action with css_path: {plan.action}"

        element = interactive_map.get(plan.element_id)
        if not element:
            return False, f"element {plan.element_id} not found"
        selector = str(element.get("css_path", "")).strip()
        if not selector:
            return False, f"element {plan.element_id} has no css_path"

        locator = page.locator(selector).first
        try:
            if plan.action == "click":
                await locator.click(timeout=timeout_ms)
                return True, f"clicked {plan.element_id}"
            if plan.action == "type":
                await locator.click(timeout=timeout_ms)
                await locator.fill(plan.text)
                if plan.press_enter:
                    await locator.press("Enter")
                return True, f"typed into {plan.element_id}: {plan.text[:80]}"
        except Exception as exc:  # noqa: BLE001
            return False, f"{plan.action} failed: {exc}"

        return False, f"unsupported action {plan.action}"

    def _heuristic_plan(
        self,
        goal_text: str,
        step_num: int,
        current_url: str,
        interactive_raw: list[dict[str, Any]],
        has_listings: bool,
        target_urls: list[str],
        used_click_ids: set[str],
        used_type_ids: set[str],
        history: list[str],
    ) -> ActionPlan:
        if step_num > self._settings.max_iterations:
            return ActionPlan(action="finish", reason="step limit reached")

        for target in target_urls:
            if not self._same_destination(current_url, target):
                return ActionPlan(action="goto", url=target, reason="navigating to explicit target URL")

        goal_lower = goal_text.lower()

        # Early finish: search/find goal reached — listings found, apply filters in CSV
        # But NOT if user gave explicit interaction instructions (введи, фильтр, нажми...)
        is_search_goal = any(w in goal_lower for w in self._SEARCH_GOAL_WORDS)
        has_explicit_interaction = self._has_explicit_interaction(goal_text)
        if is_search_goal and not has_explicit_interaction and has_listings and step_num >= 2:
            return ActionPlan(action="finish", reason="listings found for search goal")

        report_filter = parse_report_filter(goal_text)

        if is_report_request(goal_text) and has_listings and report_filter.min_price is None and step_num >= 2:
            return ActionPlan(action="finish", reason="listings available for CSV export")

        if report_filter.min_price is not None:
            price_input = self._find_price_input(interactive_raw, used_type_ids)
            if price_input:
                min_price_text = (
                    str(int(report_filter.min_price))
                    if report_filter.min_price.is_integer()
                    else f"{report_filter.min_price:.2f}"
                )
                return ActionPlan(
                    action="type",
                    element_id=price_input,
                    text=min_price_text,
                    press_enter=False,
                    reason="fill minimum price filter",
                )
            apply_button = self._find_apply_button(interactive_raw, used_click_ids)
            if apply_button and any("type:" in item for item in history[-2:]):
                return ActionPlan(action="click", element_id=apply_button, reason="apply filter")
            if has_listings and step_num >= 4:
                return ActionPlan(action="finish", reason="listings detected; apply numeric filter in CSV export")

        search_query = self._build_search_query(goal_lower)
        search_input = self._find_search_input(interactive_raw, used_type_ids)
        if search_query and search_input:
            return ActionPlan(
                action="type",
                element_id=search_input,
                text=search_query,
                press_enter=True,
                reason="use search input",
            )

        keywords = self._extract_keywords(goal_lower, target_urls)
        best_click = self._find_best_click_candidate(interactive_raw, keywords, used_click_ids)
        if best_click:
            return ActionPlan(action="click", element_id=best_click, reason="keyword match click")

        if step_num % 2 == 0:
            return ActionPlan(action="scroll", scroll_y=900, reason="explore below")
        return ActionPlan(action="wait", wait_ms=1200, reason="wait for dynamic content")

    def _extract_urls(self, goal_text: str) -> list[str]:
        urls = [m.group(0).rstrip(".,);]") for m in URL_RE.finditer(goal_text)]
        unique: list[str] = []
        seen: set[str] = set()
        for url in urls:
            if url not in seen:
                seen.add(url)
                unique.append(url)
        return unique

    def _same_destination(self, current_url: str, target_url: str) -> bool:
        current = urlparse(current_url)
        target = urlparse(target_url)
        if not target.scheme or not target.netloc:
            return False
        if current.netloc.lower() != target.netloc.lower():
            return False
        return (current.path.rstrip("/") or "/") == (target.path.rstrip("/") or "/")

    def _extract_keywords(self, goal_lower: str, target_urls: list[str]) -> list[str]:
        stopwords = {
            "и", "или", "для", "как", "надо", "нужно", "чтобы",
            "page", "site", "сайт", "перейди", "перейти", "собери",
            "csv", "отчет", "отчёт", "filter", "поиск", "search",
            "используй", "step", "steps", "пошагово", "все", "что",
            # Action verbs (not useful for search/click targeting)
            "найди", "найти", "find", "поищи", "подбери",
            # Filter/property words (pollute search queries)
            "mmr", "ммр", "порядочность", "порядочностью", "порядочности",
            "decency", "часов", "часы", "hours", "time",
            "от", "до", "больше", "меньше", "выше", "ниже",
            # Interaction words (for filter instructions)
            "введи", "ввести", "заполни", "заполнить",
            "фильтре", "фильтр", "нажми", "нажать",
            "кликни", "кликнуть", "выбери", "выбрать",
            "позиции", "позиций",
            # Generic marketplace words
            "аккаунт", "аккаунты", "акк", "account", "accounts",
            "продаж", "продажу", "продажи", "продажа",
            "все", "всё", "всех", "каждый", "страница",
            "цена", "цены", "price",
        }
        words = re.split(r"[^\wа-яА-Я0-9]+", goal_lower)
        keywords = [w for w in words if len(w) >= 3 and w not in stopwords and not w.isdigit()]
        for target in target_urls:
            parsed = urlparse(target)
            keywords.extend(p for p in parsed.path.split("/") if len(p) >= 3)
            keywords.extend(p for p in parsed.netloc.split(".") if len(p) >= 3 and p != "www")
        unique: list[str] = []
        seen: set[str] = set()
        for kw in keywords:
            if kw not in seen:
                seen.add(kw)
                unique.append(kw)
        return unique[:20]

    def _build_search_query(self, goal_lower: str) -> str:
        if any(t in goal_lower for t in ("поиск", "search", "найди", "найти", "find", "поищи")):
            kw = self._extract_keywords(goal_lower, [])
            return " ".join(kw[:3]) if kw else ""
        if not self._extract_urls(goal_lower):
            kw = self._extract_keywords(goal_lower, [])
            return " ".join(kw[:3]) if len(kw) >= 2 else ""
        return ""

    def _find_search_input(self, interactive_raw: list[dict[str, Any]], used_type_ids: set[str]) -> str:
        for elem in interactive_raw:
            if not isinstance(elem, dict):
                continue
            eid = str(elem.get("element_id", "")).strip()
            if not eid or eid in used_type_ids:
                continue
            if str(elem.get("tag", "")).lower() not in {"input", "textarea"}:
                continue
            ph = str(elem.get("placeholder", "")).lower()
            nm = str(elem.get("name_attr", "")).lower()
            if any(t in ph for t in ("search", "поиск", "найти")):
                return eid
            if str(elem.get("role", "")).lower() == "searchbox":
                return eid
            if any(t in nm for t in ("search", "query", "q")):
                return eid
        return ""

    def _find_price_input(self, interactive_raw: list[dict[str, Any]], used_type_ids: set[str]) -> str:
        for elem in interactive_raw:
            if not isinstance(elem, dict):
                continue
            eid = str(elem.get("element_id", "")).strip()
            if not eid or eid in used_type_ids:
                continue
            if str(elem.get("tag", "")).lower() not in {"input", "textarea"}:
                continue
            haystack = f"{elem.get('placeholder','')} {elem.get('name_attr','')}".lower()
            if any(t in haystack for t in ("от", "min", "price", "цена", "стоим", "from")):
                return eid
        return ""

    def _find_apply_button(self, interactive_raw: list[dict[str, Any]], used_click_ids: set[str]) -> str:
        for elem in interactive_raw:
            if not isinstance(elem, dict):
                continue
            eid = str(elem.get("element_id", "")).strip()
            if not eid or eid in used_click_ids:
                continue
            tag = str(elem.get("tag", "")).lower()
            role = str(elem.get("role", "")).lower()
            text = str(elem.get("text", "")).lower()
            if tag not in {"button", "a", "input"} and role not in {"button", "link"}:
                continue
            if any(t in text for t in ("примен", "apply", "показать", "поиск", "search", "найти", "ok")):
                return eid
        return ""

    def _find_best_click_candidate(
        self,
        interactive_raw: list[dict[str, Any]],
        keywords: list[str],
        used_click_ids: set[str],
    ) -> str:
        best_id = ""
        best_score = 0
        for elem in interactive_raw:
            if not isinstance(elem, dict):
                continue
            eid = str(elem.get("element_id", "")).strip()
            if not eid or eid in used_click_ids:
                continue
            tag = str(elem.get("tag", "")).lower()
            role = str(elem.get("role", "")).lower()
            text = str(elem.get("text", "")).lower()
            aria = str(elem.get("aria_label", "")).lower()
            href = str(elem.get("href", "")).lower()
            placeholder = str(elem.get("placeholder", "")).lower()

            if href and self._is_service_link(href):
                continue

            score = 0
            haystack = f"{text} {aria} {placeholder}"
            for kw in keywords:
                if kw in haystack:
                    score += 4
                if kw in href:
                    score += 2
            if tag in {"a", "button"} or role in {"button", "link"}:
                score += 2
            if len(text) > 2:
                score += 1

            if score > best_score:
                best_score = score
                best_id = eid

        return best_id if best_score > 0 else ""

    def _is_service_link(self, href: str) -> bool:
        lowered = href.lower()
        if lowered.startswith(("javascript:", "#", "mailto:", "tel:")):
            return True
        return any(p in lowered for p in ("sort=", "page=", "/cart", "/login", "/logout"))
