from __future__ import annotations

import csv
import json
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx

from .models import ListingItem, PageSnapshot

if TYPE_CHECKING:
    from .llm_client import DualLLMClient

logger = logging.getLogger(__name__)

_REPORT_WORDS = (
    "csv", "отчет", "отчёт", "выгруз", "собери", "экспорт", "таблиц", "список",
)

_ACCOUNT_WORDS = ("аккаунт", "акк", "account", "acct", "учетк", "профил")

_MONEY_SUFFIX_RE = r"(k|m|bn|тыс(?:яч)?|млн|млрд|million|billion)?"

# ── Currency rates cache ──────────────────────────────────────────────────────
_CBR_URL = "https://www.cbr-xml-daily.ru/daily_json.js"
_rates_cache: dict[str, float] = {"RUB": 1.0, "USD": 90.0, "EUR": 100.0}
_rates_fetched_at: float = 0.0
_RATES_TTL = 3600.0  # refresh once per hour


async def _fetch_rates() -> None:
    """Fetch current exchange rates from CBR (Central Bank of Russia)."""
    global _rates_cache, _rates_fetched_at
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(_CBR_URL)
        data: dict[str, Any] = resp.json()
        valutes = data.get("Valute", {})
        new_rates: dict[str, float] = {"RUB": 1.0}
        for code, info in valutes.items():
            nominal = float(info.get("Nominal", 1))
            value = float(info.get("Value", 0))
            if nominal > 0 and value > 0:
                new_rates[code.upper()] = value / nominal
        if new_rates:
            _rates_cache = new_rates
            _rates_fetched_at = time.time()
            logger.info("Currency rates updated: USD=%.2f EUR=%.2f", _rates_cache.get("USD", 0), _rates_cache.get("EUR", 0))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to fetch CBR rates, using cached: %s", exc)


async def get_rates() -> dict[str, float]:
    """Return current rates, refreshing from CBR if TTL expired."""
    if time.time() - _rates_fetched_at > _RATES_TTL:
        await _fetch_rates()
    return _rates_cache


# ── Property filter ──────────────────────────────────────────────────────────

@dataclass(slots=True)
class PropertyFilter:
    """A single filter criterion for a listing property (data-* attribute)."""
    attr_name: str   # e.g. "solommr", "decency", "time"
    operator: str    # "<=", ">=", "<", ">", "=="
    value: float

    def matches(self, raw_value: str | None) -> bool:
        """Test whether a raw string property value satisfies this filter."""
        if raw_value is None:
            return False
        try:
            numeric = float(raw_value)
        except (ValueError, TypeError):
            return False
        if self.operator == "<=":
            return numeric <= self.value
        if self.operator == ">=":
            return numeric >= self.value
        if self.operator == "<":
            return numeric < self.value
        if self.operator == ">":
            return numeric > self.value
        if self.operator == "==":
            return numeric == self.value
        if self.operator == "!=":
            return numeric != self.value
        return False


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass(slots=True)
class ReportFilter:
    min_price: float | None = None
    min_price_strict: bool = False
    only_accounts: bool = False
    currency: str | None = None
    property_filters: list[PropertyFilter] = field(default_factory=list)


@dataclass(slots=True)
class ReportResult:
    file_path: Path
    total_items: int
    matched_items: int


@dataclass(slots=True)
class _RuntimeFilter:
    comparison_currency: str | None
    inferred_currency: bool
    dominant_currency: str | None
    page_is_accounts: bool
    rates: dict[str, float]


# ── Property alias map (user language → data attribute key) ──────────────────

_PROPERTY_ALIASES: dict[str, str] = {
    # FunPay Dota 2
    "solo mmr": "solommr",
    "mmr": "solommr",
    "ммр": "solommr",
    "рейтинг": "solommr",
    "rating": "solommr",
    # Reputation / decency
    "порядочность": "decency",
    "порядочност": "decency",
    "decency": "decency",
    "поведение": "decency",
    "politeness": "politeness",
    # Time / hours
    "часов": "time",
    "часы": "time",
    "время": "time",
    "hours": "time",
    "time": "time",
}

# Operator patterns: (regex_prefix, operator_symbol)
_OP_PATTERNS: list[tuple[str, str]] = [
    # "до X" / "меньше X" / "< X"
    (r"(?:до|меньше|ниже|менее|less\s*than|under|below)\s+", "<="),
    (r"<=\s*", "<="),
    (r"<\s*", "<"),
    # "от X" / "больше X" / "> X"
    (r"(?:от|больше|выше|более|не\s*менее|greater\s*than|over|above|from|at\s*least)\s+", ">="),
    (r">=\s*", ">="),
    (r">\s*", ">"),
    # "равно X"
    (r"(?:равно|equals?|==)\s*", "=="),
]


def _parse_property_filters_regex(text: str) -> list[PropertyFilter]:
    """
    Parse property filters from natural language using regex.

    Handles patterns like:
      "MMR до 1000"              → PropertyFilter("solommr", "<=", 1000)
      "порядочностью от 10000"   → PropertyFilter("decency", ">=", 10000)
      "hours > 500"              → PropertyFilter("time", ">", 500)
    """
    normalized = text.lower()
    filters: list[PropertyFilter] = []
    used_aliases: set[str] = set()

    # Sort aliases longest-first to match "solo mmr" before "mmr"
    for alias, attr_key in sorted(_PROPERTY_ALIASES.items(), key=lambda x: -len(x[0])):
        if alias in used_aliases:
            continue

        # Flexible search: allow Russian word endings (порядочностью, порядочности...)
        alias_pos = normalized.find(alias)
        if alias_pos == -1:
            continue

        # Skip if a longer alias already matched this attr
        if attr_key in {f.attr_name for f in filters}:
            continue

        # Look for operator + number AFTER the alias
        # Skip the alias + possible word endings (up to 5 extra chars for Russian suffixes)
        end_of_alias = alias_pos + len(alias)
        # Skip trailing word chars (e.g. "порядочностью" has "ю" after "порядочност")
        while end_of_alias < len(normalized) and normalized[end_of_alias].isalpha():
            end_of_alias += 1
        # Use a window after the alias (up to 60 chars) and re.search to skip
        # intervening words like "введи" between alias and operator
        after_alias = normalized[end_of_alias:end_of_alias + 60].strip()

        matched = False
        for op_pattern, op_symbol in _OP_PATTERNS:
            m = re.search(rf"{op_pattern}([0-9][0-9\s.,]*)", after_alias)
            if m:
                value = _parse_number(m.group(1).strip(), None)
                if value is not None:
                    filters.append(PropertyFilter(attr_name=attr_key, operator=op_symbol, value=value))
                    used_aliases.add(alias)
                    matched = True
                    break

        if not matched:
            # Try operator + number BEFORE the alias: "от 10000 порядочность"
            before_alias = normalized[:alias_pos].strip()
            for op_pattern, op_symbol in _OP_PATTERNS:
                m = re.search(rf"{op_pattern}([0-9][0-9\s.,]*)\s*$", before_alias)
                if m:
                    value = _parse_number(m.group(1).strip(), None)
                    if value is not None:
                        filters.append(PropertyFilter(attr_name=attr_key, operator=op_symbol, value=value))
                        used_aliases.add(alias)
                        break

    return filters


async def parse_report_filter_smart(
    text: str,
    available_properties: set[str] | None = None,
    llm: "DualLLMClient | None" = None,
) -> ReportFilter:
    """
    Enhanced filter parser: price filter (regex) + property filters (regex + LLM fallback).

    Steps:
      1. parse_report_filter(text) — price, accounts, currency (unchanged)
      2. _parse_property_filters_regex(text) — regex for known aliases
      3. If regex found property filters → remove their numbers from price filter
         (avoid double-interpreting "от 10000" as both price and property)
      4. If regex found nothing but text has property keywords → LLM fallback
    """
    base_filter = parse_report_filter(text)
    prop_filters = _parse_property_filters_regex(text)

    # If property filters captured the same "от XXXX" that the price filter used,
    # remove the price filter to avoid double-counting
    if prop_filters and base_filter.min_price is not None:
        for pf in prop_filters:
            if pf.value == base_filter.min_price:
                base_filter.min_price = None
                break

    # LLM fallback: if no regex matches but text clearly mentions properties
    if not prop_filters and llm is not None and available_properties:
        has_property_words = any(alias in text.lower() for alias in _PROPERTY_ALIASES)
        if has_property_words:
            try:
                raw_json = await llm.parse_property_filters(text, sorted(available_properties))
                parsed = json.loads(raw_json)
                if isinstance(parsed, list):
                    for item in parsed:
                        attr = str(item.get("attr", "")).strip()
                        op = str(item.get("op", ">=")).strip()
                        val = item.get("value")
                        if attr and val is not None and op in {"<=", ">=", "<", ">", "==", "!="}:
                            prop_filters.append(PropertyFilter(attr_name=attr, operator=op, value=float(val)))
            except Exception:  # noqa: BLE001
                logger.debug("LLM property filter parse failed, continuing without")

    base_filter.property_filters = prop_filters
    return base_filter


# ── Public API ────────────────────────────────────────────────────────────────

def is_report_request(text: str) -> bool:
    normalized = text.lower()
    if any(word in normalized for word in _REPORT_WORDS):
        return True
    if any(word in normalized for word in ("выше", "больше", "дороже", "от ", ">")) and any(
        char.isdigit() for char in normalized
    ):
        return True
    return False


def parse_report_filter(text: str) -> ReportFilter:
    normalized = text.lower()
    only_accounts = any(word in normalized for word in _ACCOUNT_WORDS)
    currency = _detect_currency(normalized)

    strict_match = re.search(
        rf"(?:выше|больше|дороже|>|above|over|greater\s*than|more\s*than)\s*(?:чем\s*)?"
        rf"([0-9][0-9\s.,]*)\s*{_MONEY_SUFFIX_RE}",
        normalized,
    )
    inclusive_match = re.search(
        rf"(?:от|не\s*меньше|>=|from|at\s*least|not\s*less\s*than)"
        rf"\s*([0-9][0-9\s.,]*)\s*{_MONEY_SUFFIX_RE}",
        normalized,
    )

    min_price: float | None = None
    min_price_strict = False
    if strict_match:
        min_price = _parse_number(strict_match.group(1), strict_match.group(2))
        min_price_strict = True
    elif inclusive_match:
        min_price = _parse_number(inclusive_match.group(1), inclusive_match.group(2))
        min_price_strict = False

    return ReportFilter(
        min_price=min_price,
        min_price_strict=min_price_strict,
        only_accounts=only_accounts,
        currency=currency,
    )


async def build_csv_report(
    snapshot: PageSnapshot,
    report_filter: ReportFilter,
    output_dir: Path,
) -> ReportResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    rates = await get_rates()
    runtime_filter = _resolve_runtime_filter(snapshot, report_filter, rates)
    filtered_items = _filter_items(snapshot, report_filter, runtime_filter)

    logger.info(
        "CSV report url=%s total=%s matched=%s min_price=%s strict=%s prop_filters=%s",
        snapshot.final_url,
        len(snapshot.listing_items),
        len(filtered_items),
        report_filter.min_price,
        report_filter.min_price_strict,
        len(report_filter.property_filters),
    )

    # Collect unique property keys from filtered items for dynamic columns
    prop_keys: list[str] = []
    seen_keys: set[str] = set()
    for item in filtered_items:
        for key in item.properties:
            if key not in seen_keys:
                seen_keys.add(key)
                prop_keys.append(key)
    prop_keys.sort()

    base_fields = ["title", "price_value", "price_currency", "seller", "url", "source_page"]
    all_fields = base_fields + prop_keys

    host = urlparse(snapshot.final_url).netloc.replace(":", "_") or "site"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = output_dir / f"report_{host}_{stamp}.csv"

    with file_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=all_fields,
            delimiter=";",
            extrasaction="ignore",
        )
        writer.writeheader()
        for item in filtered_items:
            row = item.to_dict()
            row["source_page"] = snapshot.final_url
            for key in prop_keys:
                row[key] = item.properties.get(key, "")
            writer.writerow(row)

    return ReportResult(
        file_path=file_path,
        total_items=len(snapshot.listing_items),
        matched_items=len(filtered_items),
    )


# ── Internal helpers ──────────────────────────────────────────────────────────

def _resolve_runtime_filter(
    snapshot: PageSnapshot,
    report_filter: ReportFilter,
    rates: dict[str, float],
) -> _RuntimeFilter:
    dominant_currency = _dominant_currency(snapshot.listing_items)
    page_is_accounts = _looks_like_account(snapshot.title) or _looks_like_account(snapshot.final_url)

    if report_filter.currency:
        return _RuntimeFilter(
            comparison_currency=report_filter.currency,
            inferred_currency=False,
            dominant_currency=dominant_currency,
            page_is_accounts=page_is_accounts,
            rates=rates,
        )

    if report_filter.min_price is None:
        return _RuntimeFilter(
            comparison_currency=None,
            inferred_currency=False,
            dominant_currency=dominant_currency,
            page_is_accounts=page_is_accounts,
            rates=rates,
        )

    inferred_currency = False
    comparison_currency: str | None = None
    if dominant_currency in {"EUR", "USD"} and report_filter.min_price >= 5000:
        comparison_currency = "RUB"
        inferred_currency = True

    return _RuntimeFilter(
        comparison_currency=comparison_currency,
        inferred_currency=inferred_currency,
        dominant_currency=dominant_currency,
        page_is_accounts=page_is_accounts,
        rates=rates,
    )


def _filter_items(
    snapshot: PageSnapshot,
    report_filter: ReportFilter,
    runtime_filter: _RuntimeFilter,
) -> list[ListingItem]:
    filtered: list[ListingItem] = []
    rank_values: dict[str, float] = {}

    for item in snapshot.listing_items:
        if (
            report_filter.only_accounts
            and not runtime_filter.page_is_accounts
            and not _looks_like_account(item.title)
        ):
            continue

        comparable_price = _comparable_price(item, runtime_filter)
        if report_filter.min_price is not None:
            if comparable_price is None:
                continue
            if report_filter.min_price_strict and not (comparable_price > report_filter.min_price):
                continue
            if not report_filter.min_price_strict and not (comparable_price >= report_filter.min_price):
                continue

        # Apply property filters (data-* attribute criteria)
        if report_filter.property_filters:
            prop_match = True
            for pf in report_filter.property_filters:
                raw_val = item.properties.get(pf.attr_name)
                if not pf.matches(raw_val):
                    prop_match = False
                    break
            if not prop_match:
                continue

        filtered.append(item)
        rank_values[item.url] = comparable_price if comparable_price is not None else -1.0

    filtered.sort(key=lambda c: rank_values.get(c.url, -1.0), reverse=True)
    return filtered


def _comparable_price(item: ListingItem, runtime_filter: _RuntimeFilter) -> float | None:
    if item.price_value is None:
        return None
    comparison_currency = runtime_filter.comparison_currency
    if comparison_currency is None:
        return item.price_value
    source_currency = (item.price_currency or runtime_filter.dominant_currency or "").upper()
    if not source_currency:
        return None
    return _convert_currency(item.price_value, source_currency, comparison_currency, runtime_filter.rates)


def _convert_currency(
    value: float,
    source_currency: str,
    target_currency: str,
    rates: dict[str, float],
) -> float | None:
    src = source_currency.upper().strip()
    dst = target_currency.upper().strip()
    if not src or not dst:
        return None
    if src == dst:
        return value
    src_rate = rates.get(src)
    dst_rate = rates.get(dst)
    if src_rate is None or dst_rate is None:
        return None
    value_in_rub = value * src_rate
    return value_in_rub / dst_rate


def _dominant_currency(items: list[ListingItem]) -> str | None:
    counter: Counter[str] = Counter()
    for item in items:
        if item.price_value is None:
            continue
        currency = (item.price_currency or "").upper().strip()
        if currency:
            counter[currency] += 1
    if not counter:
        return None
    return counter.most_common(1)[0][0]


def _looks_like_account(text: str) -> bool:
    return any(word in text.lower() for word in _ACCOUNT_WORDS)


def _parse_number(raw_value: str, raw_suffix: str | None) -> float | None:
    cleaned = raw_value.replace(" ", "").replace(",", ".")
    if not cleaned:
        return None
    try:
        base_value = float(cleaned)
    except ValueError:
        return None

    suffix = (raw_suffix or "").strip().lower()
    multiplier = 1.0
    if suffix in {"k", "тыс", "тысяч"}:
        multiplier = 1_000.0 if base_value < 1000 else 1.0
    elif suffix in {"m", "млн", "million"}:
        multiplier = 1_000_000.0
    elif suffix in {"bn", "billion", "млрд"}:
        multiplier = 1_000_000_000.0

    return base_value * multiplier


def _detect_currency(normalized: str) -> str | None:
    if any(t in normalized for t in ("₽", "руб", "rub", "rur")):
        return "RUB"
    if any(t in normalized for t in ("€", "евро", "eur", "euro")):
        return "EUR"
    if any(t in normalized for t in ("$", "доллар", "usd", "dollar")):
        return "USD"
    return None
