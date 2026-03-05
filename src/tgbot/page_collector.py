from __future__ import annotations

from collections import Counter
import logging
import re
from time import perf_counter
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag
from playwright.async_api import BrowserContext

from .config import Settings
from .models import InteractiveElement, ListingItem, PageSnapshot

logger = logging.getLogger(__name__)


INTERACTIVE_INDEX_SCRIPT = """
() => {
  const selectors = [
    "a[href]",
    "button",
    "input",
    "textarea",
    "select",
    "[role='button']",
    "[role='link']",
    "[role='textbox']",
    "[onclick]",
    "[tabindex]"
  ];

  const normalize = (value) => (value || "").replace(/\\s+/g, " ").trim();

  const isVisible = (element) => {
    const style = window.getComputedStyle(element);
    if (!style) return false;
    if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") {
      return false;
    }
    const rect = element.getBoundingClientRect();
    return rect.width > 1 && rect.height > 1;
  };

  const cssPath = (element) => {
    const parts = [];
    let current = element;
    while (current && current.nodeType === Node.ELEMENT_NODE && parts.length < 6) {
      let selector = current.nodeName.toLowerCase();
      if (current.id) {
        selector += "#" + current.id;
        parts.unshift(selector);
        break;
      }
      const classList = Array.from(current.classList || []).slice(0, 2).join(".");
      if (classList) {
        selector += "." + classList;
      }
      const parent = current.parentElement;
      if (parent) {
        const siblings = Array.from(parent.children).filter((node) => node.nodeName === current.nodeName);
        if (siblings.length > 1) {
          selector += `:nth-of-type(${siblings.indexOf(current) + 1})`;
        }
      }
      parts.unshift(selector);
      current = parent;
    }
    return parts.join(" > ");
  };

  const out = [];
  const seen = new Set();
  let idx = 1;

  const all = document.querySelectorAll(selectors.join(","));
  for (const element of all) {
    if (!isVisible(element)) continue;
    const path = cssPath(element);
    if (!path || seen.has(path)) continue;
    seen.add(path);

    out.push({
      element_id: `e${idx++}`,
      tag: normalize(element.tagName).toLowerCase(),
      role: normalize(element.getAttribute("role")),
      text: normalize(element.innerText || element.textContent).slice(0, 160),
      aria_label: normalize(element.getAttribute("aria-label")),
      name_attr: normalize(element.getAttribute("name")),
      href: normalize(element.getAttribute("href")),
      placeholder: normalize(element.getAttribute("placeholder")),
      input_type: normalize(element.getAttribute("type")),
      css_path: path
    });

    if (out.length >= 500) break;
  }
  return out;
}
"""


def _normalize_spaces(text: str) -> str:
    return " ".join(text.split()).strip()


def _truncate(text: str, max_len: int) -> str:
    normalized = _normalize_spaces(text)
    if len(normalized) <= max_len:
        return normalized
    return normalized[: max_len - 3].rstrip() + "..."


def _dom_path(node: Tag, max_depth: int = 5) -> str:
    parts: list[str] = []
    current: Tag | None = node
    depth = 0
    while current is not None and depth < max_depth:
        if current.name is None:
            break
        fragment = current.name
        if current.get("id"):
            fragment += f"#{current.get('id')}"
        elif current.get("class"):
            classes = ".".join(str(v) for v in current.get("class", [])[:2])
            if classes:
                fragment += f".{classes}"
        parts.append(fragment)
        parent = current.parent
        current = parent if isinstance(parent, Tag) else None
        depth += 1
    return " > ".join(reversed(parts))


def _build_text_excerpt(soup: BeautifulSoup, max_chars: int = 2400) -> str:
    chunks: list[str] = []
    for node in soup.find_all(["h1", "h2", "h3", "p", "li"], limit=300):
        text = _normalize_spaces(node.get_text(" ", strip=True))
        if len(text) < 20:
            continue
        chunks.append(text)
        if sum(len(item) for item in chunks) >= max_chars * 2:
            break
    merged = "\n".join(chunks)
    return _truncate(merged, max_chars)


def _build_dom_stats(soup: BeautifulSoup) -> dict[str, Any]:
    all_tags = soup.find_all(True)
    tag_counter = Counter(node.name for node in all_tags if node.name)
    stats: dict[str, Any] = {
        "total_nodes": len(all_tags),
        "top_tags": tag_counter.most_common(12),
        "links": len(soup.select("a[href]")),
        "buttons": len(soup.select("button, [role='button']")),
        "inputs": len(soup.select("input, textarea, select")),
        "forms": len(soup.select("form")),
        "headings": len(soup.select("h1, h2, h3, h4, h5, h6")),
        "has_main": bool(soup.select_one("main")),
        "has_article": bool(soup.select_one("article")),
        "has_nav": bool(soup.select_one("nav")),
    }
    html_node = soup.find("html")
    if isinstance(html_node, Tag) and html_node.get("lang"):
        stats["html_lang"] = str(html_node.get("lang"))
    return stats


def _build_element_snippets(soup: BeautifulSoup, max_items: int) -> list[str]:
    candidates = soup.select("main, article, section, nav, form, aside, header, footer")
    if not candidates:
        candidates = soup.find_all(["div"], limit=max_items * 3)

    snippets: list[str] = []
    seen_texts: set[str] = set()

    for node in candidates:
        if not isinstance(node, Tag):
            continue
        text = _normalize_spaces(node.get_text(" ", strip=True))
        if len(text) < 40:
            continue
        compact_text = _truncate(text, 300)
        if compact_text in seen_texts:
            continue
        seen_texts.add(compact_text)
        path = _dom_path(node)
        snippets.append(f"{path}: {compact_text}")
        if len(snippets) >= max_items:
            break

    return snippets


def _summarize_aria_snapshot(aria_snapshot: str | None, max_items: int = 120) -> list[str]:
    if not aria_snapshot:
        return []

    summary: list[str] = []
    for raw_line in aria_snapshot.splitlines():
        if len(summary) >= max_items:
            break
        if not raw_line.strip():
            continue
        indent_count = len(raw_line) - len(raw_line.lstrip(" "))
        indent = "  " * min(indent_count // 2, 3)
        line = raw_line.strip()
        if line.startswith("-"):
            line = line[1:].strip()
        summary.append(_truncate(f"{indent}{line}", 180))

    return summary


def _parse_price_value(text: str) -> float | None:
    candidates = _extract_price_candidates(text)
    if candidates:
        return candidates[-1]
    return None


def _extract_price_candidates(text: str) -> list[float]:
    normalized = _normalize_spaces(text).replace("\xa0", " ")
    values: list[float] = []

    currency_pattern = re.compile(
        r"(\d[\d\s]{0,12}(?:[.,]\d{1,2})?)\s*(?:₽|руб(?:\.|ля|лей|ль)?|р\.?|€|eur|usd|\$)",
        flags=re.IGNORECASE,
    )
    for token in currency_pattern.findall(normalized):
        value = _token_to_float(token)
        if value is not None and value > 0:
            values.append(value)

    if values:
        return values

    fallback_pattern = re.compile(r"\d[\d\s]{2,12}(?:[.,]\d{1,2})?")
    for token in fallback_pattern.findall(normalized):
        value = _token_to_float(token)
        if value is not None and value > 0:
            values.append(value)

    return values


def _token_to_float(token: str) -> float | None:
    compact = token.replace(" ", "").replace(",", ".")
    try:
        return float(compact)
    except ValueError:
        return None


def _detect_currency(text: str) -> str:
    lower_price = text.lower()
    if "₽" in text or "rub" in lower_price or "руб" in lower_price:
        return "RUB"
    if "$" in text or "usd" in lower_price:
        return "USD"
    if "€" in text or "eur" in lower_price:
        return "EUR"
    return ""


_SKIP_DATA_ATTRS = frozenset({"data-server", "data-id", "data-ga", "data-gtm"})


def _extract_data_properties(tag: Tag) -> dict[str, str]:
    """Extract data-* attributes from an HTML tag as properties.

    Strips ``data-`` prefix.  For FunPay ``data-f-*`` attributes the ``f-``
    prefix is also removed so we get clean keys like ``solommr``, ``decency``.
    """
    props: dict[str, str] = {}
    for attr_name, attr_value in tag.attrs.items():
        if not isinstance(attr_name, str) or not attr_name.startswith("data-"):
            continue
        if attr_name in _SKIP_DATA_ATTRS:
            continue
        key = attr_name[5:]           # "data-f-solommr" → "f-solommr"
        if key.startswith("f-"):
            key = key[2:]             # "f-solommr" → "solommr"
        value = str(attr_value).strip() if attr_value else ""
        if value:
            props[key] = value
    return props


def _is_service_link(href: str) -> bool:
    lowered = href.lower()
    if lowered.startswith(("javascript:", "#", "mailto:", "tel:")):
        return True
    service_patterns = ("#reviews", "/3d/", "sort=", "page=", "/compare/", "/cart")
    return any(pattern in lowered for pattern in service_patterns)


def _choose_link(node: Tag) -> str:
    for anchor in node.select("a[href]"):
        href = str(anchor.get("href", "")).strip()
        if not href or _is_service_link(href):
            continue
        return href
    return ""


def _extract_listing_from_anchor(anchor: Tag, base_url: str) -> ListingItem | None:
    href = str(anchor.get("href", "")).strip()
    if not href or _is_service_link(href):
        return None

    full_url = urljoin(base_url, href)
    title_node = anchor.select_one(".tc-desc-text, .product-name, .product-name__category-name")
    title_raw = (
        title_node.get_text(" ", strip=True)
        if isinstance(title_node, Tag)
        else anchor.get_text(" ", strip=True)
    )
    title = _truncate(title_raw, 280)
    if len(title) < 3:
        return None

    price_node = anchor.select_one(".tc-price, .price, .price__value, [itemprop='price']")
    price_text = (
        price_node.get_text(" ", strip=True)
        if isinstance(price_node, Tag)
        else anchor.get_text(" ", strip=True)
    )

    price_value = _parse_price_value(price_text)
    currency = _detect_currency(price_text)

    seller_node = anchor.select_one(".media-user-name, .seller-name")
    seller = _truncate(seller_node.get_text(" ", strip=True), 120) if isinstance(seller_node, Tag) else ""

    properties = _extract_data_properties(anchor)

    return ListingItem(
        title=title,
        price_value=price_value,
        price_currency=currency,
        seller=seller,
        url=full_url,
        properties=properties,
    )


def _extract_listing_from_container(container: Tag, base_url: str) -> ListingItem | None:
    link_href = _choose_link(container)
    if not link_href:
        return None
    full_url = urljoin(base_url, link_href)

    title_node = container.select_one(
        ".product-name, .product-name__category-name, .tc-desc-text, [itemprop='name'], h3, h2"
    )
    if isinstance(title_node, Tag):
        title_raw = title_node.get_text(" ", strip=True)
    else:
        title_raw = ""
    if not title_raw:
        linked = container.select_one(f'a[href="{link_href}"]')
        if isinstance(linked, Tag):
            title_raw = linked.get_text(" ", strip=True)
    if not title_raw:
        return None
    title = _truncate(title_raw, 280)

    price_node = container.select_one(
        ".price__value, .price, .product-price, .old-price, [itemprop='price'], [class*='price']"
    )
    if not isinstance(price_node, Tag):
        return None
    price_text = price_node.get_text(" ", strip=True)
    price_value = _parse_price_value(price_text)
    currency = _detect_currency(price_text)

    seller_node = container.select_one(".media-user-name, .seller-name, .brand, .item-status__actual")
    seller = _truncate(seller_node.get_text(" ", strip=True), 120) if isinstance(seller_node, Tag) else ""

    properties = _extract_data_properties(container)

    return ListingItem(
        title=title,
        price_value=price_value,
        price_currency=currency,
        seller=seller,
        url=full_url,
        properties=properties,
    )


def _append_item(
    items: list[ListingItem],
    seen_urls: set[str],
    item: ListingItem | None,
    max_items: int,
) -> bool:
    if item is None:
        return False
    if not item.url or item.url in seen_urls:
        return False
    seen_urls.add(item.url)
    items.append(item)
    return len(items) >= max_items


def _extract_listing_items(soup: BeautifulSoup, base_url: str, max_items: int = 5000) -> list[ListingItem]:
    items: list[ListingItem] = []
    seen_urls: set[str] = set()

    anchor_candidates = soup.select("a.tc-item[href], a[href*='/lots/offer?id=']")
    for anchor in anchor_candidates:
        if not isinstance(anchor, Tag):
            continue
        if _append_item(items, seen_urls, _extract_listing_from_anchor(anchor, base_url), max_items):
            return items

    container_selectors = (
        ".goods-tile", ".product-card", ".product-item",
        ".catalog-item", ".item-product", "[itemtype*='Product']",
    )
    for selector in container_selectors:
        for container in soup.select(selector):
            if not isinstance(container, Tag):
                continue
            if _append_item(
                items, seen_urls, _extract_listing_from_container(container, base_url), max_items
            ):
                return items

    return items


def build_snapshot_from_raw(
    requested_url: str,
    final_url: str,
    status_code: int | None,
    title: str,
    html: str,
    a11y_snapshot: str | None,
    interactive_raw: list[dict[str, Any]] | None,
    screenshot_bytes: bytes,
    max_interactive_elements: int,
    max_snippets: int,
) -> PageSnapshot:
    soup = BeautifulSoup(html, "html.parser")
    dom_stats = _build_dom_stats(soup)
    text_excerpt = _build_text_excerpt(soup)
    snippets = _build_element_snippets(soup, max_items=max_snippets)
    a11y_summary = _summarize_aria_snapshot(a11y_snapshot)
    listing_items = _extract_listing_items(soup, base_url=final_url)

    interactive_elements: list[InteractiveElement] = []
    for raw in interactive_raw or []:
        element = InteractiveElement.from_raw(raw)
        if not element.element_id or not element.tag:
            continue
        interactive_elements.append(element)
        if len(interactive_elements) >= max_interactive_elements:
            break

    return PageSnapshot(
        requested_url=requested_url,
        final_url=final_url,
        status_code=status_code,
        title=title,
        text_excerpt=text_excerpt,
        dom_stats=dom_stats,
        interactive_elements=interactive_elements,
        listing_items=listing_items,
        element_snippets=snippets,
        accessibility_summary=a11y_summary,
        screenshot_bytes=screenshot_bytes,
    )


class PageCollector:
    """
    Playwright-based page collector. Uses a shared BrowserContext
    from BrowserPool instead of launching a new browser per request.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def collect(
        self,
        url: str,
        context: BrowserContext,
        *,
        take_screenshot: bool = False,
    ) -> PageSnapshot:
        """
        Collect a full page snapshot using the provided browser context.

        Args:
            url: Target URL (must include scheme).
            context: Playwright BrowserContext from BrowserPool.acquire().
            take_screenshot: Set True only when screenshot is explicitly needed.
        """
        timeout_ms = self._settings.request_timeout_sec * 1000
        started = perf_counter()
        logger.info("PageCollector collect url=%s take_screenshot=%s", url, take_screenshot)

        page = await context.new_page()
        try:
            response = await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            await page.wait_for_timeout(self._settings.page_wait_ms)
            await page.evaluate("window.scrollTo(0, 0)")

            title = await page.title()
            final_url = page.url
            html = await page.content()

            screenshot = b""
            if take_screenshot:
                screenshot = await page.screenshot(full_page=False, type="jpeg", quality=75)

            try:
                a11y_snapshot = await page.locator("body").aria_snapshot()
            except Exception:  # noqa: BLE001
                a11y_snapshot = ""

            interactive_raw = await page.evaluate(INTERACTIVE_INDEX_SCRIPT)

            logger.info(
                "PageCollector done url=%s status=%s html=%s interactive=%s elapsed=%.2fs",
                final_url,
                response.status if response else "n/a",
                len(html),
                len(interactive_raw or []),
                perf_counter() - started,
            )
        finally:
            await page.close()

        status_code = response.status if response is not None else None
        return build_snapshot_from_raw(
            requested_url=url,
            final_url=final_url,
            status_code=status_code,
            title=title,
            html=html,
            a11y_snapshot=a11y_snapshot,
            interactive_raw=interactive_raw,
            screenshot_bytes=screenshot,
            max_interactive_elements=self._settings.max_interactive_elements,
            max_snippets=self._settings.max_snippets,
        )
