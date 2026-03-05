from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _truncate(text: str, max_len: int) -> str:
    stripped = " ".join(text.split())
    if len(stripped) <= max_len:
        return stripped
    return stripped[: max_len - 3].rstrip() + "..."


@dataclass(slots=True)
class InteractiveElement:
    element_id: str
    tag: str
    role: str
    text: str
    aria_label: str
    name_attr: str
    href: str
    placeholder: str
    input_type: str
    css_path: str

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "InteractiveElement":
        return cls(
            element_id=str(raw.get("element_id", "")),
            tag=str(raw.get("tag", "")).lower(),
            role=str(raw.get("role", "")),
            text=str(raw.get("text", "")),
            aria_label=str(raw.get("aria_label", "")),
            name_attr=str(raw.get("name_attr", "")),
            href=str(raw.get("href", "")),
            placeholder=str(raw.get("placeholder", "")),
            input_type=str(raw.get("input_type", "")),
            css_path=str(raw.get("css_path", "")),
        )

    def to_compact_line(self) -> str:
        attrs: list[str] = [self.tag]
        if self.role:
            attrs.append(f"role={self.role}")
        if self.input_type:
            attrs.append(f"type={self.input_type}")
        if self.name_attr:
            attrs.append(f"name={self.name_attr}")
        if self.aria_label:
            attrs.append(f"aria={self.aria_label}")
        if self.placeholder:
            attrs.append(f"placeholder={self.placeholder}")
        if self.href:
            attrs.append(f"href={self.href}")
        if self.text:
            attrs.append(f"text={_truncate(self.text, 80)}")
        return f"{self.element_id}: " + "; ".join(attrs)


@dataclass(slots=True)
class ListingItem:
    title: str
    price_value: float | None
    price_currency: str
    seller: str
    url: str
    properties: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, str]:
        return {
            "title": self.title,
            "price_value": f"{self.price_value:.2f}" if self.price_value is not None else "",
            "price_currency": self.price_currency,
            "seller": self.seller,
            "url": self.url,
        }

    def to_full_dict(self) -> dict[str, str]:
        """Base fields + all properties as flat dict (for CSV with dynamic columns)."""
        d = self.to_dict()
        d.update(self.properties)
        return d


@dataclass(slots=True)
class PageSnapshot:
    requested_url: str
    final_url: str
    status_code: int | None
    title: str
    text_excerpt: str
    dom_stats: dict[str, Any] = field(default_factory=dict)
    interactive_elements: list[InteractiveElement] = field(default_factory=list)
    listing_items: list[ListingItem] = field(default_factory=list)
    element_snippets: list[str] = field(default_factory=list)
    accessibility_summary: list[str] = field(default_factory=list)
    screenshot_bytes: bytes = b""

    def compact_elements_text(self, max_items: int = 60) -> str:
        if not self.interactive_elements:
            return "none"
        lines = [element.to_compact_line() for element in self.interactive_elements[:max_items]]
        if len(self.interactive_elements) > max_items:
            lines.append(f"... and {len(self.interactive_elements) - max_items} more elements")
        return "\n".join(lines)

    def snippets_text(self, max_items: int = 12) -> str:
        if not self.element_snippets:
            return "none"
        snippets = self.element_snippets[:max_items]
        if len(self.element_snippets) > max_items:
            snippets.append(f"... and {len(self.element_snippets) - max_items} more snippets")
        return "\n".join(snippets)
