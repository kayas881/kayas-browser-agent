"""
DOM Extractor — extracts structured page elements from the browser DOM and
accessibility tree.

This is the primary (fastest) perception modality. It parses the live DOM
into a flat list of ``PageElement`` objects that the LLM can reason about.
When the DOM is obfuscated or elements are inside shadow roots, we fall back
to the accessibility tree which exposes semantic intent even when the visual
structure is complex.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from playwright.async_api import Page
import structlog

logger = structlog.get_logger(__name__)

# ────────────────────────────────────────────────────────────────────
# Data Models
# ────────────────────────────────────────────────────────────────────


@dataclass
class BoundingBox:
    """Pixel-space rectangle."""

    x: float
    y: float
    width: float
    height: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2, self.y + self.height / 2)


@dataclass
class PageElement:
    """One interactive or visible element on the page."""

    id: int                           # unique integer ID for LLM reference
    tag: str                          # e.g. "button", "input", "a"
    role: str                         # ARIA role (from accessibility tree)
    text: str                         # visible text content
    name: str                         # accessible name
    attributes: dict[str, str]        # key HTML attributes
    bbox: BoundingBox | None = None   # pixel-space bounding box
    is_interactable: bool = False     # can the user click/type here?
    is_visible: bool = True           # is it rendered on screen?
    selector: str = ""                # CSS selector for Playwright targeting
    value: str = ""                   # current value (for inputs)
    input_type: str = ""              # "text", "email", "password", etc.
    placeholder: str = ""             # placeholder text for inputs

    def summary(self) -> str:
        """One-line description for LLM context."""
        parts = [f"[{self.id}]"]
        if self.role and self.role != self.tag:
            parts.append(f"({self.role})")
        parts.append(f"<{self.tag}>")
        if self.name:
            parts.append(f'"{self.name}"')
        elif self.text:
            parts.append(f'"{self.text[:80]}"')
        if self.input_type:
            parts.append(f"type={self.input_type}")
        if self.value:
            parts.append(f"value=\"{self.value[:40]}\"")
        if self.placeholder:
            parts.append(f"placeholder=\"{self.placeholder[:40]}\"")
        if self.bbox:
            cx, cy = self.bbox.center
            parts.append(f"@({cx:.0f},{cy:.0f})")
        return " ".join(parts)


# ────────────────────────────────────────────────────────────────────
# Extraction Scripts (injected into browser via CDP)
# ────────────────────────────────────────────────────────────────────

EXTRACT_ELEMENTS_JS = """
() => {
    const INTERACTABLE_TAGS = new Set([
        'a', 'button', 'input', 'select', 'textarea', 'details', 'summary'
    ]);
    const INTERACTABLE_ROLES = new Set([
        'button', 'link', 'textbox', 'checkbox', 'radio', 'combobox',
        'listbox', 'menuitem', 'option', 'searchbox', 'slider', 'switch',
        'tab', 'spinbutton'
    ]);

    const results = [];
    const seen = new Set();

    // Walk all elements in document order
    const walker = document.createTreeWalker(
        document.body,
        NodeFilter.SHOW_ELEMENT,
        {
            acceptNode: (node) => {
                const style = window.getComputedStyle(node);
                if (style.display === 'none' || style.visibility === 'hidden') {
                    return NodeFilter.FILTER_REJECT;
                }
                return NodeFilter.FILTER_ACCEPT;
            }
        }
    );

    let elementId = 0;
    let node = walker.currentNode;
    while (node) {
        const tag = node.tagName?.toLowerCase() || '';
        const role = node.getAttribute('role') || '';
        const rect = node.getBoundingClientRect();

        // Skip zero-size elements
        if (rect.width === 0 && rect.height === 0) {
            node = walker.nextNode();
            continue;
        }

        const isInteractable =
            INTERACTABLE_TAGS.has(tag) ||
            INTERACTABLE_ROLES.has(role) ||
            node.hasAttribute('onclick') ||
            node.hasAttribute('tabindex') ||
            (node.getAttribute('contenteditable') === 'true');

        // Only include interactable elements + elements with meaningful text
        const text = (node.textContent || '').trim().slice(0, 200);
        const directText = Array.from(node.childNodes)
            .filter(n => n.nodeType === Node.TEXT_NODE)
            .map(n => n.textContent.trim())
            .join(' ')
            .slice(0, 200);

        if (!isInteractable && !directText) {
            node = walker.nextNode();
            continue;
        }

        // Generate a CSS selector
        let selector = '';
        if (node.id) {
            selector = '#' + CSS.escape(node.id);
        } else {
            const classes = Array.from(node.classList).slice(0, 3).map(c => '.' + CSS.escape(c)).join('');
            selector = tag + classes;
        }

        // Deduplicate by content hash
        const hash = tag + '|' + (directText || text).slice(0, 50) + '|' + Math.round(rect.x) + '|' + Math.round(rect.y);
        if (seen.has(hash)) {
            node = walker.nextNode();
            continue;
        }
        seen.add(hash);

        const attrs = {};
        for (const attr of ['href', 'type', 'name', 'aria-label', 'placeholder', 'value', 'src', 'action', 'method']) {
            const v = node.getAttribute(attr);
            if (v) attrs[attr] = v.slice(0, 200);
        }

        results.push({
            id: elementId++,
            tag,
            role: role || tag,
            text: directText || text,
            name: node.getAttribute('aria-label') || node.getAttribute('name') || '',
            attributes: attrs,
            bbox: {
                x: rect.x + window.scrollX,
                y: rect.y + window.scrollY,
                width: rect.width,
                height: rect.height
            },
            is_interactable: isInteractable,
            is_visible: rect.width > 0 && rect.height > 0,
            selector,
            value: node.value || '',
            input_type: node.type || '',
            placeholder: node.placeholder || ''
        });

        node = walker.nextNode();
    }

    return results;
}
"""


# ────────────────────────────────────────────────────────────────────
# DOMExtractor Class
# ────────────────────────────────────────────────────────────────────

class DOMExtractor:
    """Extracts structured page elements from a Playwright Page."""

    def __init__(self, max_elements: int = 500) -> None:
        self.max_elements = max_elements

    async def extract(self, page: Page) -> list[PageElement]:
        """Extract all relevant DOM elements from the current page.

        Returns a list of ``PageElement`` objects sorted by visual position
        (top-to-bottom, left-to-right).
        """
        try:
            raw_elements = await page.evaluate(EXTRACT_ELEMENTS_JS)
        except Exception as e:
            logger.warning("dom_extraction_failed", error=str(e))
            # Fall back to accessibility tree
            return await self._extract_from_accessibility_tree(page)

        elements: list[PageElement] = []
        for i, raw in enumerate(raw_elements[: self.max_elements]):
            bbox = None
            if raw.get("bbox"):
                b = raw["bbox"]
                bbox = BoundingBox(
                    x=b["x"], y=b["y"], width=b["width"], height=b["height"]
                )

            elements.append(
                PageElement(
                    id=i,
                    tag=raw.get("tag", ""),
                    role=raw.get("role", ""),
                    text=raw.get("text", ""),
                    name=raw.get("name", ""),
                    attributes=raw.get("attributes", {}),
                    bbox=bbox,
                    is_interactable=raw.get("is_interactable", False),
                    is_visible=raw.get("is_visible", True),
                    selector=raw.get("selector", ""),
                    value=raw.get("value", ""),
                    input_type=raw.get("input_type", ""),
                    placeholder=raw.get("placeholder", ""),
                )
            )

        # Sort top-to-bottom, left-to-right
        elements.sort(key=lambda e: (e.bbox.y if e.bbox else 0, e.bbox.x if e.bbox else 0))

        # Re-assign sequential IDs after sorting
        for i, el in enumerate(elements):
            el.id = i

        logger.info(
            "dom_extracted",
            total=len(elements),
            interactable=sum(1 for e in elements if e.is_interactable),
        )
        return elements

    async def _extract_from_accessibility_tree(self, page: Page) -> list[PageElement]:
        """Fallback: parse the accessibility tree when DOM injection fails."""
        try:
            snapshot = await page.accessibility.snapshot(interesting_only=True)
        except Exception as e:
            logger.error("accessibility_tree_failed", error=str(e))
            return []

        if not snapshot:
            return []

        elements: list[PageElement] = []
        self._walk_a11y_node(snapshot, elements, 0)

        logger.info(
            "a11y_extracted",
            total=len(elements),
            interactable=sum(1 for e in elements if e.is_interactable),
        )
        return elements[: self.max_elements]

    def _walk_a11y_node(
        self,
        node: dict[str, Any],
        elements: list[PageElement],
        counter: int,
    ) -> int:
        """Recursively walk accessibility tree nodes."""
        role = node.get("role", "")
        name = node.get("name", "")
        value = node.get("value", "")

        # Skip generic structural roles
        if role not in ("none", "generic", "group", "document", ""):
            interactable_roles = {
                "button", "link", "textbox", "checkbox", "radio",
                "combobox", "listbox", "menuitem", "option",
                "searchbox", "slider", "switch", "tab", "spinbutton",
            }
            elements.append(
                PageElement(
                    id=counter,
                    tag=role,
                    role=role,
                    text=name,
                    name=name,
                    attributes={},
                    bbox=None,
                    is_interactable=role in interactable_roles,
                    is_visible=True,
                    selector="",
                    value=str(value) if value else "",
                )
            )
            counter += 1

        for child in node.get("children", []):
            counter = self._walk_a11y_node(child, elements, counter)

        return counter

    async def get_page_metadata(self, page: Page) -> dict[str, str]:
        """Extract basic page metadata."""
        return {
            "url": page.url,
            "title": await page.title(),
        }
