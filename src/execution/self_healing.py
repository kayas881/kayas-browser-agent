"""
Self-Healing Engine — runtime recovery when standard actions fail.

When the Actor/ActionExecutor encounters failures it can't recover from
using normal strategies, the SelfHealingEngine kicks in. It can:

  1. Generate new CSS selectors for displaced elements
  2. Inject custom JavaScript to handle edge cases
  3. Dismiss unexpected popups, cookie banners, overlays
  4. Retry actions with alternate strategies
  5. Ask the LLM to write ad-hoc helper code

This is the "escape valve" — the agent's ability to self-modify at runtime.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import structlog
from playwright.async_api import Page

from src.cognition.llm_client import LLMClient

logger = structlog.get_logger(__name__)


@dataclass
class HealingResult:
    """Result of a self-healing attempt."""
    success: bool
    strategy: str
    description: str
    error: str = ""


# Common overlay/popup selectors to try dismissing
_POPUP_SELECTORS = [
    # Cookie consent banners
    "button[id*='accept']",
    "button[id*='cookie']",
    "button[class*='accept']",
    "button[class*='cookie']",
    "[id*='cookie'] button",
    "[class*='cookie'] button",
    "[aria-label*='accept']",
    "[aria-label*='consent']",
    "[aria-label*='agree']",
    # Generic close buttons
    "button[aria-label='Close']",
    "button[aria-label='close']",
    "button[class*='close']",
    "button[class*='dismiss']",
    "[class*='modal'] button[class*='close']",
    "[class*='overlay'] button[class*='close']",
    # GDPR specific
    "#onetrust-accept-btn-handler",
    ".cc-dismiss",
    ".cc-btn.cc-dismiss",
]

# JavaScript to forcefully dismiss overlays
_OVERLAY_REMOVAL_JS = """
() => {
    // Remove fixed/absolute overlays
    const removed = [];
    document.querySelectorAll('*').forEach(el => {
        const style = window.getComputedStyle(el);
        const isOverlay = (
            (style.position === 'fixed' || style.position === 'absolute') &&
            parseFloat(style.zIndex) > 999 &&
            el.offsetWidth > window.innerWidth * 0.3 &&
            el.offsetHeight > window.innerHeight * 0.3
        );
        if (isOverlay) {
            el.remove();
            removed.push(el.tagName + '.' + el.className.split(' ')[0]);
        }
    });
    // Remove any body scroll locks
    document.body.style.overflow = 'auto';
    document.documentElement.style.overflow = 'auto';
    return removed;
}
"""

# JavaScript to find an element by visible text
_FIND_BY_TEXT_JS = """
(text) => {
    const walker = document.createTreeWalker(
        document.body,
        NodeFilter.SHOW_TEXT,
        null,
        false
    );
    while (walker.nextNode()) {
        const node = walker.currentNode;
        if (node.textContent.trim().toLowerCase().includes(text.toLowerCase())) {
            const el = node.parentElement;
            if (el && el.offsetParent !== null) {
                const rect = el.getBoundingClientRect();
                return {
                    tag: el.tagName.toLowerCase(),
                    text: el.textContent.trim().substring(0, 100),
                    x: rect.x + rect.width / 2,
                    y: rect.y + rect.height / 2,
                    selector: el.id ? '#' + el.id : null
                };
            }
        }
    }
    return null;
}
"""


class SelfHealingEngine:
    """Runtime self-healing capabilities for the browser agent.

    Usage::

        healer = SelfHealingEngine(page, llm)
        result = await healer.dismiss_popups()
        result = await healer.find_element_by_text("Submit")
        result = await healer.generate_selector("the login button")
    """

    def __init__(self, page: Page, llm: LLMClient | None = None) -> None:
        self._page = page
        self._llm = llm

    async def dismiss_popups(self) -> HealingResult:
        """Try to dismiss any cookie banners, modals, or overlays.

        Goes through a list of known popup selectors, then falls back
        to forcefully removing high-z-index overlays via JS injection.
        """
        dismissed: list[str] = []

        # Strategy 1: Click known popup buttons
        for selector in _POPUP_SELECTORS:
            try:
                locator = self._page.locator(selector).first
                if await locator.is_visible(timeout=500):
                    await locator.click(timeout=2000)
                    dismissed.append(selector)
                    await asyncio.sleep(0.5)
            except Exception:
                continue

        if dismissed:
            logger.info("popups_dismissed_by_click", selectors=dismissed)
            return HealingResult(
                success=True,
                strategy="click_dismiss",
                description=f"Dismissed {len(dismissed)} popup(s) by clicking: {', '.join(dismissed[:3])}",
            )

        # Strategy 2: Forcefully remove overlays via JavaScript
        try:
            removed = await self._page.evaluate(_OVERLAY_REMOVAL_JS)
            if removed:
                logger.info("overlays_removed_by_js", removed=removed)
                return HealingResult(
                    success=True,
                    strategy="js_removal",
                    description=f"Forcefully removed {len(removed)} overlay(s): {', '.join(removed[:3])}",
                )
        except Exception as e:
            logger.debug("overlay_removal_failed", error=str(e))

        return HealingResult(
            success=False,
            strategy="none",
            description="No popups or overlays detected",
        )

    async def find_element_by_text(self, text: str) -> dict[str, Any] | None:
        """Find a visible element by its text content.

        Falls back to JavaScript text walking when Playwright selectors fail.
        """
        try:
            result = await self._page.evaluate(_FIND_BY_TEXT_JS, text)
            if result:
                logger.info("element_found_by_text", text=text[:50], element=result)
                return result
        except Exception as e:
            logger.debug("text_search_failed", error=str(e))
        return None

    async def click_by_text(self, text: str) -> HealingResult:
        """Find and click an element by its visible text."""
        element = await self.find_element_by_text(text)
        if element and element.get("x") and element.get("y"):
            await self._page.mouse.click(element["x"], element["y"])
            await asyncio.sleep(0.5)
            return HealingResult(
                success=True,
                strategy="text_click",
                description=f"Clicked '{text}' at ({element['x']:.0f}, {element['y']:.0f})",
            )
        return HealingResult(
            success=False,
            strategy="text_click",
            description=f"Could not find visible element with text '{text}'",
            error="Element not found",
        )

    async def generate_selector(self, description: str) -> str | None:
        """Ask the LLM to generate a CSS selector for a described element.

        This is the "truly self-healing" capability — the agent writes
        new selectors it never had before.
        """
        if not self._llm:
            return None

        # Get the page HTML (trimmed)
        html = await self._page.evaluate(
            "() => document.body.innerHTML.substring(0, 5000)"
        )

        response = await self._llm.chat([
            {
                "role": "system",
                "content": (
                    "You are a CSS selector expert. Given a description of an HTML element "
                    "and a snippet of the page's HTML, return ONLY a CSS selector that would "
                    "match the described element. No explanation, just the selector."
                ),
            },
            {
                "role": "user",
                "content": f"Find: {description}\n\nHTML:\n{html}",
            },
        ], temperature=0.0, max_tokens=100)

        selector = response.content.strip().strip("`'\"")
        if selector:
            # Validate the selector works
            try:
                count = await self._page.locator(selector).count()
                if count > 0:
                    logger.info("generated_selector", description=description, selector=selector)
                    return selector
            except Exception:
                pass

        logger.warning("selector_generation_failed", description=description)
        return None

    async def inject_helper(self, code: str) -> bool:
        """Inject a JavaScript helper function into the page.

        This allows the agent to dynamically extend its own capabilities
        by writing and deploying custom JS at runtime.
        """
        try:
            await self._page.evaluate(code)
            logger.info("helper_injected", code_length=len(code))
            return True
        except Exception as e:
            logger.error("helper_injection_failed", error=str(e))
            return False

    async def wait_for_network_idle(self, timeout_ms: int = 5000) -> bool:
        """Wait for network activity to settle."""
        try:
            await self._page.wait_for_load_state("networkidle", timeout=timeout_ms)
            return True
        except Exception:
            return False

    async def scroll_to_element(self, text: str) -> HealingResult:
        """Find an element by text and scroll it into view."""
        element = await self.find_element_by_text(text)
        if element:
            js = f"window.scrollTo({{ top: {element['y'] - 200}, behavior: 'smooth' }})"
            await self._page.evaluate(js)
            await asyncio.sleep(0.5)
            return HealingResult(
                success=True,
                strategy="scroll_to_text",
                description=f"Scrolled to '{text}'",
            )
        return HealingResult(
            success=False,
            strategy="scroll_to_text",
            description=f"Could not find '{text}' to scroll to",
            error="Element not found",
        )
