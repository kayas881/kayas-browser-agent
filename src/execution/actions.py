"""
Action Primitives — the specific browser actions the LLM can invoke.

Each action is a tool the cognitive layer can call.  Actions are designed
to be atomic, deterministic, and always return an ``ActionResult`` with
success/failure status and a description of what happened.

These are exposed to the LLM as function/tool definitions so it can
reason about which action to take next.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import structlog
from playwright.async_api import Page, TimeoutError as PlaywrightTimeout

from src.config import settings

logger = structlog.get_logger(__name__)


# ────────────────────────────────────────────────────────────────────
# Data Models
# ────────────────────────────────────────────────────────────────────


class ActionType(str, Enum):
    CLICK = "click"
    TYPE = "type"
    SCROLL = "scroll"
    NAVIGATE = "navigate"
    GO_BACK = "go_back"
    WAIT = "wait"
    SELECT = "select"
    HOVER = "hover"
    PRESS_KEY = "press_key"
    SCREENSHOT = "screenshot"
    EXTRACT_TEXT = "extract_text"
    CLEAR_AND_TYPE = "clear_and_type"
    DONE = "done"


@dataclass
class ActionResult:
    """Result of executing a browser action."""

    success: bool
    action: ActionType
    description: str                   # what happened, human-readable
    error: str = ""                    # error message if failed
    data: dict[str, Any] = field(default_factory=dict)  # extracted data
    url_after: str = ""                # URL after action
    title_after: str = ""              # page title after action


# ────────────────────────────────────────────────────────────────────
# Tool Definitions for LLM (OpenAI function calling schema)
# ────────────────────────────────────────────────────────────────────

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "click",
            "description": "Click on an element identified by its ID from the page state. Use this for buttons, links, checkboxes, radio buttons, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {
                        "type": "integer",
                        "description": "The numeric ID of the element to click (from the page state listing).",
                    },
                },
                "required": ["element_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Type text into an input field. The field must be identified by its element ID. This will click the field first to focus it, then type.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {
                        "type": "integer",
                        "description": "The numeric ID of the input element to type into.",
                    },
                    "text": {
                        "type": "string",
                        "description": "The text to type into the field.",
                    },
                },
                "required": ["element_id", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clear_and_type",
            "description": "Clear an input field completely and type new text. Use this when you need to replace existing text in a field.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {
                        "type": "integer",
                        "description": "The numeric ID of the input element.",
                    },
                    "text": {
                        "type": "string",
                        "description": "The new text to type after clearing.",
                    },
                },
                "required": ["element_id", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "select_option",
            "description": "Select an option from a dropdown/select element.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {
                        "type": "integer",
                        "description": "The numeric ID of the select element.",
                    },
                    "value": {
                        "type": "string",
                        "description": "The value or visible text of the option to select.",
                    },
                },
                "required": ["element_id", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navigate",
            "description": "Navigate the browser to a specific URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL to navigate to.",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "go_back",
            "description": "Navigate back to the previous page in browser history.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll the page in a direction. Use this to reveal elements that are below or above the current viewport.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": ["up", "down"],
                        "description": "Direction to scroll.",
                    },
                    "amount": {
                        "type": "integer",
                        "description": "Number of pixels to scroll. Default is 500.",
                        "default": 500,
                    },
                },
                "required": ["direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "press_key",
            "description": "Press a keyboard key (e.g., Enter, Tab, Escape, ArrowDown).",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "The key to press. Examples: 'Enter', 'Tab', 'Escape', 'ArrowDown', 'Backspace'.",
                    },
                },
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hover",
            "description": "Hover over an element to trigger hover effects or reveal hidden menus.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {
                        "type": "integer",
                        "description": "The numeric ID of the element to hover over.",
                    },
                },
                "required": ["element_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait",
            "description": "Wait for a specified number of seconds. Use when the page needs time to load or process.",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {
                        "type": "number",
                        "description": "Number of seconds to wait (1-10).",
                    },
                },
                "required": ["seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Signal that the current sub-goal or task is complete. Call this when you have finished the requested action.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Brief summary of what was accomplished.",
                    },
                },
                "required": ["summary"],
            },
        },
    },
]


# ────────────────────────────────────────────────────────────────────
# Action Executor
# ────────────────────────────────────────────────────────────────────

class ActionExecutor:
    """Executes browser actions on a Playwright Page.

    The LLM calls tool functions by name; this class dispatches those
    calls to the actual Playwright API methods.

    Usage::

        executor = ActionExecutor(page, elements)
        result = await executor.execute("click", {"element_id": 5})
    """

    def __init__(
        self,
        page: Page,
        elements: list[Any] | None = None,
    ) -> None:
        self.page = page
        self._elements = elements or []

    def update_elements(self, elements: list[Any]) -> None:
        """Update the known elements list (after re-perceiving the page)."""
        self._elements = elements

    async def execute(self, action_name: str, params: dict[str, Any]) -> ActionResult:
        """Dispatch an action by name and return the result."""
        handler = {
            "click": self._click,
            "type_text": self._type_text,
            "clear_and_type": self._clear_and_type,
            "select_option": self._select_option,
            "navigate": self._navigate,
            "go_back": self._go_back,
            "scroll": self._scroll,
            "press_key": self._press_key,
            "hover": self._hover,
            "wait": self._wait,
            "done": self._done,
        }.get(action_name)

        if handler is None:
            return ActionResult(
                success=False,
                action=ActionType.CLICK,
                description=f"Unknown action: {action_name}",
                error=f"No handler for action '{action_name}'",
            )

        try:
            result = await handler(**params)
            result.url_after = self.page.url
            result.title_after = await self.page.title()
            return result
        except Exception as e:
            logger.error("action_failed", action=action_name, error=str(e))
            try:
                action_type = ActionType(action_name)
            except ValueError:
                action_type = ActionType.CLICK
            return ActionResult(
                success=False,
                action=action_type,
                description=f"Action '{action_name}' failed",
                error=str(e),
                url_after=self.page.url,
            )

    def _get_element(self, element_id: int) -> Any:
        """Find element by ID."""
        for el in self._elements:
            if el.id == element_id:
                return el
        return None

    async def _find_playwright_element(self, element: Any) -> Any:
        """Resolve a PageElement to a Playwright Locator.

        Tries multiple strategies in order:
        1. CSS selector (if we have one)
        2. Bounding box coordinate click (if we have bbox)
        3. Text-based selection
        """
        # Strategy 1: CSS selector
        if element.selector:
            try:
                locator = self.page.locator(element.selector).first
                if await locator.is_visible(timeout=2000):
                    return locator
            except Exception:
                pass

        # Strategy 2: Role + name accessibility selector
        if element.role and element.name:
            try:
                locator = self.page.get_by_role(element.role, name=element.name).first
                if await locator.is_visible(timeout=2000):
                    return locator
            except Exception:
                pass

        # Strategy 3: Text-based
        if element.text:
            try:
                locator = self.page.get_by_text(element.text[:50], exact=False).first
                if await locator.is_visible(timeout=2000):
                    return locator
            except Exception:
                pass

        # Strategy 4: Coordinate click (last resort)
        return None

    async def _click(self, element_id: int) -> ActionResult:
        """Click on an element."""
        element = self._get_element(element_id)
        if not element:
            return ActionResult(
                success=False,
                action=ActionType.CLICK,
                description=f"Element {element_id} not found",
                error=f"No element with ID {element_id}",
            )

        # Try Playwright locator first
        locator = await self._find_playwright_element(element)
        if locator:
            try:
                await locator.click(timeout=5000)
                await self.page.wait_for_load_state("domcontentloaded", timeout=5000)
                return ActionResult(
                    success=True,
                    action=ActionType.CLICK,
                    description=f"Clicked {element.summary()}",
                )
            except PlaywrightTimeout:
                pass
            except Exception as e:
                logger.debug("locator_click_failed", error=str(e))

        # Fallback: coordinate click
        if element.bbox:
            cx, cy = element.bbox.center
            await self.page.mouse.click(cx, cy)
            await asyncio.sleep(0.5)
            return ActionResult(
                success=True,
                action=ActionType.CLICK,
                description=f"Clicked at coordinates ({cx:.0f}, {cy:.0f}) — {element.summary()}",
            )

        return ActionResult(
            success=False,
            action=ActionType.CLICK,
            description=f"Could not click element {element_id}",
            error="No locator or coordinates available",
        )

    async def _type_text(self, element_id: int, text: str) -> ActionResult:
        """Type text into an input element."""
        element = self._get_element(element_id)
        if not element:
            return ActionResult(
                success=False,
                action=ActionType.TYPE,
                description=f"Element {element_id} not found",
                error=f"No element with ID {element_id}",
            )

        locator = await self._find_playwright_element(element)
        if locator:
            try:
                await locator.click(timeout=3000)
                await locator.fill(text)
                return ActionResult(
                    success=True,
                    action=ActionType.TYPE,
                    description=f"Typed '{text[:50]}' into {element.summary()}",
                )
            except Exception as e:
                logger.debug("fill_failed_trying_type", error=str(e))
                try:
                    await locator.click(timeout=3000)
                    await locator.press_sequentially(text, delay=50)
                    return ActionResult(
                        success=True,
                        action=ActionType.TYPE,
                        description=f"Typed '{text[:50]}' into {element.summary()} (sequential)",
                    )
                except Exception as e2:
                    logger.debug("sequential_type_failed", error=str(e2))

        # Fallback: coordinate click then keyboard type
        if element.bbox:
            cx, cy = element.bbox.center
            await self.page.mouse.click(cx, cy)
            await asyncio.sleep(0.3)
            await self.page.keyboard.type(text, delay=50)
            return ActionResult(
                success=True,
                action=ActionType.TYPE,
                description=f"Typed '{text[:50]}' at ({cx:.0f}, {cy:.0f})",
            )

        return ActionResult(
            success=False,
            action=ActionType.TYPE,
            description=f"Could not type into element {element_id}",
            error="No locator or coordinates available",
        )

    async def _clear_and_type(self, element_id: int, text: str) -> ActionResult:
        """Clear a field and type new text."""
        element = self._get_element(element_id)
        if not element:
            return ActionResult(
                success=False,
                action=ActionType.CLEAR_AND_TYPE,
                description=f"Element {element_id} not found",
                error=f"No element with ID {element_id}",
            )

        locator = await self._find_playwright_element(element)
        if locator:
            try:
                await locator.click(timeout=3000)
                await locator.fill("")  # clear
                await locator.fill(text)
                return ActionResult(
                    success=True,
                    action=ActionType.CLEAR_AND_TYPE,
                    description=f"Cleared and typed '{text[:50]}' into {element.summary()}",
                )
            except Exception:
                pass

        # Fallback: select all + type
        if element.bbox:
            cx, cy = element.bbox.center
            await self.page.mouse.click(cx, cy)
            await self.page.keyboard.press("Control+a")
            await self.page.keyboard.type(text, delay=50)
            return ActionResult(
                success=True,
                action=ActionType.CLEAR_AND_TYPE,
                description=f"Cleared and typed '{text[:50]}' at ({cx:.0f}, {cy:.0f})",
            )

        return ActionResult(
            success=False,
            action=ActionType.CLEAR_AND_TYPE,
            description=f"Could not clear and type into element {element_id}",
            error="No locator or coordinates available",
        )

    async def _select_option(self, element_id: int, value: str) -> ActionResult:
        """Select an option from a dropdown."""
        element = self._get_element(element_id)
        if not element:
            return ActionResult(
                success=False,
                action=ActionType.SELECT,
                description=f"Element {element_id} not found",
                error=f"No element with ID {element_id}",
            )

        locator = await self._find_playwright_element(element)
        if locator:
            try:
                await locator.select_option(value=value, timeout=3000)
                return ActionResult(
                    success=True,
                    action=ActionType.SELECT,
                    description=f"Selected '{value}' in {element.summary()}",
                )
            except Exception:
                try:
                    await locator.select_option(label=value, timeout=3000)
                    return ActionResult(
                        success=True,
                        action=ActionType.SELECT,
                        description=f"Selected label '{value}' in {element.summary()}",
                    )
                except Exception as e:
                    return ActionResult(
                        success=False,
                        action=ActionType.SELECT,
                        description=f"Failed to select '{value}'",
                        error=str(e),
                    )

        return ActionResult(
            success=False,
            action=ActionType.SELECT,
            description=f"Could not find select element {element_id}",
            error="No locator available",
        )

    async def _navigate(self, url: str) -> ActionResult:
        """Navigate to a URL."""
        try:
            await self.page.goto(url, wait_until="domcontentloaded", timeout=settings.browser_timeout_ms)
            return ActionResult(
                success=True,
                action=ActionType.NAVIGATE,
                description=f"Navigated to {url[:100]}",
            )
        except Exception as e:
            return ActionResult(
                success=False,
                action=ActionType.NAVIGATE,
                description=f"Failed to navigate to {url[:100]}",
                error=str(e),
            )

    async def _go_back(self) -> ActionResult:
        """Go back in browser history."""
        try:
            await self.page.go_back(wait_until="domcontentloaded", timeout=settings.browser_timeout_ms)
            return ActionResult(
                success=True,
                action=ActionType.GO_BACK,
                description="Navigated back",
            )
        except Exception as e:
            return ActionResult(
                success=False,
                action=ActionType.GO_BACK,
                description="Failed to go back",
                error=str(e),
            )

    async def _scroll(self, direction: str, amount: int = 500) -> ActionResult:
        """Scroll the page."""
        delta = -amount if direction == "up" else amount
        await self.page.mouse.wheel(0, delta)
        await asyncio.sleep(0.3)
        return ActionResult(
            success=True,
            action=ActionType.SCROLL,
            description=f"Scrolled {direction} by {amount}px",
        )

    async def _press_key(self, key: str) -> ActionResult:
        """Press a keyboard key."""
        try:
            await self.page.keyboard.press(key)
            await asyncio.sleep(0.3)
            return ActionResult(
                success=True,
                action=ActionType.PRESS_KEY,
                description=f"Pressed key '{key}'",
            )
        except Exception as e:
            return ActionResult(
                success=False,
                action=ActionType.PRESS_KEY,
                description=f"Failed to press key '{key}'",
                error=str(e),
            )

    async def _hover(self, element_id: int) -> ActionResult:
        """Hover over an element."""
        element = self._get_element(element_id)
        if not element:
            return ActionResult(
                success=False,
                action=ActionType.HOVER,
                description=f"Element {element_id} not found",
                error=f"No element with ID {element_id}",
            )

        locator = await self._find_playwright_element(element)
        if locator:
            try:
                await locator.hover(timeout=3000)
                return ActionResult(
                    success=True,
                    action=ActionType.HOVER,
                    description=f"Hovered over {element.summary()}",
                )
            except Exception:
                pass

        if element.bbox:
            cx, cy = element.bbox.center
            await self.page.mouse.move(cx, cy)
            return ActionResult(
                success=True,
                action=ActionType.HOVER,
                description=f"Hovered at ({cx:.0f}, {cy:.0f})",
            )

        return ActionResult(
            success=False,
            action=ActionType.HOVER,
            description=f"Could not hover over element {element_id}",
            error="No locator or coordinates available",
        )

    async def _wait(self, seconds: float) -> ActionResult:
        """Wait for a specified duration."""
        seconds = min(max(seconds, 0.1), 10)  # clamp 0.1-10s
        await asyncio.sleep(seconds)
        return ActionResult(
            success=True,
            action=ActionType.WAIT,
            description=f"Waited {seconds:.1f} seconds",
        )

    async def _done(self, summary: str) -> ActionResult:
        """Signal task completion."""
        return ActionResult(
            success=True,
            action=ActionType.DONE,
            description=f"Task completed: {summary}",
            data={"done": True, "summary": summary},
        )
