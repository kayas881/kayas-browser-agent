"""
CDP Harness — thin raw websocket layer for direct Chrome DevTools Protocol
communication.

This is the self-healing escape hatch.  When Playwright's API isn't enough
(injecting JS, monitoring console logs, intercepting network requests),
we talk directly to the browser via CDP.
"""

from __future__ import annotations

import json
from typing import Any, Callable

import structlog

logger = structlog.get_logger(__name__)


class CDPHarness:
    """Direct CDP communication layer via Playwright's CDP sessions.

    This wraps Playwright's CDPSession (not a raw websocket) for safety,
    but gives us full access to all CDP domains.

    Usage::

        session = await browser_manager.get_cdp_session()
        harness = CDPHarness(session)
        result = await harness.evaluate_js("document.title")
    """

    def __init__(self, cdp_session: Any) -> None:
        self._session = cdp_session
        self._console_listeners: list[Callable] = []

    async def evaluate_js(self, expression: str) -> Any:
        """Execute JavaScript in the page context and return the result.

        This is the core self-healing capability — if the agent needs
        a function that doesn't exist, it can write and inject it here.
        """
        try:
            result = await self._session.send(
                "Runtime.evaluate",
                {
                    "expression": expression,
                    "returnByValue": True,
                    "awaitPromise": True,
                },
            )
            if "exceptionDetails" in result:
                error = result["exceptionDetails"]
                logger.warning("js_evaluation_error", error=str(error))
                return {"error": str(error)}
            return result.get("result", {}).get("value")
        except Exception as e:
            logger.error("cdp_evaluate_failed", error=str(e))
            return {"error": str(e)}

    async def inject_script(self, script: str) -> bool:
        """Inject a JavaScript function/script into the page context.

        Used for self-healing: the agent can define new helper functions
        at runtime that persist for the lifetime of the page.
        """
        try:
            await self._session.send(
                "Runtime.evaluate",
                {
                    "expression": script,
                    "returnByValue": False,
                },
            )
            logger.info("script_injected", length=len(script))
            return True
        except Exception as e:
            logger.error("script_injection_failed", error=str(e))
            return False

    async def start_console_monitoring(self) -> None:
        """Start capturing browser console logs via CDP.

        Console logs are invaluable for diagnosing silent failures
        (JS errors, network issues, etc.).
        """
        await self._session.send("Runtime.enable")
        self._session.on(
            "Runtime.consoleAPICalled",
            self._on_console_message,
        )
        logger.info("console_monitoring_started")

    def _on_console_message(self, params: dict[str, Any]) -> None:
        """Handle incoming console messages."""
        msg_type = params.get("type", "log")
        args = params.get("args", [])
        text_parts = []
        for arg in args:
            val = arg.get("value") or arg.get("description", "")
            if val:
                text_parts.append(str(val))
        message = " ".join(text_parts)

        if msg_type == "error":
            logger.warning("console_error", message=message[:500])
        elif msg_type == "warning":
            logger.debug("console_warning", message=message[:200])

        for listener in self._console_listeners:
            listener(msg_type, message)

    def on_console(self, callback: Callable[[str, str], None]) -> None:
        """Register a callback for console messages.

        Args:
            callback: Function(type, message) called for each console log.
        """
        self._console_listeners.append(callback)

    async def enable_network_interception(self) -> None:
        """Enable network request/response monitoring via CDP."""
        await self._session.send("Network.enable")
        logger.info("network_interception_enabled")

    async def get_cookies(self) -> list[dict[str, Any]]:
        """Get all cookies from the current browser context."""
        result = await self._session.send("Network.getAllCookies")
        return result.get("cookies", [])

    async def emulate_media(self, media: str = "screen") -> None:
        """Emulate CSS media type (screen, print)."""
        await self._session.send(
            "Emulation.setEmulatedMedia",
            {"media": media},
        )

    async def take_screenshot_cdp(self) -> str:
        """Take a screenshot directly via CDP (returns base64 PNG)."""
        result = await self._session.send(
            "Page.captureScreenshot",
            {"format": "png"},
        )
        return result.get("data", "")

    async def detach(self) -> None:
        """Detach the CDP session."""
        try:
            await self._session.detach()
            logger.info("cdp_session_detached")
        except Exception:
            pass
