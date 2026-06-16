"""
Browser Manager — handles Chromium lifecycle, launch, and connection.

Provides persistent browser profiles (cookies/sessions survive restarts),
headed mode for debugging, and tab management.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import structlog
from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    async_playwright,
)

from src.config import settings

logger = structlog.get_logger(__name__)


class BrowserManager:
    """Manages a persistent Chromium browser instance.

    Usage::

        bm = BrowserManager()
        await bm.launch()
        page = await bm.new_page()
        # ... do stuff ...
        await bm.close()
    """

    def __init__(self) -> None:
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._pages: dict[str, Page] = {}

    @property
    def is_running(self) -> bool:
        return self._browser is not None and self._browser.is_connected()

    @property
    def context(self) -> BrowserContext:
        if self._context is None:
            raise RuntimeError("Browser not launched. Call launch() first.")
        return self._context

    async def launch(self) -> None:
        """Launch a Chromium browser with persistent profile."""
        if self.is_running:
            logger.info("browser_already_running")
            return

        self._playwright = await async_playwright().start()

        # Ensure profile directory exists
        profile_dir = settings.profile_path
        profile_dir.mkdir(parents=True, exist_ok=True)

        # Launch with persistent context (preserves cookies, localStorage, etc.)
        self._context = await self._playwright.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=settings.browser_headless,
            viewport={
                "width": settings.browser_viewport_width,
                "height": settings.browser_viewport_height,
            },
            # Anti-detection basics
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-first-run",
                "--no-default-browser-check",
            ],
            ignore_default_args=["--enable-automation"],
            # Permissions
            permissions=["geolocation", "notifications"],
            # Timeouts
            timeout=settings.browser_timeout_ms,
        )

        # Track the default page
        if self._context.pages:
            page = self._context.pages[0]
            self._pages["main"] = page
        else:
            page = await self._context.new_page()
            self._pages["main"] = page

        logger.info(
            "browser_launched",
            headless=settings.browser_headless,
            profile=str(profile_dir),
            pages=len(self._context.pages),
        )

    async def get_page(self, name: str = "main") -> Page:
        """Get a named page, creating it if it doesn't exist."""
        if name not in self._pages or self._pages[name].is_closed():
            page = await self.context.new_page()
            self._pages[name] = page
            logger.info("page_created", name=name)
        return self._pages[name]

    async def new_page(self, name: str | None = None) -> Page:
        """Open a new tab/page."""
        page = await self.context.new_page()
        tab_name = name or f"tab_{len(self._pages)}"
        self._pages[tab_name] = page
        logger.info("new_page_opened", name=tab_name)
        return page

    async def close_page(self, name: str) -> None:
        """Close a specific page/tab."""
        if name in self._pages:
            page = self._pages.pop(name)
            if not page.is_closed():
                await page.close()
            logger.info("page_closed", name=name)

    async def list_pages(self) -> list[dict[str, str]]:
        """List all open pages with their names, URLs, and titles."""
        result = []
        for name, page in list(self._pages.items()):
            if page.is_closed():
                del self._pages[name]
                continue
            result.append({
                "name": name,
                "url": page.url,
                "title": await page.title(),
            })
        return result

    async def navigate(self, url: str, page_name: str = "main") -> Page:
        """Navigate a page to a URL and wait for load."""
        page = await self.get_page(page_name)
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=settings.browser_timeout_ms)
            logger.info("navigated", url=url[:100], page=page_name)
        except Exception as e:
            logger.warning("navigation_failed", url=url[:100], error=str(e))
            # Still return the page — it might have partially loaded
        return page

    async def get_cdp_session(self, page_name: str = "main") -> Any:
        """Get a raw CDP session for advanced operations.

        This is the escape hatch for operations Playwright doesn't support
        natively (JS injection, console monitoring, network interception).
        """
        page = await self.get_page(page_name)
        return await page.context.new_cdp_session(page)

    async def close(self) -> None:
        """Shut down the browser and clean up."""
        if self._context:
            try:
                await self._context.close()
            except Exception as e:
                logger.warning("context_close_error", error=str(e))
            self._context = None

        if self._playwright:
            await self._playwright.stop()
            self._playwright = None

        self._pages.clear()
        logger.info("browser_closed")

    async def __aenter__(self) -> BrowserManager:
        await self.launch()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()
