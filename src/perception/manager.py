"""
Perception Manager — orchestrates multi-modal page perception.

Implements the fallback chain:
    DOM extraction  →  Accessibility Tree  →  LLM Vision

Produces a ``PageState`` that the cognitive layer consumes.
"""

from __future__ import annotations

import base64
from pathlib import Path

import structlog
from playwright.async_api import Page

from src.config import settings
from src.perception.dom_extractor import DOMExtractor, PageElement
from src.perception.fusion import PageState, merge_dom_and_vision
from src.perception.vision import VisionAnalyzer

logger = structlog.get_logger(__name__)


class PerceptionManager:
    """Orchestrates the full perception pipeline.

    Usage::

        pm = PerceptionManager()
        state = await pm.perceive(page)
        print(state.get_interactable_summary())
    """

    def __init__(
        self,
        *,
        use_vision: bool = False,
        max_elements: int | None = None,
    ) -> None:
        self.dom_extractor = DOMExtractor(
            max_elements=max_elements or settings.max_dom_elements
        )
        self.vision_analyzer = VisionAnalyzer()
        self.use_vision = use_vision

    async def perceive(
        self,
        page: Page,
        *,
        force_vision: bool = False,
        save_screenshot: bool = True,
    ) -> PageState:
        """Perceive the current page state through all available modalities.

        Args:
            page: Playwright page to perceive.
            force_vision: If True, always run LLM vision even if DOM works.
            save_screenshot: If True, save screenshot to disk for debugging.

        Returns:
            PageState with all extracted information.
        """
        # ── 1. Take screenshot ────────────────────────────────────
        screenshot_bytes = await page.screenshot(full_page=False, type="png")
        screenshot_b64 = base64.b64encode(screenshot_bytes).decode("utf-8")

        screenshot_path = ""
        if save_screenshot:
            screenshot_path = await self._save_screenshot(screenshot_bytes, page.url)

        # ── 2. Extract DOM elements (primary) ─────────────────────
        dom_elements = await self.dom_extractor.extract(page)
        perception_source = "dom"

        # ── 3. Vision analysis (fallback or supplement) ───────────
        vision_elements: list[PageElement] = []
        page_description = ""

        if force_vision or (self.use_vision and len(dom_elements) < 5):
            # DOM probably failed — use vision
            logger.info("using_vision_fallback", dom_count=len(dom_elements))
            vision_result = await self.vision_analyzer.analyze(screenshot_bytes)
            vision_elements = vision_result.elements
            page_description = vision_result.description
            perception_source = "vision" if not dom_elements else "hybrid"

        # ── 4. Merge elements ─────────────────────────────────────
        if dom_elements and vision_elements:
            all_elements = merge_dom_and_vision(dom_elements, vision_elements)
            perception_source = "hybrid"
        elif dom_elements:
            all_elements = dom_elements
        else:
            all_elements = vision_elements

        interactable = [e for e in all_elements if e.is_interactable]

        # ── 5. Page metadata ──────────────────────────────────────
        metadata = await self.dom_extractor.get_page_metadata(page)

        scroll_position = await page.evaluate(
            "() => ({x: window.scrollX, y: window.scrollY})"
        )
        page_dimensions = await page.evaluate(
            "() => ({width: document.documentElement.scrollWidth, "
            "height: document.documentElement.scrollHeight})"
        )
        viewport_dimensions = await page.evaluate(
            "() => ({width: window.innerWidth, height: window.innerHeight})"
        )

        # ── 6. Build PageState ────────────────────────────────────
        state = PageState(
            url=metadata["url"],
            title=metadata["title"],
            elements=all_elements,
            interactable_elements=interactable,
            screenshot_b64=screenshot_b64,
            screenshot_path=screenshot_path,
            page_description=page_description,
            perception_source=perception_source,
            dom_element_count=len(dom_elements),
            vision_element_count=len(vision_elements),
            scroll_position=scroll_position,
            page_dimensions=page_dimensions,
            viewport_dimensions=viewport_dimensions,
        )

        logger.info(
            "perception_complete",
            url=state.url[:80],
            source=perception_source,
            elements=len(all_elements),
            interactable=len(interactable),
        )
        return state

    async def _save_screenshot(self, screenshot_bytes: bytes, url: str) -> str:
        """Save screenshot to disk and return the file path."""
        from datetime import datetime

        screenshots_dir = settings.screenshots_path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Clean URL for filename
        clean_url = url.replace("https://", "").replace("http://", "")
        clean_url = "".join(c if c.isalnum() else "_" for c in clean_url)[:50]
        filename = f"{timestamp}_{clean_url}.png"
        filepath = screenshots_dir / filename

        filepath.write_bytes(screenshot_bytes)
        return str(filepath)

    async def close(self) -> None:
        """Clean up resources."""
        await self.vision_analyzer.close()
