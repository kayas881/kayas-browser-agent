"""
Fusion — merges multi-modal perception signals into a unified PageState.

The PageState is the single source of truth that the cognitive layer
operates on.  It combines DOM elements, vision-detected elements,
page metadata, and a screenshot into one coherent snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.perception.dom_extractor import PageElement


@dataclass
class PageState:
    """Unified representation of the current browser page state.

    This is what the Planner/Actor/Validator all receive as input.
    """

    # ── Identity ──────────────────────────────────────────────────
    url: str = ""
    title: str = ""
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    # ── Elements ──────────────────────────────────────────────────
    elements: list[PageElement] = field(default_factory=list)
    interactable_elements: list[PageElement] = field(default_factory=list)

    # ── Visual ────────────────────────────────────────────────────
    screenshot_b64: str = ""          # base64-encoded PNG
    screenshot_path: str = ""         # path to saved screenshot file
    page_description: str = ""        # natural-language description from vision

    # ── Source info ───────────────────────────────────────────────
    perception_source: str = "dom"    # "dom", "accessibility", "vision", "hybrid"
    dom_element_count: int = 0
    vision_element_count: int = 0

    # ── Page metrics ──────────────────────────────────────────────
    scroll_position: dict[str, float] = field(
        default_factory=lambda: {"x": 0, "y": 0}
    )
    page_dimensions: dict[str, float] = field(
        default_factory=lambda: {"width": 0, "height": 0}
    )
    viewport_dimensions: dict[str, float] = field(
        default_factory=lambda: {"width": 0, "height": 0}
    )

    @property
    def has_elements(self) -> bool:
        return len(self.elements) > 0

    @property
    def element_count(self) -> int:
        return len(self.elements)

    def get_element_by_id(self, element_id: int) -> PageElement | None:
        """Look up an element by its sequential ID."""
        for el in self.elements:
            if el.id == element_id:
                return el
        return None

    def get_interactable_summary(self, max_elements: int = 100) -> str:
        """Generate a compact text summary of interactable elements for LLM context.

        This is what gets injected into the LLM prompt so it knows what it
        can click/type on.
        """
        lines = [
            f"Page: {self.title} ({self.url})",
            f"Scroll: ({self.scroll_position['x']:.0f}, {self.scroll_position['y']:.0f})",
            f"Elements: {self.element_count} total, {len(self.interactable_elements)} interactable",
            "",
            "Interactable elements:",
        ]
        for el in self.interactable_elements[:max_elements]:
            lines.append(f"  {el.summary()}")

        if len(self.interactable_elements) > max_elements:
            remaining = len(self.interactable_elements) - max_elements
            lines.append(f"  ... and {remaining} more elements")

        return "\n".join(lines)

    def get_full_summary(self, max_elements: int = 200) -> str:
        """Generate a complete text summary including all visible elements."""
        lines = [
            f"Page: {self.title} ({self.url})",
            f"Source: {self.perception_source}",
            f"Scroll: ({self.scroll_position['x']:.0f}, {self.scroll_position['y']:.0f})",
            f"Page size: {self.page_dimensions['width']:.0f}x{self.page_dimensions['height']:.0f}",
            f"Viewport: {self.viewport_dimensions['width']:.0f}x{self.viewport_dimensions['height']:.0f}",
            "",
        ]

        if self.page_description:
            lines.append(f"Description: {self.page_description}")
            lines.append("")

        lines.append(f"All elements ({self.element_count}):")
        for el in self.elements[:max_elements]:
            prefix = "●" if el.is_interactable else "○"
            lines.append(f"  {prefix} {el.summary()}")

        if len(self.elements) > max_elements:
            remaining = len(self.elements) - max_elements
            lines.append(f"  ... and {remaining} more elements")

        return "\n".join(lines)


def merge_dom_and_vision(
    dom_elements: list[PageElement],
    vision_elements: list[PageElement],
) -> list[PageElement]:
    """Merge DOM-extracted and vision-detected elements, deduplicating
    by spatial overlap.

    DOM elements take priority (they have selectors for reliable clicking).
    Vision elements are added only if they don't spatially overlap with
    any DOM element.
    """
    if not vision_elements:
        return dom_elements
    if not dom_elements:
        return vision_elements

    merged = list(dom_elements)
    existing_centers = set()

    for el in dom_elements:
        if el.bbox:
            cx, cy = el.bbox.center
            # Quantize to 20px grid for fuzzy matching
            existing_centers.add((round(cx / 20), round(cy / 20)))

    added = 0
    for vel in vision_elements:
        if vel.bbox:
            cx, cy = vel.bbox.center
            grid_key = (round(cx / 20), round(cy / 20))
            if grid_key not in existing_centers:
                vel.id = len(merged)
                merged.append(vel)
                existing_centers.add(grid_key)
                added += 1

    return merged
