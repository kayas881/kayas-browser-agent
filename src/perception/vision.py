"""
Vision — sends screenshots to GPT-4.1-mini for visual understanding.

Since we have 4 GB VRAM (RTX 3050) which is too tight for OmniParser V2
locally, we use the LLM's built-in vision capability instead.  Screenshots
are base64-encoded and sent to Azure OpenAI GPT-4.1-mini which natively
supports image inputs.

This gives us:
  • Element identification when DOM extraction fails (canvas, shadow DOM)
  • Visual layout understanding (where things are relative to each other)
  • Text extraction from images / screenshots via the LLM
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path

import httpx
import structlog
from PIL import Image

from src.config import settings
from src.perception.dom_extractor import BoundingBox, PageElement

logger = structlog.get_logger(__name__)


@dataclass
class VisionResult:
    """Result from vision analysis."""

    elements: list[PageElement]
    description: str  # natural-language page summary
    raw_response: str


class VisionAnalyzer:
    """Uses GPT-4.1-mini vision to analyze screenshots."""

    SYSTEM_PROMPT = """You are a browser automation vision system. Analyze the screenshot and identify ALL interactive elements on the page.

For each element, output a JSON array with objects containing:
- "id": sequential integer starting from 0
- "tag": HTML element type (button, input, a, select, textarea, etc.)
- "role": ARIA role or functional role
- "text": visible text on or near the element
- "name": accessible name or label
- "input_type": for inputs, the type (text, email, password, checkbox, etc.)
- "placeholder": placeholder text if visible
- "is_interactable": true if the user can click/type on it
- "bbox": {"x": pixels_from_left, "y": pixels_from_top, "width": px, "height": px}

Also provide a brief "description" of the page's current state.

Respond with ONLY valid JSON in this format:
{
    "description": "Brief page description",
    "elements": [...]
}"""

    def __init__(self) -> None:
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=60.0)
        return self._client

    async def analyze(
        self,
        screenshot_bytes: bytes,
        *,
        max_elements: int = 50,
    ) -> VisionResult:
        """Analyze a screenshot using GPT-4.1-mini vision.

        Args:
            screenshot_bytes: PNG screenshot as bytes.
            max_elements: Maximum elements to return.

        Returns:
            VisionResult with detected elements and page description.
        """
        # Resize if needed to reduce token cost (max 1280px wide)
        img = Image.open(io.BytesIO(screenshot_bytes))
        if img.width > 1280:
            ratio = 1280 / img.width
            img = img.resize((1280, int(img.height * ratio)), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            screenshot_bytes = buf.getvalue()

        b64_image = base64.b64encode(screenshot_bytes).decode("utf-8")

        client = await self._get_client()

        # Azure OpenAI chat completions endpoint
        url = f"{settings.azure_openai_endpoint}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "api-key": settings.azure_openai_api_key,
        }
        payload = {
            "model": settings.azure_openai_deployment,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Analyze this browser screenshot. Identify up to {max_elements} interactive elements with their bounding boxes.",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{b64_image}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
            "temperature": 0.1,
            "max_tokens": settings.llm_max_tokens,
        }

        try:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except Exception as e:
            logger.error("vision_analysis_failed", error=str(e))
            return VisionResult(elements=[], description="Vision analysis failed", raw_response=str(e))

        # Parse the LLM's JSON response
        return self._parse_response(content)

    def _parse_response(self, raw: str) -> VisionResult:
        """Parse the LLM's JSON response into structured elements."""
        # Strip markdown code fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            lines = lines[1:]  # remove opening fence
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]  # remove closing fence
            cleaned = "\n".join(lines)

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("vision_json_parse_failed", raw_length=len(raw))
            return VisionResult(
                elements=[],
                description="Failed to parse vision response",
                raw_response=raw,
            )

        description = data.get("description", "")
        elements: list[PageElement] = []

        for i, el_data in enumerate(data.get("elements", [])):
            bbox = None
            if "bbox" in el_data and el_data["bbox"]:
                b = el_data["bbox"]
                bbox = BoundingBox(
                    x=b.get("x", 0),
                    y=b.get("y", 0),
                    width=b.get("width", 0),
                    height=b.get("height", 0),
                )

            elements.append(
                PageElement(
                    id=i,
                    tag=el_data.get("tag", "unknown"),
                    role=el_data.get("role", ""),
                    text=el_data.get("text", ""),
                    name=el_data.get("name", ""),
                    attributes={},
                    bbox=bbox,
                    is_interactable=el_data.get("is_interactable", False),
                    is_visible=True,
                    selector="",
                    value=el_data.get("value", ""),
                    input_type=el_data.get("input_type", ""),
                    placeholder=el_data.get("placeholder", ""),
                )
            )

        logger.info(
            "vision_analyzed",
            elements_found=len(elements),
            description_length=len(description),
        )
        return VisionResult(elements=elements, description=description, raw_response=raw)

    async def describe_page(self, screenshot_bytes: bytes) -> str:
        """Get a natural-language description of the current page state."""
        result = await self.analyze(screenshot_bytes, max_elements=0)
        return result.description

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
