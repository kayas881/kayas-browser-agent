"""
LLM Client — unified interface to Azure OpenAI GPT-4.1-mini.

Handles:
  • Chat completions with tool/function calling
  • Vision (image) inputs
  • Retry with exponential backoff
  • Token counting and cost tracking
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import structlog

from src.config import settings

logger = structlog.get_logger(__name__)


@dataclass
class LLMResponse:
    """Response from an LLM call."""

    content: str = ""                      # text response
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # function calls
    finish_reason: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


class LLMClient:
    """Azure OpenAI GPT-4.1-mini client with tool calling support.

    Usage::

        client = LLMClient()
        response = await client.chat(
            messages=[{"role": "user", "content": "Hello"}],
            tools=TOOL_DEFINITIONS,
        )
        if response.has_tool_calls:
            for call in response.tool_calls:
                print(call["function"]["name"], call["function"]["arguments"])
    """

    def __init__(self) -> None:
        self._client: httpx.AsyncClient | None = None
        self._total_tokens_used: int = 0
        self._total_requests: int = 0

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=120.0)
        return self._client

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: str | dict | None = None,
    ) -> LLMResponse:
        """Send a chat completion request to Azure OpenAI.

        Args:
            messages: Chat message history.
            tools: Tool/function definitions for the model to call.
            temperature: Sampling temperature (default from settings).
            max_tokens: Max response tokens (default from settings).
            tool_choice: "auto", "required", "none", or specific tool.

        Returns:
            LLMResponse with content and/or tool calls.
        """
        client = await self._get_client()

        url = f"{settings.azure_openai_endpoint}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "api-key": settings.azure_openai_api_key,
        }

        payload: dict[str, Any] = {
            "model": settings.azure_openai_deployment,
            "messages": messages,
            "temperature": temperature or settings.llm_temperature,
        }
        
        # 5.4 models use max_completion_tokens instead of max_tokens
        if "5.4" in settings.azure_openai_deployment:
            payload["max_completion_tokens"] = max_tokens or settings.llm_max_tokens
        else:
            payload["max_tokens"] = max_tokens or settings.llm_max_tokens

        if tools:
            payload["tools"] = tools
            if tool_choice:
                payload["tool_choice"] = tool_choice

        # Retry with exponential backoff
        max_retries = 3
        for attempt in range(max_retries):
            try:
                start = time.monotonic()
                resp = await client.post(url, headers=headers, json=payload)
                latency = (time.monotonic() - start) * 1000

                if resp.status_code == 429:
                    # Rate limited — back off
                    wait = min(2 ** attempt * 2, 30)
                    logger.warning("rate_limited", wait_seconds=wait, attempt=attempt)
                    await asyncio.sleep(wait)
                    continue

                if resp.status_code != 200:
                    logger.error("api_error", status=resp.status_code, text=resp.text)
                resp.raise_for_status()
                data = resp.json()

                self._total_requests += 1
                usage = data.get("usage", {})
                self._total_tokens_used += usage.get("total_tokens", 0)

                return self._parse_response(data, latency)

            except httpx.HTTPStatusError as e:
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    logger.warning(
                        "llm_request_failed",
                        status=e.response.status_code,
                        attempt=attempt,
                        retrying_in=wait,
                    )
                    await asyncio.sleep(wait)
                else:
                    logger.error("llm_request_exhausted", error=str(e))
                    return LLMResponse(
                        content=f"LLM request failed: {e}",
                        finish_reason="error",
                    )

            except Exception as e:
                logger.error("llm_request_error", error=str(e), attempt=attempt)
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                else:
                    return LLMResponse(
                        content=f"LLM request error: {e}",
                        finish_reason="error",
                    )

        return LLMResponse(content="All retries exhausted", finish_reason="error")

    def _parse_response(self, data: dict[str, Any], latency_ms: float) -> LLMResponse:
        """Parse the Azure OpenAI response into a structured LLMResponse."""
        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {})

        # Extract tool calls
        tool_calls = []
        for tc in message.get("tool_calls", []):
            fn = tc.get("function", {})
            # Parse arguments from JSON string
            try:
                args = json.loads(fn.get("arguments", "{}"))
            except json.JSONDecodeError:
                args = {}

            tool_calls.append({
                "id": tc.get("id", ""),
                "function": {
                    "name": fn.get("name", ""),
                    "arguments": args,
                },
            })

        response = LLMResponse(
            content=message.get("content", "") or "",
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason", ""),
            usage=data.get("usage", {}),
            raw=data,
            latency_ms=latency_ms,
        )

        logger.debug(
            "llm_response",
            content_length=len(response.content),
            tool_calls=len(response.tool_calls),
            tokens=response.usage.get("total_tokens", 0),
            latency_ms=f"{latency_ms:.0f}",
        )
        return response

    async def chat_with_vision(
        self,
        text_prompt: str,
        image_b64: str,
        *,
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send a chat request with an image (vision) input.

        Args:
            text_prompt: Text to accompany the image.
            image_b64: Base64-encoded PNG image.
            system_prompt: Optional system prompt.
            tools: Optional tool definitions.

        Returns:
            LLMResponse.
        """
        messages: list[dict[str, Any]] = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": text_prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_b64}",
                        "detail": "high",
                    },
                },
            ],
        })

        return await self.chat(messages, tools=tools)

    @property
    def stats(self) -> dict[str, Any]:
        """Usage statistics."""
        return {
            "total_requests": self._total_requests,
            "total_tokens": self._total_tokens_used,
        }

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
