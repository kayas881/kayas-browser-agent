"""
Working Memory — manages the LLM context window budget.

The context window is the agent's "RAM".  We must fit the system prompt,
page state, conversation history, memory context, and tool definitions
into a finite token budget.  WorkingMemory handles:
  • Estimating token counts
  • Prioritising what goes into the context window
  • Sliding window over conversation history (drop old messages)
  • Injecting memory context from episodic/wiki stores
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import structlog

from src.memory.schemas import MemoryContext

logger = structlog.get_logger(__name__)


# Simple token estimator: ~4 chars per token for English text
_CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Quick token count estimate without a tokenizer."""
    return len(text) // _CHARS_PER_TOKEN + 1


@dataclass
class WorkingMemory:
    """Manages what fits into the LLM context window.

    Usage::

        wm = WorkingMemory(max_tokens=16000)
        wm.set_system_prompt(system_prompt)
        wm.add_user_message("Fill out the form")
        wm.add_page_state(state_summary)
        wm.inject_memory(memory_context)

        messages = wm.get_messages()  # fits within budget
    """

    max_tokens: int = 16000
    # Token budget allocation (percentages)
    system_budget: float = 0.15     # 15% for system prompt
    memory_budget: float = 0.10     # 10% for memory context
    page_budget: float = 0.30       # 30% for current page state
    history_budget: float = 0.45    # 45% for conversation history

    _system_prompt: str = ""
    _memory_context: str = ""
    _messages: list[dict[str, Any]] = field(default_factory=list)
    _total_tokens_estimate: int = 0

    def set_system_prompt(self, prompt: str) -> None:
        """Set the system prompt (always included, never trimmed)."""
        self._system_prompt = prompt

    def inject_memory(self, context: MemoryContext) -> None:
        """Inject memory context that will be prepended to the conversation."""
        parts: list[str] = []
        if context.domain_knowledge:
            parts.append(f"## Domain Knowledge\n{context.domain_knowledge}")
        if context.relevant_episodes:
            parts.append("## Past Experiences")
            for ep in context.relevant_episodes[:3]:
                parts.append(ep)
        if context.relevant_procedures:
            parts.append("## Known Procedures")
            for proc in context.relevant_procedures[:2]:
                parts.append(proc)
        if context.cached_sequences > 0:
            parts.append(f"\n(Note: {context.cached_sequences} cached action sequences available for this domain)")

        self._memory_context = "\n\n".join(parts)

    def add_message(self, role: str, content: str) -> None:
        """Add a message to the conversation history."""
        self._messages.append({"role": role, "content": content})
        self._total_tokens_estimate += estimate_tokens(content)

    def get_messages(self) -> list[dict[str, Any]]:
        """Build the final message list that fits within the token budget.

        Returns messages in order: system → memory → trimmed history.
        """
        result: list[dict[str, Any]] = []

        # 1. System prompt (always included)
        if self._system_prompt:
            result.append({"role": "system", "content": self._system_prompt})

        # 2. Memory context (injected as a system message)
        if self._memory_context:
            budget = int(self.max_tokens * self.memory_budget)
            trimmed_memory = self._trim_to_budget(self._memory_context, budget)
            if trimmed_memory:
                result.append({
                    "role": "system",
                    "content": f"[MEMORY CONTEXT]\n{trimmed_memory}",
                })

        # 3. Conversation history (most recent messages prioritized)
        history_budget = int(self.max_tokens * self.history_budget)
        trimmed_history = self._trim_history(self._messages, history_budget)
        result.extend(trimmed_history)

        return result

    def get_token_estimate(self) -> dict[str, int]:
        """Current token usage breakdown."""
        return {
            "system": estimate_tokens(self._system_prompt),
            "memory": estimate_tokens(self._memory_context),
            "history": self._total_tokens_estimate,
            "budget": self.max_tokens,
        }

    def clear_history(self) -> None:
        """Clear conversation history (keep system prompt and memory)."""
        self._messages.clear()
        self._total_tokens_estimate = 0

    def _trim_to_budget(self, text: str, budget_tokens: int) -> str:
        """Trim text to fit within a token budget."""
        max_chars = budget_tokens * _CHARS_PER_TOKEN
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "\n... (trimmed)"

    def _trim_history(
        self,
        messages: list[dict[str, Any]],
        budget_tokens: int,
    ) -> list[dict[str, Any]]:
        """Keep the most recent messages that fit within the budget.

        Always preserves the first user message (the original task)
        and the most recent messages.
        """
        if not messages:
            return []

        # Always keep the first message (original task)
        first_msg = messages[0] if messages else None
        remaining = messages[1:] if len(messages) > 1 else []

        # Work backwards from the most recent messages
        result: list[dict[str, Any]] = []
        tokens_used = estimate_tokens(first_msg["content"]) if first_msg else 0

        for msg in reversed(remaining):
            content = msg.get("content", "")
            if isinstance(content, list):
                # Vision messages with image data — estimate conservatively
                msg_tokens = 500
            else:
                msg_tokens = estimate_tokens(str(content))

            if tokens_used + msg_tokens > budget_tokens:
                break
            result.insert(0, msg)
            tokens_used += msg_tokens

        # Prepend the first message
        if first_msg:
            final = [first_msg]
            if result and len(remaining) > len(result):
                # Add a note about trimmed history
                trimmed_count = len(remaining) - len(result)
                final.append({
                    "role": "system",
                    "content": f"[{trimmed_count} earlier messages trimmed to fit context window]",
                })
            final.extend(result)
            return final

        return result
