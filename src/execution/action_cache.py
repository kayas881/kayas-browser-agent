"""
Action Cache — replays successful action sequences without LLM inference.

When the agent successfully completes a sub-goal, the action sequence is
hashed and cached.  If the agent encounters the same (url_pattern + goal)
again, it replays the cached sequence deterministically — no LLM call needed.

If the replay fails (e.g., the website changed its layout), the cache entry
is marked unreliable and the agent falls back to normal LLM-driven execution.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import structlog
from playwright.async_api import Page

from src.execution.actions import ActionExecutor
from src.memory.episodic import EpisodicMemory
from src.memory.schemas import ActionRecord, CachedActionSequence

logger = structlog.get_logger(__name__)


class ActionCache:
    """Caches and replays successful action sequences.

    Usage::

        cache = ActionCache(episodic_memory)

        # After a successful sub-goal
        cache.record_success(url, goal, action_records)

        # Before executing a new sub-goal
        sequence = cache.lookup(url, goal)
        if sequence and sequence.reliability > 0.7:
            success = await cache.replay(sequence, page, elements)
    """

    MIN_RELIABILITY = 0.7  # Below this, force fresh LLM inference

    def __init__(self, episodic: EpisodicMemory) -> None:
        self._episodic = episodic

    def record_success(
        self,
        url: str,
        goal: str,
        actions: list[ActionRecord],
    ) -> CachedActionSequence:
        """Record a successful action sequence for future replay."""
        url_pattern = self._url_to_pattern(url)
        cache_key = self._make_key(url_pattern, goal)

        # Check if we already have this sequence
        existing = self._episodic.get_cached_sequence(url_pattern, goal)

        if existing:
            existing.success_count += 1
            existing.last_used_at = datetime.now(timezone.utc)
            existing.last_succeeded_at = datetime.now(timezone.utc)
            existing.actions = actions  # update to latest successful sequence
            self._episodic.save_cached_sequence(existing)
            logger.info(
                "cache_updated",
                key=cache_key[:8],
                goal=goal[:50],
                successes=existing.success_count,
            )
            return existing

        seq = CachedActionSequence(
            cache_key=cache_key,
            url_pattern=url_pattern,
            goal_description=goal,
            actions=actions,
            success_count=1,
            last_succeeded_at=datetime.now(timezone.utc),
        )
        self._episodic.save_cached_sequence(seq)
        logger.info("cache_created", key=cache_key[:8], goal=goal[:50])
        return seq

    def record_failure(self, url: str, goal: str) -> None:
        """Record that a cached sequence failed on replay."""
        url_pattern = self._url_to_pattern(url)
        existing = self._episodic.get_cached_sequence(url_pattern, goal)
        if existing:
            existing.failure_count += 1
            existing.last_used_at = datetime.now(timezone.utc)
            self._episodic.save_cached_sequence(existing)
            logger.warning(
                "cache_failure_recorded",
                key=existing.cache_key[:8],
                reliability=f"{existing.reliability:.0%}",
            )

    def lookup(self, url: str, goal: str) -> CachedActionSequence | None:
        """Look up a cached sequence for a (url, goal) pair.

        Returns None if no cache exists or reliability is too low.
        """
        url_pattern = self._url_to_pattern(url)
        seq = self._episodic.get_cached_sequence(url_pattern, goal)

        if not seq:
            return None

        if seq.reliability < self.MIN_RELIABILITY:
            logger.info(
                "cache_skipped_low_reliability",
                key=seq.cache_key[:8],
                reliability=f"{seq.reliability:.0%}",
            )
            return None

        return seq

    async def replay(
        self,
        sequence: CachedActionSequence,
        page: Page,
        elements: list[Any],
    ) -> bool:
        """Replay a cached action sequence on the page.

        Returns True if all actions succeeded, False if any failed.
        """
        executor = ActionExecutor(page, elements)
        logger.info(
            "cache_replay_start",
            goal=sequence.goal_description[:50],
            actions=len(sequence.actions),
        )

        for i, action in enumerate(sequence.actions):
            if action.action_name == "done":
                continue  # skip done markers

            result = await executor.execute(action.action_name, action.action_args)

            if not result.success:
                logger.warning(
                    "cache_replay_failed_at_step",
                    step=i,
                    action=action.action_name,
                    error=result.error,
                )
                return False

            # Small delay between actions
            await asyncio.sleep(0.3)

        logger.info(
            "cache_replay_complete",
            goal=sequence.goal_description[:50],
        )
        return True

    # ── Helpers ───────────────────────────────────────────────────

    @staticmethod
    def _url_to_pattern(url: str) -> str:
        """Convert a URL to a pattern (domain + path, no query params).

        Example: "https://www.google.com/search?q=test" → "google.com/search"
        """
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower().replace("www.", "")
            path = parsed.path.rstrip("/")
            return f"{domain}{path}"
        except Exception:
            return url

    @staticmethod
    def _make_key(url_pattern: str, goal: str) -> str:
        content = f"{url_pattern}|{goal.lower().strip()}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def get_stats(self) -> dict[str, Any]:
        """Cache statistics."""
        sequences = self._episodic.list_cached_sequences()
        if not sequences:
            return {"total_cached": 0}
        return {
            "total_cached": len(sequences),
            "total_replays": sum(s.success_count for s in sequences),
            "avg_reliability": sum(s.reliability for s in sequences) / len(sequences),
        }
