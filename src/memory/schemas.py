"""
Memory Schemas — Pydantic models for all memory objects.

These models define the structure of data stored in episodic memory,
the wiki, and the action cache.  Using Pydantic ensures data integrity
and makes serialization/deserialization to SQLite and JSON trivial.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ────────────────────────────────────────────────────────────────────
# Episodic Memory Models
# ────────────────────────────────────────────────────────────────────


class TaskStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    PARTIAL = "partial"
    ABORTED = "aborted"


class ActionRecord(BaseModel):
    """Single browser action within a sub-goal."""

    action_name: str
    action_args: dict[str, Any] = {}
    success: bool = False
    description: str = ""
    error: str = ""
    timestamp: datetime = Field(default_factory=_now)


class SubGoalRecord(BaseModel):
    """Record of a single sub-goal execution."""

    sub_goal_id: int
    description: str
    success_criteria: str
    status: str = "pending"
    attempts: int = 0
    actions: list[ActionRecord] = []
    validation_status: str = ""
    validation_confidence: float = 0.0
    validation_evidence: str = ""
    error_history: list[str] = []
    started_at: datetime = Field(default_factory=_now)
    completed_at: datetime | None = None


class Episode(BaseModel):
    """A complete task episode — everything that happened during one task.

    This is the fundamental unit of episodic memory.  It captures the
    full trajectory: what the user asked for, how the agent planned it,
    what actions it took, and whether it succeeded.
    """

    id: str = ""                        # auto-generated UUID
    task: str                           # original user goal
    status: TaskStatus = TaskStatus.FAILED
    url_start: str = ""                 # URL when task started
    url_end: str = ""                   # URL when task ended
    domain: str = ""                    # extracted domain (e.g. "google.com")
    sub_goals: list[SubGoalRecord] = []
    total_actions: int = 0
    total_llm_calls: int = 0
    plan_analysis: str = ""             # Planner's initial analysis
    error: str = ""
    started_at: datetime = Field(default_factory=_now)
    completed_at: datetime | None = None
    duration_seconds: float = 0.0

    # Compressed summary for cross-session retrieval (WebCoach-style)
    compressed_summary: str = ""

    @property
    def success_rate(self) -> float:
        if not self.sub_goals:
            return 0.0
        succeeded = sum(1 for sg in self.sub_goals if sg.status == "success")
        return succeeded / len(self.sub_goals)


# ────────────────────────────────────────────────────────────────────
# Action Cache Models
# ────────────────────────────────────────────────────────────────────


class CachedActionSequence(BaseModel):
    """A cached sequence of actions that successfully completed a sub-goal.

    Keyed by (url_pattern + goal_hash), replayed deterministically
    without LLM inference on repeat tasks.
    """

    cache_key: str                       # hash of (url_pattern, goal_description)
    url_pattern: str                     # regex-like URL pattern
    goal_description: str                # what this sequence accomplishes
    actions: list[ActionRecord] = []
    success_count: int = 0               # times replayed successfully
    failure_count: int = 0               # times replay failed (triggers re-inference)
    created_at: datetime = Field(default_factory=_now)
    last_used_at: datetime = Field(default_factory=_now)
    last_succeeded_at: datetime | None = None

    @property
    def reliability(self) -> float:
        total = self.success_count + self.failure_count
        if total == 0:
            return 0.0
        return self.success_count / total


# ────────────────────────────────────────────────────────────────────
# Wiki Models
# ────────────────────────────────────────────────────────────────────


class WikiEntity(BaseModel):
    """Knowledge about a specific website or service."""

    name: str                            # e.g. "Google", "GitHub"
    url: str = ""
    domain: str = ""
    login_required: bool = False
    known_quirks: list[str] = []
    form_fields: list[dict[str, str]] = []  # [{name, selector, type, notes}]
    last_visited: datetime | None = None
    notes: str = ""


class WikiProcedure(BaseModel):
    """A learned step-by-step procedure."""

    name: str                            # e.g. "Google Search"
    prerequisites: list[str] = []
    steps: list[str] = []
    common_failures: list[dict[str, str]] = []  # [{failure, recovery}]
    success_criteria: list[str] = []
    last_verified: datetime | None = None


# ────────────────────────────────────────────────────────────────────
# Working Memory Models
# ────────────────────────────────────────────────────────────────────


class MemoryContext(BaseModel):
    """Context retrieved from memory for the Planner.

    This is what gets injected into the Planner's prompt when it's
    creating a plan for a new task.
    """

    relevant_episodes: list[str] = []     # compressed summaries of past episodes
    relevant_procedures: list[str] = []   # step-by-step guides
    domain_knowledge: str = ""            # wiki entry for the current domain
    cached_sequences: int = 0             # number of cached action sequences available
