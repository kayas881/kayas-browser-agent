"""
Planner — decomposes high-level user goals into atomic sub-goals.

The Planner is the strategic brain. It never touches the browser directly.
It receives the user's goal + current page state and outputs a structured
plan of sub-goals that the Actor will execute one-by-one.

Supports replanning: if the Validator reports a failure, the Planner
adjusts the remaining plan based on the error feedback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog

from src.cognition.llm_client import LLMClient
from src.perception.fusion import PageState

logger = structlog.get_logger(__name__)

# Load the system prompt from file
_PROMPT_DIR = Path(__file__).parent / "prompts"


def _load_prompt(name: str) -> str:
    path = _PROMPT_DIR / name
    return path.read_text(encoding="utf-8")


@dataclass
class SubGoal:
    """A single atomic sub-goal to be executed by the Actor."""

    id: int
    description: str
    success_criteria: str
    requires_navigation: bool = False
    estimated_actions: int = 3
    status: str = "pending"  # pending, in_progress, success, failed, skipped
    attempts: int = 0
    error_history: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "success_criteria": self.success_criteria,
            "status": self.status,
            "attempts": self.attempts,
        }


@dataclass
class Plan:
    """A structured plan of sub-goals."""

    analysis: str
    sub_goals: list[SubGoal]
    notes: str = ""
    total_sub_goals: int = 0
    original_goal: str = ""

    @property
    def completed_goals(self) -> list[SubGoal]:
        return [g for g in self.sub_goals if g.status == "success"]

    @property
    def pending_goals(self) -> list[SubGoal]:
        return [g for g in self.sub_goals if g.status in ("pending", "failed")]

    @property
    def current_goal(self) -> SubGoal | None:
        for g in self.sub_goals:
            if g.status in ("pending", "in_progress", "failed"):
                return g
        return None

    @property
    def is_complete(self) -> bool:
        return all(g.status in ("success", "skipped") for g in self.sub_goals)

    @property
    def progress_summary(self) -> str:
        completed = len(self.completed_goals)
        total = len(self.sub_goals)
        lines = [f"Progress: {completed}/{total} sub-goals complete"]
        for g in self.sub_goals:
            icon = {"pending": "○", "in_progress": "▶", "success": "●", "failed": "✗", "skipped": "−"}.get(g.status, "?")
            lines.append(f"  {icon} [{g.id}] {g.description} ({g.status})")
        return "\n".join(lines)


class Planner:
    """Decomposes user goals into structured sub-goal plans.

    Usage::

        planner = Planner(llm)
        plan = await planner.create_plan("Fill out the form", page_state)
        # ... Actor executes sub-goals ...
        # If a sub-goal fails:
        plan = await planner.replan(plan, failed_goal, error, page_state)
    """

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm
        self._system_prompt = _load_prompt("planner_system.md")

    async def create_plan(
        self,
        goal: str,
        page_state: PageState,
        *,
        memory_context: str = "",
    ) -> Plan:
        """Create an initial plan for a user goal.

        Args:
            goal: The user's natural language goal.
            page_state: Current state of the browser page.
            memory_context: Optional context from memory (past experiences).

        Returns:
            A structured Plan with ordered sub-goals.
        """
        user_content = self._build_planning_prompt(goal, page_state, memory_context)

        response = await self._llm.chat(
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.15,
        )

        plan = self._parse_plan(response.content, goal)
        logger.info(
            "plan_created",
            goal=goal[:80],
            sub_goals=len(plan.sub_goals),
            analysis=plan.analysis[:100],
        )
        return plan

    async def replan(
        self,
        current_plan: Plan,
        failed_goal: SubGoal,
        error_report: str,
        page_state: PageState,
    ) -> Plan:
        """Replan after a sub-goal failure.

        Args:
            current_plan: The existing plan with progress.
            failed_goal: The sub-goal that failed.
            error_report: Error details from the Validator.
            page_state: Current page state after the failure.

        Returns:
            An updated Plan with adjusted remaining sub-goals.
        """
        completed_summary = "\n".join(
            f"  ● [{g.id}] {g.description} — DONE"
            for g in current_plan.completed_goals
        )

        user_content = f"""## Replanning Required

### Original Goal
{current_plan.original_goal}

### Completed Sub-Goals
{completed_summary or "  (none yet)"}

### Failed Sub-Goal
ID: {failed_goal.id}
Description: {failed_goal.description}
Success Criteria: {failed_goal.success_criteria}
Attempts: {failed_goal.attempts}

### Error Report from Validator
{error_report}

### Current Page State
{page_state.get_interactable_summary()}

### Instructions
Create a REVISED plan starting from the failed sub-goal. Do NOT re-do completed sub-goals.
Adjust your approach based on the error report. The failed sub-goal has been attempted {failed_goal.attempts} time(s) already.
"""

        response = await self._llm.chat(
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
        )

        new_plan = self._parse_plan(response.content, current_plan.original_goal)

        # Preserve completed goals from the old plan
        merged_goals = list(current_plan.completed_goals) + new_plan.sub_goals

        # Re-number IDs
        for i, g in enumerate(merged_goals):
            g.id = i + 1

        new_plan.sub_goals = merged_goals
        new_plan.original_goal = current_plan.original_goal
        new_plan.total_sub_goals = len(merged_goals)

        logger.info(
            "replanned",
            preserved_goals=len(current_plan.completed_goals),
            new_goals=len(new_plan.sub_goals) - len(current_plan.completed_goals),
        )
        return new_plan

    def _build_planning_prompt(
        self,
        goal: str,
        page_state: PageState,
        memory_context: str,
    ) -> str:
        parts = [
            f"## User Goal\n{goal}",
            f"\n## Current Page State\n{page_state.get_interactable_summary()}",
        ]
        if memory_context:
            parts.append(f"\n## Relevant Memory\n{memory_context}")
        parts.append("\n## Instructions\nCreate a plan to accomplish this goal. Respond with JSON only.")
        return "\n".join(parts)

    def _parse_plan(self, raw_content: str, goal: str) -> Plan:
        """Parse the LLM's JSON response into a Plan."""
        # Clean up markdown fences
        content = raw_content.strip()
        if content.startswith("```"):
            lines = content.split("\n")
            lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines)

        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            logger.warning("plan_parse_failed", raw_length=len(raw_content))
            # Create a fallback single-step plan
            return Plan(
                analysis="Failed to parse plan — falling back to direct execution",
                sub_goals=[
                    SubGoal(
                        id=1,
                        description=goal,
                        success_criteria="The task appears to be completed",
                        estimated_actions=5,
                    )
                ],
                total_sub_goals=1,
                original_goal=goal,
            )

        sub_goals = []
        for sg_data in data.get("sub_goals", []):
            sub_goals.append(
                SubGoal(
                    id=sg_data.get("id", len(sub_goals) + 1),
                    description=sg_data.get("description", ""),
                    success_criteria=sg_data.get("success_criteria", ""),
                    requires_navigation=sg_data.get("requires_navigation", False),
                    estimated_actions=sg_data.get("estimated_actions", 3),
                )
            )

        return Plan(
            analysis=data.get("analysis", ""),
            sub_goals=sub_goals,
            notes=data.get("notes", ""),
            total_sub_goals=data.get("total_sub_goals", len(sub_goals)),
            original_goal=goal,
        )
