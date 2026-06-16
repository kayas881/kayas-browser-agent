"""
Validator — verifies that sub-goals were actually achieved.

The Validator is the skeptic. After the Actor executes a sub-goal,
the Validator compares the before/after page states and determines
if the expected state change actually occurred. This catches silent
failures where the Actor reports success but nothing actually changed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TYPE_CHECKING

import structlog

from src.cognition.llm_client import LLMClient
from src.cognition.planner import SubGoal
from src.perception.fusion import PageState

if TYPE_CHECKING:
    from src.cognition.actor import ActorResult

logger = structlog.get_logger(__name__)

_PROMPT_DIR = Path(__file__).parent / "prompts"


def _load_prompt(name: str) -> str:
    return (_PROMPT_DIR / name).read_text(encoding="utf-8")


@dataclass
class ValidationResult:
    """Result of validating a sub-goal execution."""

    status: str  # "success", "failed", "uncertain"
    confidence: float  # 0.0 - 1.0
    evidence: str
    failure_reason: str = ""
    suggested_recovery: str = ""
    state_changes: list[str] = None
    warnings: list[str] = None

    def __post_init__(self):
        if self.state_changes is None:
            self.state_changes = []
        if self.warnings is None:
            self.warnings = []

    @property
    def passed(self) -> bool:
        return self.status == "success" and self.confidence >= 0.6

    def to_error_report(self) -> str:
        """Generate an error report for the Planner to use during replanning."""
        lines = [
            f"Status: {self.status} (confidence: {self.confidence:.0%})",
            f"Evidence: {self.evidence}",
        ]
        if self.failure_reason:
            lines.append(f"Failure reason: {self.failure_reason}")
        if self.suggested_recovery:
            lines.append(f"Suggested recovery: {self.suggested_recovery}")
        if self.warnings:
            lines.append(f"Warnings: {'; '.join(self.warnings)}")
        return "\n".join(lines)


class Validator:
    """Validates sub-goal completion by comparing page states.

    Usage::

        validator = Validator(llm)
        result = await validator.validate(sub_goal, state_before, state_after, actor_result)
    """

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm
        self._system_prompt = _load_prompt("validator_system.md")

    async def validate(
        self,
        sub_goal: SubGoal,
        state_before: PageState,
        state_after: PageState,
        actor_result: ActorResult,
    ) -> ValidationResult:
        """Validate whether a sub-goal was actually achieved.

        Args:
            sub_goal: The sub-goal that was attempted.
            state_before: Page state before the Actor's actions.
            state_after: Page state after the Actor's actions.
            actor_result: The Actor's reported result.

        Returns:
            ValidationResult with status, confidence, and evidence.
        """
        # Quick structural checks before calling the LLM
        quick_result = self._quick_structural_check(sub_goal, state_before, state_after, actor_result)
        if quick_result:
            logger.info(
                "validation_quick",
                sub_goal_id=sub_goal.id,
                status=quick_result.status,
                confidence=quick_result.confidence,
            )
            return quick_result

        # Full LLM validation
        user_content = self._build_validation_prompt(
            sub_goal, state_before, state_after, actor_result
        )

        response = await self._llm.chat(
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.1,
        )

        result = self._parse_validation(response.content)

        logger.info(
            "validation_complete",
            sub_goal_id=sub_goal.id,
            status=result.status,
            confidence=result.confidence,
            evidence=result.evidence[:100],
        )
        return result

    def _quick_structural_check(
        self,
        sub_goal: SubGoal,
        state_before: PageState,
        state_after: PageState,
        actor_result: ActorResult,
    ) -> ValidationResult | None:
        """Fast heuristic checks before calling the LLM.

        Returns a ValidationResult if the check is conclusive, None otherwise.
        """
        # If the actor didn't take any actions, that's a failure
        if actor_result.total_actions == 0:
            return ValidationResult(
                status="failed",
                confidence=0.95,
                evidence="The Actor took no actions at all",
                failure_reason="No actions were executed",
                suggested_recovery="The sub-goal may need to be reformulated",
            )

        # If the actor hit max actions without completing, likely failed
        if not actor_result.success and actor_result.error:
            return ValidationResult(
                status="failed",
                confidence=0.8,
                evidence=f"Actor reported failure: {actor_result.error}",
                failure_reason=actor_result.error,
                suggested_recovery="Try a different approach to achieve this sub-goal",
            )

        # Navigation sub-goals: check if URL changed
        if sub_goal.requires_navigation:
            if state_before.url != state_after.url:
                return ValidationResult(
                    status="success",
                    confidence=0.9,
                    evidence=f"URL changed from '{state_before.url}' to '{state_after.url}'",
                    state_changes=[f"Navigated to {state_after.url}"],
                )
            elif state_before.title != state_after.title:
                return ValidationResult(
                    status="success",
                    confidence=0.8,
                    evidence=f"Page title changed to '{state_after.title}'",
                    state_changes=[f"Title changed to {state_after.title}"],
                )

        # No quick determination — let LLM decide
        return None

    def _build_validation_prompt(
        self,
        sub_goal: SubGoal,
        state_before: PageState,
        state_after: PageState,
        actor_result: ActorResult,
    ) -> str:
        """Build the prompt for LLM validation."""
        # Compact before/after comparison
        before_summary = (
            f"URL: {state_before.url}\n"
            f"Title: {state_before.title}\n"
            f"Elements: {state_before.element_count}\n"
            f"Interactable: {len(state_before.interactable_elements)}"
        )
        after_summary = state_after.get_interactable_summary()

        return f"""## Sub-Goal to Validate
**Description:** {sub_goal.description}
**Success Criteria:** {sub_goal.success_criteria}

## Actor's Report
Success: {actor_result.success}
Summary: {actor_result.summary}
Actions taken: {actor_result.total_actions}
Action trace:
{actor_result.action_summary}

## Page State BEFORE
{before_summary}

## Page State AFTER
{after_summary}

## Your Task
Determine if the sub-goal's success criteria were met. Respond with JSON only."""

    def _parse_validation(self, raw_content: str) -> ValidationResult:
        """Parse the LLM's validation response."""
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
            logger.warning("validation_parse_failed")
            # Default to uncertain
            return ValidationResult(
                status="uncertain",
                confidence=0.5,
                evidence="Could not parse validation response",
                suggested_recovery="Re-attempt the sub-goal",
            )

        return ValidationResult(
            status=data.get("status", "uncertain"),
            confidence=float(data.get("confidence", 0.5)),
            evidence=data.get("evidence", ""),
            failure_reason=data.get("failure_reason", ""),
            suggested_recovery=data.get("suggested_recovery", data.get("suggested_action", "")),
            state_changes=data.get("state_changes", []),
            warnings=data.get("warnings", []),
        )
