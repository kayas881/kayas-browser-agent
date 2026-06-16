"""
Actor — executes a single sub-goal using the browser.

The Actor is the execution arm. It receives ONE sub-goal from the Planner,
perceives the page, and executes browser actions through tool calls until
the sub-goal is complete or max actions are reached.

The Actor is deliberately narrow-focused: it does NOT think about the
overall task, only the specific sub-goal it's given.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog

from src.cognition.llm_client import LLMClient
from src.cognition.planner import SubGoal
from src.execution.actions import ActionExecutor, ActionResult, ActionType, TOOL_DEFINITIONS
from src.perception.fusion import PageState
from src.perception.manager import PerceptionManager

logger = structlog.get_logger(__name__)

_PROMPT_DIR = Path(__file__).parent / "prompts"


def _load_prompt(name: str) -> str:
    return (_PROMPT_DIR / name).read_text(encoding="utf-8")


@dataclass
class ActionTrace:
    """Record of a single action taken by the Actor."""

    action_name: str
    action_args: dict[str, Any]
    result: ActionResult
    iteration: int


@dataclass
class ActorResult:
    """Result of the Actor executing a sub-goal."""

    success: bool
    summary: str
    action_traces: list[ActionTrace] = field(default_factory=list)
    total_actions: int = 0
    final_page_state: PageState | None = None
    error: str = ""

    @property
    def action_summary(self) -> str:
        """Compact summary of all actions taken."""
        lines = []
        for trace in self.action_traces:
            status = "OK" if trace.result.success else "FAIL"
            lines.append(
                f"  [{status}] {trace.action_name}({trace.action_args}) → {trace.result.description}"
            )
        return "\n".join(lines) if lines else "  (no actions taken)"


class Actor:
    """Executes a single sub-goal through browser actions.

    Usage::

        actor = Actor(llm, perception)
        result = await actor.execute(sub_goal, page, page_state)
    """

    MAX_ACTIONS_PER_SUBGOAL = 8

    def __init__(
        self,
        llm: LLMClient,
        perception: PerceptionManager,
    ) -> None:
        self._llm = llm
        self._perception = perception
        self._system_prompt = _load_prompt("actor_system.md")

    async def execute(
        self,
        sub_goal: SubGoal,
        page: Any,  # Playwright Page
        initial_state: PageState,
    ) -> ActorResult:
        """Execute a single sub-goal on the browser page.

        Args:
            sub_goal: The specific sub-goal to accomplish.
            page: The Playwright page object.
            initial_state: Current page state.

        Returns:
            ActorResult with action traces and outcome.
        """
        action_traces: list[ActionTrace] = []
        current_state = initial_state

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt},
            {
                "role": "user",
                "content": self._build_initial_prompt(sub_goal, current_state),
            },
        ]

        for iteration in range(self.MAX_ACTIONS_PER_SUBGOAL):
            # Ask LLM for next action
            response = await self._llm.chat(messages, tools=TOOL_DEFINITIONS)

            # If LLM responds with text only (no tool call)
            if not response.has_tool_calls:
                messages.append({"role": "assistant", "content": response.content})

                # Check if it's signaling completion via text
                if any(word in response.content.lower() for word in ("done", "complete", "finished", "accomplished")):
                    return ActorResult(
                        success=True,
                        summary=response.content[:200],
                        action_traces=action_traces,
                        total_actions=len(action_traces),
                        final_page_state=current_state,
                    )

                # Prompt it to take action
                messages.append({
                    "role": "user",
                    "content": "Please call a tool to take your next action, or call `done` if the sub-goal is complete.",
                })
                continue

            # Build assistant message with tool calls
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": response.content or "",
            }
            assistant_msg["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["function"]["name"],
                        "arguments": json.dumps(tc["function"]["arguments"]),
                    },
                }
                for tc in response.tool_calls
            ]
            messages.append(assistant_msg)

            # Execute each tool call
            executor = ActionExecutor(page, current_state.elements)

            for tool_call in response.tool_calls:
                fn_name = tool_call["function"]["name"]
                fn_args = tool_call["function"]["arguments"]
                call_id = tool_call["id"]

                # Handle done signal
                if fn_name == "done":
                    summary = fn_args.get("summary", "Sub-goal completed")
                    trace = ActionTrace(
                        action_name="done",
                        action_args=fn_args,
                        result=ActionResult(
                            success=True,
                            action=ActionType.DONE,
                            description=summary,
                        ),
                        iteration=iteration,
                    )
                    action_traces.append(trace)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps({"success": True, "summary": summary}),
                    })

                    # Re-perceive to get final state
                    current_state = await self._perception.perceive(page, save_screenshot=False)

                    return ActorResult(
                        success=True,
                        summary=summary,
                        action_traces=action_traces,
                        total_actions=len(action_traces),
                        final_page_state=current_state,
                    )

                # Execute browser action
                result = await executor.execute(fn_name, fn_args)

                trace = ActionTrace(
                    action_name=fn_name,
                    action_args=fn_args,
                    result=result,
                    iteration=iteration,
                )
                action_traces.append(trace)

                logger.info(
                    "actor_action",
                    sub_goal_id=sub_goal.id,
                    action=fn_name,
                    success=result.success,
                    description=result.description[:100],
                )

                # Feed result back
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps({
                        "success": result.success,
                        "description": result.description,
                        "error": result.error,
                        "url": result.url_after,
                    }),
                })

            # Re-perceive the page after actions
            current_state = await self._perception.perceive(page, save_screenshot=False)

            # Update context with new page state
            messages.append({
                "role": "user",
                "content": (
                    f"Updated page state after action:\n"
                    f"```\n{current_state.get_interactable_summary()}\n```\n\n"
                    f"Actions remaining: {self.MAX_ACTIONS_PER_SUBGOAL - iteration - 1}. "
                    f"Continue working on the sub-goal or call `done` when complete."
                ),
            })

        # Max actions reached
        logger.warning(
            "actor_max_actions_reached",
            sub_goal_id=sub_goal.id,
            actions_taken=len(action_traces),
        )
        return ActorResult(
            success=False,
            summary=f"Max actions ({self.MAX_ACTIONS_PER_SUBGOAL}) reached without completing sub-goal",
            action_traces=action_traces,
            total_actions=len(action_traces),
            final_page_state=current_state,
            error="Exceeded maximum action count",
        )

    def _build_initial_prompt(self, sub_goal: SubGoal, state: PageState) -> str:
        """Build the initial prompt for the Actor."""
        return f"""## Your Sub-Goal
**Description:** {sub_goal.description}
**Success Criteria:** {sub_goal.success_criteria}
**Max Actions:** {self.MAX_ACTIONS_PER_SUBGOAL}

## Current Page State
```
{state.get_interactable_summary()}
```

Execute the actions needed to accomplish this sub-goal. Call ONE tool at a time."""
