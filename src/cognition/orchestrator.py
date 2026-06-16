"""
Orchestrator — runs the full Planner → Actor → Validator cognitive loop.

This is the brain of the autonomous agent. For each user task:
1. Query memory for relevant past experiences and wiki knowledge
2. Planner decomposes the goal into sub-goals
3. For each sub-goal:
   a. Check action cache for a replayable sequence
   b. Actor executes browser actions (or replay cached sequence)
   c. Validator checks if the sub-goal was achieved
   d. If failed: Self-healing → retry or Planner replans
4. Save the episode to episodic memory
5. Cache successful action sequences
6. Update wiki with new knowledge

The Orchestrator manages retries, tracks progress, and ensures the
agent doesn't get stuck in infinite loops.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import structlog
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.cognition.actor import Actor, ActorResult
from src.cognition.llm_client import LLMClient
from src.cognition.planner import Plan, Planner, SubGoal
from src.cognition.validator import ValidationResult, Validator
from src.config import settings
from src.execution.action_cache import ActionCache
from src.execution.self_healing import SelfHealingEngine
from src.memory.episodic import EpisodicMemory
from src.memory.schemas import (
    ActionRecord,
    Episode,
    MemoryContext,
    SubGoalRecord,
    TaskStatus,
)
from src.memory.wiki import WikiManager
from src.perception.fusion import PageState
from src.perception.manager import PerceptionManager

logger = structlog.get_logger(__name__)
console = Console()


@dataclass
class SubGoalReport:
    """Report for a single sub-goal execution."""

    sub_goal: SubGoal
    actor_result: ActorResult | None = None
    validation_result: ValidationResult | None = None
    attempts: int = 0
    used_cache: bool = False


@dataclass
class TaskReport:
    """Final report for an entire task."""

    goal: str
    success: bool
    plan: Plan | None = None
    sub_goal_reports: list[SubGoalReport] = field(default_factory=list)
    total_actions: int = 0
    total_llm_calls: int = 0
    error: str = ""
    episode_id: str = ""

    @property
    def summary(self) -> str:
        status = "SUCCESS" if self.success else "FAILED"
        completed = sum(1 for r in self.sub_goal_reports if r.sub_goal.status == "success")
        total = len(self.sub_goal_reports)
        return (
            f"Task: {self.goal[:80]}\n"
            f"Status: {status}\n"
            f"Sub-goals: {completed}/{total} completed\n"
            f"Total actions: {self.total_actions}"
        )


class Orchestrator:
    """Runs the Planner → Actor → Validator loop with memory.

    Usage::

        orch = Orchestrator(llm, perception)
        report = await orch.execute_task("Fill out the form", page)
    """

    def __init__(
        self,
        llm: LLMClient,
        perception: PerceptionManager,
    ) -> None:
        self._llm = llm
        self._perception = perception
        self._planner = Planner(llm)
        self._actor = Actor(llm, perception)
        self._validator = Validator(llm)

        # Memory subsystems
        self._episodic = EpisodicMemory()
        self._episodic.init_db()
        self._wiki = WikiManager()
        self._action_cache = ActionCache(self._episodic)

    async def execute_task(
        self,
        goal: str,
        page: Any,  # Playwright Page
        *,
        memory_context: str = "",
    ) -> TaskReport:
        """Execute a full task through the cognitive loop.

        Args:
            goal: The user's natural language goal.
            page: The Playwright page to operate on.
            memory_context: Optional extra context from the user.

        Returns:
            TaskReport with complete execution history.
        """
        report = TaskReport(goal=goal, success=False)
        task_started = datetime.now(timezone.utc)

        try:
            # ── 1. Initial perception ─────────────────────────────
            console.print(Panel(
                f"[bold]{goal}[/]",
                title="[bold cyan]Task[/]",
                border_style="cyan",
            ))

            initial_state = await self._perception.perceive(page)
            self._print_page_state(initial_state)

            # ── 2. Dismiss any popups first ───────────────────────
            healer = SelfHealingEngine(page, self._llm)
            heal_result = await healer.dismiss_popups()
            if heal_result.success:
                console.print(f"[dim]Self-healing: {heal_result.description}[/]")
                initial_state = await self._perception.perceive(page)

            # ── 3. Query memory ───────────────────────────────────
            domain = self._extract_domain(initial_state.url)
            mem_context = self._build_memory_context(domain, goal)

            if mem_context.relevant_episodes or mem_context.domain_knowledge:
                console.print("[dim]Memory context loaded[/]")

            # ── 4. Create plan ────────────────────────────────────
            console.print("\n[bold yellow]Planning...[/]")
            combined_memory = memory_context
            if mem_context.domain_knowledge:
                combined_memory += f"\n\n{mem_context.domain_knowledge}"
            if mem_context.relevant_episodes:
                combined_memory += "\n\nPast experiences:\n" + "\n".join(mem_context.relevant_episodes[:3])

            plan = await self._planner.create_plan(
                goal, initial_state, memory_context=combined_memory
            )
            report.plan = plan
            self._print_plan(plan)

            if not plan.sub_goals:
                report.error = "Planner produced no sub-goals"
                return report

            # ── 5. Execute sub-goals ──────────────────────────────
            current_state = initial_state

            while not plan.is_complete:
                current_goal = plan.current_goal
                if current_goal is None:
                    break

                sg_report = await self._execute_subgoal(
                    current_goal, plan, page, current_state, healer
                )
                report.sub_goal_reports.append(sg_report)
                report.total_actions += (
                    sg_report.actor_result.total_actions if sg_report.actor_result else 0
                )

                if sg_report.sub_goal.status == "success":
                    # Cache successful action sequence
                    if sg_report.actor_result and sg_report.actor_result.action_traces:
                        self._cache_successful_actions(
                            current_state.url, current_goal.description,
                            sg_report.actor_result,
                        )

                    # Update state for next sub-goal
                    if sg_report.actor_result and sg_report.actor_result.final_page_state:
                        current_state = sg_report.actor_result.final_page_state
                    else:
                        current_state = await self._perception.perceive(page)

                elif sg_report.sub_goal.status == "failed":
                    if sg_report.sub_goal.attempts >= settings.max_retries_per_subgoal:
                        # Too many retries — try replanning
                        console.print(
                            f"\n[bold red]Sub-goal [{current_goal.id}] failed after "
                            f"{current_goal.attempts} attempts. Replanning...[/]"
                        )
                        error_report = (
                            sg_report.validation_result.to_error_report()
                            if sg_report.validation_result
                            else "Unknown failure"
                        )

                        current_state = await self._perception.perceive(page)
                        plan = await self._planner.replan(
                            plan, current_goal, error_report, current_state
                        )
                        report.plan = plan
                        self._print_plan(plan)

            # ── 6. Final assessment ───────────────────────────────
            report.success = plan.is_complete
            self._print_final_report(report)

            # ── 7. Save episode to memory ─────────────────────────
            report.episode_id = self._save_episode(
                report, plan, initial_state.url, page.url, task_started
            )

        except Exception as e:
            logger.error("orchestrator_error", error=str(e))
            report.error = str(e)
            report.success = False
            console.print(f"\n[bold red]Orchestrator error: {e}[/]")

        return report

    async def _execute_subgoal(
        self,
        sub_goal: SubGoal,
        plan: Plan,
        page: Any,
        current_state: PageState,
        healer: SelfHealingEngine,
    ) -> SubGoalReport:
        """Execute and validate a single sub-goal.

        Checks the action cache first — if we have a reliable cached sequence
        for this (URL, goal), replay it instead of using the LLM.
        """
        sg_report = SubGoalReport(sub_goal=sub_goal)
        sub_goal.status = "in_progress"
        sub_goal.attempts += 1
        sg_report.attempts = sub_goal.attempts

        console.print(Panel(
            f"[bold]{sub_goal.description}[/]\n"
            f"[dim]Criteria: {sub_goal.success_criteria}[/]\n"
            f"[dim]Attempt: {sub_goal.attempts}/{settings.max_retries_per_subgoal}[/]",
            title=f"[bold blue]Sub-Goal [{sub_goal.id}] of {plan.total_sub_goals}[/]",
            border_style="blue",
        ))

        state_before = current_state

        # ── Try action cache first ────────────────────────────────
        cached = self._action_cache.lookup(current_state.url, sub_goal.description)
        if cached:
            console.print(f"[dim]Cache hit! Replaying {len(cached.actions)} actions...[/]")
            replay_success = await self._action_cache.replay(
                cached, page, current_state.elements
            )
            if replay_success:
                state_after = await self._perception.perceive(page, save_screenshot=False)
                actor_result = ActorResult(
                    success=True,
                    summary=f"Replayed {len(cached.actions)} cached actions",
                    total_actions=len(cached.actions),
                    final_page_state=state_after,
                )
                sg_report.actor_result = actor_result
                sg_report.used_cache = True
                self._action_cache.record_success(
                    current_state.url, sub_goal.description, cached.actions
                )
            else:
                console.print("[dim]Cache replay failed, falling back to LLM...[/]")
                self._action_cache.record_failure(current_state.url, sub_goal.description)
                cached = None  # Fall through to LLM

        # ── LLM-driven execution (no cache or cache failed) ───────
        if not cached or not sg_report.used_cache:
            actor_result = await self._actor.execute(sub_goal, page, current_state)
            sg_report.actor_result = actor_result
            self._print_actor_result(actor_result)

        # ── Validator checks ──────────────────────────────────────
        state_after = sg_report.actor_result.final_page_state if sg_report.actor_result else None
        if state_after is None:
            state_after = await self._perception.perceive(page)

        console.print("[dim]Validating...[/]")
        validation = await self._validator.validate(
            sub_goal, state_before, state_after, sg_report.actor_result or ActorResult(success=False, summary="No result")
        )
        sg_report.validation_result = validation
        self._print_validation(validation)

        # ── Update sub-goal status ────────────────────────────────
        if validation.passed:
            sub_goal.status = "success"
            console.print(f"[bold green]  Sub-goal [{sub_goal.id}] PASSED[/]")
        else:
            # Try self-healing before declaring failure
            if sub_goal.attempts <= 1:
                console.print("[dim]Attempting self-healing...[/]")
                heal = await healer.dismiss_popups()
                if heal.success:
                    console.print(f"[dim]  Healed: {heal.description}[/]")
                    # Don't count this attempt — the popup was blocking
                    sub_goal.attempts -= 1

            sub_goal.status = "failed"
            sub_goal.error_history.append(validation.to_error_report())
            console.print(f"[bold red]  Sub-goal [{sub_goal.id}] FAILED[/]")

        return sg_report

    # ── Memory Integration ────────────────────────────────────────

    def _build_memory_context(self, domain: str, goal: str) -> MemoryContext:
        """Query all memory stores for relevant context."""
        context = MemoryContext()

        # Wiki: domain knowledge
        if domain:
            context.domain_knowledge = self._wiki.get_domain_knowledge(domain)

        # Episodic: past experiences on this domain
        if domain:
            episodes = self._episodic.query_by_domain(domain, limit=3)
            context.relevant_episodes = [ep.compressed_summary for ep in episodes]

        # Episodic: similar past tasks
        similar = self._episodic.query_by_similarity(goal, limit=2)
        for ep in similar:
            if ep.compressed_summary not in context.relevant_episodes:
                context.relevant_episodes.append(ep.compressed_summary)

        # Wiki: relevant procedures
        procedures = self._wiki.search_procedures(domain or goal)
        context.relevant_procedures = [
            f"{proc.name}: " + " -> ".join(proc.steps[:5])
            for proc in procedures[:3]
        ]

        # Cache: count available sequences
        if domain:
            seqs = self._episodic.list_cached_sequences()
            context.cached_sequences = len([s for s in seqs if domain in s.url_pattern])

        return context

    def _save_episode(
        self,
        report: TaskReport,
        plan: Plan,
        url_start: str,
        url_end: str,
        started_at: datetime,
    ) -> str:
        """Save the completed task as an episode."""
        sub_goal_records = []
        for sg_report in report.sub_goal_reports:
            actions = []
            if sg_report.actor_result:
                for trace in sg_report.actor_result.action_traces:
                    actions.append(ActionRecord(
                        action_name=trace.action_name,
                        action_args=trace.action_args,
                        success=trace.result.success,
                        description=trace.result.description,
                        error=trace.result.error,
                    ))

            sub_goal_records.append(SubGoalRecord(
                sub_goal_id=sg_report.sub_goal.id,
                description=sg_report.sub_goal.description,
                success_criteria=sg_report.sub_goal.success_criteria,
                status=sg_report.sub_goal.status,
                attempts=sg_report.attempts,
                actions=actions,
                validation_status=sg_report.validation_result.status if sg_report.validation_result else "",
                validation_confidence=sg_report.validation_result.confidence if sg_report.validation_result else 0.0,
                validation_evidence=sg_report.validation_result.evidence if sg_report.validation_result else "",
                error_history=sg_report.sub_goal.error_history,
            ))

        episode = Episode(
            task=report.goal,
            status=TaskStatus.SUCCESS if report.success else TaskStatus.FAILED,
            url_start=url_start,
            url_end=url_end,
            sub_goals=sub_goal_records,
            total_actions=report.total_actions,
            plan_analysis=plan.analysis if plan else "",
            error=report.error,
            started_at=started_at,
        )

        episode_id = self._episodic.save_episode(episode)
        console.print(f"[dim]Episode saved: {episode_id}[/]")
        return episode_id

    def _cache_successful_actions(
        self,
        url: str,
        goal: str,
        actor_result: ActorResult,
    ) -> None:
        """Cache a successful sub-goal's action sequence."""
        actions = [
            ActionRecord(
                action_name=trace.action_name,
                action_args=trace.action_args,
                success=trace.result.success,
                description=trace.result.description,
            )
            for trace in actor_result.action_traces
            if trace.action_name != "done"
        ]
        if actions:
            self._action_cache.record_success(url, goal, actions)

    @staticmethod
    def _extract_domain(url: str) -> str:
        try:
            parsed = urlparse(url)
            return parsed.netloc.lower().replace("www.", "")
        except Exception:
            return ""

    def get_memory_stats(self) -> dict:
        """Get combined stats from all memory subsystems."""
        return {
            "episodic": self._episodic.get_stats(),
            "cache": self._action_cache.get_stats(),
            "wiki_entities": len(self._wiki.list_entities()),
            "wiki_procedures": len(self._wiki.list_procedures()),
        }

    # ── Display helpers ───────────────────────────────────────────

    def _print_page_state(self, state: PageState) -> None:
        console.print(Panel(
            f"[dim]{state.url}[/]\n"
            f"Elements: {state.element_count} total, "
            f"{len(state.interactable_elements)} interactable | "
            f"Source: {state.perception_source}",
            title="[bold green]Page State[/]",
            border_style="green",
        ))

    def _print_plan(self, plan: Plan) -> None:
        table = Table(
            title="Execution Plan",
            border_style="yellow",
            show_lines=True,
        )
        table.add_column("#", style="bold", width=4)
        table.add_column("Sub-Goal", style="cyan")
        table.add_column("Success Criteria", style="dim")
        table.add_column("Status", width=10)

        for sg in plan.sub_goals:
            status_style = {
                "pending": "dim",
                "in_progress": "blue",
                "success": "green",
                "failed": "red",
                "skipped": "dim",
            }.get(sg.status, "white")
            table.add_row(
                str(sg.id),
                sg.description,
                sg.success_criteria[:60],
                f"[{status_style}]{sg.status}[/]",
            )

        console.print(table)
        if plan.notes:
            console.print(f"[dim]Notes: {plan.notes}[/]")

    def _print_actor_result(self, result: ActorResult) -> None:
        status = "[green]OK[/]" if result.success else "[red]FAIL[/]"
        console.print(f"\n  Actor: {status} ({result.total_actions} actions)")
        console.print(f"  Summary: {result.summary[:200]}")
        if result.action_traces:
            for trace in result.action_traces[-3:]:
                act_status = "[green]OK[/]" if trace.result.success else "[red]FAIL[/]"
                console.print(
                    f"    {act_status} {trace.action_name}({trace.action_args})"
                )

    def _print_validation(self, result: ValidationResult) -> None:
        status_style = {
            "success": "green",
            "failed": "red",
            "uncertain": "yellow",
        }.get(result.status, "white")
        console.print(
            f"  Validator: [{status_style}]{result.status}[/] "
            f"(confidence: {result.confidence:.0%})"
        )
        console.print(f"  Evidence: {result.evidence[:200]}")
        if result.warnings:
            for w in result.warnings:
                console.print(f"  [yellow]Warning: {w}[/]")

    def _print_final_report(self, report: TaskReport) -> None:
        if report.success:
            console.print(Panel(
                f"[bold green]TASK COMPLETED SUCCESSFULLY[/]\n\n{report.summary}",
                title="[bold green]Result[/]",
                border_style="green",
            ))
        else:
            console.print(Panel(
                f"[bold red]TASK FAILED[/]\n\n{report.summary}\n"
                f"{f'Error: {report.error}' if report.error else ''}",
                title="[bold red]Result[/]",
                border_style="red",
            ))
