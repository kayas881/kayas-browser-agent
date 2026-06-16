"""
Autonomous Browser AI — Main entry point.

Provides a CLI-driven agent with two execution modes:
  • Phase 2 mode (default): Planner → Actor → Validator cognitive loop
  • Phase 1 mode (fallback): Simple single-agent loop for quick tasks

The user types a task in natural language, and the agent decomposes it
into sub-goals, executes each one, validates the result, and replans
on failure.
"""

from __future__ import annotations

import asyncio
import json
import sys

import structlog
from rich.console import Console
from rich.panel import Panel

from src.config import settings
from src.cognition.llm_client import LLMClient
from src.cognition.orchestrator import Orchestrator
from src.execution.actions import ActionExecutor, TOOL_DEFINITIONS
from src.execution.browser import BrowserManager
from src.perception.manager import PerceptionManager

# ── Logging setup ─────────────────────────────────────────────────
structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)

logger = structlog.get_logger(__name__)
console = Console()


# ── Phase 1 simple loop (kept as fallback for quick commands) ─────

SIMPLE_SYSTEM_PROMPT = """You are an autonomous browser agent. You can see and interact with web pages to accomplish the user's goals.

## Your Capabilities
You receive the current page state including:
- The page URL and title
- A list of all interactive elements with IDs you can reference
- Each element shows: [ID] (role) <tag> "text" type=... @(x,y)

## How to Act
1. Analyze the page state to understand what you see
2. Choose ONE action at a time from your available tools
3. After each action, you'll receive the updated page state
4. Continue until the task is complete, then call `done`

## Rules
- Always reference elements by their numeric ID
- For form filling: click the field first if typing doesn't work
- If a page is loading, use `wait` before trying again
- If an element isn't visible, try `scroll` to find it
- If you're stuck, try a different approach
- Call `done` with a summary when the task is finished

## Important for Form Filling
- Look for input fields and their labels carefully
- Use `type_text` for most text inputs
- Use `clear_and_type` if you need to replace existing text
- Use `select_option` for dropdown menus
- Use `click` for buttons, checkboxes, and radio buttons
- After filling a form, look for a submit/save button and click it"""


async def simple_agent_loop(
    task: str,
    browser: BrowserManager,
    perception: PerceptionManager,
    llm: LLMClient,
) -> None:
    """Phase 1 simple loop — kept as fallback for quick one-off tasks."""
    page = await browser.get_page()
    max_iterations = 15
    messages: list[dict] = [
        {"role": "system", "content": SIMPLE_SYSTEM_PROMPT},
        {"role": "user", "content": f"Task: {task}"},
    ]

    for iteration in range(max_iterations):
        console.print(f"\n[bold cyan]-- Iteration {iteration + 1}/{max_iterations} --[/]")

        state = await perception.perceive(page, save_screenshot=True)
        page_context = state.get_interactable_summary()

        messages.append({
            "role": "user",
            "content": f"Current page state:\n```\n{page_context}\n```\n\nChoose your next action. You have {max_iterations - iteration} iterations remaining.",
        })

        console.print(Panel(
            f"[dim]{state.url}[/]\n"
            f"Elements: {state.element_count} total, {len(state.interactable_elements)} interactable\n"
            f"Source: {state.perception_source}",
            title="[bold green]Page State[/]",
            border_style="green",
        ))

        response = await llm.chat(messages, tools=TOOL_DEFINITIONS)

        if response.content:
            console.print(Panel(
                response.content[:500],
                title="[bold yellow]Agent Thinking[/]",
                border_style="yellow",
            ))

        if not response.has_tool_calls:
            messages.append({"role": "assistant", "content": response.content})
            if "done" in response.content.lower() or "complete" in response.content.lower():
                console.print("[bold green]Agent believes task is complete.[/]")
                break
            continue

        assistant_msg: dict = {"role": "assistant", "content": response.content or ""}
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

        executor = ActionExecutor(page, state.elements)

        for tool_call in response.tool_calls:
            fn_name = tool_call["function"]["name"]
            fn_args = tool_call["function"]["arguments"]
            call_id = tool_call["id"]

            console.print(f"  [bold blue]-> {fn_name}[/]({fn_args})")

            if fn_name == "done":
                summary = fn_args.get("summary", "Task complete")
                console.print(f"\n[bold green]DONE: {summary}[/]")
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps({"success": True, "summary": summary}),
                })
                return

            result = await executor.execute(fn_name, fn_args)
            status = "[green]OK[/]" if result.success else "[red]FAIL[/]"
            console.print(f"    {status} {result.description}")
            if result.error:
                console.print(f"    [red]Error: {result.error}[/]")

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

            await asyncio.sleep(0.5)

    console.print("[bold yellow]Max iterations reached.[/]")


# ── Main entry point ──────────────────────────────────────────────

async def run() -> None:
    """Main async entry point."""
    console.print(Panel(
        "[bold]Autonomous Browser AI Agent[/] [dim]v0.3 — Memory + Self-Healing[/]\n"
        f"Model: {settings.azure_openai_deployment}\n"
        f"Mode: {'Headless' if settings.browser_headless else 'Headed'}\n"
        f"Architecture: Planner -> Actor -> Validator + Memory\n\n"
        "Commands:\n"
        "  [cyan]goto <url>[/]     — Navigate to a URL\n"
        "  [cyan]screenshot[/]     — Capture and analyze current page\n"
        "  [cyan]elements[/]       — List all page elements\n"
        "  [cyan]history[/]        — Show recent task history\n"
        "  [cyan]stats[/]          — Show memory statistics\n"
        "  [cyan]wiki[/]           — Show wiki entries\n"
        "  [cyan]simple <task>[/]   — Use Phase 1 simple loop\n"
        "  [cyan]<any text>[/]     — Execute with Planner-Actor-Validator\n"
        "  [cyan]quit[/]           — Exit",
        title="[bold cyan]Browser Agent[/]",
        border_style="cyan",
    ))

    browser = BrowserManager()
    perception = PerceptionManager()
    llm = LLMClient()
    orchestrator = Orchestrator(llm, perception)

    try:
        await browser.launch()
        console.print("[green]Browser launched[/]")

        while True:
            console.print()
            task = console.input("[bold cyan]Task>[/] ").strip()

            if not task:
                continue
            if task.lower() in ("quit", "exit", "q"):
                break

            # ── Direct commands ───────────────────────────────────
            if task.lower().startswith("goto "):
                url = task[5:].strip()
                if not url.startswith("http"):
                    url = f"https://{url}"
                await browser.navigate(url)
                console.print(f"[green]Navigated to {url}[/]")
                continue

            if task.lower() == "screenshot":
                state = await perception.perceive(await browser.get_page())
                console.print(f"[green]Screenshot saved: {state.screenshot_path}[/]")
                console.print(state.get_interactable_summary())
                continue

            if task.lower() == "elements":
                state = await perception.perceive(await browser.get_page())
                console.print(state.get_full_summary())
                continue

            # ── Memory commands ───────────────────────────────────
            if task.lower() == "history":
                from rich.table import Table
                episodes = orchestrator._episodic.query_recent(limit=10)
                if not episodes:
                    console.print("[dim]No task history yet.[/]")
                else:
                    table = Table(title="Task History", border_style="blue")
                    table.add_column("ID", width=8)
                    table.add_column("Task", style="cyan")
                    table.add_column("Status")
                    table.add_column("Actions", justify="right")
                    table.add_column("Duration")
                    for ep in episodes:
                        st_style = "green" if ep.status.value == "success" else "red"
                        table.add_row(
                            ep.id,
                            ep.task[:60],
                            f"[{st_style}]{ep.status.value}[/]",
                            str(ep.total_actions),
                            f"{ep.duration_seconds:.0f}s",
                        )
                    console.print(table)
                continue

            if task.lower() == "stats":
                mem_stats = orchestrator.get_memory_stats()
                console.print(Panel(
                    f"Episodes: {mem_stats['episodic']['total_episodes']} total, "
                    f"{mem_stats['episodic']['success_rate']:.0f}% success rate\n"
                    f"Total actions: {mem_stats['episodic']['total_actions']}\n"
                    f"Avg duration: {mem_stats['episodic']['avg_duration_seconds']}s\n"
                    f"Cached sequences: {mem_stats['cache'].get('total_cached', 0)}\n"
                    f"Wiki entities: {mem_stats['wiki_entities']}\n"
                    f"Wiki procedures: {mem_stats['wiki_procedures']}",
                    title="[bold blue]Memory Stats[/]",
                    border_style="blue",
                ))
                continue

            if task.lower() == "wiki":
                entities = orchestrator._wiki.list_entities()
                procedures = orchestrator._wiki.list_procedures()
                console.print("[bold]Wiki Entities:[/]")
                for e in entities:
                    console.print(f"  - {e}")
                if not entities:
                    console.print("  [dim](none yet)[/]")
                console.print("[bold]Wiki Procedures:[/]")
                for p in procedures:
                    console.print(f"  - {p}")
                if not procedures:
                    console.print("  [dim](none yet)[/]")
                continue

            # ── Phase 1 simple mode ───────────────────────────────
            if task.lower().startswith("simple "):
                actual_task = task[7:].strip()
                console.print("[dim]Using Phase 1 simple loop...[/]")
                await simple_agent_loop(actual_task, browser, perception, llm)
                console.print(f"\n[dim]LLM Stats: {llm.stats}[/]")
                continue

            # ── Phase 2 cognitive loop (default) ──────────────────
            page = await browser.get_page()
            report = await orchestrator.execute_task(task, page)
            console.print(f"\n[dim]LLM Stats: {llm.stats}[/]")
            if report.episode_id:
                console.print(f"[dim]Episode: {report.episode_id}[/]")

    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/]")
    finally:
        await perception.close()
        await llm.close()
        await browser.close()
        console.print("[green]Cleaned up.[/]")


def main() -> None:
    """Sync entry point."""
    asyncio.run(run())


if __name__ == "__main__":
    main()
