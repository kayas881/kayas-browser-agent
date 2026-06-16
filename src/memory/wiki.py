"""
LLM Wiki — agent-maintained markdown knowledge base.

The wiki is a directory of markdown files that the agent owns, writes, and
maintains.  It follows the Karpathy LLM Wiki pattern:

  Sources → Wiki → Schema

The agent proactively consolidates what it learns about websites, procedures,
and quirks into structured markdown files.  Before each task, the Planner
queries the wiki for relevant domain knowledge.

Directory structure::

    wiki/
    ├── schema.md           ← Rules (do not modify)
    ├── entities/           ← One file per website/service
    │   ├── google.md
    │   └── github.md
    └── procedures/         ← Step-by-step guides
        ├── google_search.md
        └── github_login.md
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog

from src.memory.schemas import WikiEntity, WikiProcedure

logger = structlog.get_logger(__name__)

_WIKI_DIR = Path("./wiki")


class WikiManager:
    """Manages the agent's markdown knowledge base.

    Usage::

        wiki = WikiManager()
        wiki.save_entity(WikiEntity(name="Google", domain="google.com", ...))
        knowledge = wiki.get_domain_knowledge("google.com")
    """

    def __init__(self, wiki_dir: str | Path | None = None) -> None:
        self._dir = Path(wiki_dir) if wiki_dir else _WIKI_DIR
        self._entities_dir = self._dir / "entities"
        self._procedures_dir = self._dir / "procedures"
        self._entities_dir.mkdir(parents=True, exist_ok=True)
        self._procedures_dir.mkdir(parents=True, exist_ok=True)

    # ── Entity Operations ─────────────────────────────────────────

    def save_entity(self, entity: WikiEntity) -> Path:
        """Save or update an entity knowledge file."""
        filename = self._slugify(entity.name) + ".md"
        filepath = self._entities_dir / filename

        content = self._render_entity(entity)
        filepath.write_text(content, encoding="utf-8")

        logger.info("wiki_entity_saved", name=entity.name, path=str(filepath))
        return filepath

    def get_entity(self, name: str) -> WikiEntity | None:
        """Load an entity by name."""
        filename = self._slugify(name) + ".md"
        filepath = self._entities_dir / filename
        if not filepath.exists():
            return None
        return self._parse_entity(filepath)

    def get_entity_by_domain(self, domain: str) -> WikiEntity | None:
        """Find an entity by its domain."""
        domain = domain.lower().replace("www.", "")
        for filepath in self._entities_dir.glob("*.md"):
            content = filepath.read_text(encoding="utf-8")
            if domain in content.lower():
                return self._parse_entity(filepath)
        return None

    def list_entities(self) -> list[str]:
        """List all known entity names."""
        return [
            f.stem.replace("_", " ").title()
            for f in self._entities_dir.glob("*.md")
            if f.name != ".gitkeep"
        ]

    # ── Procedure Operations ──────────────────────────────────────

    def save_procedure(self, procedure: WikiProcedure) -> Path:
        """Save or update a procedure file."""
        filename = self._slugify(procedure.name) + ".md"
        filepath = self._procedures_dir / filename

        content = self._render_procedure(procedure)
        filepath.write_text(content, encoding="utf-8")

        logger.info("wiki_procedure_saved", name=procedure.name, path=str(filepath))
        return filepath

    def get_procedure(self, name: str) -> WikiProcedure | None:
        """Load a procedure by name."""
        filename = self._slugify(name) + ".md"
        filepath = self._procedures_dir / filename
        if not filepath.exists():
            return None
        return self._parse_procedure(filepath)

    def search_procedures(self, query: str) -> list[WikiProcedure]:
        """Find procedures matching a query string."""
        query_lower = query.lower()
        results = []
        for filepath in self._procedures_dir.glob("*.md"):
            if filepath.name == ".gitkeep":
                continue
            content = filepath.read_text(encoding="utf-8")
            if query_lower in content.lower():
                proc = self._parse_procedure(filepath)
                if proc:
                    results.append(proc)
        return results

    def list_procedures(self) -> list[str]:
        """List all known procedure names."""
        return [
            f.stem.replace("_", " ").title()
            for f in self._procedures_dir.glob("*.md")
            if f.name != ".gitkeep"
        ]

    # ── Domain Knowledge Query ────────────────────────────────────

    def get_domain_knowledge(self, domain: str) -> str:
        """Get all relevant knowledge for a domain as a text block.

        This is what gets injected into the Planner's context.
        """
        parts: list[str] = []

        entity = self.get_entity_by_domain(domain)
        if entity:
            parts.append(f"## Known info about {entity.name}")
            if entity.known_quirks:
                parts.append("Quirks:")
                for q in entity.known_quirks:
                    parts.append(f"  - {q}")
            if entity.form_fields:
                parts.append("Form fields:")
                for ff in entity.form_fields:
                    parts.append(f"  - {ff.get('name', '?')}: {ff.get('type', '?')} ({ff.get('notes', '')})")
            if entity.notes:
                parts.append(f"Notes: {entity.notes}")

        # Find relevant procedures
        procedures = self.search_procedures(domain)
        for proc in procedures[:3]:
            parts.append(f"\n## Procedure: {proc.name}")
            for i, step in enumerate(proc.steps, 1):
                parts.append(f"  {i}. {step}")
            if proc.common_failures:
                parts.append("  Common failures:")
                for f in proc.common_failures:
                    parts.append(f"    - {f.get('failure', '?')}: {f.get('recovery', '?')}")

        return "\n".join(parts) if parts else ""

    # ── Rendering ─────────────────────────────────────────────────

    @staticmethod
    def _render_entity(entity: WikiEntity) -> str:
        lines = [
            f"# {entity.name}",
            "",
            f"## URL\n{entity.url}" if entity.url else "",
            f"\n## Domain\n{entity.domain}" if entity.domain else "",
            f"\n## Login Required\n{'yes' if entity.login_required else 'no'}",
        ]
        if entity.known_quirks:
            lines.append("\n## Known Quirks")
            for q in entity.known_quirks:
                lines.append(f"- {q}")
        if entity.form_fields:
            lines.append("\n## Form Fields")
            lines.append("| Field Name | Selector/ID | Type | Notes |")
            lines.append("|------------|-------------|------|-------|")
            for ff in entity.form_fields:
                lines.append(
                    f"| {ff.get('name', '')} | {ff.get('selector', '')} "
                    f"| {ff.get('type', '')} | {ff.get('notes', '')} |"
                )
        if entity.last_visited:
            lines.append(f"\n## Last Visited\n{entity.last_visited.isoformat()}")
        if entity.notes:
            lines.append(f"\n## Notes\n{entity.notes}")
        return "\n".join(lines)

    @staticmethod
    def _render_procedure(proc: WikiProcedure) -> str:
        lines = [f"# {proc.name}", ""]
        if proc.prerequisites:
            lines.append("## Prerequisites")
            for p in proc.prerequisites:
                lines.append(f"- {p}")
        lines.append("\n## Steps")
        for i, step in enumerate(proc.steps, 1):
            lines.append(f"{i}. {step}")
        if proc.common_failures:
            lines.append("\n## Common Failures")
            for f in proc.common_failures:
                lines.append(f"- **{f.get('failure', '?')}**: {f.get('recovery', '?')}")
        if proc.success_criteria:
            lines.append("\n## Success Criteria")
            for sc in proc.success_criteria:
                lines.append(f"- {sc}")
        if proc.last_verified:
            lines.append(f"\n## Last Verified\n{proc.last_verified.isoformat()}")
        return "\n".join(lines)

    # ── Parsing (read back from markdown) ─────────────────────────

    def _parse_entity(self, filepath: Path) -> WikiEntity | None:
        """Parse an entity markdown file back into a WikiEntity."""
        try:
            content = filepath.read_text(encoding="utf-8")
            name = filepath.stem.replace("_", " ").title()

            # Extract sections using regex
            url = self._extract_section(content, "URL")
            domain = self._extract_section(content, "Domain")
            login = self._extract_section(content, "Login Required")
            notes = self._extract_section(content, "Notes")

            quirks: list[str] = []
            quirks_section = self._extract_section(content, "Known Quirks")
            if quirks_section:
                quirks = [line.lstrip("- ").strip() for line in quirks_section.split("\n") if line.strip().startswith("-")]

            return WikiEntity(
                name=name,
                url=url.strip(),
                domain=domain.strip(),
                login_required=login.strip().lower() == "yes",
                known_quirks=quirks,
                notes=notes.strip(),
            )
        except Exception as e:
            logger.warning("wiki_parse_error", path=str(filepath), error=str(e))
            return None

    def _parse_procedure(self, filepath: Path) -> WikiProcedure | None:
        """Parse a procedure markdown file back into a WikiProcedure."""
        try:
            content = filepath.read_text(encoding="utf-8")
            name = filepath.stem.replace("_", " ").title()

            steps_section = self._extract_section(content, "Steps")
            steps: list[str] = []
            if steps_section:
                steps = [
                    re.sub(r"^\d+\.\s*", "", line).strip()
                    for line in steps_section.split("\n")
                    if re.match(r"^\d+\.", line.strip())
                ]

            return WikiProcedure(name=name, steps=steps)
        except Exception as e:
            logger.warning("wiki_parse_error", path=str(filepath), error=str(e))
            return None

    @staticmethod
    def _extract_section(content: str, heading: str) -> str:
        """Extract text under a ## heading until the next heading."""
        pattern = rf"##\s+{re.escape(heading)}\s*\n(.*?)(?=\n##|\Z)"
        match = re.search(pattern, content, re.DOTALL)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _slugify(name: str) -> str:
        """Convert a name to a filesystem-safe slug."""
        slug = name.lower().strip()
        slug = re.sub(r"[^a-z0-9]+", "_", slug)
        slug = slug.strip("_")
        return slug or "unnamed"
