"""
Episodic Memory — SQLite-backed store for task trajectories.

Every task the agent executes is logged as an Episode:  the user's goal,
the sub-goals, every action taken, and the final outcome.  This allows
the agent to:
  • Recall past experiences on similar tasks or domains
  • Avoid repeating mistakes ("last time on Kayak, step 3 had a CAPTCHA")
  • Compress trajectories into short summaries for cross-session guidance
    (WebCoach-style WebCondenser pattern)
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import structlog

from src.memory.schemas import (
    ActionRecord,
    CachedActionSequence,
    Episode,
    SubGoalRecord,
    TaskStatus,
)

logger = structlog.get_logger(__name__)

# Default DB path
_DEFAULT_DB = Path("./data/episodes.db")


class EpisodicMemory:
    """SQLite-backed episodic memory store.

    Usage::

        memory = EpisodicMemory()
        memory.init_db()

        # After completing a task
        episode = Episode(task="Search Google", status=TaskStatus.SUCCESS, ...)
        memory.save_episode(episode)

        # Before starting a new task
        past = memory.query_by_domain("google.com", limit=3)
        relevant = memory.query_by_similarity("Search Google for X", limit=3)
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._db_path = Path(db_path) if db_path else _DEFAULT_DB
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None

    def init_db(self) -> None:
        """Create tables if they don't exist."""
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")

        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS episodes (
                id TEXT PRIMARY KEY,
                task TEXT NOT NULL,
                status TEXT NOT NULL,
                url_start TEXT DEFAULT '',
                url_end TEXT DEFAULT '',
                domain TEXT DEFAULT '',
                sub_goals_json TEXT DEFAULT '[]',
                total_actions INTEGER DEFAULT 0,
                total_llm_calls INTEGER DEFAULT 0,
                plan_analysis TEXT DEFAULT '',
                error TEXT DEFAULT '',
                started_at TEXT NOT NULL,
                completed_at TEXT,
                duration_seconds REAL DEFAULT 0.0,
                compressed_summary TEXT DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_episodes_domain ON episodes(domain);
            CREATE INDEX IF NOT EXISTS idx_episodes_status ON episodes(status);
            CREATE INDEX IF NOT EXISTS idx_episodes_started ON episodes(started_at);

            CREATE TABLE IF NOT EXISTS action_cache (
                cache_key TEXT PRIMARY KEY,
                url_pattern TEXT NOT NULL,
                goal_description TEXT NOT NULL,
                actions_json TEXT DEFAULT '[]',
                success_count INTEGER DEFAULT 0,
                failure_count INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                last_used_at TEXT NOT NULL,
                last_succeeded_at TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_cache_url ON action_cache(url_pattern);
        """)
        self._conn.commit()
        logger.info("episodic_db_initialized", path=str(self._db_path))

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self.init_db()
        return self._conn  # type: ignore

    # ── Episode CRUD ──────────────────────────────────────────────

    def save_episode(self, episode: Episode) -> str:
        """Save a completed episode. Returns the episode ID."""
        if not episode.id:
            episode.id = str(uuid.uuid4())[:8]

        if not episode.domain and episode.url_start:
            episode.domain = self._extract_domain(episode.url_start)

        if episode.completed_at is None:
            episode.completed_at = datetime.now(timezone.utc)

        if episode.duration_seconds == 0 and episode.completed_at:
            dt = episode.completed_at - episode.started_at
            episode.duration_seconds = dt.total_seconds()

        # Compress the trajectory into a summary if not already done
        if not episode.compressed_summary:
            episode.compressed_summary = self._compress_episode(episode)

        self.conn.execute(
            """INSERT OR REPLACE INTO episodes
               (id, task, status, url_start, url_end, domain, sub_goals_json,
                total_actions, total_llm_calls, plan_analysis, error,
                started_at, completed_at, duration_seconds, compressed_summary)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                episode.id,
                episode.task,
                episode.status.value,
                episode.url_start,
                episode.url_end,
                episode.domain,
                json.dumps([sg.model_dump(mode="json") for sg in episode.sub_goals]),
                episode.total_actions,
                episode.total_llm_calls,
                episode.plan_analysis,
                episode.error,
                episode.started_at.isoformat(),
                episode.completed_at.isoformat() if episode.completed_at else None,
                episode.duration_seconds,
                episode.compressed_summary,
            ),
        )
        self.conn.commit()
        logger.info(
            "episode_saved",
            id=episode.id,
            task=episode.task[:60],
            status=episode.status.value,
            actions=episode.total_actions,
        )
        return episode.id

    def get_episode(self, episode_id: str) -> Episode | None:
        """Retrieve an episode by ID."""
        row = self.conn.execute(
            "SELECT * FROM episodes WHERE id = ?", (episode_id,)
        ).fetchone()
        if not row:
            return None
        return self._row_to_episode(row)

    def query_by_domain(self, domain: str, *, limit: int = 5) -> list[Episode]:
        """Find past episodes on the same domain."""
        rows = self.conn.execute(
            "SELECT * FROM episodes WHERE domain = ? ORDER BY started_at DESC LIMIT ?",
            (domain, limit),
        ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def query_by_similarity(self, task: str, *, limit: int = 5) -> list[Episode]:
        """Find past episodes with similar tasks.

        Uses simple keyword matching. For production, replace with
        embedding-based similarity via a vector store.
        """
        # Extract keywords (simple approach — split and filter short words)
        keywords = [w.lower() for w in task.split() if len(w) > 3]
        if not keywords:
            return []

        # Build LIKE clauses for each keyword
        conditions = " OR ".join(["task LIKE ?" for _ in keywords])
        params = [f"%{kw}%" for kw in keywords]
        params.append(str(limit))

        rows = self.conn.execute(
            f"SELECT * FROM episodes WHERE {conditions} ORDER BY started_at DESC LIMIT ?",
            params,
        ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def query_recent(self, *, limit: int = 10) -> list[Episode]:
        """Get the most recent episodes."""
        rows = self.conn.execute(
            "SELECT * FROM episodes ORDER BY started_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def get_stats(self) -> dict[str, Any]:
        """Overall memory statistics."""
        row = self.conn.execute(
            """SELECT
                 COUNT(*) as total,
                 SUM(CASE WHEN status='success' THEN 1 ELSE 0 END) as successes,
                 SUM(total_actions) as total_actions,
                 AVG(duration_seconds) as avg_duration
               FROM episodes"""
        ).fetchone()
        return {
            "total_episodes": row["total"],
            "successes": row["successes"],
            "success_rate": (row["successes"] / row["total"] * 100) if row["total"] > 0 else 0,
            "total_actions": row["total_actions"] or 0,
            "avg_duration_seconds": round(row["avg_duration"] or 0, 1),
        }

    # ── Action Cache ──────────────────────────────────────────────

    def save_cached_sequence(self, seq: CachedActionSequence) -> None:
        """Save or update a cached action sequence."""
        self.conn.execute(
            """INSERT OR REPLACE INTO action_cache
               (cache_key, url_pattern, goal_description, actions_json,
                success_count, failure_count, created_at, last_used_at, last_succeeded_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                seq.cache_key,
                seq.url_pattern,
                seq.goal_description,
                json.dumps([a.model_dump(mode="json") for a in seq.actions]),
                seq.success_count,
                seq.failure_count,
                seq.created_at.isoformat(),
                seq.last_used_at.isoformat(),
                seq.last_succeeded_at.isoformat() if seq.last_succeeded_at else None,
            ),
        )
        self.conn.commit()

    def get_cached_sequence(self, url_pattern: str, goal: str) -> CachedActionSequence | None:
        """Look up a cached action sequence."""
        cache_key = self._make_cache_key(url_pattern, goal)
        row = self.conn.execute(
            "SELECT * FROM action_cache WHERE cache_key = ?", (cache_key,)
        ).fetchone()
        if not row:
            return None
        return self._row_to_cached_sequence(row)

    def list_cached_sequences(self, *, limit: int = 20) -> list[CachedActionSequence]:
        """List all cached sequences sorted by reliability."""
        rows = self.conn.execute(
            """SELECT * FROM action_cache
               ORDER BY success_count DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [self._row_to_cached_sequence(r) for r in rows]

    # ── Helpers ───────────────────────────────────────────────────

    @staticmethod
    def _extract_domain(url: str) -> str:
        try:
            parsed = urlparse(url)
            return parsed.netloc.lower().replace("www.", "")
        except Exception:
            return ""

    @staticmethod
    def _make_cache_key(url_pattern: str, goal: str) -> str:
        content = f"{url_pattern}|{goal.lower().strip()}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    @staticmethod
    def _compress_episode(episode: Episode) -> str:
        """Compress a full episode into a short summary for cross-session guidance.

        This is the WebCoach WebCondenser pattern — turns a verbose
        action trajectory into a compact guide another session can use.
        """
        lines = [
            f"Task: {episode.task}",
            f"Domain: {episode.domain}",
            f"Status: {episode.status.value}",
            f"Actions: {episode.total_actions}",
            f"Duration: {episode.duration_seconds:.0f}s",
        ]
        for sg in episode.sub_goals:
            status_icon = "OK" if sg.status == "success" else "FAIL"
            lines.append(f"  [{status_icon}] {sg.description}")
            if sg.error_history:
                lines.append(f"    Error: {sg.error_history[-1][:100]}")
        if episode.error:
            lines.append(f"Error: {episode.error[:200]}")
        return "\n".join(lines)

    def _row_to_episode(self, row: sqlite3.Row) -> Episode:
        sub_goals_data = json.loads(row["sub_goals_json"])
        sub_goals = []
        for sg_data in sub_goals_data:
            actions = [ActionRecord(**a) for a in sg_data.pop("actions", [])]
            sub_goals.append(SubGoalRecord(actions=actions, **sg_data))

        return Episode(
            id=row["id"],
            task=row["task"],
            status=TaskStatus(row["status"]),
            url_start=row["url_start"],
            url_end=row["url_end"],
            domain=row["domain"],
            sub_goals=sub_goals,
            total_actions=row["total_actions"],
            total_llm_calls=row["total_llm_calls"],
            plan_analysis=row["plan_analysis"],
            error=row["error"],
            started_at=datetime.fromisoformat(row["started_at"]),
            completed_at=datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None,
            duration_seconds=row["duration_seconds"],
            compressed_summary=row["compressed_summary"],
        )

    def _row_to_cached_sequence(self, row: sqlite3.Row) -> CachedActionSequence:
        actions = [ActionRecord(**a) for a in json.loads(row["actions_json"])]
        return CachedActionSequence(
            cache_key=row["cache_key"],
            url_pattern=row["url_pattern"],
            goal_description=row["goal_description"],
            actions=actions,
            success_count=row["success_count"],
            failure_count=row["failure_count"],
            created_at=datetime.fromisoformat(row["created_at"]),
            last_used_at=datetime.fromisoformat(row["last_used_at"]),
            last_succeeded_at=datetime.fromisoformat(row["last_succeeded_at"]) if row["last_succeeded_at"] else None,
        )

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None
