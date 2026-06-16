"""
Unit tests for memory subsystems: episodic memory, wiki, action cache.
"""

import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, ".")

from src.memory.schemas import (
    ActionRecord,
    CachedActionSequence,
    Episode,
    SubGoalRecord,
    TaskStatus,
    WikiEntity,
    WikiProcedure,
)
from src.memory.episodic import EpisodicMemory
from src.memory.wiki import WikiManager
from src.memory.working import WorkingMemory, estimate_tokens


def test_episodic_memory():
    """Test episode CRUD and querying."""
    print("\n=== Episodic Memory Tests ===")

    # Use a temp DB
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    try:
        mem = EpisodicMemory(db_path)
        mem.init_db()

        # Create and save an episode
        episode = Episode(
            task="Fill out contact form on example.com",
            status=TaskStatus.SUCCESS,
            url_start="https://example.com/contact",
            url_end="https://example.com/thank-you",
            total_actions=5,
            sub_goals=[
                SubGoalRecord(
                    sub_goal_id=1,
                    description="Fill in name field",
                    success_criteria="Name field contains John Doe",
                    status="success",
                    attempts=1,
                    actions=[
                        ActionRecord(action_name="click", action_args={"element_id": 3}, success=True),
                        ActionRecord(action_name="type_text", action_args={"element_id": 3, "text": "John Doe"}, success=True),
                    ],
                ),
                SubGoalRecord(
                    sub_goal_id=2,
                    description="Click submit button",
                    success_criteria="Form submitted",
                    status="success",
                    attempts=1,
                    actions=[
                        ActionRecord(action_name="click", action_args={"element_id": 10}, success=True),
                    ],
                ),
            ],
        )

        episode_id = mem.save_episode(episode)
        print(f"  OK - Episode saved: {episode_id}")

        # Retrieve it
        loaded = mem.get_episode(episode_id)
        assert loaded is not None
        assert loaded.task == "Fill out contact form on example.com"
        assert loaded.status == TaskStatus.SUCCESS
        assert len(loaded.sub_goals) == 2
        assert len(loaded.sub_goals[0].actions) == 2
        print(f"  OK - Episode loaded with {len(loaded.sub_goals)} sub-goals")

        # Query by domain
        by_domain = mem.query_by_domain("example.com")
        assert len(by_domain) == 1
        print(f"  OK - Query by domain: {len(by_domain)} episodes")

        # Query by similarity
        similar = mem.query_by_similarity("fill form contact")
        assert len(similar) >= 1
        print(f"  OK - Query by similarity: {len(similar)} episodes")

        # Compressed summary
        assert loaded.compressed_summary != ""
        print(f"  OK - Compressed summary: {len(loaded.compressed_summary)} chars")

        # Stats
        stats = mem.get_stats()
        assert stats["total_episodes"] == 1
        assert stats["successes"] == 1
        print(f"  OK - Stats: {stats}")

        mem.close()
    finally:
        try:
            os.unlink(db_path)
        except PermissionError:
            pass


def test_action_cache():
    """Test action caching and retrieval."""
    print("\n=== Action Cache Tests ===")

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    try:
        mem = EpisodicMemory(db_path)
        mem.init_db()

        from src.execution.action_cache import ActionCache
        cache = ActionCache(mem)

        # Record a successful action sequence
        actions = [
            ActionRecord(action_name="click", action_args={"element_id": 3}, success=True),
            ActionRecord(action_name="type_text", action_args={"element_id": 3, "text": "John"}, success=True),
        ]
        seq = cache.record_success(
            "https://example.com/contact",
            "Fill in name field",
            actions,
        )
        print(f"  OK - Cached sequence saved (key={seq.cache_key[:8]})")

        # Retrieve it via the cache
        loaded = cache.lookup("https://example.com/contact", "Fill in name field")
        assert loaded is not None
        assert len(loaded.actions) == 2
        assert loaded.reliability == 1.0
        print(f"  OK - Cache retrieved: {len(loaded.actions)} actions, reliability={loaded.reliability:.0%}")

        # Record another success (should increment counter)
        cache.record_success("https://example.com/contact", "Fill in name field", actions)
        loaded2 = cache.lookup("https://example.com/contact", "Fill in name field")
        assert loaded2.success_count == 2
        print(f"  OK - Success count incremented: {loaded2.success_count}")

        # Record a failure — this drops reliability to 67% (below 70% threshold)
        cache.record_failure("https://example.com/contact", "Fill in name field")
        # lookup returns None because reliability is too low — this is correct!
        loaded3 = cache.lookup("https://example.com/contact", "Fill in name field")
        assert loaded3 is None, "Expected None because reliability dropped below threshold"
        print(f"  OK - Failure recorded: lookup returns None (reliability below 70%)")

        # But the raw DB record should still be there
        all_seqs = mem.list_cached_sequences()
        assert len(all_seqs) >= 1
        assert all_seqs[0].failure_count == 1
        print(f"  OK - Raw DB record has failure_count={all_seqs[0].failure_count}")

        # Stats
        stats = cache.get_stats()
        assert stats["total_cached"] >= 1
        print(f"  OK - Cache stats: {stats}")

        mem.close()
    finally:
        try:
            os.unlink(db_path)
        except PermissionError:
            pass  # Windows may hold lock


def test_wiki():
    """Test wiki entity and procedure management."""
    print("\n=== Wiki Tests ===")

    with tempfile.TemporaryDirectory() as tmp_dir:
        wiki = WikiManager(tmp_dir)

        # Save an entity
        entity = WikiEntity(
            name="Example Site",
            url="https://example.com",
            domain="example.com",
            login_required=False,
            known_quirks=["Cookie banner appears on first visit", "Contact form uses AJAX"],
            notes="Simple static site with a contact form",
        )
        path = wiki.save_entity(entity)
        assert path.exists()
        print(f"  OK - Entity saved: {path.name}")

        # Load it back
        loaded = wiki.get_entity("Example Site")
        assert loaded is not None
        assert loaded.name == "Example Site"
        print(f"  OK - Entity loaded: {loaded.name}")

        # Find by domain
        by_domain = wiki.get_entity_by_domain("example.com")
        assert by_domain is not None
        print(f"  OK - Entity found by domain: {by_domain.name}")

        # Save a procedure
        proc = WikiProcedure(
            name="Fill Contact Form",
            prerequisites=["Navigate to /contact"],
            steps=[
                "Find the name input field",
                "Type the name",
                "Find the email input field",
                "Type the email",
                "Click Submit",
            ],
            common_failures=[
                {"failure": "Cookie banner blocks form", "recovery": "Dismiss the cookie banner first"},
            ],
            success_criteria=["Thank you message appears"],
        )
        wiki.save_procedure(proc)
        print("  OK - Procedure saved")

        # Search procedures
        results = wiki.search_procedures("contact")
        assert len(results) >= 1
        print(f"  OK - Procedure search: {len(results)} results")

        # Domain knowledge
        knowledge = wiki.get_domain_knowledge("example.com")
        assert "Cookie banner" in knowledge
        print(f"  OK - Domain knowledge: {len(knowledge)} chars")

        # List
        entities = wiki.list_entities()
        procedures = wiki.list_procedures()
        print(f"  OK - Listed: {len(entities)} entities, {len(procedures)} procedures")


def test_working_memory():
    """Test context window budget management."""
    print("\n=== Working Memory Tests ===")

    wm = WorkingMemory(max_tokens=200)  # Very small budget to force trimming
    wm.set_system_prompt("You are a helpful agent.")

    # Add messages with substantial content to exceed the budget
    for i in range(20):
        wm.add_message("user", f"This is user message number {i}. " * 10)
        wm.add_message("assistant", f"This is assistant response number {i}. " * 10)

    messages = wm.get_messages()

    # Should have trimmed old messages  (budget=200 tokens, ~90 tokens for history budget)
    assert len(messages) < 42  # Less than system + 40 messages
    assert messages[0]["role"] == "system"  # System prompt first
    print(f"  OK - Trimmed to {len(messages)} messages (from 40 + system)")

    # Token estimate
    estimate = wm.get_token_estimate()
    assert estimate["budget"] == 200
    print(f"  OK - Token estimate: {estimate}")

    # Simple token estimator
    tokens = estimate_tokens("Hello world this is a test")
    assert tokens > 0
    print(f"  OK - Token estimate for 'Hello world...': {tokens}")


if __name__ == "__main__":
    test_episodic_memory()
    test_action_cache()
    test_wiki()
    test_working_memory()
    print("\n" + "=" * 50)
    print("ALL MEMORY TESTS PASSED")
    print("=" * 50)
