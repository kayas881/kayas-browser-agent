"""
Centralized configuration loaded from environment variables / .env file.

All settings are validated by Pydantic on startup — if a required key is
missing the process crashes immediately with a clear error instead of
failing silently halfway through a task.
"""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Azure OpenAI ──────────────────────────────────────────────
    azure_openai_endpoint: str
    azure_openai_api_key: str
    azure_openai_deployment: str = "gpt-4.1-mini"

    # ── Browser ───────────────────────────────────────────────────
    browser_headless: bool = False
    browser_profile_dir: str = "./data/browser_profiles/default"
    browser_viewport_width: int = 1280
    browser_viewport_height: int = 900
    browser_timeout_ms: int = 30_000

    # ── Perception ────────────────────────────────────────────────
    screenshot_dir: str = "./data/screenshots"
    max_dom_elements: int = 500  # cap to avoid context explosion

    # ── Cognition ─────────────────────────────────────────────────
    max_retries_per_subgoal: int = 3
    max_subgoals_per_task: int = 20
    llm_temperature: float = 0.2
    llm_max_tokens: int = 4096

    # ── Logging ───────────────────────────────────────────────────
    log_level: str = "INFO"

    # ── Derived helpers ───────────────────────────────────────────
    @property
    def profile_path(self) -> Path:
        return Path(self.browser_profile_dir).resolve()

    @property
    def screenshots_path(self) -> Path:
        p = Path(self.screenshot_dir).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p


# Singleton — import this everywhere
settings = Settings()  # type: ignore[call-arg]
