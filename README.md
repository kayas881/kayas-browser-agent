# Autonomous Browser AI Agent

A Python experiment in using both page structure and screenshots to decide what to do in Chromium. I wanted to see how far a planner, an executor and a check after the action could get on ordinary page tasks. The README describes this checkout’s capabilities. Multi-site reliability and higher autonomy remain experiments.

## Quick Start

```bash
# 1. Install uv (if not already)
pip install uv

# 2. Create virtual environment
uv venv .venv

# 3. Activate it
.venv\Scripts\activate      # Windows
source .venv/bin/activate    # Linux/macOS

# 4. Install dependencies
uv pip install -e ".[dev]"

# 5. Install Chromium for Playwright
python -m playwright install chromium

# 6. Copy and fill in your API keys
cp .env.example .env
# PowerShell: Copy-Item .env.example .env
# Use a development Azure OpenAI deployment and keep credentials local.

# 7. Run the agent
python -m src.main
```

Python 3.12 or newer is declared in [`pyproject.toml`](pyproject.toml). Azure settings are in [`.env.example`](.env.example). Use a test page and a separate browser profile when checking a new configuration.

## Architecture

```
User ──→ Cognition (LLM) ──→ Execution (Playwright/CDP)
              ↕                        ↕
         Memory (SQLite/           Perception (DOM +
         Neo4j/Wiki)               Vision/LLM)
```

### Layers

| Layer | Directory | Purpose |
|-------|-----------|---------|
| **Perception** | `src/perception/` | Multi-modal page understanding (DOM → A11y → Vision) |
| **Execution** | `src/execution/` | Browser control, action primitives, self-healing |
| **Cognition** | `src/cognition/` | LLM-powered planning, acting, and validation |
| **Memory** | `src/memory/` | Episodic, semantic, and wiki storage |
| **Infrastructure** | `src/infrastructure/` | Package scaffold for follow-up work |

## Where to start reading

The [orchestrator](src/cognition/orchestrator.py) ties the planner, actor and validator together. [Browser setup](src/execution/browser.py) manages Chromium, while the [CLI](src/main.py) exposes page inspection and memory commands. The [memory tests](tests/test_memory.py) cover local memory behavior. They do not measure site coverage or validate provider calls.

For a first run, use a local page and inspect it with the CLI’s `elements` or `screenshot` commands. Keep task execution on test pages until you’ve checked the configuration and what the model sends to the browser.

## Tech Stack

- **Python 3.12+** with async/await
- **Playwright** + raw CDP for browser control
- **Azure OpenAI GPT-4.1-mini** for reasoning and vision
- **Pydantic** for config and data validation
- REST serving and graph memory appear in the roadmap. This README covers the checked-in CLI experiment.

## License

MIT
