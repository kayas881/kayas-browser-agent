# Autonomous Browser AI Agent

A persistent, self-evolving autonomous browser agent that perceives web pages through multi-modal signals (DOM + Vision), reasons about complex multi-step goals, executes browser actions through direct CDP control, and learns from its own experiences.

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

# 5. Install Chromium browser
playwright install chromium

# 6. Copy and fill in your API keys
cp .env.example .env
# Edit .env with your Azure OpenAI credentials

# 7. Run the agent
python -m src.main
```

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
| **Infrastructure** | `src/infrastructure/` | Daemon, telemetry, auth, task queue |

## Usage

```
Task> goto google.com
Task> Fill out the contact form with name "John Doe" and email "john@example.com"
Task> screenshot
Task> elements
Task> quit
```

## Tech Stack

- **Python 3.12+** with async/await
- **Playwright** + raw CDP for browser control
- **Azure OpenAI GPT-4.1-mini** for reasoning and vision
- **Pydantic** for config and data validation
- **FastAPI** for REST API (Phase 4)
- **Graphiti + Neo4j** for temporal knowledge graphs (Phase 3)

## License

MIT
