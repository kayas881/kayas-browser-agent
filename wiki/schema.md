# LLM Wiki Schema

This file defines the rules for how the agent organizes its wiki entries.
The agent MUST follow these rules when creating or updating wiki files.

## Directory Structure

```
wiki/
├── schema.md          ← This file (do not modify)
├── entities/          ← One file per website/service/concept
│   ├── google.md
│   ├── github.md
│   └── ...
└── procedures/        ← Step-by-step guides the agent has learned
    ├── google_search.md
    ├── github_create_repo.md
    └── ...
```

## Entity Files (`entities/`)

Each entity file documents what the agent knows about a specific website or service.

### Format

```markdown
# {Service Name}

## URL
{primary URL}

## Login Required
{yes/no}

## Known Quirks
- {quirk 1}
- {quirk 2}

## Form Fields
| Field Name | Selector/ID | Type | Notes |
|------------|-------------|------|-------|

## Last Visited
{ISO timestamp}

## Notes
{free-form observations}
```

## Procedure Files (`procedures/`)

Each procedure file is a step-by-step guide for accomplishing a specific task.

### Format

```markdown
# {Task Name}

## Prerequisites
- {prerequisite 1}

## Steps
1. {step 1}
2. {step 2}

## Common Failures
- {failure mode}: {recovery action}

## Success Criteria
- {how to verify the task was completed}

## Last Verified
{ISO timestamp}
```

## Rules

1. **One entity per file** — do not combine multiple websites into one file
2. **Update, don't duplicate** — if a file already exists, update it
3. **Timestamp everything** — always include when information was learned
4. **Document failures** — every failure should be recorded for future reference
5. **Be specific** — use exact selectors, exact field names, exact URLs
