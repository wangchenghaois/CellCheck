# Contributing

Issues and pull requests are welcome. Please include the dataset conventions, exact command, and a minimal synthetic reproduction when reporting a defect. Do not commit human-subject data or credentials.

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check src tests
uv build
```

Metric changes should document the estimand, scale assumptions, and how missing or constant groups are handled. Keep synthetic fixtures small and deterministic. Do not describe effect overlap as statistical DEG recall unless a replicate-aware differential-expression procedure is added.
