# Contributing

Thanks for helping improve NeuralOpt-Alpha.

## Development setup

```bash
python -m venv .venv
. .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .[dev]
```

## Tests

```bash
pytest -q
```

## Style

- Keep code simple and well-commented when necessary.
- Prefer small, focused PRs.
- Add or update tests when changing behavior.

## Reporting issues

Please include:
- Steps to reproduce
- Expected vs actual behavior
- Environment details (OS, Python, torch version)
