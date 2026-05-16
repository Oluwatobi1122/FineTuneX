# Contributing to FineTuneX

Thank you for your interest in contributing! FineTuneX is a community project and we welcome contributions of all kinds — bug reports, feature requests, documentation improvements, and code.

## Getting Started

### 1. Fork & clone

```bash
git clone https://github.com/yourusername/FineTuneX.git
cd FineTuneX
```

### 2. Install in dev mode

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

### 3. Create a branch

```bash
git checkout -b feat/my-awesome-feature
```

## Development Guidelines

### Code style

We use **black** for formatting and **ruff** for linting:

```bash
black finetunex/ tests/
ruff check finetunex/ tests/ --fix
```

### Type hints

All public functions must have type annotations. We use `mypy` for checking:

```bash
mypy finetunex/ --ignore-missing-imports
```

### Tests

Every new feature needs tests. We use `pytest`:

```bash
pytest tests/ -v
```

Please keep test coverage above **80%** for any new modules.

### Commits

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add DoRA support to LoRA injection
fix: handle tokenizer without pad_token
docs: update QLoRA benchmark table
test: add collator padding edge case
refactor: split dataset.py into loader + collator
```

## Pull Request Process

1. Ensure all tests pass: `pytest tests/ -v`
2. Ensure lint passes: `black --check . && ruff check .`
3. Update `README.md` if you're adding a feature
4. Add an entry to `CHANGELOG.md`
5. Open a PR against `main` with a clear description

## Reporting Bugs

Open a GitHub issue with:
- Your Python / PyTorch / CUDA version
- The config YAML you used
- The full traceback
- Steps to reproduce

## Feature Requests

Open a GitHub issue labeled `enhancement` with a clear description of the use case and proposed API.

---

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
