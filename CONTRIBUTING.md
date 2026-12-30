# Contributing to Flambeau

Thanks for your interest in contributing to **Flambeau** (Apache-2.0, Copyright 2026 Menezis AI).

## Local Development Setup

### Python Engine (`src/flambeau/`)

```bash
git clone https://github.com/menezis-ai/flambeau.git
cd flambeau
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Start a real Memgraph 3.12+ instance for integration tests:

```bash
docker run -d --name flambeau-memgraph -p 7687:7687 memgraph/memgraph-mage:3.12.0
```

Run the full validation suite:

```bash
ruff check src tests
black --check src tests
MEMGRAPH_URI=bolt://127.0.0.1:7687 pytest --cov=flambeau
```

### Rust Crate (`crates/flambeau/`)

```bash
cd crates/flambeau
cargo test
cargo clippy --all-targets -- -D warnings
cargo doc --no-deps
```

## Pull Request Guidelines

- Keep all new Python files under `src/flambeau/` prefixed with `# SPDX-License-Identifier: Apache-2.0`.
- Keep links in `README.md` absolute (`https://...`) so PyPI rendering stays valid.
- Include unit or Memgraph integration tests for behavioral changes.
- Ensure `tests/test_apache_boundary.py`, `ruff`, and `black --check` pass before opening a PR.

## License

By contributing, you agree that your contributions will be licensed under the [Apache License, Version 2.0](https://github.com/menezis-ai/flambeau/blob/main/LICENSE).
