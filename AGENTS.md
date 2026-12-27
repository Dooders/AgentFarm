# Agent instructions (AgentFarm)

This file is for **automated coding agents** working in this repository. Human contributors may prefer [CONTRIBUTING.md](CONTRIBUTING.md) and the [README](README.md).

## Project

**AgentFarm** is a Python-first simulation and analysis platform for agent-based modeling, reinforcement learning experiments, and related research (see README for feature overview). The installable package lives under `farm/`. Tests live under `tests/`. There is a small JavaScript test suite for the editor under `farm/editor/`.

**Note:** [docs/design/proposals/agents-and-decisions.md](docs/design/proposals/agents-and-decisions.md) is a research proposal about agent populations. It is **not** this file and is unrelated to agent tooling.

## Environment setup

Use a **virtual environment** for development and tests.

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

- **Python:** 3.11+ (`requires-python` in `pyproject.toml`; CI runs 3.11 and 3.12).
- **Dependencies:** runtime dependencies are declared in `pyproject.toml` `[project.dependencies]`; `requirements.txt` just installs `-e .[dev]`. Edit `pyproject.toml`, not `requirements.txt`, when adding a dependency, then run `make lock` (needs `uv`) to refresh `requirements-lock.txt`. CI installs from the lock and fails `make lock-check` if it is stale.
- **Redis:** Optional; used for some memory features (see README).
- **Editor UI:** From `farm/editor/`, use Node 22 and `npm ci` (or `npm install`) before running Jest.

## Commands

Run these from the repository root unless noted.

| Task | Command |
|------|---------|
| Default test suite | `pytest` |
| Tests with coverage (matches CI style) | `pytest -q --cov=farm --cov-report=term-missing` |
| Include slow or integration tests | `pytest -m ""` or `pytest -m integration` / `-m slow` as needed |
| Editor Jest tests | `cd farm/editor && npm test -- --runInBand` |
| Docs internal link check | `python scripts/check_docs_links.py` |
| Refresh / verify the CI lock file | `make lock` / `make lock-check` (requires `pip install uv==0.14.0`) |
| Regenerate docs URL redirects | `python scripts/generate_doc_redirects.py` |
| Regenerate verified spatial benchmark artifacts | `PYTHONHASHSEED=0 python benchmarks/implementations/spatial/comprehensive_spatial_benchmark.py --verified` |

`pytest.ini` excludes `slow` and `integration` markers by default. Use `-m` to opt in when you need those suites.

**Linting:** Ruff and Pylint are configured in `pyproject.toml` (`[tool.ruff]`, `[tool.pylint.*]`). Run `ruff check .` and/or `pylint farm` if you change Python code.

## Code conventions

- **Style:** PEP 8; line length 120 for Ruff/Pylint where configured.
- **Design:** Prefer SOLID, DRY, KISS, and composition over inheritance when refactoring or adding features (see `.cursor/rules/design-principles.mdc` in this repo).
- **Tests:** Add or update tests under `tests/` for behavior changes. Use markers defined in `pytest.ini` (`unit`, `integration`, `slow`, `db`, `ml`, etc.) where appropriate.

## Layout (quick reference)

| Path | Role |
|------|------|
| `farm/` | Main Python package (simulation core, API, analysis, config, etc.) |
| `tests/` | Pytest suite |
| `farm/editor/` | Editor-related assets and Jest tests |
| `docs/` | Documentation and design notes |
| `benchmarks/` | Performance benchmarks |

When changing behavior, locate the closest existing patterns in `farm/` and mirror their structure, typing, and logging (`structlog` via `farm.utils` logging helpers where applicable).

## Cursor Cloud specific instructions

### Services overview

| Service | How to run | Notes |
|---------|-----------|-------|
| Simulation (CLI) | `source venv/bin/activate && python run_simulation.py --environment development --steps N` | Produces a `.db` file in `simulations/`. |
| API server | `source venv/bin/activate && uvicorn farm.api.server:app --host 0.0.0.0 --port 5000` | Do **not** use `python -m farm.api.server` — the `reload=True` flag in `__main__` requires an import string and exits with `WARNING: You must pass the application as an import string …`. Use the `uvicorn` command directly. |
| Pytest | `source venv/bin/activate && pytest` | See `AGENTS.md > Commands` table for variants. Default suite currently passes cleanly (≈6.5k tests; CUDA/optional-dep tests are skipped). |
| Jest (editor) | `cd farm/editor && npm test -- --runInBand` | Requires Node 22. Run `source /home/ubuntu/.nvm/nvm.sh && nvm use 22` first. |
| Lint | `source venv/bin/activate && ruff check .` | ≈163 pre-existing warnings; these are in the repo, not regressions. Ruff/Pylint may need to be `pip install`-ed separately if not in your env. |

### Gotchas

- **API server startup**: Always use `uvicorn farm.api.server:app` instead of `python -m farm.api.server`. The latter's `reload=True` flag causes `WARNING: You must pass the application as an import string to enable 'reload' or 'workers'` and silently exits.
- **Node version**: The editor tests require Node 22. Run `source /home/ubuntu/.nvm/nvm.sh && nvm use 22` before `npm test`.
- **`python3.12-venv` and `python3-tk`**: Must be installed via `apt` — they are not in `requirements.txt`. The update script handles this. The pre-provisioned `venv/` in Cursor Cloud uses Python 3.12.
- **Ruff/Pylint not in `requirements.txt`**: `ruff` and `pylint` must be `pip install`-ed separately; the update script handles this.
- **Simulation determinism**: `run_simulation.py` automatically restarts itself with `PYTHONHASHSEED=0` if not set. This is normal behavior, not an error.
- **Pytest logging noise**: Some tests trigger `structlog` memory-monitor warnings on stderr (`CRITICAL: Memory usage at …`). This is cosmetic and does not indicate test failure — check the actual pass/fail summary line.
