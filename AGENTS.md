# Agent Instructions

- Before running tests, ensure a virtual environment exists at `.venv`.
- If `.venv` is missing, create it with `uv venv .venv`.
- After making code changes and before running tests, refresh dev dependencies with `uv pip install .[dev]`.
- Prefer running tests from the project venv.
- Before the final check before push, run the tests with `REAL_TESTS=1`.
