.PHONY: install lint format typecheck test check docs docs-serve

install:        ## Create .venv from uv.lock (exact versions)
	uv sync --all-groups

lint:           ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format:         ## Auto-fix lint issues and format
	uv run ruff check --fix .
	uv run ruff format .

typecheck:      ## Static type checking
	uv run mypy packages

test:           ## Run the test suite
	uv run pytest

check: lint typecheck test   ## Everything CI runs

docs:           ## Build the study site into ./site
	uv run --group docs mkdocs build

docs-serve:     ## Preview the study site at http://127.0.0.1:8000
	uv run --group docs mkdocs serve
