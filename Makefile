.PHONY: install lint format typecheck test check docs docs-serve migrate seed api demo

install:        ## Create .venv from uv.lock (exact versions)
	uv sync --all-groups

lint:           ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format:         ## Auto-fix lint issues and format
	uv run ruff check --fix .
	uv run ruff format .

typecheck:      ## Static type checking
	uv run mypy packages apps

test:           ## Run the test suite
	uv run pytest

check: lint typecheck test   ## Everything CI runs

docs:           ## Build the study site into ./site
	uv run --group docs mkdocs build

docs-serve:     ## Preview the study site at http://127.0.0.1:8001 (the API uses 8000)
	uv run --group docs mkdocs serve -a 127.0.0.1:8001

migrate:        ## Apply database migrations (uses COGNIVEX_DATABASE_URL)
	uv run alembic -c apps/api/alembic.ini upgrade head

seed:           ## Load deterministic demo tenants; prints API keys once
	uv run cognivex seed

api:            ## Run the API with auto-reload at http://127.0.0.1:8000/docs
	uv run uvicorn cognivex_api.main:app --reload

demo:           ## Capstone: Helio journey through every module (temp DB, ~1 min)
	uv run cognivex demo
