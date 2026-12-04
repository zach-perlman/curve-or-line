.PHONY: install install-vllm fmt lint typecheck test test-model check run smoke prefetch

# .env (HF_TOKEN, HF_HOME, UV_CACHE_DIR; written by infra/setup_box.sh, never committed) goes into every recipe's
# environment, so `make prefetch` / `make test-model` see the token as scripts/run.sh does. Plain KEY=value lines.
-include .env
export

VLLM_VERSION ?= 0.34.0

install:            ## env + git hooks
	uv sync
	uv run pre-commit install

install-vllm:       ## vLLM in its own venv (.venv-vllm, its own torch); unsteered sampling only, prefix caching off
	uv venv --allow-existing --python 3.12 .venv-vllm  # re-runs keep the venv (no prompt, no non-TTY failure)
	VIRTUAL_ENV=.venv-vllm uv pip install "vllm==$(VLLM_VERSION)"
	.venv-vllm/bin/python -c "import vllm; print('vllm', vllm.__version__)"

fmt:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff format --check .
	uv run ruff check .

typecheck:
	uv run pyright

test:               ## fast unit tests: CPU, no network (tiny models built from configs)
	uv run pytest

test-model:         ## tests that download real tokenizers/models (run on the box)
	uv run pytest -m model

check: lint typecheck test

# make run JOB=jobs/exp03_budget_gate/budget_gate_qwen36.yaml
run:                ## job in a detached tmux session, log in log/
	@test -n "$(JOB)" || { echo "usage: make run JOB=jobs/<exp>/<id>.yaml"; exit 2; }
	bash scripts/run.sh $(JOB)

smoke:              ## quick foreground run: no git checks, spec.smoke=True, output in cache/smoke/
	@test -n "$(JOB)" || { echo "usage: make smoke JOB=jobs/<exp>/<id>.yaml"; exit 2; }
	uv run python -m curveline.run $(JOB) --smoke

prefetch:           ## download a model and pin its revision: make prefetch MODEL=qwen3.6-27b
	@test -n "$(MODEL)" || { echo "usage: make prefetch MODEL=<key of curveline.models.MODELS>"; exit 2; }
	uv run python scripts/prefetch.py $(MODEL)
