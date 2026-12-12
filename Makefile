.PHONY: install install-vllm lock-vllm fmt lint typecheck test test-model check run smoke prefetch pin vllm-smoke \
	check-cache lanes day1 dryrun

# .env (HF_TOKEN, HF_HOME, UV_CACHE_DIR; written by infra/setup_box.sh, never committed) goes into every recipe's
# environment, so `make prefetch` / `make test-model` see the token as scripts/run.sh does. Plain KEY=value lines.
-include .env
export
export PATH := $(HOME)/.local/bin:$(PATH)

VLLM_VERSION ?= 0.34.0
# vllm and every dependency at an exact version (make lock-vllm writes it)
VLLM_LOCK := configs/vllm.lock.txt

install:            ## env + git hooks
	uv sync
	uv run pre-commit install

install-vllm:       ## vLLM in its own venv (.venv-vllm, its own torch) at the lock's exact versions; prefix caching off
	@grep -qx "vllm==$(VLLM_VERSION)" $(VLLM_LOCK) || { echo "$(VLLM_LOCK) does not pin vllm==$(VLLM_VERSION): make lock-vllm"; exit 1; }
	uv venv --allow-existing --python 3.12 .venv-vllm  # re-runs keep the venv (no prompt, no non-TTY failure)
	VIRTUAL_ENV=.venv-vllm uv pip sync $(VLLM_LOCK)  # exactly the lock: nothing resolved on the box
	.venv-vllm/bin/python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"

lock-vllm:          ## re-resolve vllm==VLLM_VERSION and its dependencies into $(VLLM_LOCK) (commit it; say so in the next job spec)
	echo "vllm==$(VLLM_VERSION)" | uv pip compile - --python-version 3.12 --python-platform x86_64-manylinux_2_28 -o $(VLLM_LOCK)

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

# make run JOB=jobs/exp03_budget_gate/qwen38.yaml
run:                ## one job in a detached tmux session, log in log/
	@test -n "$(JOB)" || { echo "usage: make run JOB=jobs/<exp>/<id>.yaml"; exit 2; }
	bash scripts/run.sh $(JOB)

smoke:              ## quick foreground run: no git checks, spec.smoke=True, output in cache/smoke/
	@test -n "$(JOB)" || { echo "usage: make smoke JOB=jobs/<exp>/<id>.yaml"; exit 2; }
	uv run python -m curveline.run $(JOB) --smoke

prefetch:           ## download and pin: make prefetch MODEL=qwen3.8-27b, or a whole session: make prefetch SESSION=session1
	@test -n "$(MODEL)$(SESSION)" || { echo "usage: make prefetch MODEL=<key> | SESSION=<name> (configs/prefetch.txt)"; exit 2; }
	uv run python scripts/prefetch.py $(MODEL) $(if $(SESSION),--session $(SESSION))

pin:                ## pin every model of SESSION (default session1; Hub API only, seconds), then commit the pins
	uv run python scripts/prefetch.py --session $(or $(SESSION),session1) --pin-only
	@git status --short configs/revisions.json

vllm-smoke:         ## one request through the vLLM venv with exp07/exp08's exact arguments (Qwen3.5-0.8B, an 8 GB share)
	CURVELINE_GPU_GB=8 uv run python -m curveline.sample smoke qwen3.5-0.8b

check-cache:        ## box check of the prompt cache on MODEL (~7-9 GPU-min, estimate); must PASS before any exp12 job on it
	@test -n "$(MODEL)" || { echo "usage: make check-cache MODEL=qwen3.8-27b"; exit 2; }
	uv run python scripts/check_cache.py --model $(MODEL) \
	  || { echo "!! FAIL: run exp12 jobs with CURVELINE_NO_CACHE=1 (whole-prompt passes, several times slower: docs/RUNBOOK.md)"; exit 1; }

# make lanes PLAN=configs/plans/day1.yaml [ARGS=--skip-done]
lanes:              ## a plan of jobs side by side on one GPU (curveline.lanes): checks in the foreground, runs in tmux
	@test -n "$(PLAN)" || { echo "usage: make lanes PLAN=configs/plans/<name>.yaml [ARGS=...]"; exit 2; }
	uv run python -m curveline.lanes $(PLAN) --check $(ARGS)
	bash scripts/run.sh --plan $(PLAN) $(ARGS)

dryrun:             ## step 0 on a cheap CUDA-13 GPU (~$2): setup, tests, vLLM, pins, the lanes runner on the 0.8B
	SESSION=dryrun MODELS=qwen3.5-0.8b bash infra/setup_box.sh
	$(MAKE) check
	$(MAKE) test-model
	$(MAKE) vllm-smoke
	$(MAKE) pin SESSION=session1
	uv run python -m curveline.lanes configs/plans/dryrun.yaml --smoke --poll-s 5
	@echo ">> dry run passed. Commit and push the pins, then stop this box and rent the H200 (make day1):"
	@echo "   git add configs/revisions.json && git commit -m 'Pin model revisions' && git push"

day1:               ## first H200 session: setup, then sanity, cache checks and the day-1 jobs (rung-2 bins; lanes, tmux)
	SESSION=session1 MODELS=qwen3.5-0.8b bash infra/setup_box.sh
	$(MAKE) test-model
	$(MAKE) lanes PLAN=configs/plans/day1.yaml ARGS=--skip-done
