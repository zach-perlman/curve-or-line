#!/usr/bin/env bash
# Bootstrap a fresh GPU box (one H200). Idempotent; re-run after restarts.
#   git clone <repo> && cd curve-or-line && bash infra/setup_box.sh
# Env knobs: PERSIST (cache root; auto-detected), MODELS (keys to prefetch, default the CPU proxy and the primary),
# VLLM=0 (skip the vLLM venv).
set -euo pipefail

die() { echo "!! $*" >&2; exit 1; }
warn() { echo "!! $*" >&2; }

# Big disk for caches: a mounted volume if present, else the provider's scratch disk, else $HOME.
pick_persist() {
  for d in /workspace /ephemeral; do
    [ -d "$d" ] && [ -w "$d" ] && { echo "$d"; return; }
  done
  echo "$HOME"
}
PERSIST="${PERSIST:-$(pick_persist)}"
export HF_HOME="${HF_HOME:-$PERSIST/hf}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PERSIST/uv-cache}"
MODELS="${MODELS:-qwen3.5-0.8b qwen3.6-27b}"
mkdir -p "$HF_HOME" "$UV_CACHE_DIR"
echo ">> caches under $PERSIST ($(df -h "$PERSIST" | awk 'NR==2 {print $4}') free)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || die "nvidia-smi failed: no GPU driver?"

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

# Persist the cache locations for new shells; the marked block is rewritten so PERSIST changes stick.
sed -i '/# >>> setup_box >>>/,/# <<< setup_box <<</d' ~/.bashrc 2>/dev/null || true
cat >> ~/.bashrc <<RC
# >>> setup_box >>>
export HF_HOME=$HF_HOME
export UV_CACHE_DIR=$UV_CACHE_DIR
export PATH="\$HOME/.local/bin:\$PATH"
# <<< setup_box <<<
RC

uv sync --locked

# .env: scripts/run.sh sources it (non-interactive shells skip ~/.bashrc). Never commit it.
if [ ! -f .env ]; then
  printf '%s\n' '# HF_TOKEN avoids 429s on large downloads and is needed for the gated Gemma repos:' \
    '#   https://huggingface.co/settings/tokens (read access; accept the Gemma licences on their model pages)' \
    'HF_TOKEN=' > .env
  echo ">> wrote .env: fill in HF_TOKEN"
fi
for kv in "HF_HOME=$HF_HOME" "UV_CACHE_DIR=$UV_CACHE_DIR"; do
  key=${kv%%=*}
  if grep -q "^$key=" .env; then sed -i "s|^$key=.*|$kv|" .env; else echo "$kv" >> .env; fi
done
set -a; source .env; set +a
[ -n "${HF_TOKEN:-}" ] || warn "HF_TOKEN is empty in .env: Gemma downloads will fail, others may hit 429s"

# Run a real kernel: torch.cuda.is_available() can be True while kernels still fail.
echo ">> CUDA check"
uv run python - <<'PY' || die "CUDA kernels fail (driver vs torch CUDA mismatch?)"
import torch
x = torch.ones(2, device="cuda")
assert (x * 2).sum().item() == 4.0
print(f"   torch {torch.__version__} (CUDA {torch.version.cuda}) on {torch.cuda.get_device_name(0)}: ok")
PY

# Qwen3.5/3.6/3.8 linear-attention layers: without these kernels transformers silently falls back to slow torch code.
echo ">> gated-DeltaNet kernels"
uv run python - <<'PY' || true
import importlib
for name, hint in [
    ("fla", "flash-linear-attention is a project dependency: re-run `uv sync --locked`"),
    ("causal_conv1d", "optional (needs nvcc): `uv pip install --no-build-isolation causal-conv1d`; `uv sync` removes "
                      "it again, `uv run` keeps it. Without it the conv runs on the slower torch path"),
]:
    try:
        importlib.import_module(name)
        print(f"   {name}: ok")
    except Exception as e:  # any import failure means the slow path
        print(f"!! {name} missing ({type(e).__name__}): {hint}")
PY

# vLLM lives in its own venv (it pins its own torch) and talks to this env through JSONL files only.
if [ "${VLLM:-1}" != "0" ]; then
  echo ">> vLLM venv (.venv-vllm)"
  make install-vllm
fi

for m in $MODELS; do
  echo ">> prefetch $m"
  uv run python scripts/prefetch.py "$m"
done

command -v tmux >/dev/null || die "tmux missing: apt-get install -y tmux (runs go through scripts/run.sh)"
touch ~/.tmux.conf
grep -q '^set -g mouse on' ~/.tmux.conf || printf '%s\n' 'set -g mouse on' 'set -g history-limit 50000' >> ~/.tmux.conf
tmux source-file ~/.tmux.conf 2>/dev/null || true
echo ">> next: make check && make test-model   (open a new shell or 'source ~/.bashrc' first)"
