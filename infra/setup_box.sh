#!/usr/bin/env bash
# Bootstrap a fresh GPU box (one H200, or a cheap CUDA-13 card for `make dryrun`). Idempotent; re-run after restarts.
#   git clone <repo> && cd curve-or-line && bash infra/setup_box.sh     (make day1 / make dryrun call it)
# Clone onto the big disk (RunPod: /workspace, the volume that survives a stop) so the two venvs (~20 GB) do not fill
# a small container disk.
# Env knobs (HF_HOME and UV_CACHE_DIR also from .env): PERSIST (cache root; auto-detected), SESSION (the download list in configs/prefetch.txt that the disk
# check sizes for, default session1), MODELS (keys to download now, default the 0.8B: the lanes runner downloads the
# rest of the session in the background while jobs run; `make prefetch SESSION=session1` downloads it all now),
# VLLM=0 (skip the vLLM venv), MIN_FREE_GB (disk check; default the session's weights + 30 GB of venvs and caches +
# a quarter for results, at least 10 GB).
set -euo pipefail

die() { echo "!! $*" >&2; exit 1; }
warn() { echo "!! $*" >&2; }

# Fresh images may lack these (RunPod/Vast run as root); every run goes through tmux (scripts/run.sh), make runs the
# vLLM install and the box targets, and build-essential's C compiler builds Triton's kernel launchers (fla, below).
need=()
for tool in tmux git curl make; do command -v "$tool" >/dev/null || need+=("$tool"); done
{ command -v gcc && command -v g++; } >/dev/null || need+=(build-essential)
if [ "${#need[@]}" -gt 0 ]; then
  echo ">> installing ${need[*]}"
  sudo_=""; [ "$(id -u)" -eq 0 ] || sudo_="sudo"
  $sudo_ apt-get update -qq && $sudo_ env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${need[@]}" \
    || die "could not install ${need[*]}"
fi

# Big disk for caches: a mounted volume if present, else the provider's scratch disk, else $HOME.
pick_persist() {
  for d in /workspace /ephemeral; do
    [ -d "$d" ] && [ -w "$d" ] && { echo "$d"; return; }
  done
  echo "$HOME"
}
# Cache locations already in .env count as set (the shell's own win), so a re-run never moves them back to defaults.
if [ -f .env ]; then
  for key in HF_HOME UV_CACHE_DIR; do
    val=$(sed -n "s/^$key=//p" .env | tail -1)
    if [ -z "${!key:-}" ] && [ -n "$val" ]; then export "$key=$val"; fi
  done
fi
PERSIST="${PERSIST:-$(pick_persist)}"
export HF_HOME="${HF_HOME:-$PERSIST/hf}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PERSIST/uv-cache}"
SESSION="${SESSION:-session1}"
MODELS="${MODELS:-qwen3.5-0.8b}"
mkdir -p "$HF_HOME" "$UV_CACHE_DIR"
echo ">> caches under $PERSIST ($(df -h "$PERSIST" | awk 'NR==2 {print $4}') free)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || die "nvidia-smi failed: no GPU driver?"
echo ">> $(nproc) CPUs, $(free -g | awk '/^Mem:/ {print $2}') GB RAM (CPU stages run beside the GPU jobs)"

# torch 2.15 (cu132, main env) and vLLM 0.34 (torch 2.14, cu130) ship CUDA 13 only: the driver must be R580 or newer.
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
[ "${driver%%.*}" -ge 580 ] 2>/dev/null \
  || die "NVIDIA driver $driver < 580: torch 2.15 / vLLM 0.34 need CUDA 13. Rent a host with CUDA >= 13.0 (RunPod: a CUDA 13 template; Vast: CUDA filter >= 13.0)"

# Disk: every model of SESSION at once (configs/prefetch.txt), plus venvs, caches and results. Snapshots already in
# $HF_HOME count as available, so a re-run passes.
session_gb=$(awk -v s="$SESSION" '{sub(/#.*/, "")} NF >= 4 {for (i = 4; i <= NF; i++) if ($i == s) t += $2}
  END {printf "%.0f", t}' configs/prefetch.txt)
[ "${session_gb:-0}" -gt 0 ] || die "no session $SESSION in configs/prefetch.txt"
min_free_gb="${MIN_FREE_GB:-$(awk -v g="$session_gb" 'BEGIN {m = g / 4; if (m < 10) m = 10; printf "%.0f", g + 30 + m}')}"
free_gb=$(df -P -BG "$PERSIST" | awk 'NR==2 {gsub("G", "", $4); print $4}')
cached_gb=$(du -s -BG "$HF_HOME" 2>/dev/null | awk '{gsub("G", "", $1); print $1}')
echo ">> session $SESSION: ${session_gb} GB of weights; disk check ${min_free_gb} GB"
if [ $((free_gb + ${cached_gb:-0})) -lt "$min_free_gb" ]; then
  echo "!! Session $SESSION (configs/prefetch.txt, GB on disk):" >&2
  awk -v s="$SESSION" '{sub(/#.*/, "")} NF >= 4 {for (i = 4; i <= NF; i++) if ($i == s) printf "     %-20s %6.1f\n", $1, $2}' \
    configs/prefetch.txt >&2
  die "$PERSIST has ${free_gb} GB free (+${cached_gb:-0} GB already cached) < ${min_free_gb} GB (MIN_FREE_GB overrides)"
fi

# Repo and caches on different filesystems: uv cannot hardlink from its cache and copies instead (say so explicitly).
repo_fs=$(df -P "$PWD" | awk 'NR==2 {print $6}')
persist_fs=$(df -P "$PERSIST" | awk 'NR==2 {print $6}')
if [ "$repo_fs" != "$persist_fs" ]; then
  export UV_LINK_MODE=copy
  warn "repo is on $repo_fs, caches on $persist_fs: the venvs (~20 GB) go on $repo_fs (UV_LINK_MODE=copy set)." \
    "On RunPod clone into /workspace so they survive a stop."
fi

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
${UV_LINK_MODE:+export UV_LINK_MODE=$UV_LINK_MODE}
export PATH="\$HOME/.local/bin:\$PATH"
# <<< setup_box <<<
RC

uv sync --locked

# .env: scripts/run.sh sources it and the Makefile includes it (non-interactive shells skip ~/.bashrc). Never commit
# it. Plain KEY=value lines, no quotes (make reads quotes literally).
if [ ! -f .env ]; then
  printf '%s\n' '# HF_TOKEN avoids 429s on large downloads and is needed for the gated google/gemma-2-9b:' \
    '#   https://huggingface.co/settings/tokens (read access; accept the Gemma 2 licence on its model page)' \
    'HF_TOKEN=' > .env
  echo ">> wrote .env: fill in HF_TOKEN"
fi
for kv in "HF_HOME=$HF_HOME" "UV_CACHE_DIR=$UV_CACHE_DIR" ${UV_LINK_MODE:+"UV_LINK_MODE=$UV_LINK_MODE"}; do
  key=${kv%%=*}
  if grep -q "^$key=" .env; then sed -i "s|^$key=.*|$kv|" .env; else echo "$kv" >> .env; fi
done
set -a; source .env; set +a
[ -n "${HF_TOKEN:-}" ] || warn "HF_TOKEN is empty in .env: gemma-2-9b downloads will fail, others may hit 429s"

# Run a real kernel: torch.cuda.is_available() can be True while kernels still fail.
echo ">> CUDA check"
uv run python - <<'PY' || die "CUDA kernels fail (driver vs torch CUDA mismatch?)"
import torch
x = torch.ones(2, device="cuda")
assert (x * 2).sum().item() == 4.0
print(f"   torch {torch.__version__} (CUDA {torch.version.cuda}) on {torch.cuda.get_device_name(0)}: ok")
PY

# Qwen3.5/3.6/3.8 linear-attention layers: run fla's gated-delta kernels once (Triton compiles them on first use, so an
# import check alone proves nothing). If fla is installed but its kernels fail, hybrid runs crash rather than fall back.
echo ">> gated-DeltaNet kernels (fla)"
uv run python - <<'PY' || die "fla gated-delta kernels fail on this GPU (flash-linear-attention vs torch/triton?)"
import torch
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

B, T, H, K = 1, 64, 4, 128
def r(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
g = -torch.rand(B, T, H, device="cuda")  # log-space decay, <= 0
beta = torch.rand(B, T, H, device="cuda", dtype=torch.bfloat16)
o, state = chunk_gated_delta_rule(r(B, T, H, K), r(B, T, H, K), r(B, T, H, K), g=g, beta=beta,
                                  output_final_state=True, use_qk_l2norm_in_kernel=True)
# keywords: fused_recurrent's 5th positional argument is gk, not beta
o1, _ = fused_recurrent_gated_delta_rule(r(B, 1, H, K), r(B, 1, H, K), r(B, 1, H, K), g=g[:, :1], beta=beta[:, :1],
                                         initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
torch.cuda.synchronize()
assert o.shape == (B, T, H, K) and o1.shape == (B, 1, H, K)
assert torch.isfinite(o.float()).all() and torch.isfinite(o1.float()).all()
print("   fla chunk + fused_recurrent gated delta rule: ok")
PY
# causal-conv1d: skip. No wheel exists for torch 2.15 and a source build needs nvcc 13.x. Without it transformers runs
# the short conv in torch and prints a one-time "falling back to its reference PyTorch implementation" warning:
# grep the exp00 logs for 'falling back' (expected for causal_conv1d only, never for fla's gated delta rule).
echo "   causal_conv1d: skipped on purpose (torch fallback; one 'falling back' warning per run is expected)"

# vLLM lives in its own venv (it pins its own torch) and talks to this env through JSONL files only.
if [ "${VLLM:-1}" != "0" ]; then
  echo ">> vLLM venv (.venv-vllm)"
  make install-vllm
fi

for m in $MODELS; do
  echo ">> prefetch $m"
  uv run python scripts/prefetch.py "$m"
done

touch ~/.tmux.conf
grep -q '^set -g mouse on' ~/.tmux.conf || printf '%s\n' 'set -g mouse on' 'set -g history-limit 50000' >> ~/.tmux.conf
tmux source-file ~/.tmux.conf 2>/dev/null || true
echo ">> next: make test-model, then make lanes PLAN=configs/plans/<plan>.yaml (make day1 / make dryrun do this)"
echo "   (in a new shell, 'source ~/.bashrc' first)"
