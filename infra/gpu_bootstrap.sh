#!/usr/bin/env bash
# Idempotent GPU-box setup. infra/set-gpu copies this to every new rental and runs it; safe to re-run.
set -euo pipefail
chmod 600 /root/.env
touch /root/.no_auto_tmux                      # vast: stop wrapping SSH sessions in tmux
mkdir -p /workspace/runs /workspace/hf_cache   # logs + model cache on the big disk

cat > /root/gpu_env.sh <<'EOF'
set -a; . /root/.env; set +a
export HF_HOME=/workspace/hf_cache
EOF

cat > /root/run_job.sh <<'EOF'
#!/usr/bin/env bash
# Usage: run_job.sh JOB DIR CMD
# Runs CMD in DIR inside a detached tmux session named JOB.
# Log: /workspace/runs/JOB.log; its last line is "EXIT <code> <time>" once CMD finishes.
set -euo pipefail
job="$1"; dir="$2"; cmd="$3"
log="/workspace/runs/$job.log"
if tmux has-session -t "=$job" 2>/dev/null || [ -e "$log" ]; then
  echo "job '$job' already exists (tmux session or $log); pick a new name" >&2; exit 1
fi
tmux new-session -d -s "$job" bash -c '
  source /root/gpu_env.sh; cd "$1"; export JOB="$2"
  echo "START $(date -Is) $3" > "$4"
  bash -c "$3" >> "$4" 2>&1; code=$?
  echo "EXIT $code $(date -Is)" >> "$4"
' _ "$dir" "$job" "$cmd" "$log"
echo "started $job in $dir; log: $log"
EOF
chmod +x /root/run_job.sh

if ! command -v tmux >/dev/null || ! command -v rsync >/dev/null; then
  apt-get update -qq && apt-get install -y -qq tmux rsync
fi
# The driver only: the repo never uses the system python or torch (its torch lives in the uv venv, and
# infra/setup_box.sh runs a CUDA kernel there), so a plain CUDA image without torch is fine.
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/ready: /' \
  || { echo "!! nvidia-smi failed: no GPU driver on this box?" >&2; exit 1; }
