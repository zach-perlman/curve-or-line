#!/usr/bin/env bash
# Run one job in its own detached tmux session; output is tee'd to log/<session>.log.
#   bash scripts/run.sh jobs/exp03_budget_gate/budget_gate_qwen36.yaml [--smoke]     (or: make run JOB=...)
#   tmux attach -t <session>     (Ctrl-b d to detach; the run keeps going)
#   tail -f log/<session>.log    (same output, survives the session)
set -euo pipefail

[ $# -ge 1 ] || { echo "usage: $0 <jobs/<exp>/<id>.yaml> [--smoke]" >&2; exit 2; }
command -v tmux >/dev/null || { echo "tmux not installed (apt-get install -y tmux)" >&2; exit 1; }
[ -f "$1" ] || { echo "no job spec $1" >&2; exit 2; }

id=$(basename "$1" .yaml)
session="${id//[.:]/-}-$(date +%Y%m%d-%H%M%S)"   # tmux names cannot hold '.' or ':'
mkdir -p log
log="log/${session}.log"

# .env carries HF_TOKEN, HF_HOME etc.: export it before Python starts (huggingface_hub reads it on import); the tmux
# shell is non-interactive, so ~/.bashrc does not provide it.
cmd='export PATH="$HOME/.local/bin:$PATH"; set -a; [ -f .env ] && . ./.env; set +a; '
cmd+="uv run python -m curveline.run $(printf '%q ' "$@") 2>&1 | tee -a $(printf '%q' "$log")"
cmd+="; echo \"[exit \${PIPESTATUS[0]}] \$(date '+%F %T')\" | tee -a $(printf '%q' "$log")"
# Keep the pane open after the run so its last output can still be read on attach.
tmux new-session -d -s "$session" -c "$PWD" bash -c "$cmd; exec bash"

echo "session: $session"
echo "  attach: tmux attach -t $session"
echo "  log:    tail -f $log"
