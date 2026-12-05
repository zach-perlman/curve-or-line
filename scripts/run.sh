#!/usr/bin/env bash
# Run one job, or a lanes plan, in its own detached tmux session; output is tee'd to log/<session>.log.
#   bash scripts/run.sh jobs/<exp>/<id>.yaml [--smoke]            (or: make run JOB=...)
#   bash scripts/run.sh --plan configs/plans/day1.yaml [args]      (or: make lanes PLAN=... ARGS=...; args go to
#                                                                   python -m curveline.lanes)
#   tmux attach -t <session>     (Ctrl-b d to detach; the run keeps going)
#   tail -f log/<session>.log    (same output, survives the session)
set -euo pipefail

usage() { echo "usage: $0 <jobs/<exp>/<id>.yaml> [--smoke] | --plan <configs/plans/<name>.yaml> [args]" >&2; exit 2; }
[ $# -ge 1 ] || usage
command -v tmux >/dev/null || { echo "tmux not installed (apt-get install -y tmux)" >&2; exit 1; }

if [ "$1" = "--plan" ]; then
  [ $# -ge 2 ] && [ -f "$2" ] || { echo "no plan ${2:-}" >&2; usage; }
  id="lanes-$(basename "$2" .yaml)"
  py=(-m curveline.lanes "${@:2}")
else
  [ -f "$1" ] || { echo "no job spec $1" >&2; exit 2; }
  id=$(basename "$1" .yaml)
  py=(-m curveline.run "$@")
fi

session="${id//[.:]/-}-$(date +%Y%m%d-%H%M%S)"   # tmux names cannot hold '.' or ':'
mkdir -p log
log="log/${session}.log"

# .env carries HF_TOKEN, HF_HOME etc.: export it before Python starts (huggingface_hub reads it on import); the tmux
# shell is non-interactive, so ~/.bashrc does not provide it.
cmd='export PATH="$HOME/.local/bin:$PATH"; set -a; [ -f .env ] && . ./.env; set +a; '
cmd+="uv run python $(printf '%q ' "${py[@]}") 2>&1 | tee -a $(printf '%q' "$log")"
cmd+="; echo \"[exit \${PIPESTATUS[0]}] \$(date '+%F %T')\" | tee -a $(printf '%q' "$log")"
# Keep the pane open after the run so its last output can still be read on attach.
tmux new-session -d -s "$session" -c "$PWD" bash -c "$cmd; exec bash"

echo "session: $session"
echo "  attach: tmux attach -t $session"
echo "  log:    tail -f $log"
