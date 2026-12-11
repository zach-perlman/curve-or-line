#!/usr/bin/env bash
# Drive a rented Vast.ai GPU box from the VPS (run from the VPS checkout; the box is the `gpu` ssh alias that
# infra/set-gpu HOST PORT writes, after which /root/run_job.sh exists on the box).
#   bash scripts/box.sh setup [SESSION]        clone the repo to /workspace/curve-or-line (if absent; this branch as a
#                                              git bundle when origin is not a URL or the box cannot clone it), write
#                                              its .env (HF_TOKEN and WANDB_API_KEY from ~/.env only, surrounding
#                                              quotes stripped, and WANDB_MODE=offline), run infra/setup_box.sh
#   bash scripts/box.sh sync                   fast-forward the box checkout to this checkout's branch (refuses a
#                                              dirty box tree; re-ships the bundle for a box cloned from one, ships one
#                                              when origin lacks this commit; fails unless the box ends at this commit)
#   bash scripts/box.sh lanes <plan.yaml...> [-- lanes args]   the lanes runner in the foreground of
#                                              /root/run_job.sh: its log ends "EXIT <code> <time>" when the plan ends
#                                              (lanes and kernel start refuse unless the box is at this commit)
#   bash scripts/box.sh run <what> "<cmd>"     a one-off command in BOX_DIR as job col-<what>-<MMDD-HHMM> (e.g.
#                                              run testmodel "make test-model"), .env loaded
#   bash scripts/box.sh kernel start NAME [--local-only] [--question TEXT] | exec NAME [FILE|-] [--prediction TEXT]
#                                              [--timeout SEC] [--show-output] | card NAME FILE | rerun NAME |
#                                              stop NAME | status [NAME] | list    explore kernels (scripts/kernel.py;
#                                              a local-only kernel's exec prints no output without --show-output)
#   bash scripts/box.sh status <job>           tail of /workspace/runs/<job>.log, and whether it still runs
#   bash scripts/box.sh pull                   results/ runs/ log/ cache/check_cache_*.json from the box, never a
#                                              directory with LOCAL_ONLY.txt nor completion files of refusal runs
#                                              (their numbers come from the <run dir>.numbers/ beside them); then
#                                              wandb sync of the pulled offline W&B runs (the box runs W&B offline)
#   bash scripts/box.sh predestroy             before destroying the box: every run pulled (summary.json sizes
#                                              match), every LOCAL_ONLY run's numbers pulled, nothing left to pull,
#                                              no explore kernel live, no job running; prints OK / NOT OK per check,
#                                              exits 1 on any NOT OK
#   bash scripts/box.sh restore                the same files back onto a fresh box (after setup)
#   bash scripts/box.sh pins                   the box's configs/revisions.json (written by `make pin` there) into
#                                              this checkout, then shows the diff; you commit it
# Env: BOX (ssh host, default gpu), BOX_DIR (default /workspace/curve-or-line), LINES (status tail, default 40);
# BOX_RUN_JOB and BOX_RUNS (default /root/run_job.sh, /workspace/runs: what infra/gpu_bootstrap.sh installs);
# CLONE_TIMEOUT (s, default 120) for the box's clone of origin; KERNEL_WAIT (s, default 300) for a kernel to start;
# WANDB_BIN (the wandb CLI for pull's sync; default this checkout's .venv/bin/wandb, else wandb on PATH).
# Use scripts/box.sh, not a generic rsync-based GPU script: those strip .git and delete the box's results.
set -euo pipefail

BOX="${BOX:-gpu}"
BOX_DIR="${BOX_DIR:-/workspace/curve-or-line}"
BOX_RUN_JOB="${BOX_RUN_JOB:-/root/run_job.sh}"
BOX_RUNS="${BOX_RUNS:-/workspace/runs}"
BOX_BUNDLE="${BOX_DIR}.bundle"  # the box clone's origin when this checkout's origin is not a network URL
REPO="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
SECRETS_RE='^(HF_TOKEN|WANDB_API_KEY)='
ENV_RE='^(HF_TOKEN|WANDB_API_KEY|WANDB_MODE)='  # the box .env lines setup writes (the rest of the file is kept)
FILT=""
trap '[ -z "$FILT" ] || rm -f "$FILT"' EXIT

die() { echo "!! $*" >&2; exit 1; }
say() { echo ">> $*"; }
q() { printf '%q' "$1"; }
on_box() { ssh "$BOX" "$@"; }
usage() { awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}" >&2; exit 2; }
# Every command run in BOX_DIR gets uv on PATH and the box .env (HF_HOME, HF_TOKEN, ...) exported, and W&B offline:
# runs log to <run dir>/wandb/ on the box, and pull syncs them from the VPS.
BOX_ENV='export PATH="$HOME/.local/bin:$PATH"; set -a; [ -f .env ] && . ./.env; set +a; export WANDB_MODE=offline; '

need_bootstrap() {
  on_box test -x "$(q "$BOX_RUN_JOB")" || die "$BOX has no $BOX_RUN_JOB: run bash infra/set-gpu HOST PORT first"
}

branch() {
  local b
  b=$(git -C "$REPO" symbolic-ref --short -q HEAD) || die "$REPO is on a detached HEAD: check out a branch"
  echo "$b"
}

network_origin() {  # this checkout's origin if the box can reach it (a URL or user@host:path), else nothing
  local url
  url=$(git -C "$REPO" remote get-url origin 2>/dev/null || true)
  if [[ "$url" =~ ^(https?|ssh|git):// || "$url" =~ ^[^/]+@[^:/]+: ]]; then echo "$url"; fi
}

warn_dirty_vps() {
  if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
    echo "!! $REPO has uncommitted changes: only commits reach the box" >&2
  fi
}

ship_bundle() {  # this checkout's branch as a git bundle at $BOX_BUNDLE
  local b tmp
  b=$(branch)
  tmp=$(mktemp --suffix=.bundle)
  git -C "$REPO" bundle create -q "$tmp" "$b"
  scp -q "$tmp" "$BOX:$BOX_BUNDLE"
  rm -f "$tmp"
}

job_name() {  # col-<what>-<MMDD-HHMM>; run_job.sh refuses a name it has seen
  echo "col-$1-$(date +%m%d-%H%M)"
}

start_job() {  # start_job <job> <command run in BOX_DIR>
  on_box "$(q "$BOX_RUN_JOB") $(q "$1") $(q "$BOX_DIR") $(q "$2")"
  echo "   status: bash scripts/box.sh status $1"
}

# Everything the box keeps that the VPS should hold too (results are written once and never deleted here); never an
# explore kernel's connection file (runs/explore/.kernels/: its key drives a live kernel on the box).
SYNC_FILTER='+ /results/***
- /runs/explore/.kernels/
+ /runs/***
- /log/lanes.lock
+ /log/***
+ /cache/
+ /cache/check_cache_*.json
- *'

# Rules that keep refusal completions on the box: every directory with LOCAL_ONLY.txt, and the completion files in
# every directory under results/ or runs/ whose path names refusal in any case, at any depth (exp08 writes
# completions.jsonl, *_samples.jsonl, handlabel.csv without the marker; explore runs sit one level deeper, and a run
# may nest its files further down). Printed as rsync filter rules, computed on the box at call time.
local_only_rules() {
  on_box "cd $(q "$BOX_DIR") && {
    find results runs log cache -name LOCAL_ONLY.txt -printf 'dir %h\n' 2>/dev/null || true
    find results runs -type d -ipath '*refusal*' -printf 'refusal %p\n' 2>/dev/null || true
  }" | while read -r kind path; do
    [[ "$path" =~ ^(results|runs|log|cache)/[A-Za-z0-9._/+=-]+$ && "$path" != *..* ]] \
      || die "unexpected path from the box: $(q "$path")"
    if [ "$kind" = dir ]; then
      echo "- /$path/"
    else
      for f in completions.jsonl '*_samples.jsonl' '*_requests.jsonl' 'handlabel*' 'examples.*'; do
        echo "- /$path/$f"
      done
    fi
  done
}

cmd_setup() {
  local session="${1:-session1}" origin
  need_bootstrap
  if on_box test -d "$(q "$BOX_DIR/.git")"; then
    say "$BOX:$BOX_DIR exists: not cloning (bash scripts/box.sh sync updates it)"
  else
    origin=$(network_origin)
    warn_dirty_vps
    # A private origin needs credentials the box does not have: no prompt, a time limit, then the bundle.
    if [ -n "$origin" ] && say "clone $origin -> $BOX:$BOX_DIR" \
      && on_box "GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND='ssh -o BatchMode=yes' timeout $(q "${CLONE_TIMEOUT:-120}") \
        git clone -q $(q "$origin") $(q "$BOX_DIR") && git -C $(q "$BOX_DIR") checkout -q $(q "$(branch)")"; then
      :
    else
      [ -z "$origin" ] || echo "!! the box could not clone $origin (private, or no network): falling back to a bundle" >&2
      say "shipping branch $(branch) as a bundle ($BOX_BUNDLE)"
      ship_bundle
      on_box "git clone -q -b $(q "$(branch)") $(q "$BOX_BUNDLE") $(q "$BOX_DIR")"
    fi
  fi
  # The box .env gets the two secrets it needs and nothing else from ~/.env; values go over stdin, never echoed.
  # Other lines already there (HF_HOME etc., written by setup_box.sh) are kept. Surrounding quotes come off each
  # value (KEY="v" or KEY='v' -> KEY=v): the box Makefile's `include .env` would keep them as part of the value.
  local secrets
  secrets=$(grep -E "$SECRETS_RE" "$HOME/.env" | sed -E "s/^([A-Z_]+)=([\"'])(.*)\2[[:space:]]*$/\1=\3/" || true)
  for key in HF_TOKEN WANDB_API_KEY; do
    grep -qE "^$key=." <<<"$secrets" || echo "!! $key is missing or empty in ~/.env" >&2
  done
  printf '%s\n' "$secrets" | on_box "cd $(q "$BOX_DIR") && umask 077 && \
    { grep -vE $(q "$ENV_RE") .env 2>/dev/null || true; cat; echo WANDB_MODE=offline; } > .env.new && mv .env.new .env"
  say "wrote $BOX:$BOX_DIR/.env (HF_TOKEN, WANDB_API_KEY, WANDB_MODE=offline)"
  local job
  job=$(job_name "setup")
  start_job "$job" "SESSION=$(q "$session") bash infra/setup_box.sh"
}

cmd_sync() {
  local b box_origin here src=origin
  b=$(branch)
  here=$(git -C "$REPO" rev-parse HEAD)
  on_box test -d "$(q "$BOX_DIR/.git")" || die "no checkout at $BOX:$BOX_DIR: bash scripts/box.sh setup first"
  [ -z "$(on_box "git -C $(q "$BOX_DIR") status --porcelain")" ] \
    || die "the box tree is dirty (git -C $BOX_DIR status on the box); commit or discard there first"
  warn_dirty_vps
  box_origin=$(on_box "git -C $(q "$BOX_DIR") remote get-url origin")
  if [ "$box_origin" = "$BOX_BUNDLE" ]; then
    ship_bundle  # a box cloned from a bundle: the bundle is its origin
  elif ! on_box "cd $(q "$BOX_DIR") && GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND='ssh -o BatchMode=yes' \
      timeout $(q "${CLONE_TIMEOUT:-120}") git fetch -q origin $(q "$b") && git cat-file -e $(q "$here^{commit}")" \
      2>/dev/null; then
    # origin (GitHub) lacks this checkout's commit (not pushed yet) or its branch: ship them as a bundle instead
    echo "!! origin cannot give the box ${here:0:10} on $b (not pushed yet?): shipping the branch as a bundle" >&2
    ship_bundle
    src="$BOX_BUNDLE"
  fi
  # fetch first, so a branch the box has not seen yet can be checked out (a bundle fetch sets no origin/<branch>)
  on_box "cd $(q "$BOX_DIR") && git fetch -q $(q "$src") $(q "$b") && { git rev-parse -q --verify \
    $(q "refs/heads/$b") >/dev/null && git checkout -q $(q "$b") || git checkout -q -b $(q "$b") FETCH_HEAD; } \
    && git merge -q --ff-only FETCH_HEAD"
  same_commit " after sync: the box has commits this checkout lacks (git -C $BOX_DIR log on the box), or origin could" \
    "not give it this commit (push first: git push)"
  say "$BOX:$BOX_DIR at $(on_box "git -C $(q "$BOX_DIR") log --oneline -1")"
}

same_commit() {  # same_commit [hint...]: die unless the box checkout is at this checkout's HEAD (jobs record it)
  local here there hint="${*:-: bash scripts/box.sh sync}"
  here=$(git -C "$REPO" rev-parse HEAD)
  there=$(on_box "git -C $(q "$BOX_DIR") rev-parse HEAD") || die "no checkout at $BOX:$BOX_DIR: setup first"
  [ "$here" = "$there" ] || die "the box is at ${there:0:10}, this checkout at ${here:0:10}$hint"
}

cmd_lanes() {
  local plans=() args=() p
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do plans+=("$1"); shift; done
  [ $# -gt 0 ] && shift
  args=("$@")
  [ ${#plans[@]} -gt 0 ] || usage
  for p in "${plans[@]}"; do [ -f "$REPO/$p" ] || die "no plan $p in $REPO"; done
  need_bootstrap
  same_commit
  warn_live_kernels
  local cmd="$BOX_ENV exec uv run python -m curveline.lanes"
  for p in "${plans[@]}" ${args[@]+"${args[@]}"}; do cmd+=" $(q "$p")"; done
  local names=()
  for p in "${plans[@]}"; do names+=("$(basename "$p" .yaml | tr -c 'A-Za-z0-9_\n-' -)"); done
  start_job "$(job_name "lanes-$(IFS=+; echo "${names[*]}")")" "$cmd"
}

warn_live_kernels() {  # an explore kernel's model holds GPU memory the plan's jobs may need
  local live
  live=$(on_box "tmux ls -F '#{session_name}' 2>/dev/null | grep '^col-kernel-'" || true)
  [ -z "$live" ] || echo "!! explore kernel(s) live on the box: $(echo $live). Its model holds GPU memory, and the" \
    "lanes runner fails a GPU job that finds no room for stall_min (30 min): free the model in a cell" \
    "(explore.free()) or bash scripts/box.sh kernel stop NAME first" >&2
}

cmd_run() {
  [ $# -eq 2 ] || usage
  [[ "$1" =~ ^[A-Za-z0-9_-]+$ ]] || die "the job's <what> is letters, digits, '_', '-', got $(q "$1")"
  need_bootstrap
  on_box test -d "$(q "$BOX_DIR/.git")" || die "no checkout at $BOX:$BOX_DIR: bash scripts/box.sh setup first"
  start_job "$(job_name "$1")" "$BOX_ENV $2"
}

kernel_py() {  # the box command running scripts/kernel.py <args> in BOX_DIR with the box venv
  local cmd="cd $(q "$BOX_DIR") && $BOX_ENV exec uv run python scripts/kernel.py" a
  for a in "$@"; do cmd+=" $(q "$a")"; done
  echo "$cmd"
}

cmd_kernel() {
  [ $# -ge 1 ] || usage
  local sub="$1" name="${2:-}"
  shift
  [ -z "$name" ] || [[ "$name" =~ ^[A-Za-z0-9_.-]+$ ]] || die "a kernel name is letters, digits, '_', '.', '-'"
  case "$sub" in
    start)
      [ $# -ge 1 ] || usage
      shift
      local session="col-kernel-$name" log="runs/explore/.kernels/$name.log" t0 out
      same_commit  # the kernel's manifest and notebook record the box's commit: it must be this checkout's
      on_box "tmux has-session -t $(q "=$session")" 2>/dev/null && die "$session already runs on $BOX"
      on_box "cd $(q "$BOX_DIR") && mkdir -p runs/explore/.kernels && tmux new-session -d -s $(q "$session") \
        $(q "$(kernel_py start "$name" --foreground "$@") >> $(q "$log") 2>&1")"
      t0=$(date +%s)
      while out=$(on_box "$(kernel_py status "$name")" 2>/dev/null || true); ! grep -q '^live: True' <<<"$out"; do
        if ! on_box "tmux has-session -t $(q "=$session")" 2>/dev/null; then
          on_box "tail -n 20 $(q "$BOX_DIR/$log")" >&2 || true
          die "kernel $name did not start (log above: $BOX:$BOX_DIR/$log)"
        fi
        [ $(($(date +%s) - t0)) -lt "${KERNEL_WAIT:-300}" ] || die "kernel $name not live after ${KERNEL_WAIT:-300}s"
        sleep 2
      done
      on_box "$(kernel_py status "$name")"
      say "kernel $name runs in tmux session $session on $BOX (log $BOX_DIR/$log)"
      ;;
    exec)
      [ $# -ge 1 ] || usage
      shift
      local file=- args=()
      if [ $# -gt 0 ] && [[ "$1" != --* ]]; then file="$1"; shift; fi
      args=("$@")
      if [ "$file" = - ]; then
        on_box "$(kernel_py exec "$name" ${args[@]+"${args[@]}"})"
      else
        [ -f "$file" ] || die "no file $file"
        on_box "$(kernel_py exec "$name" ${args[@]+"${args[@]}"})" < "$file"
      fi
      ;;
    card)
      [ $# -eq 2 ] || usage
      [ -f "$2" ] || die "no file $2"
      on_box "$(kernel_py card "$name")" < "$2"
      ;;
    rerun)  # model load plus every cell: a job of its own, not the foreground of ssh
      [ $# -eq 1 ] || usage
      need_bootstrap
      start_job "$(job_name "kernel-rerun-$name")" "$BOX_ENV exec uv run python scripts/kernel.py rerun $(q "$name")"
      ;;
    stop)
      [ $# -eq 1 ] || usage
      on_box "$(kernel_py stop "$name")"
      on_box "tmux kill-session -t $(q "=col-kernel-$name")" 2>/dev/null || true
      ;;
    status)
      if [ -n "$name" ]; then on_box "$(kernel_py status "$name")"; else on_box "$(kernel_py list)"; fi
      ;;
    list) on_box "$(kernel_py list)" ;;
    *) usage ;;
  esac
}

cmd_status() {
  [ $# -eq 1 ] || usage
  local log="$BOX_RUNS/$1.log"
  on_box "tail -n $(q "${LINES:-40}") $(q "$log")" || die "no log $log on $BOX"
  if on_box "tmux has-session -t $(q "=$1")" 2>/dev/null && ! on_box "tail -n 1 $(q "$log") | grep -q '^EXIT '"; then
    say "$1: running"
  else
    say "$1: finished ($(on_box "grep '^EXIT ' $(q "$log") | tail -n 1"))"
  fi
}

cmd_pull() {
  FILT=$(mktemp)
  local_only_rules > "$FILT"  # set -e: no pull at all if the box cannot list them
  say "pull $BOX:$BOX_DIR -> $REPO ($(wc -l < "$FILT") local-only rules)"
  printf '%s\n' "$SYNC_FILTER" >> "$FILT"
  rsync -a --prune-empty-dirs --filter="merge $FILT" "$BOX:$BOX_DIR/" "$REPO/"
  # A LOCAL_ONLY marker or refusal run that appeared while rsync ran: remove what slipped through.
  local rule path
  while read -r _ rule; do
    path="$REPO$rule"
    # shellcheck disable=SC2086 # the rule's glob (e.g. *_samples.jsonl) is meant to expand
    for f in ${path%/}; do
      if [ -e "$f" ]; then
        rm -rf -- "$f"
        echo "!! removed $f: local only (appeared on the box during the pull)" >&2
      fi
    done
  done < <(local_only_rules)
  wandb_sync
  say "done; Vast keeps nothing after the box is destroyed: pull after every session (predestroy before destroying)"
}

wandb_key() {  # WANDB_API_KEY from the environment or ~/.env (never printed)
  local key="${WANDB_API_KEY:-}"
  [ -n "$key" ] || key=$(sed -n 's/^WANDB_API_KEY=//p' "$HOME/.env" 2>/dev/null | tail -n 1)
  key="${key%\"}"; key="${key#\"}"; key="${key%\'}"; key="${key#\'}"
  printf '%s' "$key"
}

wandb_sync() {  # sync the pulled offline W&B runs not synced yet; skipped, with a message, without the CLI or a key
  local dirs=() d bin key code=0
  while IFS= read -r d; do
    compgen -G "$d/*.wandb.synced" >/dev/null || dirs+=("$d")
  done < <(find "$REPO/results" "$REPO/runs" -type d -name 'offline-run-*' -path '*/wandb/*' 2>/dev/null | sort)
  [ ${#dirs[@]} -gt 0 ] || return 0
  bin="${WANDB_BIN:-}"
  if [ -z "$bin" ]; then
    if [ -x "$REPO/.venv/bin/wandb" ]; then bin="$REPO/.venv/bin/wandb"; else bin=$(command -v wandb || true); fi
  fi
  if [ -z "$bin" ] || [ ! -x "$bin" ]; then
    echo "!! W&B: ${#dirs[@]} offline run(s) not synced: no wandb CLI (uv sync here, or WANDB_BIN=...); pull again" >&2
    return 0
  fi
  key=$(wandb_key)
  if [ -z "$key" ]; then
    echo "!! W&B: ${#dirs[@]} offline run(s) not synced: no WANDB_API_KEY in the environment or ~/.env" >&2
    return 0
  fi
  say "W&B: syncing ${#dirs[@]} offline run(s)"
  # The key goes to wandb through its environment only; its output is filtered so the key could never be echoed.
  WANDB_API_KEY="$key" "$bin" sync "${dirs[@]}" 2>&1 \
    | K="$key" awk '{ while (ENVIRON["K"] != "" && (i = index($0, ENVIRON["K"])) > 0)
                        $0 = substr($0, 1, i - 1) "<WANDB_API_KEY>" substr($0, i + length(ENVIRON["K"])); print }' \
    || code=$?
  [ "$code" -eq 0 ] || echo "!! W&B: wandb sync failed (exit $code); bash scripts/box.sh pull retries the unsynced runs" >&2
}

# What predestroy checks, listed on the box (one line each): run dirs (local only?, done.json?, summary.json size),
# every file of the <run dir>.numbers/ dirs with its size, live explore kernels and running jobs.
INVENTORY='
{ find results -mindepth 3 -maxdepth 3 -name manifest.json; find runs -mindepth 3 -maxdepth 4 -name manifest.json \
    -not -path "*/.kernels/*"; } 2>/dev/null | sort | while read -r m; do
  d=${m%/manifest.json}
  case "$d" in *.numbers|*/rerun) continue ;; esac
  s=-; [ -f "$d/summary.json" ] && s=$(stat -c %s "$d/summary.json")
  echo "run $([ -f "$d/LOCAL_ONLY.txt" ] && echo 1 || echo 0) $([ -f "$d/done.json" ] && echo 1 || echo 0) $s $d"
done
find results runs -type f -path "*.numbers/*" -printf "%s %p\n" 2>/dev/null | while read -r s p; do
  d=${p%%.numbers/*}  # under a LOCAL_ONLY dir (a kernel rerun: RUN_DIR.numbers) it stays on the box: not checked
  while d=$(dirname "$d"); [ "$d" != . ] && [ ! -f "$d/LOCAL_ONLY.txt" ]; do :; done
  [ "$d" != . ] || echo "num $s $p"
done
alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null; }
pid_of() { sed -n "s/.*\"pid\": *\([0-9][0-9]*\).*/\1/p" "$1" | head -n 1; }
for f in runs/explore/.kernels/*.state.json; do
  [ -f "$f" ] || continue
  p=$(pid_of "$f")
  alive "$p" && tr "\0" " " < "/proc/$p/cmdline" 2>/dev/null | grep -q ipykernel && echo "kernel $(basename "$f" .state.json)"
done
tmux ls -F "#{session_name}" 2>/dev/null | while read -r t; do
  case "$t" in col-kernel-*) echo "kernel $t"; continue ;; esac
  if [ -f "$BOX_RUNS/$t.log" ]; then tail -n 1 "$BOX_RUNS/$t.log" | grep -q "^EXIT " || echo "job $t"
  elif [ -f "log/$t.log" ]; then tail -n 1 "log/$t.log" | grep -q "^\[exit " || echo "job $t"
  elif [ "${t#col-}" != "$t" ]; then echo "job $t"; fi
done
[ -f log/lanes.lock ] && alive "$(pid_of log/lanes.lock)" && echo "job lanes-runner(log/lanes.lock)"
# Every job process group the lock names (lanes.check_lock): a runner killed by SIGKILL leaves its jobs running.
group_alive() { [ "$1" -gt 1 ] && { e=$(kill -0 -- "-$1" 2>&1) || case "$e" in *ermitted*) ;; *) false ;; esac; }; }
[ -f log/lanes.lock ] && tr "\n" " " < log/lanes.lock | sed -n "s/.*\"jobs\": *{\([^}]*\)}.*/\1/p" \
  | { grep -oE "\"[^\"]+\": *[0-9]+" || true; } | sed "s/\"\([^\"]*\)\": *\([0-9]*\)/\1 \2/" | while read -r j g; do
  group_alive "$g" && echo "job lanes-job:$j(pgid-$g)"
done
true
'

cmd_predestroy() {
  on_box test -d "$(q "$BOX_DIR/.git")" || die "no checkout at $BOX:$BOX_DIR"
  local inv kind a b c path here bad=0 runs=0 locals=0 nfiles=0 listing pending
  local -A numfiles=() numdirs=()
  inv=$(on_box "cd $(q "$BOX_DIR") && BOX_RUNS=$(q "$BOX_RUNS") bash -s" <<<"$INVENTORY")
  notok() { echo "NOT OK  $*"; bad=1; }
  say "predestroy: what destroying $BOX would lose ($BOX:$BOX_DIR vs $REPO)"
  while read -r kind a b c; do  # numbers files first: the run lines check against them
    [ "$kind" = num ] || continue
    [[ "$b" =~ ^(results|runs)/[A-Za-z0-9._/+=-]+$ && "$b" != *..* ]] || die "unexpected path from the box: $(q "$b")"
    numfiles["$b"]=$a
    numdirs["${b%%.numbers/*}"]=1
  done <<<"$inv"
  while read -r kind a b c path; do
    [ "$kind" = run ] || continue
    [[ "$path" =~ ^(results|runs)/[A-Za-z0-9._/+=-]+$ && "$path" != *..* ]] || die "unexpected path from the box: $(q "$path")"
    runs=$((runs + 1))
    if [ "$a" = 1 ]; then  # local only: never pulled; its numbers dir must be there and pulled
      locals=$((locals + 1))
      [ -n "${numdirs[$path]:-}" ] || notok "$path: local only and no $(basename "$path").numbers/ beside it on the box" \
        "(a run from before review 6, or one that failed early): its numbers go with the box"
    elif [ ! -d "$REPO/$path" ]; then
      notok "$path: not on the VPS (bash scripts/box.sh pull)"
    else
      here=-; [ -f "$REPO/$path/summary.json" ] && here=$(stat -c %s "$REPO/$path/summary.json")
      [ "$here" = "$c" ] || notok "$path: summary.json is $c bytes on the box, $here here (bash scripts/box.sh pull)"
      [ "$b" = 0 ] || [ -f "$REPO/$path/done.json" ] || notok "$path: done.json not pulled (bash scripts/box.sh pull)"
    fi
  done <<<"$inv"
  for path in "${!numfiles[@]}"; do
    nfiles=$((nfiles + 1))
    here=-; [ -f "$REPO/$path" ] && here=$(stat -c %s "$REPO/$path")
    [ "$here" = "${numfiles[$path]}" ] || notok "$path: not pulled (bash scripts/box.sh pull)"
  done
  [ "$bad" = 1 ] || echo "OK      $runs run dirs pulled; $locals local-only, with $nfiles numbers files pulled"
  FILT=$(mktemp)
  local_only_rules > "$FILT"
  printf '%s\n' "$SYNC_FILTER" >> "$FILT"
  listing=$(rsync -a --dry-run --itemize-changes --prune-empty-dirs --filter="merge $FILT" "$BOX:$BOX_DIR/" "$REPO/")
  pending=$(grep -c '^>f' <<<"$listing" || true)
  if [ "$pending" -eq 0 ]; then echo "OK      nothing left to pull (a dry-run pull copies no file)"
  else notok "$pending file(s) not pulled yet (bash scripts/box.sh pull)"; fi
  local kernels jobs
  kernels=$(awk '$1 == "kernel" { print $2 }' <<<"$inv" | sort -u | tr '\n' ' ')
  if [ -z "$kernels" ]; then echo "OK      no explore kernel live"
  else notok "explore kernel(s) live: $kernels(bash scripts/box.sh kernel stop NAME)"; fi
  jobs=$(awk '$1 == "job" { print $2 }' <<<"$inv" | sort -u | tr '\n' ' ')
  if [ -z "$jobs" ]; then echo "OK      no job running"
  else notok "job(s) running: $jobs(bash scripts/box.sh status <job>; lanes-job: a process group log/lanes.lock names)"
  fi
  if [ "$bad" = 1 ]; then
    echo "!! NOT OK: do not destroy the box yet" >&2
    return 1
  fi
  say "OK: destroying the box loses nothing the VPS does not hold (refusal completions stay behind by design)"
}

cmd_restore() {
  on_box test -d "$(q "$BOX_DIR/.git")" || die "no checkout at $BOX:$BOX_DIR: bash scripts/box.sh setup first"
  FILT=$(mktemp)
  printf '%s\n' "$SYNC_FILTER" > "$FILT"
  say "restore $REPO -> $BOX:$BOX_DIR (results, runs, log, cache checks)"
  rsync -a --prune-empty-dirs --filter="merge $FILT" "$REPO/" "$BOX:$BOX_DIR/"
}

cmd_pins() {
  local src="$BOX_DIR/configs/revisions.json" dst="$REPO/configs/revisions.json"
  on_box test -f "$(q "$src")" || die "no $BOX:$src: run make pin on the box first (bash scripts/box.sh run pin \"make pin\")"
  say "pins $BOX:$src -> configs/revisions.json"
  on_box cat "$(q "$src")" > "$dst.tmp"
  mv "$dst.tmp" "$dst"
  git -C "$REPO" --no-pager diff --stat -- configs/revisions.json
  say "check the diff, then: git add configs/revisions.json && git commit -m \"Pin model revisions\""
}

[ $# -ge 1 ] || usage
what="$1"
shift
case "$what" in
  setup) cmd_setup "$@" ;;
  sync) cmd_sync "$@" ;;
  lanes) cmd_lanes "$@" ;;
  run) cmd_run "$@" ;;
  kernel) cmd_kernel "$@" ;;
  status) cmd_status "$@" ;;
  pull) cmd_pull "$@" ;;
  predestroy) cmd_predestroy "$@" ;;
  restore) cmd_restore "$@" ;;
  pins) cmd_pins "$@" ;;
  *) usage ;;
esac
