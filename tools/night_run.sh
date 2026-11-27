#!/usr/bin/env bash
# Overnight measurement run for PP2. Never starts until iron has been continuously idle for
# QUIET_SECS (default 30 min), then re-acquires a quiet window before every phase.
#
# "Idle" means ALL of: inkling-squid-pp2.service not active, both GPUs < 1 GiB, and no other
# squid5090 process. A foreign process counts as busy even when VRAM looks free, because
# someone else's run can sit between allocations. Other people's processes are NEVER
# signalled, stopped or restarted by this script - it only waits.
#
# usage: tools/night_run.sh [max_hours]        (default 8)
#        QUIET_SECS=1800 tools/night_run.sh   (minimum continuous idle before first touch)
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
cd "$REPO" || exit 1

MAX_HOURS="${1:-8}"
QUIET_SECS="${QUIET_SECS:-1800}"
POLL=60
DEADLINE=$(( $(date +%s) + MAX_HOURS * 3600 ))

mkdir -p .night
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$REPO/.night/night-$STAMP.log"
ln -sfn "$LOG" "$REPO/.night/latest"
exec >>"$LOG" 2>&1
say() { printf '[%s] %s\n' "$(date -u +%H:%M:%SZ)" "$*"; }

say "night run start; branch=$(git rev-parse --abbrev-ref HEAD) commit=$(git rev-parse --short HEAD)"
say "requires ${QUIET_SECS}s continuous idle; deadline +${MAX_HOURS}h"

probe() {
  local out
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=15 iron '
    printf "svc=%s\n" "$(systemctl --user is-active inkling-squid-pp2.service 2>/dev/null || echo unknown)"
    printf "gpu=%s\n" "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd" " -)"
    printf "procs=%s\n" "$(pgrep -f "[z]ig-out/bin/squid5090 (generate|serve|bench)" | wc -l)"
  ' 2>/dev/null) || return 1
  SVC=$(printf '%s\n' "$out" | sed -n 's/^svc=//p')
  local g; g=$(printf '%s\n' "$out" | sed -n 's/^gpu=//p')
  read -r G0 G1 <<<"$g"
  FOREIGN=$(printf '%s\n' "$out" | sed -n 's/^procs=//p')
  return 0
}

idle_now() {
  probe || { say "  (ssh probe failed)"; return 1; }
  local why=""
  [ "$SVC" = "active" ] && why="service active"
  if [ "${G0:-99999}" -gt 1024 ] 2>/dev/null; then why="${why:+$why; }gpu0 ${G0}MiB"; fi
  if [ "${G1:-99999}" -gt 1024 ] 2>/dev/null; then why="${why:+$why; }gpu1 ${G1}MiB"; fi
  if [ "${FOREIGN:-1}" -gt 0 ] 2>/dev/null; then why="${why:+$why; }${FOREIGN} squid5090 proc(s)"; fi
  if [ -n "$why" ]; then say "  busy: $why (g0=${G0:-?} g1=${G1:-?})"; return 1; fi
  say "  idle sample (g0=${G0} g1=${G1} svc=$SVC procs=$FOREIGN)"
  return 0
}

wait_quiet() {
  local label="$1" streak=0
  while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    if idle_now; then
      streak=$(( streak + POLL ))
      say "  $label: quiet ${streak}/${QUIET_SECS}s"
      if [ "$streak" -ge "$QUIET_SECS" ]; then say "  $label: window acquired"; return 0; fi
    else
      if [ "$streak" -gt 0 ]; then say "  $label: quiet streak reset (was ${streak}s)"; fi
      streak=0
    fi
    sleep "$POLL"
  done
  say "  $label: deadline reached without a quiet window"
  return 1
}

phase() {
  local label="$1"; shift
  say "phase: $label"
  wait_quiet "$label" || return 1
  if "$@"; then say "$label OK"; return 0; fi
  say "$label FAILED (see above)"
  return 1
}

# Build is CPU-only, but it still rsyncs to the measurement host, so it waits too.
if ! phase "build" bash -c "cd '$REPO' && '$HERE/bench_pp2.sh' sync && '$HERE/bench_pp2.sh' build"; then
  say "cannot build; stopping"; exit 1
fi

REF_OK=0; A_OK=0
if phase "ref" bash -c "cd '$REPO' && '$HERE/bench_pp2.sh' ref --yes"; then REF_OK=1; fi
if phase "bench-A" bash -c "cd '$REPO' && '$HERE/bench_pp2.sh' run --classes A --runs 3 --tokens-a 512 --layouts reverse,12:12 --yes"; then A_OK=1; fi

say "phase: summarize"
"$HERE/bench_pp2.sh" summarize 2>&1 | tee "$REPO/.night/summary-$STAMP.md" || say "summarize failed"

say "ref_ok=$REF_OK benchA_ok=$A_OK"
say "rows: $(ls -t "$REPO"/tools/results/*/runs.jsonl 2>/dev/null | head -1)"
say "night run done"
