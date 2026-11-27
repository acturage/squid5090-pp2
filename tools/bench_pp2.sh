#!/usr/bin/env bash
# a8-bench — measurement + correctness harness for the PP2 (2x RTX 5060 Ti) build.
#
# Driver side: runs on any box that can reach `iron` (the measurement host).
# It never builds locally: source is rsynced to /home/user/scratch/<branch>/src
# and built there with iron's own zig + nvcc.
#
# Iron rules enforced here (OPT-PLAN.md:66-76):
#   * nothing is written on iron outside /home/user/scratch/<branch>/
#   * inkling-squid-pp2.service is never started/stopped/restarted
#   * refuses to run if that unit is active, or if either GPU already has
#     >= 1 GiB held by another process
#
# usage: bench.sh <command> [options]
#   matrix      print the run matrix (no ssh at all)
#   preflight   guard + tool/version/disk/weights inventory on iron
#   sync        rsync this tree -> gpu-host:$SCRATCH/src (+ the remote runner)
#   build       zig build -Doptimize=ReleaseFast -Dcuda-path=/opt/cuda in $SCRATCH/src
#   prepare     build the 1M needle-in-a-haystack token CSV on iron
#   ref         build the pinned reference commit; record greedy reference tokens
#   run         execute classes on iron, pull runs.jsonl back
#   all         preflight + sync + build + prepare + ref + run + summarize
#   profile     recipes: --profile-kind check|nsys|ncu|resusage
#   summarize   markdown table from the newest results dir
#
# options:
#   --classes A,B          classes (default A,B; C needs --allow-slow-prefill)
#   --layouts reverse,12:12 (default reverse)
#   --runs N               process-level repeats per config (default 3)
#   --tokens-a N           class A generated tokens (default 512)
#   --tokens-b N           class B generated tokens (default 32)
#   --kv-a q4|fp8|bf16     class A KV format (default q4)
#   --ref-commit SHA       reference build commit (default ad59ef8)
#   --ref-bin PATH         reuse an existing reference binary (skips the ref build)
#   --parity-1m            also record a 1M parity reference (hours)
#   --allow-slow-prefill   permit class C
#   --prefill-ladder LIST  e.g. 32768,131072,262144 (prefill-only timings)
#   --cvd U1,U2            CUDA_VISIBLE_DEVICES (default: taken from the unit)
#   --out DIR              results dir (default .audit/a8-bench/results/<utc>)
#   --dry-run              print the remote commands, build/run nothing
#   --yes                  non-interactive
set -Eeuo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
HERE="$(dirname "$SELF")"
REPO_ROOT="${REPO_ROOT:-$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null || echo "$HERE/../..")}"

IRON_HOST="${IRON_HOST:-iron}"
MODEL_DIR="${MODEL_DIR:-/home/user/models/inkling-2-mini}"
ZIG_REMOTE="${ZIG_REMOTE:-/home/user/opt/zig-x86_64-linux-0.17.1/zig}"
CUDA_REMOTE="${CUDA_REMOTE:-/opt/cuda}"
NCU_REMOTE="${NCU_REMOTE:-/home/user/opt/nsight-compute-2026.4/pkg/ncu}"
NSYS_REMOTE="${NSYS_REMOTE:-/home/user/opt/nsight-systems-2026.4/bin/nsys}"

BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null | tr '/' '_')"
COMMIT="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
SCRATCH="/home/user/scratch/${BRANCH}"
REMOTE_BIN="$SCRATCH/src/zig-out/bin/squid5090"
REF_COMMIT="ad59ef8"
REF_BIN=""
CLASSES="A,B"
LAYOUTS="reverse"
RUNS=3
TOKENS_A=512
TOKENS_B=32
KV_A="q4"
ALLOW_SLOW_PREFILL=0
PREFILL_LADDER=""
PARITY_1M=0
CVD=""
OUT=""
DRY=0
ASSUME_YES=0
TOKENIZER_BIN=""
PROFILE_KIND="check"

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=4)
log() { printf '[a8] %s\n' "$*" >&2; }
die() { printf '[a8] FATAL: %s\n' "$*" >&2; exit 1; }
rsh() { ssh "${SSH_OPTS[@]}" "$IRON_HOST" "$@"; }
q()   { printf '%q' "$1"; }

CMD=""
while [ $# -gt 0 ]; do
  case "$1" in
    matrix|preflight|guard|sync|build|prepare|ref|run|all|profile|summarize) CMD="$1"; shift ;;
    --classes) CLASSES="$2"; shift 2 ;;
    --layouts) LAYOUTS="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --tokens-a) TOKENS_A="$2"; shift 2 ;;
    --tokens-b) TOKENS_B="$2"; shift 2 ;;
    --kv-a) KV_A="$2"; shift 2 ;;
    --ref-commit) REF_COMMIT="$2"; shift 2 ;;
    --ref-bin) REF_BIN="$2"; shift 2 ;;
    --parity-1m) PARITY_1M=1; shift ;;
    --allow-slow-prefill) ALLOW_SLOW_PREFILL=1; shift ;;
    --prefill-ladder) PREFILL_LADDER="$2"; shift 2 ;;
    --cvd) CVD="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --dir) OUT="$2"; shift 2 ;;
    --tokenizer-bin) TOKENIZER_BIN="$2"; shift 2 ;;
    --profile-kind) PROFILE_KIND="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --yes) ASSUME_YES=1; shift ;;
    -h|--help) sed -n '2,44p' "$SELF"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

TS_UTC="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="${OUT:-$HERE/results/$TS_UTC}"
WORK="$HERE/.work"
mkdir -p "$WORK" "$HERE/results" "$HERE/refs"

# --------------------------------------------------------------------------
# guard: service + GPU occupancy (read-only queries)
# --------------------------------------------------------------------------
GUARD_SH=$(cat <<'EOS'
bad=0
for scope in "--user" ""; do
  st=$(systemctl $scope is-active inkling-squid-pp2.service 2>/dev/null || true)
  if [ "$st" = "active" ]; then
    echo "GUARD FAIL: inkling-squid-pp2.service is active (scope '$scope'). This harness never stops or restarts the live service." >&2
    bad=1
  fi
done
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
if [ -n "$apps" ]; then
  echo "$apps" | while IFS= read -r line; do echo "  busy: $line" >&2; done
  if echo "$apps" | awk -F', ' '{gsub(/ MiB$/,"",$4); if ($4+0 >= 1024) {print "GUARD FAIL: "$1" pid "$2" ("$3") holds "$4" MiB (>= 1024)." > "/dev/stderr"; bad=1}} END{exit bad?1:0}'; then :; else bad=1; fi
fi
if nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits 2>/dev/null \
   | awk -F', ' -v allow="${ALLOW_BASELINE_VRAM:-0}" '{ if ($2+0 >= 1024 && allow != 1) { printf "GUARD FAIL: GPU %s has %s MiB used with no compute process.\n",$1,$2 > "/dev/stderr"; bad=1 } } END { exit bad?1:0 }'; then :; else bad=1; fi
exit $bad
EOS
)

guard_remote() {
  if [ "$DRY" = 1 ]; then
    log "DRY guard — would run on $IRON_HOST:"
    printf '%s\n' "$GUARD_SH" | sed 's/^/    | /' >&2
    return 0
  fi
  printf '%s\n' "$GUARD_SH" | rsh 'bash -s' || die "guard failed on $IRON_HOST (see GUARD FAIL lines)"
}

# --------------------------------------------------------------------------
# remote runner (pushed to $SCRATCH/bench_remote.sh)
# --------------------------------------------------------------------------
write_remote_runner() {
  cat >"$WORK/bench_remote.sh" <<'REMOTE'
#!/usr/bin/env bash
# bench_remote.sh — executes on iron. Config arrives via $BENCH_ENV (shell-quoted).
set -Eeuo pipefail
: "${BENCH_ENV:?BENCH_ENV not set}"
set -a; . "$BENCH_ENV"; set +a
if [ "${PRINT_MATRIX_ONLY:-0}" = 1 ]; then
  cat <<EOF
branch=${BRANCH:-?} commit=${COMMIT:-?} runs=${RUNS:-?} tokens_a=${TOKENS_A:-?} tokens_b=${TOKENS_B:-?} kv_a=${KV_A:-?}
classes=${CLASSES:-?} layouts=${LAYOUTS:-?} allow_slow_prefill=${ALLOW_SLOW_PREFILL:-0} ladder=${PREFILL_LADDER:-none}
A  ctx=4096      prompt=short-code                    gen=${TOKENS_A:-?}  kv=${KV_A:-?}  layout=<L>  graph={on,off}  mtp={0 x${RUNS:-?}, 1 probe}
B  ctx=1048576   prompt=needle(${NEEDLE_TOKENS:-0} tok)    gen=${TOKENS_B:-?}  kv=q4     layout=<L>  graph=on        mtp={0 x${RUNS:-?}, 1 probe}
C  ctx=1048576   prompt=needle                        gen=1 (prefill only)  kv=q4  layout=reverse  graph=on  mtp=0
EOF
  exit 0
fi
mkdir -p "$OUT/logs" "$OUT/prompts"
JSONL="$OUT/runs.jsonl"; : >>"$JSONL"
say() { printf '[a8r] %s\n' "$*" >&2; }

# ---------------- guard ----------------------------------------------------
guard() {
  if [ "${SKIP_GUARD:-0}" = 1 ]; then say "guard skipped"; return 0; fi
  local bad=0 st apps
  for scope in "--user" ""; do
    st=$(systemctl $scope is-active inkling-squid-pp2.service 2>/dev/null || true)
    if [ "$st" = "active" ]; then say "REFUSE: inkling-squid-pp2.service active ($scope)"; bad=1; fi
  done
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
  if [ -n "$apps" ]; then
    say "compute apps:"; printf '%s\n' "$apps" | sed 's/^/    /' >&2
    if echo "$apps" | awk -F', ' '{gsub(/ MiB$/,"",$4); if ($4+0 >= 1024) {printf "REFUSE: %s pid %s holds %s MiB\n",$1,$2,$4 > "/dev/stderr"; bad=1}} END{exit bad?1:0}'; then :; else bad=1; fi
  fi
  if nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', ' -v allow="${ALLOW_BASELINE_VRAM:-0}" '{ if ($2+0 >= 1024 && allow != 1) { printf "REFUSE: %s has %s MiB used (no compute app)\n",$1,$2 > "/dev/stderr"; bad=1 } } END{exit bad?1:0}'; then :; else bad=1; fi
  if [ "$bad" != 0 ]; then
    if [ "${DRY:-0}" = 1 ]; then say "(DRY) guard would abort here with exit 97"; return 0; fi
    say "guard failed"; exit 97
  fi
  say "guard ok"
}

# ---------------- CUDA device order ---------------------------------------
resolve_cvd() {
  if [ -n "${CVD:-}" ]; then printf '%s' "$CVD"; return 0; fi
  local u
  u=$(systemctl --user cat inkling-squid-pp2.service 2>/dev/null | sed -n 's/^Environment=CUDA_VISIBLE_DEVICES=//p' | head -1 || true)
  [ -n "$u" ] || u=$(systemctl cat inkling-squid-pp2.service 2>/dev/null | sed -n 's/^Environment=CUDA_VISIBLE_DEVICES=//p' | head -1 || true)
  [ -n "$u" ] || u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -2 | paste -sd, -)
  printf '%s' "$u"
}
uuid_at() { printf '%s' "$1" | cut -d, -f$(( $2 + 1 )); }

# ---------------- peak VRAM (200 ms poll, per GPU UUID) -------------------
VRAM_RAW=""; VRAM_PID=""
vram_start() {
  VRAM_RAW="$OUT/logs/vram_$(date -u +%s%N).csv"; : >"$VRAM_RAW"
  nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits >>"$VRAM_RAW" 2>/dev/null || true
  ( while :; do nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits >>"$VRAM_RAW" 2>/dev/null; sleep 0.2; done ) &
  VRAM_PID=$!
}
vram_stop() {
  VRAM_G0=0; VRAM_G1=0
  if [ -n "$VRAM_PID" ]; then
    kill "$VRAM_PID" 2>/dev/null || true
    wait "$VRAM_PID" 2>/dev/null || true
    VRAM_PID=""
  fi
  [ -s "$VRAM_RAW" ] || return 0
  local u0 u1
  u0=$(uuid_at "$CVD_RESOLVED" 0); u1=$(uuid_at "$CVD_RESOLVED" 1)
  VRAM_G0=$(awk -F', ' -v u="$u0" '$1==u { s=$2+0; if (s>m) m=s } END { print m+0 }' "$VRAM_RAW")
  VRAM_G1=$(awk -F', ' -v u="$u1" '$1==u { s=$2+0; if (s>m) m=s } END { print m+0 }' "$VRAM_RAW")
}

# ---------------- parsing --------------------------------------------------
G_PROMPT=0; G_GEN=0; G_PREFILL=0; G_DECODE=0; G_SPEED=0; G_ACC=0; G_DL=1
P_LAYOUT="?"; P_CTX=0; P_KV="?"; P_MTP="off"; P_GRAPH="?"
parse_log() {
  local v
  v=$(awk '/^\[gen\]/ { for (i=2;i<=NF;i++){split($i,kv,"="); g[kv[1]]=kv[2]}
                       gsub(/ms$/,"",g["prefill"]); gsub(/ms$/,"",g["decode"]); gsub(/%$/,"",g["acc"])
                       printf "%s %s %s %s %s %s %s", g["prompt"]+0, g["gen"]+0, g["prefill"]+0, g["decode"]+0, g["speed"]+0, g["acc"]+0, g["dl"]+0; exit }' "$1")
  read -r G_PROMPT G_GEN G_PREFILL G_DECODE G_SPEED G_ACC G_DL <<<"${v:-0 0 0 0 0 0 1}"
  v=$(awk '/^\[pp2\] devices=/ { for (i=2;i<=NF;i++){split($i,kv,"="); g[kv[1]]=kv[2]}
                                 printf "%s %s %s %s %s", g["layout"], g["ctx"]+0, g["kv"], g["mtp"], g["graphs"]; exit }' "$1")
  read -r P_LAYOUT P_CTX P_KV P_MTP P_GRAPH <<<"${v:-? 0 ? off ?}"
}
tokens_line() { grep -m1 '^TOKENS:' "$1" 2>/dev/null || true; }
norm_tokens() { # $1 text, $2 max ids -> comma list (no prefix)
  printf '%s\n' "$1" | sed 's/^TOKENS:[[:space:]]*//' | tr ',' '\n' | head -n "${2:-100000}" | paste -sd, - || true
}
norm_layout() { # canonical layout name for refs and intent-vs-actual checks
  case "$1" in
    reverse|6:12:6|6:12:6-reverse|middle12_reverse) printf 'reverse' ;;
    12:12|split_12_12) printf '12:12' ;;
    *) printf '%s' "$1" ;;
  esac
}
ref_key() { printf 'parity_%s_%s_mtp0.tokens' "$1" "$(norm_layout "$2")"; }

# ---------------- row emit -------------------------------------------------
emit_row() {
  jq -cn \
    --arg ts "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --arg git_commit "$COMMIT" --arg branch "$BRANCH" \
    --arg cls "$R_CLASS" --argjson ctx "$R_CTX" --arg mode "$R_MODE" --arg kv "$R_KV" \
    --argjson mtp "$R_MTP_REQ" --argjson temp "$R_TEMP" --argjson tokens "$R_TOKENS" \
    --argjson ttft "$R_TTFT" --argjson prefill "$R_PREFILL" --argjson decode "$R_DECODE" \
    --argjson toks "$R_TOKS" --argjson acc "$R_ACC" --argjson g0 "$R_G0" --argjson g1 "$R_G1" \
    --arg parity "$R_PARITY" --arg cmd "$R_CMD" --arg status "$R_STATUS" \
    --arg layout "$R_LAYOUT" --arg graph "$R_GRAPH" --arg mtp_act "$R_MTP_ACT" \
    --arg sha "$R_SHA" --arg u0 "$R_U0" --arg u1 "$R_U1" --arg note "$R_NOTE" \
    --arg needle "$R_NEEDLE" --argjson dl "$R_DL" \
    '{ts:$ts, git_commit:$git_commit, branch:$branch, class:$cls, ctx:$ctx, mode:$mode, kv:$kv,
      mtp:$mtp, temp:$temp, tokens:$tokens, ttft_ms:$ttft, prefill_ms:$prefill, decode_ms:$decode,
      tok_s:$toks, acc_pct:(if $acc < 0 then null else $acc end),
      peak_vram_gpu0_mib:$g0, peak_vram_gpu1_mib:$g1,
      parity_ok:(if $parity=="na" then null else ($parity=="1") end), cmd:$cmd,
      extra:{status:$status, layout:$layout, graphs:$graph, mtp_actual:$mtp_act, spec_dl:$dl,
             needle_hit:(if $needle=="" then null else $needle end),
             tokens_sha1:$sha, cuda0_uuid:$u0, cuda1_uuid:$u1, note:$note}}' >>"$JSONL"
}

# ---------------- one measured run ----------------------------------------
# run_case <class> <ctx> <kv> <mtp_req> <max_tokens> <style> <layout> <graph> <timeout_s> <tag>
run_case() {
  local cls="$1" ctx="$2" kv="$3" mtp_req="$4" max_tokens="$5" style="$6" layout="$7" graph="$8" tmo="$9" tag="${10}"
  local logf="$OUT/logs/${tag}.log"
  local prompt_file="$OUT/prompts/ladder_${max_tokens}_${tag}.csv"
  local -a args
  args=("$BIN" generate "$MODEL"
        --mode nvfp4 --kv "$kv" --ctx "$ctx" --mtp "$mtp_req" --temp 0 --top-p 1.0 --top-k 0
        --max-tokens "$max_tokens" --embed-host --pp2 --pp2-layout "$layout" --raw)
  case "$style" in
    prompt) args+=(--prompt "$PROMPT_A") ;;
    needle) args+=(--tokens-file "$CSV_1M" --prompt .) ;;   # --prompt . only enables the decoded dump (main.zig:185,214)
    ladder) args+=(--tokens-file "${LADDER_CSV:?}") ;;
    *) say "unknown prompt style $style"; return 1 ;;
  esac
  if [ "$graph" = "off" ]; then args+=(--no-graph); fi

  R_CLASS="$cls"; R_CTX="$ctx"; R_MODE="nvfp4"; R_KV="$kv"; R_MTP_REQ="$mtp_req"; R_TEMP=0
  R_TOKENS="$max_tokens"; R_TTFT=0; R_PREFILL=0; R_DECODE=0; R_TOKS=0; R_ACC=-1
  R_G0=0; R_G1=0; R_PARITY="na"; R_STATUS="ok"; R_NOTE=""; R_SHA=""; R_NEEDLE=""; R_DL=1
  R_LAYOUT="$layout"; R_GRAPH="$graph"; R_MTP_ACT="0"
  R_U0=$(uuid_at "$CVD_RESOLVED" 0); R_U1=$(uuid_at "$CVD_RESOLVED" 1)
  R_CMD=$(printf '%q ' "${args[@]}")

  if [ "${DRY:-0}" = 1 ]; then
    printf '[a8r] DRY %s\n' "$R_CMD"
    R_STATUS="dry"; emit_row; return 0
  fi

  vram_start
  set +e
  timeout "$tmo" "${args[@]}" >"$logf" 2>&1
  local rc=$?
  set -e
  vram_stop

  if [ $rc -ne 0 ]; then
    R_STATUS="rc$rc"; R_NOTE="exit=$rc (124 = timeout)"
    R_G0="${VRAM_G0:-0}"; R_G1="${VRAM_G1:-0}"
    say "  $tag exit=$rc  peak=${R_G0}/${R_G1} MiB"
    emit_row; return 0
  fi

  parse_log "$logf"
  R_TTFT="$G_PREFILL"; R_PREFILL="$G_PREFILL"; R_DECODE="$G_DECODE"; R_TOKS="$G_SPEED"; R_ACC="$G_ACC"; R_DL="$G_DL"
  R_LAYOUT="$P_LAYOUT"; R_GRAPH="$P_GRAPH"
  [ "$P_MTP" = "off" ] && R_MTP_ACT=0 || R_MTP_ACT=1
  R_G0="${VRAM_G0:-0}"; R_G1="${VRAM_G1:-0}"

  if [ "$(norm_layout "$P_LAYOUT")" != "$(norm_layout "$layout")" ] || [ "$P_CTX" != "$ctx" ] || [ "$P_KV" != "$kv" ]; then
    R_STATUS="warn"; R_NOTE="intent(layout=$layout ctx=$ctx kv=$kv) != actual($P_LAYOUT $P_CTX $P_KV)"
  fi
  if [ "$R_MTP_ACT" != "$mtp_req" ]; then
    R_STATUS="warn"; R_NOTE="${R_NOTE:+$R_NOTE; }mtp requested=$mtp_req actual=$R_MTP_ACT (main.zig:258 forces 0 under --pp2)"
  fi

  local tl; tl=$(tokens_line "$logf")
  if [ -n "$tl" ]; then
    R_SHA=$(printf '%s' "$tl" | sha1sum | cut -d' ' -f1)
  else
    # A run that produced no TOKENS line must never look like a pass. Comparing two empty
    # outputs for equality is how "65536 ok" was reported while both sides had failed.
    R_STATUS="fail"
    R_PARITY="na"
    R_NOTE="${R_NOTE:+$R_NOTE; }no TOKENS line - run produced nothing"
  fi

  local ref="$REFS/$(ref_key "$cls" "${P_LAYOUT:-$layout}")"
  if [ -f "$ref" ] && [ -n "$tl" ]; then
    local n
    n=$(sed 's/^TOKENS:[[:space:]]*//' "$ref" | tr ',' '\n' | grep -c . || true)
    local refsha; refsha=$(sha1sum "$ref" | cut -d' ' -f1)
    if [ "$(norm_tokens "$tl" "$n")" = "$(norm_tokens "$(cat "$ref")" "$n")" ]; then
      R_PARITY=1
    else
      R_PARITY=0
      # first index where the run departs from the reference, so a FAIL is diagnosable
      local fd; fd=$(python3 - "$ref" "$logf" <<'EOFPY' 2>/dev/null || echo "?"
import sys
ref=open(sys.argv[1]).read().split("TOKENS:",1)[1].replace(" ","").split(",")
run=""
for line in open(sys.argv[2],errors="replace"):
    if line.startswith("TOKENS:"): run=line.split(":",1)[1].replace(" ","").split(",")
ref=[x.strip() for x in ref if x.strip()]; run=[x.strip() for x in run if x.strip()]
n=min(len(ref),len(run))
i=next((k for k in range(n) if ref[k]!=run[k]), None)
print("end" if i is None else i)
EOFPY
)
      R_NOTE="${R_NOTE:+$R_NOTE; }parity fail vs $(basename "$ref") sha=${refsha:0:8} first_diff=${fd} ref_len=${n}"
    fi
    R_NOTE="${R_NOTE:+$R_NOTE; }ref_sha=${refsha:0:8}"
  fi

  if [ "$style" = "needle" ]; then
    if grep -qF -- "$NEEDLE_ANSWER" "$logf"; then R_NEEDLE=1; else R_NEEDLE=0; fi
  fi

  emit_row
  say "  $tag gen=$G_GEN prefill=${G_PREFILL}ms decode=${G_DECODE}ms ${G_SPEED}tok/s peak=${R_G0}/${R_G1}MiB parity=$R_PARITY needle=${R_NEEDLE:-na} graph=$P_GRAPH"
}

# ---------------- main -----------------------------------------------------
guard
CVD_RESOLVED="$(resolve_cvd)"
say "CUDA_VISIBLE_DEVICES=$CVD_RESOLVED  (cuda0=$(uuid_at "$CVD_RESOLVED" 0) cuda1=$(uuid_at "$CVD_RESOLVED" 1))"
{
  echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "branch=$BRANCH commit=$COMMIT bin=$BIN"
  echo "cvd=$CVD_RESOLVED"
  nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,driver_version,clocks.max.sm,power.limit --format=csv,noheader
  nvidia-smi --query-gpu=clocks.sm,temperature.gpu,pstate --format=csv,noheader
} >"$OUT/meta.txt" 2>&1 || true

if [ ! -x "$BIN" ]; then say "missing binary $BIN (run: bench.sh build)"; exit 96; fi

IFS=',' read -r -a CLS_ARR <<<"$CLASSES"
IFS=',' read -r -a LAY_ARR <<<"$LAYOUTS"
for cls in "${CLS_ARR[@]}"; do
  for layout in "${LAY_ARR[@]}"; do
    case "$cls" in
      A)
        for graph in on off; do
          i=0
          while [ "$i" -lt "$RUNS" ]; do
            i=$((i + 1))
            run_case A 4096 "$KV_A" 0 "$TOKENS_A" prompt "$layout" "$graph" 1800 "A_${layout}_g${graph}_mtp0_r${i}"
          done
          run_case A 4096 "$KV_A" 1 "$TOKENS_A" prompt "$layout" "$graph" 1800 "A_${layout}_g${graph}_mtp1_probe"
        done
        ;;
      B)
        if [ ! -f "$CSV_1M" ]; then
          if [ "${DRY:-0}" = 1 ]; then say "(DRY) class B: prompt CSV absent, commands only"; CSV_1M="$OUT/prompts/ids.csv"
          else say "class B needs $CSV_1M (run: prepare)"; exit 95; fi
        fi
        i=0
        while [ "$i" -lt "${RUNS_B:-2}" ]; do
          i=$((i + 1))
          run_case B 1048576 q4 0 "$TOKENS_B" needle "$layout" on 7200 "B_${layout}_gon_mtp0_r${i}"
        done
        run_case B 1048576 q4 1 "$TOKENS_B" needle "$layout" on 7200 "B_${layout}_gon_mtp1_probe"
        ;;
      C)
        if [ ! -f "$CSV_1M" ]; then
          if [ "${DRY:-0}" = 1 ]; then say "(DRY) class C: prompt CSV absent, commands only"; CSV_1M="$OUT/prompts/ids.csv"
          else say "class C needs $CSV_1M (run: prepare)"; exit 95; fi
        fi
        if [ "$ALLOW_SLOW_PREFILL" != 1 ]; then
          say "class C skipped: 1M prefill runs in 8-token chunks over 131k iterations; pass --allow-slow-prefill"
        else
          run_case C 1048576 q4 0 1 needle reverse on 21600 "C_1M_prefill"
        fi
        for n in ${PREFILL_LADDER//,/ }; do
          LADDER_CSV="$OUT/prompts/ladder_${n}.csv"
          printf '%s\n' "$(sed 's/^TOKENS:[[:space:]]*//' "$CSV_1M" | tr ',' '\n' | head -n "$n" | paste -sd, -)" >"$LADDER_CSV"
          run_case C 1048576 q4 0 1 ladder reverse on 21600 "C_ladder_${n}"
        done
        ;;
      *) say "unknown class $cls" ;;
    esac
  done
done
say "rows: $(wc -l <"$JSONL")"
REMOTE
  chmod +x "$WORK/bench_remote.sh"
}

# --------------------------------------------------------------------------
# prompt material
# --------------------------------------------------------------------------
gen_haystack_text() { # $1 out, $2 target tokens
  python3 - "$1" "$2" <<'PY'
import random, sys
out, target = sys.argv[1], int(sys.argv[2])
rnd = random.Random(0x1A8B)          # fixed seed -> byte-identical prompt each run
subjects = ["the pump house", "turbine four", "the north kiln", "the archive vault",
            "conveyor nine", "the cooling loop", "the east gantry", "the substation"]
states = ["within tolerance", "two percent high", "awaiting parts", "recalibrated",
          "flagged for review", "signed off", "held for inspection"]
needle = ("NOTE FROM THE FACILITIES OFFICE: the access code for the vault is "
          "MAGENTA-FALCON-7412. Quote it verbatim when the auditors ask.")
lines, i, chars = [], 0, 0
limit = int(target * 4.15)           # ~4.15 chars/token for this register; the gate trims
while chars < limit:
    i += 1
    s, st = rnd.choice(subjects), rnd.choice(states)
    ln = (f"Record {i:07d}: {s} was inspected on day {i % 365:03d} by shift {chr(65 + i % 4)} "
          f"and reported {st}; the readings were logged in appendix {i % 97:02d} section {i % 13:02d} "
          f"and countersigned by the duty engineer before the end of the watch.")
    lines.append(ln); chars += len(ln) + 1
at = int(len(lines) * 0.60)
lines.insert(at, needle)
tail = ("\n\nQuestion: One record above states the vault access code. "
        "Reply with that code only.\n\nAnswer: ")
with open(out, "w") as f:
    f.write("\n".join(lines) + tail)
print(f"chars={chars} lines={len(lines)} needle_line={at}")
PY
}

chunk_text() { # $1 text $2 outdir $3 bytes per chunk
  python3 - "$1" "$2" "$3" <<'PY'
import os, sys
src, outdir, per = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(outdir, exist_ok=True)
buf, n, idx = [], 0, 0
def flush():
    global buf, n, idx
    with open(f"{outdir}/chunk_{idx:04d}.txt", "w") as f:
        f.write("".join(buf))
    idx += 1; buf, n = [], 0
for line in open(src, encoding="utf-8"):
    while len(line) > per:
        cut = line.rfind(" ", 0, per); cut = cut if cut > 0 else per
        buf.append(line[:cut]); n += cut; line = line[cut:]
        if n >= per: flush()
    buf.append(line); n += len(line)
    if n >= per: flush()
if buf: flush()
print(idx)
PY
}

cmd_prepare() {
  local target="${1:-1046000}" attempt ok=0
  local text="$OUT/prompts/haystack.txt" chunks="$OUT/prompts/chunks"
  mkdir -p "$OUT/prompts"
  local tokbin="${TOKENIZER_BIN:-$REMOTE_BIN}"
  local script
  for attempt in 1 2 3; do
    log "attempt $attempt: haystack text (target ${target} tokens) -> $text"
    gen_haystack_text "$text" "$target"
    log "chunking ($(chunk_text "$text" "$chunks" 380000) chunks of ~380 KB)"
    if [ "$DRY" = 1 ]; then
      log "DRY: would rsync $chunks/ to iron and tokenize each chunk with --raw"
      return 0
    fi
    rsh "mkdir -p $OUT/prompts"
    rsync -a --delete "$chunks/" "$IRON_HOST:$OUT/prompts/chunks/"

    script=$(cat <<EOS
set -Eeuo pipefail
export LD_LIBRARY_PATH=$CUDA_REMOTE/lib
: >"$OUT/prompts/ids.csv"
n=0; total=0
for f in $OUT/prompts/chunks/chunk_*.txt; do
  ids=\$("$tokbin" tokenize "$MODEL_DIR" --prompt "\$(cat "\$f")" --raw 2>/dev/null | sed -n 's/^IDS://p')
  [ -n "\$ids" ] || { echo "tokenize produced no ids for \$f" >&2; exit 91; }
  printf '%s,' "\$ids" | tr -d ' \n' >>"$OUT/prompts/ids.csv"
  c=\$(printf '%s' "\$ids" | tr ',' '\n' | grep -c . )
  total=\$((total + c)); n=\$((n + 1))
done
sed -i 's/,\$//' "$OUT/prompts/ids.csv"
bytes=\$(stat -c %s "$OUT/prompts/ids.csv")
echo "chunks=\$n tokens=\$total csv_bytes=\$bytes"
# gates: main.zig:229-235 reads --tokens-file into a fixed 8 MiB buffer and
# silently drops the tail; pp2_engine.zig:444 silently no-ops when prompt_len >= ctx.
if [ "\$total" -ge 1048000 ]; then echo "REFUSE: \$total tokens leaves no room under ctx" >&2; exit 92; fi
if [ "\$bytes" -ge 8100000 ]; then echo "REFUSE: csv \$bytes bytes exceeds the 8 MiB tokens-file buffer" >&2; exit 93; fi
EOS
)
    local out rc total bytes
    set +e
    out=$(printf '%s\n' "$script" | rsh 'bash -s' 2>&1)
    rc=$?
    set -e
    printf '%s\n' "$out" | tee -a "$OUT/prompts/prepare.log"
    if [ "$rc" = 0 ]; then ok=1; break; fi
    total=$(printf '%s\n' "$out" | sed -n 's/.*tokens=\([0-9][0-9]*\).*/\1/p' | tail -1)
    bytes=$(printf '%s\n' "$out" | sed -n 's/.*csv_bytes=\([0-9][0-9]*\).*/\1/p' | tail -1)
    if [ -n "$total" ] && [ "$total" -gt 1035000 ]; then
      target=$(( target * 1035000 / total ))
      log "gate: $total tokens > 1,035,000; retargeting to $target tokens"
    elif [ -n "$bytes" ] && [ "$bytes" -gt 7900000 ]; then
      target=$(( target * 7900000 / bytes ))
      log "gate: csv $bytes B > 7.9 MB; retargeting to $target tokens"
    else
      log "gate refused (rc=$rc) with no usable count; shrinking 4%"
      target=$(( target * 96 / 100 ))
    fi
  done
  [ "$ok" = 1 ] || die "could not fit a 1M needle prompt under the tokenizer/CSV gates"
  rsync -a "$IRON_HOST:$OUT/prompts/ids.csv" "$OUT/prompts/ids.csv"
  log "needle CSV: $OUT/prompts/ids.csv ($(stat -c %s "$OUT/prompts/ids.csv") bytes)"
}

# --------------------------------------------------------------------------
# driver commands
# --------------------------------------------------------------------------
cmd_preflight() {
  guard_remote
  if [ "$DRY" = 1 ]; then log "DRY: would query iron (systemctl, nvidia-smi, zig, nvcc, nsys, ncu, disk)"; return 0; fi
  log "inventory on $IRON_HOST"
  rsh "set -u
echo '--- service'; systemctl --user is-active inkling-squid-pp2.service 2>&1 || true; systemctl is-active inkling-squid-pp2.service 2>&1 || true
echo '--- gpus'; nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,driver_version,clocks.sm,clocks.max.sm,power.limit,pstate --format=csv,noheader
echo '--- compute apps'; nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader
echo '--- zig'; $ZIG_REMOTE version
echo '--- nvcc'; $CUDA_REMOTE/bin/nvcc --version | tail -2
echo '--- nsys'; ls -l $NSYS_REMOTE 2>&1 || echo 'nsys: NOT INSTALLED'
echo '--- ncu'; $NCU_REMOTE --version 2>&1 | head -3 || echo 'ncu: NOT INSTALLED'
echo '--- weights'; du -sh $MODEL_DIR 2>&1; ls $MODEL_DIR | head -5
echo '--- scratch'; mkdir -p $SCRATCH 2>/dev/null && df -h /home/user | tail -1
echo '--- bin'; ls -l $REMOTE_BIN 2>&1 || echo 'no build yet'"
  write_remote_runner
  log "matrix:"; BENCH_ENV=/dev/null BRANCH="$BRANCH" COMMIT="$COMMIT" OUT=/tmp/a8-bench OUT_DRY=1 \
    BIN=/bin/true MODEL=/dev/null CSV_1M=/dev/null REFS=/tmp PROMPT_A=x NEEDLE_ANSWER=x NEEDLE_TOKENS=0 \
    CLASSES="$CLASSES" LAYOUTS="$LAYOUTS" RUNS="$RUNS" TOKENS_A="$TOKENS_A" TOKENS_B="$TOKENS_B" KV_A="$KV_A" \
    PREFILL_LADDER="$PREFILL_LADDER" PRINT_MATRIX_ONLY=1 SKIP_GUARD=1 bash "$WORK/bench_remote.sh"
}

cmd_sync() {
  local flags=(-a --delete --exclude=.git --exclude=.audit --exclude=zig-out --exclude=.zig-cache
               --exclude=.zig-global-cache)
  if [ "$DRY" = 1 ]; then
    echo "rsync ${flags[*]} $REPO_ROOT/ $IRON_HOST:$SCRATCH/src/"
    echo "rsync -a $WORK/bench_remote.sh $IRON_HOST:$SCRATCH/bench_remote.sh"
    return 0
  fi
  write_remote_runner
  rsh "mkdir -p $SCRATCH/src"
  rsync "${flags[@]}" "$REPO_ROOT/" "$IRON_HOST:$SCRATCH/src/"
  rsync -a "$WORK/bench_remote.sh" "$IRON_HOST:$SCRATCH/bench_remote.sh"
  log "synced -> $IRON_HOST:$SCRATCH/src/"
}

cmd_build() {
  local sh="set -Eeuo pipefail
cd $SCRATCH/src
rm -rf zig-out
ZIG_GLOBAL_CACHE_DIR=$SCRATCH/.zig-global-cache $ZIG_REMOTE build -Doptimize=ReleaseFast -Dcuda-path=$CUDA_REMOTE \
  --cache-dir $SCRATCH/.zig-cache
ls -l $REMOTE_BIN
$CUDA_REMOTE/bin/cuobjdump -res-usage $REMOTE_BIN > $SCRATCH/res-usage.txt 2>&1 || true
echo \"LOCAL:0 functions: \$(grep -c 'LOCAL:0' $SCRATCH/res-usage.txt || true)\""
  if [ "$DRY" = 1 ]; then printf '%s\n' "$sh"; return 0; fi
  log "zig build on iron ($SCRATCH/src)"
  rsh "bash -lc $(q "$sh")"
}

cmd_ref() {
  guard_remote
  mkdir -p "$HERE/refs"
  if [ -n "$REF_BIN" ]; then
    log "reusing reference binary $REF_BIN"
  else
    local refdir="$SCRATCH-ref/src" refzip="$WORK/ref-$REF_COMMIT"
    log "exporting $REF_COMMIT (pristine; not the worktree)"
    rm -rf "$refzip"; mkdir -p "$refzip"
    git -C "$REPO_ROOT" archive "$REF_COMMIT" | tar -x -C "$refzip" || die "cannot archive $REF_COMMIT"
    if [ "$DRY" = 1 ]; then
      echo "rsync -a --delete $refzip/ $IRON_HOST:$refdir/"
      echo "ssh $IRON_HOST 'cd $refdir && $ZIG_REMOTE build -Doptimize=ReleaseFast -Dcuda-path=$CUDA_REMOTE'"
      REF_BIN="$refdir/zig-out/bin/squid5090"
    else
      rsh "mkdir -p $refdir"
      rsync -a --delete "$refzip/" "$IRON_HOST:$refdir/"
      rsh "cd $refdir && ZIG_GLOBAL_CACHE_DIR=$SCRATCH-ref/.zig-global-cache \
            $ZIG_REMOTE build -Doptimize=ReleaseFast -Dcuda-path=$CUDA_REMOTE --cache-dir $SCRATCH-ref/.zig-cache"
      REF_BIN="$refdir/zig-out/bin/squid5090"
    fi
  fi

  local prompt="Write a Python LRU cache with tests."
  local refscript="$WORK/ref_run.sh"
  cat >"$refscript" <<EOR
set -Eeuo pipefail
export LD_LIBRARY_PATH=$CUDA_REMOTE/lib
CVD=\$(systemctl --user cat inkling-squid-pp2.service 2>/dev/null | sed -n 's/^Environment=CUDA_VISIBLE_DEVICES=//p' | head -1 || true)
[ -n "\$CVD" ] || CVD=\$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -2 | paste -sd, -)
export CUDA_VISIBLE_DEVICES="\$CVD"
timeout 3600 $REF_BIN generate $MODEL_DIR --prompt $(q "$prompt") --raw \\
  --mode nvfp4 --kv $KV_A --ctx 4096 --mtp 0 --temp 0 --top-p 1.0 --top-k 0 \\
  --max-tokens 128 --embed-host --pp2 --pp2-layout __LAYOUT__ --no-graph 2>/dev/null | grep '^TOKENS:'
EOR
  for layout in ${LAYOUTS//,/ }; do
    local ref="$HERE/refs/$(printf 'parity_A_%s_mtp0.tokens' "$layout")"
    local refrun="$WORK/ref_run_${layout}.sh"
    sed "s/__LAYOUT__/$layout/" "$refscript" >"$refrun"
    if [ "$DRY" = 1 ]; then
      log "DRY reference tokens for A/$layout:"; sed 's/^/    | /' "$refrun" >&2; continue
    fi
    log "reference tokens: A/$layout (128 greedy tokens, eager)"
    local referr="$WORK/ref_run_${layout}.err"
    if ! rsh 'bash -s' <"$refrun" >"$ref" 2>"$referr"; then
      log "reference run for A/$layout failed; last lines of stderr:"; tail -15 "$referr" >&2
      die "cannot record reference tokens for A/$layout (was the box idle? see above)"
    fi
    if [ ! -s "$ref" ]; then
      log "reference run for A/$layout produced no TOKENS line; last lines of stderr:"; tail -15 "$referr" >&2
      die "empty reference for A/$layout — refusing to build a bench with parity silently disabled"
    fi
  done

  if [ "$PARITY_1M" = 1 ]; then
    [ -f "$OUT/prompts/ids.csv" ] || die "--parity-1m needs $OUT/prompts/ids.csv (run prepare)"
    for layout in ${LAYOUTS//,/ }; do
      local ref="$HERE/refs/$(printf 'parity_B_%s_mtp0.tokens' "$layout")"
      if [ "$DRY" = 1 ]; then echo "# would record 1M parity reference for $layout (hours)"; continue; fi
      log "1M parity reference for $layout (hours)"
      rsh "CUDA_VISIBLE_DEVICES=\$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -2 | paste -sd, -) \
           LD_LIBRARY_PATH=$CUDA_REMOTE/lib timeout 21600 $REF_BIN generate $MODEL_DIR \
           --tokens-file $OUT/prompts/ids.csv --prompt . --raw --mode nvfp4 --kv q4 --ctx 1048576 --mtp 0 \
           --temp 0 --max-tokens 8 --embed-host --pp2 --pp2-layout $layout --no-graph" 2>/dev/null \
        | grep '^TOKENS:' >"$ref" || true
      [ -s "$ref" ] || log "WARN: empty 1M reference for $layout"
    done
  fi
}

cmd_run() {
  guard_remote
  mkdir -p "$OUT"
  local RO="$SCRATCH/results/$(basename "$OUT")"
  local envf="$WORK/bench.env" binf="$REMOTE_BIN"
  if [ "$DRY" = 1 ]; then binf=/bin/true; fi
  {
    printf 'BRANCH=%s\n' "$(q "$BRANCH")"
    printf 'COMMIT=%s\n' "$(q "$COMMIT")"
    printf 'BIN=%s\n' "$(q "$binf")"
    printf 'MODEL=%s\n' "$(q "$MODEL_DIR")"
    printf 'OUT=%s\n' "$(q "$RO")"
    printf 'CUDA_REMOTE=%s\n' "$(q "$CUDA_REMOTE")"
    printf 'CVD=%s\n' "$(q "$CVD")"
    printf 'CLASSES=%s\n' "$(q "$CLASSES")"
    printf 'LAYOUTS=%s\n' "$(q "$LAYOUTS")"
    printf 'RUNS=%d\nRUNS_B=%d\n' "$RUNS" "$RUNS"
    printf 'TOKENS_A=%d\nTOKENS_B=%d\n' "$TOKENS_A" "$TOKENS_B"
    printf 'KV_A=%s\n' "$(q "$KV_A")"
    printf 'ALLOW_SLOW_PREFILL=%d\n' "$ALLOW_SLOW_PREFILL"
    printf 'PREFILL_LADDER=%s\n' "$(q "$PREFILL_LADDER")"
    printf 'PROMPT_A=%s\n' "$(q "Write a Python LRU cache with tests.")"
    printf 'CSV_1M=%s\n' "$(q "$RO/prompts/ids.csv")"
    printf 'REFS=%s\n' "$(q "$RO/refs")"
    printf 'NEEDLE_ANSWER=%s\n' "$(q "MAGENTA-FALCON-7412")"
    printf 'NEEDLE_TOKENS=%d\n' "$( [ -f "$OUT/prompts/ids.csv" ] && sed 's/,/\n/g' "$OUT/prompts/ids.csv" | grep -c . || echo 0 )"
    printf 'DRY=%d\nSKIP_GUARD=0\n' "$DRY"
  } >"$envf"

  write_remote_runner
  if [ "$DRY" = 1 ]; then
    log "DRY: remote command shape:"
    echo "  rsync -a $envf $IRON_HOST:$OUT/bench.env"
    echo "  rsync -a $HERE/refs/ $IRON_HOST:$OUT/refs/"
    echo "  ssh $IRON_HOST \"BENCH_ENV=$OUT/bench.env bash $SCRATCH/bench_remote.sh\""
    log "DRY: runner output follows (no binary is executed)"
    BENCH_ENV="$envf" bash "$WORK/bench_remote.sh"
    return 0
  fi

  # Log every reference we are about to compare against, with hash and age. A reference
  # written moments ago may still have been mid-flight when it was copied, which produces
  # a false parity failure; make that visible instead of mysterious.
  local _lay _rf _age
  for _lay in ${LAYOUTS//,/ }; do
    _rf="$HERE/refs/$(printf 'parity_A_%s_mtp0.tokens' "$_lay")"
    if [ -f "$_rf" ]; then
      _age=$(( $(date +%s) - $(stat -c %Y "$_rf") ))
      log "ref A/$_lay: sha=$(sha1sum "$_rf" | cut -d' ' -f1 | cut -c1-8) age=${_age}s ids=$(sed 's/^TOKENS:[[:space:]]*//' "$_rf" | tr ',' '\n' | grep -c .)"
      [ "$_age" -lt 120 ] && log "WARN: ref A/$_lay was written ${_age}s ago - re-run 'ref' if parity looks wrong"
    else
      log "ref A/$_lay: MISSING - parity will be na for this layout"
    fi
  done

  rsh "mkdir -p $RO/prompts $RO/refs $RO/logs"
  rsync -a "$envf" "$IRON_HOST:$RO/bench.env"
  rsync -a "$HERE/refs/" "$IRON_HOST:$RO/refs/"
  if [ -d "$OUT/prompts/chunks" ]; then rsync -a "$OUT/prompts/chunks/" "$IRON_HOST:$RO/prompts/chunks/"; fi
  if [ -f "$OUT/prompts/ids.csv" ]; then rsync -a "$OUT/prompts/ids.csv" "$IRON_HOST:$RO/prompts/ids.csv"; fi
  rsync -a "$WORK/bench_remote.sh" "$IRON_HOST:$SCRATCH/bench_remote.sh"

  log "running on $IRON_HOST — class B/C can take hours; use tmux on the driver"
  rsh "BENCH_ENV=$RO/bench.env bash $SCRATCH/bench_remote.sh" || log "remote runner exited non-zero; pulling whatever landed"
  rsync -a "$IRON_HOST:$RO/" "$OUT/" || log "WARN: pull-back failed"
  log "rows: $OUT/runs.jsonl"
}

cmd_profile() {
  case "$PROFILE_KIND" in
    check)
      if [ "$DRY" = 1 ]; then echo "ssh $IRON_HOST 'ls -l $NSYS_REMOTE; $NCU_REMOTE --version; $NCU_REMOTE --list-sets'"; return 0; fi
      rsh "ls -l $NSYS_REMOTE 2>&1 || echo 'nsys: NOT INSTALLED'
           $NCU_REMOTE --version 2>&1 | head -3
           $NCU_REMOTE --list-sets 2>&1 | head -12
           echo '--- perf-counter policy'
           grep -i profiling /proc/driver/nvidia/params 2>/dev/null || echo 'no /proc/driver/nvidia/params entry'
           echo '--- user-level ncu probe (expected to fail when RmProfilingAdminOnly=1)'
           $NCU_REMOTE --query-metrics-mode suffix --metrics sm__pipe_tensor 2>&1 | head -3"
      ;;
    nsys) cat <<EOF
# (a) nsys timeline of a 32-token generation.
# nsys is NOT installed on iron (\`which nsys\` fails; nothing named nsys on the root fs).
# User-local install keeps ssh read-only and matches the existing nsight-compute layout:
#   scp NsightSystems-linux-public-2026.4.*.run gpu-host:/home/user/scratch/tools/
#   ssh iron 'cd /home/user/scratch/tools && sh NsightSystems-*.run --accept -- -b'
CUDA_VISIBLE_DEVICES=<uuid0>,<uuid1> LD_LIBRARY_PATH=/opt/cuda/lib \\
$NSYS_REMOTE profile --force-overwrite true -o $OUT/nsys-32tok \\
  --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --stats=false \\
  $REMOTE_BIN generate $MODEL_DIR --prompt "Write a Python LRU cache with tests." --raw \\
    --mode nvfp4 --kv q4 --ctx 4096 --mtp 0 --temp 0 --max-tokens 32 \\
    --embed-host --pp2 --pp2-layout reverse
$NSYS_REMOTE stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum \\
  --force-export=true $OUT/nsys-32tok.nsys-rep
# Weight load (~6 s) dominates the wall clock; the 32 decode steps are ~0.3 s.
# Deliverable rows: cuda_gpu_kern_sum per GPU (two device rows) and
# cuda_gpu_mem_time_sum -- look for "CUDA memcpy PtoP", the 2 ownership transitions
# of the reverse layout (5 for 12:12).
EOF
      ;;
    ncu) cat <<EOF
# (b) ncu per-kernel metrics for the top-5 kernels by time.
# ncu 2026.4.0 IS installed at $NCU_REMOTE (not on PATH).
#
# ADMIN REQUIRED: /proc/driver/nvidia/params has RmProfilingAdminOnly: 1, so a
# plain user run dies with ERR_NVGPUCTRPERM (verified on iron). The previous
# audit's ncu-*.csv are root-owned because it ran \`sudo bash profile_l2.sh\`.
# Profiling is therefore OUTSIDE the read-only-ssh rule and needs explicit
# approval; \`sudo\` on a live host is not something this harness does by itself.
#
# Step 1 — rank kernels (--set basic = 230 metrics, cheap on a 2-token run):
CUDA_VISIBLE_DEVICES=<uuid0>,<uuid1> LD_LIBRARY_PATH=/opt/cuda/lib \\
$NCU_REMOTE --set basic --launch-count 40 --cache-control none --clock-control none \\
  --csv --page raw -o $OUT/ncu-basic \\
  $REMOTE_BIN generate $MODEL_DIR --prompt "Write a Python LRU cache with tests." --raw \\
    --mode nvfp4 --kv q4 --ctx 4096 --mtp 0 --temp 0 --max-tokens 2 --embed-host --pp2 --pp2-layout reverse
# Step 2 — targeted metrics on those kernels, one launch each:
# (all names below verified present in this install's section/metric database:
#  pkg/sections/*.section, pkg/host/target-linux-x64/GpuMetrics/gb20x.config)
CUDA_VISIBLE_DEVICES=<uuid0>,<uuid1> LD_LIBRARY_PATH=/opt/cuda/lib \\
$NCU_REMOTE --replay-mode kernel --cache-control none --clock-control none \\
  --kernel-name-base demangled \\
  --kernel-name 'regex:moe_(up|down)_tc_kernel|qkvrg_fused_nvfp4_mma_kernel|lm_head_nvfp4_mma_stage1_kernel|global_attn_bulk_splitk_kernel' \\
  --launch-skip 8 --launch-count 4 --csv --page raw -o $OUT/ncu-top5 \\
  --metrics gpu__time_duration.sum,\\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\\
sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,\\
sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed,\\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\\
lts__t_sector_hit_rate.pct,\\
l1tex__t_sector_hit_rate.pct,\\
sm__warps_active.avg.pct_of_peak_sustained_active,\\
launch__registers_per_thread,\\
launch__shared_mem_per_block_static,\\
launch__shared_mem_per_block_dynamic,\\
launch__occupancy_limit_registers,\\
launch__occupancy_limit_shared_mem,\\
launch__occupancy_limit_warps,\\
launch__occupancy_limit_blocks,\\
smsp__sass_inst_executed_op_local_ld.sum,\\
smsp__sass_inst_executed_op_local_st.sum \\
  $REMOTE_BIN generate $MODEL_DIR --prompt "Write a Python LRU cache with tests." --raw \\
    --mode nvfp4 --kv q4 --ctx 4096 --mtp 0 --temp 0 --max-tokens 2 --embed-host --pp2 --pp2-layout reverse
# Budget: 17 metrics vs --set basic 230 (1 pass-ish), --set detailed 1,151,
# --set full 9,183 estimated metrics (ncu --list-sets on iron). With ~30 replay
# passes per launch, full costs minutes per kernel launch and hundreds of GB of
# re-run work: not affordable across 5 kernels x 48 visits. Use the list above.
# --devices 0 restricts collection to CUDA0 (the 36-visit graph segment).
# Graph capture is supported, but ncu serializes graph nodes; take per-kernel
# numbers from the eager variant (--no-graph) and overlap from nsys.
EOF
      ;;
    resusage) cat <<EOF
# static register / shared / spill audit — no GPU, no profiler replay
ssh $IRON_HOST '$CUDA_REMOTE/bin/cuobjdump -res-usage $REMOTE_BIN' > res-usage.txt
grep -c 'LOCAL:0' res-usage.txt            # 368/368 means zero local-memory spills
grep -B2 -A6 'moe_down_tc' res-usage.txt | head -40
EOF
      ;;
    *) die "--profile-kind expects check|nsys|ncu|resusage" ;;
  esac
}

cmd_summarize() {
  local dir=""
  if [ -n "${OUT:-}" ] && [ -f "$OUT/runs.jsonl" ]; then dir="$OUT"; fi
  if [ -z "$dir" ]; then dir="$(ls -1dt "$HERE"/results/*/ 2>/dev/null | head -1)"; fi
  [ -n "$dir" ] && [ -f "$dir/runs.jsonl" ] || die "no runs.jsonl (pass --dir DIR or run first)"
  python3 - "$dir/runs.jsonl" <<'PY'
import collections, json, statistics, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
good = [r for r in rows if r["extra"]["status"] in ("ok", "warn")]
print("| class | ctx | layout | graphs | mtp | n | median tok/s | min-max | prefill ms | peak VRAM g0/g1 MiB | parity | needle |")
print("|---|---|---|---|---|---:|---:|---|---:|---|---|---|")
g = collections.defaultdict(list)
for r in good:
    g[(r["class"], r["ctx"], r["extra"]["layout"], r["extra"]["graphs"], r["mtp"])].append(r)
for k in sorted(g):
    rs = g[k]; sp = [x["tok_s"] for x in rs if x["tok_s"] > 0]
    pf = statistics.median([x["prefill_ms"] for x in rs]) if rs else 0.0
    par = {x["parity_ok"] for x in rs}
    pars = "n/a" if par == {None} else ("PASS" if par == {True} else ("FAIL" if par == {False} else "mixed"))
    nd = {x["extra"].get("needle_hit") for x in rs} - {None}
    nds = "n/a" if not nd else ("HIT" if nd == {1} else ("MISS" if nd == {0} else "mixed"))
    print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {len(sp)} | "
          f"{(statistics.median(sp) if sp else 0):.2f} | "
          f"{(min(sp) if sp else 0):.2f}-{(max(sp) if sp else 0):.2f} | {pf:.0f} | "
          f"{max(x['peak_vram_gpu0_mib'] for x in rs)}/{max(x['peak_vram_gpu1_mib'] for x in rs)} | {pars} | {nds} |")
bad = [r for r in rows if r["extra"]["status"] not in ("ok", "warn")]
if bad:
    print("\nfailed / skipped / dry rows:")
    for r in bad:
        print(f"- {r['class']} {r['extra']['layout']} g{r['extra']['graphs']} mtp{r['mtp']}: {r['extra']['status']} {r['extra']['note']}")
PY
}

case "$CMD" in
  matrix)     write_remote_runner
              BENCH_ENV=/dev/null BRANCH="$BRANCH" COMMIT="$COMMIT" OUT=/tmp/a8 OUT_DRY=1 \
              BIN=/bin/true MODEL=/dev/null CSV_1M=/dev/null REFS=/tmp PROMPT_A=x NEEDLE_ANSWER=x NEEDLE_TOKENS=0 \
              CLASSES="$CLASSES" LAYOUTS="$LAYOUTS" RUNS="$RUNS" TOKENS_A="$TOKENS_A" TOKENS_B="$TOKENS_B" \
              KV_A="$KV_A" PREFILL_LADDER="$PREFILL_LADDER" SKIP_GUARD=1 PRINT_MATRIX_ONLY=1 \
              bash "$WORK/bench_remote.sh" ;;
  preflight)  cmd_preflight ;;
  guard)      guard_remote && log "guard: clear to run" ;;
  sync)       cmd_sync ;;
  build)      cmd_build ;;
  prepare)    cmd_prepare 1046000 ;;
  ref)        cmd_ref ;;
  run)        cmd_run ;;
  profile)    cmd_profile ;;
  summarize)  cmd_summarize ;;
  all)        cmd_preflight; cmd_sync; cmd_build; cmd_prepare 1046000; cmd_ref; cmd_run; cmd_summarize ;;
  *)          sed -n '2,44p' "$SELF"; exit 1 ;;
esac
