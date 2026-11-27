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
  if [ -n "$tl" ]; then R_SHA=$(printf '%s' "$tl" | sha1sum | cut -d' ' -f1); fi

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
