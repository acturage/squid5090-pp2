#!/usr/bin/env bash
# run_one.sh <n> <mode: pp2|per8|single> <tag> [from_pos] [binary]
# Waits for BOTH cards to be free (>15.4 GiB free each, no compute apps), runs one
# greedy generate with the state/logits dump on, retries on clash.
set -uo pipefail
n="$1"; mode="$2"; pre="$3"; from="${4:-999999}"
BIN="${5:-/home/iron/scratch/logits512/inst/src/zig-out/bin/squid5090}"
MODEL=/home/iron/models/inkling-2-mini
[ -f "/tmp/pf${n}.csv" ] || { echo "missing /tmp/pf${n}.csv"; exit 2; }
args=("$BIN" generate "$MODEL" --mode nvfp4 --kv "${KV:-auto}" --ctx 8192 --mtp 0 \
      --temp 0.0001 --top-p 1.0 --top-k 0 --max-tokens 1 --embed-host --raw \
      --tokens-file "/tmp/pf${n}.csv")
case "$mode" in
  pp2)    args+=(--pp2 --pp2-layout reverse) ;;
  per8)   args+=(--pp2 --pp2-layout reverse) ;;
  single) : ;;
  *) echo "bad mode"; exit 2 ;;
esac
[ "$mode" = per8 ] && export SQUID_NO_TC_PREFILL=1 || unset SQUID_NO_TC_PREFILL
export SQUID_STATE_DUMP="$pre" SQUID_STATE_DUMP_FROM="$from"

free_ok() {
  local apps free
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')
  [ -n "$apps" ] && return 1
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  while read -r m; do [ "$m" -lt 15400 ] && return 1; done <<< "$free"
  return 0
}
for attempt in 1 2 3 4 5; do
  for i in $(seq 1 120); do free_ok && break; sleep 5; done
  free_ok || { echo "GPU busy, giving up"; exit 3; }
  sleep 2
  rm -f "${pre}.rows.bin" "${pre}.rows.idx" "${pre}.bin" "${pre}.idx"
  start=$(date +%s)
  "${args[@]}" > "${pre}.log" 2>&1
  rc=$?; end=$(date +%s)
  if grep -q '^TOKENS:' "${pre}.log"; then
    echo "rc=$rc wall=$((end-start))s attempt=$attempt"
    grep -m1 '^TOKENS:' "${pre}.log"
    grep -m1 '^\[gen\]' "${pre}.log"
    echo -n "state records: "; grep -c '^\[state\]' "${pre}.log"
    ls -la "${pre}.rows.bin" 2>/dev/null
    exit 0
  fi
  echo "attempt $attempt failed rc=$rc: $(grep -m1 -E 'error_code|panic' "${pre}.log")"
  sleep 15
done
echo "FAILED after retries"; tail -5 "${pre}.log"; exit 1
