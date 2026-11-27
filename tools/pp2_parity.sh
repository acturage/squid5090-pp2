#!/bin/sh
# PP2 correctness gate: single-GPU frozen binary vs two-GPU layer-split binary.
# Usage: tools/pp2_parity.sh [MODEL_DIR] [BASELINE_BIN] [PP2_BIN]
set -eu

MODEL_DIR=${1:-/home/iron/models/inkling-2-mini}
BASELINE_BIN=${2:-/home/iron/Projects/squid5090/bin/squid5090-3ee093c}
PP2_BIN=${3:-/home/iron/Projects/squid5090-pp2/zig-out/bin/squid5090}

PROMPT='Write a Python function that returns the nth Fibonacci number.'
COMMON="--mode nvfp4 --kv q4 --ctx 32768 --mtp 0 --temp 0 --max-tokens 64 --embed-host"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

run_baseline() {
    "$BASELINE_BIN" generate "$MODEL_DIR" --prompt "$PROMPT" $COMMON >"$TMP/base.log" 2>&1
    grep '^TOKENS:' "$TMP/base.log" >"$TMP/base.tokens"
}

run_pp2() {
    "$PP2_BIN" generate "$MODEL_DIR" --prompt "$PROMPT" $COMMON --pp2 --no-graph >"$TMP/pp2.log" 2>&1
    grep '^TOKENS:' "$TMP/pp2.log" >"$TMP/pp2.tokens"
}

run_baseline
run_pp2

if ! grep -qE '\[pp2\] devices=0,1 (layout=(12:12|6:12:6-reverse)|split=12:12)' "$TMP/pp2.log"; then
    echo 'FAIL: PP2 marker missing; --pp2 was not implemented or did not run.'
    grep '\[pp2\]' "$TMP/pp2.log" || true
    exit 1
fi

if ! cmp -s "$TMP/base.tokens" "$TMP/pp2.tokens"; then
    echo 'FAIL: greedy token parity differs.'
    printf 'baseline: '; cat "$TMP/base.tokens"
    printf 'pp2:      '; cat "$TMP/pp2.tokens"
    exit 1
fi

base_ms=$(sed -n 's/.*decode=\([0-9.]*\)ms.*/\1/p' "$TMP/base.log" | head -1)
pp2_ms=$(sed -n 's/.*decode=\([0-9.]*\)ms.*/\1/p' "$TMP/pp2.log" | head -1)
echo "PASS: PP2 greedy token parity. decode base=${base_ms}ms pp2=${pp2_ms}ms"
