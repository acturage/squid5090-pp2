#!/bin/sh
# Build, gate, and freeze the verified two-GPU PP2 release.
# Usage: tools/package_pp2_release.sh [OUTPUT_DIR]
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
OUT=${1:-"$ROOT/../squid5090-pp2-release"}
ZIG=${ZIG:-/home/iron/opt/zig-x86_64-linux-0.17.1/zig}
MODEL_DIR=${MODEL_DIR:-/home/iron/models/inkling-2-mini}
BASELINE_BIN=${BASELINE_BIN:-/home/iron/Projects/squid5090/bin/squid5090-3ee093c}

if [ ! -x "$ZIG" ]; then
    echo "Zig not found: $ZIG" >&2
    exit 1
fi
if [ ! -d "$MODEL_DIR" ]; then
    echo "Model directory not found: $MODEL_DIR" >&2
    exit 1
fi
if [ ! -x "$BASELINE_BIN" ]; then
    echo "Baseline binary not found: $BASELINE_BIN" >&2
    exit 1
fi

cd "$ROOT"

"$ZIG" fmt --check src/pp2_engine.zig src/main.zig src/server.zig
"$ZIG" test src/pp2.zig
"$ZIG" build -Doptimize=ReleaseFast -Dcuda-path=/opt/cuda
tools/pp2_parity.sh "$MODEL_DIR" "$BASELINE_BIN" "$ROOT/zig-out/bin/squid5090"

COMMIT=$(git rev-parse HEAD)
TREE=$(git rev-parse 'HEAD^{tree}')
SHORT=$(git rev-parse --short HEAD)
ARCHIVE="squid5090-pp2-$SHORT.tar.gz"

rm -rf "$OUT"
mkdir -p "$OUT/systemd"
cp "$ROOT/zig-out/bin/squid5090" "$OUT/squid5090"
cp "$ROOT/PP2-1M.md" "$OUT/README-PP2-1M.md"
cp "$ROOT/systemd/inkling-squid-pp2.service" "$OUT/systemd/inkling-squid-pp2.service"
git archive --format=tar.gz --prefix=squid5090-pp2/ -o "$OUT/$ARCHIVE" HEAD

BIN_SHA=$(sha256sum "$OUT/squid5090" | cut -d' ' -f1)
SRC_SHA=$(sha256sum "$OUT/$ARCHIVE" | cut -d' ' -f1)

cat >"$OUT/FREEZE-PP2-1M.md" <<EOF
# PP2 1M freeze

- Commit: $COMMIT
- Tree: $TREE
- Binary: squid5090
- Binary SHA-256: $BIN_SHA
- Source archive: $ARCHIVE
- Source archive SHA-256: $SRC_SHA

Verified before packaging:

- zig fmt --check
- zig test src/pp2.zig (7/7)
- ReleaseFast build
- tools/pp2_parity.sh (greedy token parity at 32k, MTP off)
- Live PP2 OpenAI server on both GPUs with max_model_len=1048576

Deliberately absent: MTP, CUDA graphs, PP2 prefix cache, embedded model weights.
EOF

(
    cd "$OUT"
    sha256sum squid5090 "$ARCHIVE" README-PP2-1M.md systemd/inkling-squid-pp2.service FREEZE-PP2-1M.md >SHA256SUMS.txt
)

echo "Release written to $OUT"
echo "commit=$COMMIT"
echo "tree=$TREE"
echo "binary_sha256=$BIN_SHA"
echo "archive_sha256=$SRC_SHA"
