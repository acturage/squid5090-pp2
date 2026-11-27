set -Eeuo pipefail
export LD_LIBRARY_PATH=/opt/cuda/lib
CVD=$(systemctl --user cat inkling-squid-pp2.service 2>/dev/null | sed -n 's/^Environment=CUDA_VISIBLE_DEVICES=//p' | head -1 || true)
[ -n "$CVD" ] || CVD=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -2 | paste -sd, -)
export CUDA_VISIBLE_DEVICES="$CVD"
timeout 3600 /home/iron/scratch/p0-gpu-profile-ref/src/zig-out/bin/squid5090 generate /home/iron/models/inkling-2-mini --prompt Write\ a\ Python\ LRU\ cache\ with\ tests. --raw \
  --mode nvfp4 --kv q4 --ctx 4096 --mtp 0 --temp 0 --top-p 1.0 --top-k 0 \
  --max-tokens 128 --embed-host --pp2 --pp2-layout __LAYOUT__ --no-graph 2>/dev/null | grep '^TOKENS:'
