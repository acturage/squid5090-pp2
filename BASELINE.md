# Measured baseline — iron, 2026-11-27

Everything here was executed, not estimated. Commands are copy-pasteable.

## Hardware (queried, `squid5090 gpuid -`)

| | GPU0 | GPU1 |
|---|---|---|
| name | NVIDIA GeForce RTX 5060 Ti | NVIDIA GeForce RTX 5060 Ti |
| compute capability | 12.0 | 12.0 |
| SMs | 36 | 36 |
| L2 | 32.0 MiB | 32.0 MiB |
| regs/SM | 65,536 | 65,536 |
| smem/SM | 100 KiB | 100 KiB |
| smem/block opt-in | 99 KiB | 99 KiB |
| max threads/SM | 1,536 | 1,536 |
| memory bus | 128-bit | 128-bit |
| nominal DRAM bw | 448 GB/s | 448 GB/s |
| usable VRAM | 15.5 GiB | 15.5 GiB |

Consequences that matter for kernel work:

- 99 KiB opt-in shared memory means upstream's 98–99 KiB multi-stage pipeline is *just*
  feasible and leaves zero headroom; such a block also pins occupancy at 1 block/SM.
- 36 CTAs = one full wave. Any grid of 144 CTAs is 4 waves; 576 CTAs is 16 waves. Wave
  quantisation, not occupancy, will govern most launch-geometry choices here.
- 1,536 threads/SM caps blocks at 48 warps/SM → a 256-thread block gives 6 blocks/SM max.

## Build + run

Build (iron, scratch copy — never the live tree):

    rsync -a --exclude .git --exclude zig-out --exclude .zig-cache ./ gpu-host:/home/user/scratch/<name>/
    ssh iron 'cd /home/user/scratch/<name> && /home/user/opt/zig-x86_64-linux-0.17.1/zig build -Doptimize=ReleaseFast -Dcuda-path=/opt/cuda'

Hardware probe (no VRAM, works while the box is busy):

    ./zig-out/bin/squid5090 gpuid -

## Baseline throughput, branch `p0-gpu-profile` (main + device probe only)

    squid5090 generate /home/user/models/inkling-2-mini \
      --prompt "Write a detailed Python implementation of an LRU cache with a doubly linked list and a hash map." \
      --mode nvfp4 --kv q4 --ctx 32768 --mtp 0 --temp 0 --max-tokens 32 \
      --embed-host --pp2 --pp2-layout reverse

    2026-11-27  [gen] prompt=34 gen=32 prefill=109.67ms decode=274.72ms speed=112.84 tok/s | mtp=0

## Layout comparison, same binary, same prompt (ctx 32768, 256 tokens, 3 runs, greedy)

| layout | median tok/s | min–max | prefill | graphs |
|---|---:|---|---:|---|
| `--pp2-layout reverse` (6/12/6) | **113.68** | 113.47–113.69 | 164.28 ms | on |
| `--pp2-layout 12:12` | **112.36** | 112.11–112.37 | 167.31 ms | **off** |

Two things follow. First, the layouts are within 1.2% of each other at 32k single-stream, so
12/12 is a usable baseline for anything involving concurrency and costs almost nothing in
single-stream decode. Second, **12/12 runs with `graphs=off`** — the graph capture path is
only wired for the 6/12/6 middle loop, so the two rows are not graph-for-graph comparable.
Any claim that "12/12 is slower" must say it is slower *without graphs* until a 12/12 capture
path exists.

Context: PP2-1M.md / SOURCE-INFO record 114.66 (baseline) / 113.36 (eager PP2) / 113.58
(graph PP2) tok/s for 512 generated tokens at 32k. A 32-token run carries more prefill
overhead per token, so 112.84 is consistent with no regression.

## Iron's state at fork time

- `inkling-squid-pp2.service`: inactive.
- Live tree `/home/user/Projects/squid5090-pp2-reverse` at ad59ef8 **plus uncommitted**
  changes to `cuda/kernels_prefill.cu`, `src/engine.zig`, `src/pp2_engine.zig`
  (the batched-prefill port) — frozen here as branch `wip-iron-live`.
- That uncommitted port **fails**: `peer_copy failed rc=1 dst_dev=1 src_dev=0 bytes=18432`
  → `CUDA runtime call failed with error_code=1` → panic at `src/pp2_engine.zig:888`
  in `generate_with_hint`, during the cross-device prefill state transfer. Earlier run
  (23:44) died the same way. So the batched prefill is not a working base as it stands.
- Another session was benchmarking that live tree during this work (a single-vs-PP2 parity
  comparison at ctx 32768). Coordinate before using iron for long runs.
