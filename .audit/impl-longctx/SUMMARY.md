# impl-longctx — making long-context prefill measurable on PP2

Commits on `feat/longctx-pp2` (from `p0-gpu-profile`):

1. `longctx: real PP2 fill with per-chunk timings, summary and guard rails`
2. `recall: planted-marker retrieval verification over one PP2 fill`

`longctx` used to reject `--pp2` (`src/main.zig`), so every 1M prefill number in
the docs was an extrapolation (`docs/audit-2026-11-27/a8-bench.md`, OPT-111).
It now runs the production PP2 prefill loop and reports every chunk. The new
`recall` mode adds retrieval verification: markers planted at token depths, KV
population per device/visit, and one separate greedy query per marker.

Nothing in `cuda/kernels*`, the batched per-8 switch, or the decode path was
changed. All new prefill-loop work is gated on `PP2Engine.prefill_observer`,
which only `longctx`/`recall` install; serve/generate/bench/kld see a null
observer. Single-GPU `longctx` is byte-identical when `--pp2` is absent.

## 1. Chunk-level fill benchmark (`longctx --pp2`)

Per chunk, on stdout:

```
[longctx] chunk=0 tokens=8 cumulative=8 chunk_ms=33.431 chunk_tok_s=239.3 vram_gpu0=8246MiB vram_gpu1=7939MiB path=per-8
{"chunk":0,"tokens":8,"cumulative":8,"ms":33.431,"tok_s":239.30,"vram_mib":[8246,7939],"path":"per-8"}
```

Then a summary:

```
=== LONGCTX PP2 SUMMARY ===
  layout=6:12:6-reverse kv=q4 ctx=1048576 prompt_tokens=1048575
  chunks=131072 tokens_filled=1048575 chunk_tokens=8 (min=8 max=8) path=per-8 SQUID_NO_TC_PREFILL=unset
  total_ms=... overall_tok_s=...
  first_chunk_tok_s=... last_chunk_tok_s=... last/first=...
  peak_vram_gpu0=...MiB peak_vram_gpu1=...MiB
  engine_prefill_ms=... (context reset + first-token copyback included)
```

- `vram_*` is `cudaMemGetInfo` sampled after both pipeline streams complete, so
  it belongs to that chunk and includes the CUDA context (the number that
  predicts an OOM), not just the engine arena.
- `path` is derived from the observed chunk size, so it becomes `batched`
  automatically when the batched prefill branch merges.
  `SQUID_NO_TC_PREFILL` still wins and is printed.
- No prompt given -> a deterministic synthetic filler of `ctx-1` tokens.
- One process, no reset between chunks; the summary's first-vs-last tok/s is
  the accumulated-context slowdown, un-averaged.

Commands (reverse 6/12/6, the service layout):

```sh
ssh iron 'export LD_LIBRARY_PATH=/opt/cuda/lib; B=/home/iron/scratch/feat_longctx-pp2/src/zig-out/bin/squid5090
  $B longctx /home/iron/models/inkling-2-mini --mode nvfp4 --kv q4 --ctx 65536   --pp2 --pp2-layout reverse > lc_64k.log
  $B longctx /home/iron/models/inkling-2-mini --mode nvfp4 --kv q4 --ctx 262144  --pp2 --pp2-layout reverse > lc_256k.log
  $B longctx /home/iron/models/inkling-2-mini --mode nvfp4 --kv q4 --ctx 524288  --pp2 --pp2-layout reverse > lc_512k.log
  $B longctx /home/iron/models/inkling-2-mini --mode nvfp4 --kv q4 --ctx 1048576 --pp2 --pp2-layout reverse > lc_1m_reverse.log'
```

Same for the other layout: `--pp2-layout 12:12` -> `lc_1m_12-12.log`.
Useful variants: `--tokens-file ids.csv` (real prompt, token CSV),
`SQUID_NO_TC_PREFILL=1 $B longctx ...` (force the exact per-8 path and see it in
`path=`). 1M at 8 tokens/chunk is 131,072 chunks and ~262k lines: always
redirect to a file.

## 2. Retrieval verifier (`recall --pp2`)

What it does, in one process:

1. Tokenizes a token-dense filler, then splices one unique
   `RECALL-<depth>-<8 hex>` marker per `--depths` entry **in token space**, at
   exactly that token index. Filler tokens still come from the real tokenizer;
   the realised depth is re-found by searching the final token stream and any
   delta is printed. Marker hex is deterministic and written to the sidecar.
2. Fills the haystack once through the same instrumented prefill loop, then
   asserts `tokens_filled == haystack` (requirement 1: tokens were processed).
3. Snapshots the whole context (local recurrent state + global-KV prefix, per
   device, host RAM) and restores it before **each** query, so every marker is
   asked separately and no query inherits the previous query's tokens.
4. Prints per-visit KV population:

```
[recall-kv] gpu=0 visit=23 global populated=1048415/1048576 kv_cap=1048576
[recall-kv] gpu=0 visit=22 local populated=1280/1048576 window=1280 ring_head=255 live_slots=1280
```

   A global visit short of the haystack length is a loud `RECALL FAIL` and a
   non-zero exit; local visits are checked against `min(len, window)` and
   `len % window` (ring head).
5. Decodes each answer greedily (temperature forced to 0) and checks the exact
   hex. Output per depth, plus `--markers-out` JSONL ground truth:

```
[recall] depth=1046528 realised=1046528 marker=RECALL-1046528-xxxxxxxx hit=YES answer=" RECALL-1046528-xxxxxxxx."
{"depth":1046528,"realised_depth":1046528,"marker":"RECALL-1046528-xxxxxxxx","hex":"xxxxxxxx","hit":true,"answer":"..."}
```

Exit code is 0 only when every marker hit **and** the KV population is complete.

Commands:

```sh
ssh iron 'export LD_LIBRARY_PATH=/opt/cuda/lib; B=/home/iron/scratch/feat_longctx-pp2/src/zig-out/bin/squid5090
  $B recall /home/iron/models/inkling-2-mini --mode nvfp4 --kv q4 --ctx 65536   --pp2 --pp2-layout reverse \
     --depths 1024,32768,63488 --markers-out mk_64k.jsonl  > rc_64k.log
  $B recall /home/iron/models/inkling-2-mini --mode nvfp4 --kv q4 --ctx 262144  --pp2 --pp2-layout reverse \
     --depths 1024,65536,131072,261000 --markers-out mk_256k.jsonl > rc_256k.log
  $B recall /home/iron/models/inkling-2-mini --mode nvfp4 --kv q4 --ctx 524288  --pp2 --pp2-layout reverse \
     --depths 1024,65536,262144,523000 --markers-out mk_512k.jsonl > rc_512k.log
  $B recall /home/iron/models/inkling-2-mini --mode nvfp4 --kv q4 --ctx 1048576 --pp2 --pp2-layout reverse \
     --depths 1024,65536,262144,524288,786432,1046528 --markers-out mk_1m.jsonl > rc_1m_reverse.log'
```

Swap `reverse` for `12:12` for the other layout. `--refill` drops the snapshot
and re-fills once per depth: correct at any ctx, N x the fill cost; use it when
host RAM for the snapshot is unavailable.

The haystack is `ctx-161` tokens (161 reserved for question+answer, which the
generation guard requires), so at `--ctx 1048576` the fill is 1,048,415 tokens
and the deepest marker (`ctx-2048`) sits inside it.

## 3. Verification status — timing unverified

Verified on iron (zig 0.17.1, `-Doptimize=ReleaseFast`, `LOCAL:0 368`):

- clean build after each commit;
- CPU-only CLI: usage text lists both modes; `--pp2-layout nope` exits 1 with
  its message; `tokenize /nonexistent` exits 1 before any GPU work;
- `longctx --pp2` smoke, ctx 4096, reverse: 512 chunks over 4,095 tokens,
  8.96 s (~457 tok/s), peak 8246/7939 MiB, JSONL parsed clean;
- `recall` smoke, ctx 4096, depths 1024/3000: 3,935-token fill, 2/2 markers
  retrieved, `kv_population=ok`, sidecar written, exit 0.

**Timing numbers at 64K/256K/512K/1M are unverified.** The batched-prefill agent
owns these cards; only the short 4K smoke runs above were taken, during a gap
when both GPUs were idle. At ~400 tok/s the per-8 path needs roughly 45-70
minutes for a 1M fill, so every long command above is prepared, not measured.
Retrieval quality at depth is likewise unverified beyond 4K.

## 4. Limits and honest failure modes

- **1M VRAM on reverse is thin.** Measured load at 1M is 14,404 MiB on the
  middle card of 15.5 GiB usable (`PP2-1M.md`), ~1.9 GiB headroom. The verifier
  never reduces ctx: `longctx`/`recall` preflight both cards and refuse to
  start below 32 MiB free, naming the GPU and `chunk=0`. An arena `cudaMalloc`
  failure at init happens before any chunk exists (one allocation per device);
  there is no chunk to name, so that path is covered by the preflight, not by
  the chunk hook. A future mid-run allocator must set the same
  `prefill_abort_chunk/device/rc` fields.
- **Chunk hook fails soft.** A failed `cudaMemGetInfo` mid-run aborts the fill
  with `[pp2] VRAM query failed ... chunk=N gpu=G rc=R` and a `[longctx] fill
  aborted at chunk=...` line + non-zero exit; it never panics.
- **Per-8 only on this branch.** This tree has only the per-8 PP2 prefill loop;
  the batched path lives on `feat/prefill-boundary` (and has a >752-token
  correctness bug being fixed). `path=` reports what actually ran, so merging
  that branch needs no change here except the same one-line hook call in its
  batched loop.
- **KV population is the engine's position counter**, not a byte readback: it
  proves how many positions the loop advanced and that the ring geometry is
  consistent, not that every K/V byte is non-zero (q4 bytes may legitimately be
  zero).
- **Snapshot host RAM at 1M** is ~8.7 GiB of global KV prefixes (8 global
  visits x 1088 B/token) plus ~250 MiB local state; the exact per-GPU MiB are
  printed before allocation. `--refill` is the fallback.
