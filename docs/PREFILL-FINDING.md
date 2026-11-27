# Batched prefill — the finding, the block, the acceptance bar

Status: **the single highest-priority engineering item in PP2.** Correctness is NOT established
above 752 prompt tokens, and no 1M fill has ever been measured. Treat the speed number below as
a kernel measurement, not a system result, until both are closed.

## What is wrong today

`src/pp2_engine.zig:532` feeds every non-final prompt chunk as `min(remaining, 8)` tokens through
the **decode** execution chain — ~57 kernel launches per token, 131,072 iterations for a 1M fill.
The batched path (`p_wgemm_kernel`, multi-stage grouped MoE GEMM, already compiled in the fork)
is unreachable from `--pp2`: it is only wired into the single-GPU `Engine.generate`.

## Measured (iron, 2x RTX 5060 Ti, reverse 6/12/6, ctx 8192, 4096-token prompt)

| path | prefill | throughput |
|---|---|---|
| per-8 exact (`SQUID_NO_TC_PREFILL=1`) | 12,106 ms | 338 tok/s |
| batched (`feat/prefill-boundary`) | **992 ms** | **4,127 tok/s** |

12.5x. The 1M projection (52 min -> ~4 min) is a **linear extrapolation from 4,096 tokens, not a
measurement** — larger contexts add global-attention work, KV traffic and cache pressure, so the
real curve must be measured (see OPT-111 / `longctx --pp2`).

## The correctness block — a tile-remainder condition, not a length limit

Single-GPU (no `--pp2`) and the per-8 PP2 path agree with each other; batched diverges. The trigger
is not the prompt length but the length of the batched chunk:

| prompt | batched chunk | chunk mod 256 | verdict |
|---|---|---|---|
| 256 | 248 | 248 | **OK** (zero full tiles) |
| 512 | 504 | 248 | MISMATCH |
| 760 | 752 | 240 | OK |
| 768 | 760 | 248 | MISMATCH |
| 776 | 768 | 0 | OK |
| 784 / 792 / 800 | 776 / 784 / 792 | 8 / 16 / 24 | OK |
| 1024 | 1016 | 248 | MISMATCH |
| 1032 | 1024 | 0 | OK |
| 2048 | 2040 | 248 | MISMATCH |
| 4096 | 2048 then 2040 | 0 then 248 | MISMATCH |

**Rule, against the per-8 reference: fails iff `chunk > 512` and `chunk % 256 == 248`.**

Why the threshold is 512 and not 256: `dispatch_wgemm_tm` selects the tile-M template by batch size
(`kernels_prefill.cu:1485-1501`), `TM=32` for `B <= 512` and `TM=128` for `B > 512`. Chunk 504 uses
TM=32 and passes; 760 / 1016 / 2040 use TM=128 and fail. So the defect lives in the **TM=128 tile
path** at a 248-token remainder, not in the batched chunking as such.

**Separate second bug, not to be conflated:** at n=512 the *per-8* PP2 path also diverges from
single-GPU (196997,825 vs 68014,146043), while at 768 and 1024 per-8 matches single-GPU. That is
PP2-specific and length-specific - it is not the tile bug, and comparing batched directly to
single-GPU mixes the two. Always compare batched against per-8; use single-GPU as a third opinion.

248 = 31 x 8, so the shape is a tail that consumes full 8-token slots and leaves the last slot of a
32-slot group unwritten, or a mask/loop bound derived from `chunk % 256` with an off-by-one. Suspect
every derivation of tile count, slot mask or loop bound from `batch_size / 256`, `/ 8`, `>> 8`,
`& 255` in `cuda/kernels_prefill.cu` and `cuda/kernels_common.cuh`.

## Acceptance bar (all required before this reaches the service)

1. Greedy token parity against **both** single-GPU and per-8 at 752, 760, 768, 776, 784, 792, 800,
   1024, 1536, 2048, 3072, 4096 — exact tokens, not similar text.
2. Three repeated runs per size (nondeterminism is real here: a PDL race already produced three
   different token streams from one binary).
3. Both layouts (reverse 6/12/6 and 12:12) and both GPU init orders.
4. 4,096-token prefill still under ~1.5 s.
5. A **real** filled 64K, 256K, 512K and 1M fill with per-chunk timing, not extrapolation.
6. Only then does batched prefill become the default behind `--pp2`.

## Method for the fix

Instrument the boundary, not just the visits: checkpoints A (chunk complete, before commit),
B (after commit, before tail), C (after the tail's first token), D (after all 8 tail tokens).
For each: hash, **first differing element index**, max abs/rel diff, shape/stride, owning device,
absolute position, ring head+length, stream/event deps. A hash localises; the first differing
index names the bug. The dump must not add stream syncs to the hot path — if enabling it makes the
failure disappear, that is a race finding in itself.
