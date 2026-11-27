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

## The correctness block

Single-GPU (no `--pp2`) and the per-8 PP2 path agree with each other; batched diverges:

| prompt | batched prefix | exact tail | single-GPU | per-8 | batched |
|---|---|---|---|---|---|
| 752 | 744 | 8 | 52,155682 | same | **same** |
| 768 | 760 | 8 | 68014,146043 | same | **196997,825** |
| 1024 | 1016 | 8 | 68014,146043 | same | 196997,825 |
| 4096 | 2048 + 2040 | 8 | 68014,146043 | same | 196997,825 |

Above 752 the batched path keeps returning its short-context answer — it behaves as if the context
stopped growing. The structure (batched chunk + 8-token exact tail) is identical in the correct and
incorrect cases, so chunk size is not the cause. The suspect is the state handed from the batched
chunk to the trailing exact chunk: absolute position bookkeeping, short-conv ring commit, or the
residual/block carry.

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
