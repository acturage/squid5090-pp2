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

## The correctness block — current state (2026-11-27, revised twice)

**Two corrections have been made to this section, both from measurement:**

1. The `chunk % 256 == 248` rule is **disproved**. Retreating 8 tokens (chunk 760 -> 752) still
   fails at n=768, while the same chunk 752 *passes* at n=760. Same chunk, different outcome, so
   the residue is not causal.
2. The "per-8 also diverges at 512" claim is **withdrawn**. Measured three ways, 68014 vs 196997 is
   a near-tie whose argmax flips with KV format (logit margin +0.049 fp8, +0.26 per-8/fp8,
   -0.018 per-8/q4, -0.164 per-8/bf16). Per-8 and single-GPU agree to KL 0.0062. Batched is the
   outlier at KL 0.84-1.0 nats in every KV format (.audit/impl-logits512/SUMMARY.md, copied to
   docs/audit-2026-11-27/logits512.md).

**What is established now**

- The defect is in the **PP2 cross-device batched chunk** (`run_prefill_chunk_batched`), not in a
  chunk shape: single-GPU also runs a 504-token chunk at n=512 and is correct.
- It is already present in the **prefill output**: logits at position 511 are wrong before any
  sampling, and the state entering the final 8-token block is 5.12 off at the first GPU0 core
  visit (520-token control: 0.26, no element above 0.5).
- **256-aligned chunking fixes the small-shape cases**: with every batched chunk a whole number of
  256-token groups, batched == per-8 at 512, 768, 1024, 1536, 2048, 3072, 4096 and 8192, on random
  non-periodic prompts, both layouts, deterministic across repeats (branch `diag/retreat-248`,
  commit f343c45). It costs speed: 4,096 tokens 1,490 ms vs 983 ms unaligned.
- **A second, larger defect remains above 8,192**: at 16,384 and 32,768 the aligned path diverges
  again, and at 65,536 it degenerates to `220, 68051, 68051, 68051...` - first token right, then
  repetition, i.e. corrupted context rather than rounding. Prime suspect is the chunk-to-chunk
  carry (conv ring head / KV positions across successive chunks), not the tail handoff.

**Test-prompt warning, learned the hard way:** a periodic prompt (a block repeated) makes many
different contexts return the same argmax, which masks errors at one length and exposes them at
another. All of the above was re-derived on random non-periodic token streams; do not sweep
lengths with a repeating prompt.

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
