# 512-token prefill parity: which implementation is wrong, and where

Host `iron` (2x RTX 5060 Ti 16 GiB, CUDA 13.4, zig 0.17.1), model
`/home/user/models/inkling-2-mini`, `--mode nvfp4 --kv auto (=fp8) --ctx 8192
--mtp 0 --temp 0.0001 --top-p 1.0 --top-k 0 --max-tokens 1`, prompt
`/tmp/pf512.csv` (128-id block repeated 4x).

## Verdict

**The outlier is PP2 *batched*, not single-GPU and not PP2 per-8.**

- At 512 the two candidate tokens are a genuine near-tie in the correct
  implementations: `p(68014)=0.482` vs `p(196997)=0.459` — a **0.0488 logit**
  margin. Anything that perturbs the last-token state by ~0.05 flips the argmax.
- PP2 **batched** does not flip a tie, it *replaces the distribution*:
  `p(196997)=0.929`, `68014` demoted 2.40 nats, rank 3..5 reordered,
  `KL(per8‖batched) = 1.00` nats vs `KL(single‖per8) = 0.0062` nats (160x).
- So "the two PP2 paths agree" was never the case at 512 in this tree. The
  premise's `PP2 per-8 = 196997` reproduces **only** under `--kv q4`/`--kv bf16`,
  and there it is the near-tie flipping, not a defect: per-8's margin is −0.018
  (q4) / −0.164 (bf16), i.e. the two tokens are 0.02–0.16 nats apart, while
  batched's margin is 2.5–2.8 nats in every KV format.

## Three-way table, final prompt position (token 512 of 512), pre-sampling

| impl | rank | token | logit | prob | gap rank1-rank2 | greedy token |
|---|---|---|---:|---:|---:|---|
| single-GPU (no `--pp2`) | 1 | **68014** | 29.241 | 0.482 | +0.0488 | 68014 |
| | 2 | 196997 | 29.192 | 0.459 | | |
| | 3 | 151029 | 25.866 | 0.0165 | | |
| | 4 | 198 | 25.461 | 0.0110 | | |
| | 5 | 63 | 24.927 | 0.00645 | | |
| PP2 per-8 (`SQUID_NO_TC_PREFILL=1`) | 1 | **68014** | 29.309 | 0.527 | +0.260 | 68014 |
| | 2 | 196997 | 29.049 | 0.406 | | |
| | 3 | 151029 | 26.058 | 0.0204 | | |
| | 4 | 198 | 25.560 | 0.0124 | | |
| | 5 | 63 | 24.992 | 0.00703 | | |
| PP2 batched (`--pp2`) | 1 | **196997** | 29.645 | 0.929 | **−2.800** | 196997 |
| | 2 | 68014 | 26.844 | 0.0565 | | |
| | 3 | 151029 | 24.273 | 0.00432 | | |
| | 4 | 63 | 23.996 | 0.00327 | | |
| | 5 | 198906 | 22.679 | 0.00088 | | |

Pairwise full-vocabulary distance at that position (top-20 overlap):

| pair | KL(a‖b) | KL(b‖a) | top-20 |
|---|---:|---:|---:|
| single ↔ per-8 | 0.006241 | 0.006234 | 19/20 |
| single ↔ batched | 0.842577 | 0.522462 | 13/20 |
| per-8 ↔ batched | 0.999095 | 0.629670 | 13/20 |

## 520 control (must agree — it does)

Chunk 512 (256-aligned) instead of 504:

| impl | top-1 | logit | prob | gap | token |
|---|---|---:|---:|---:|---|
| single | 12 | 29.601 | 0.9996 | +9.79 | 12 |
| per-8 | 12 | 29.417 | 0.9995 | +9.31 | 12 |
| batched | 12 | 29.464 | 0.9955 | +6.52 | 12 |

KL(single‖per-8) = 0.000112, KL(per-8‖batched) = 0.003476, KL(single‖batched)
= 0.003676. The control holds at the argmax (and for the whole head, since the
top-1 carries 99.9 % of the mass); the framing is therefore right — 512 is a
real exception, not a general disagreement.

## Why "per-8 = 196997" was in the report, and why it is not a bug

The 512 tie is decided by KV format, in the *same* implementation — but only by
tenths of a nat, never by nats:

| 512 | kv=fp8 (`auto`) | kv=q4 | kv=bf16 |
|---|---|---|---|
| single-GPU: 68014 minus 196997 | +0.0488 → 68014 | +0.0725 → 68014 | +0.0932 → 68014 |
| PP2 per-8: 68014 minus 196997 | +0.2601 → 68014 | **−0.0181** → 196997 | **−0.1636** → 196997 |
| PP2 batched: 68014 minus 196997 | −2.8003 → 196997 | −2.5562 → 196997 | −2.6135 → 196997 |

`--kv bf16` and `--kv q4` flip per-8 to 196997 while single-GPU stays on 68014,
because the top-2 pair is separated by 0.02–0.26 logits. So the earlier
"per-8 diverges from single-GPU at n=512 only" (PREFILL-FINDING.md §"Separate
second bug") is a mis-attribution of a near-tie, not a second defect: the
`196997,825` reading was taken with `--kv q4` or `--kv bf16`,
not from a broken per-8 path. The direction of the margin is the tell: single
has 0.05–0.09, per-8 has 0.02–0.26 *either way*, batched has **2.5–2.8 every
time**. Batched is the only implementation whose *distribution* (not just argmax)
changes (KL 0.84–1.0 nats vs 0.006 for single↔per-8).

## Where the divergence enters: prefill output, before the sampler

1. **Not the sampler.** All three run greedy argmax (`--top-k 0 --top-p 1`,
   `inv_temp` barely >0 to force the logits write). The logits at position 511
   already differ by 2.8 nats for batched, so the tokens differ because the
   prefill output differs.
2. **Not the LM head alone.** The state the batched chunk hands to the final
   8-token block is already wrong. Tracing visit-by-visit at that block
   (`pos 504`, tag `exact`, last 8 rows = positions 504..511), per-8 vs batched:

   | checkpoint | 512 (fails) | 520 (passes, calibrated baseline) |
   |---|---|---|
   | visit 0 entry (embeddings) | 0 exactly | 0 exactly |
   | visit 5 end of GPU1 prelude | max\|Δh\| = 0.0322 (34/18432 >0.01) | max\|Δh\| = 0.0329 (72/18432 >0.01) |
   | visit 6 first looped-core visit (GPU0) | **max 5.12, 455/18432 >0.5** | max 0.26, **0** >0.5 |
   | visit 24 / 34 / 42 | 66.8 / 41.2 / 44.1 | 36.8 / 32.3 / 82.5 |
   | visit 47 (last, feeds LM head) | max 28.5 (11 295/18432 >0.5), `k_ring` max 4.43 (10 206/16384 >0.5) | max 32.9 (11 176/18432 >0.5) |

   Note the prelude drift at visit 5 is the *same* (~0.033) at both lengths: the
   504-chunk run is not more wrong going into GPU0. The difference appears at the
   first core visit, which amplifies identically-sized input drift by 160x at 512
   but only 8x at 520 (0.033 → 5.12 vs 0.033 → 0.26). That is GPU0's attention
   over the state the batched chunk wrote, and it is where the 504 chunk's
   content (global `k_ring`, block history) says something different from the
   512 chunk. Later visits have similar magnitudes at both lengths (v42 is even
   larger at 520), so the visit-to-visit cascade by itself discriminates nothing.

   Sample values, last row (position 511) at visit 47, per-8:
   `[-0.8706, -1.3145, -2.8520, -0.4507, 2.2878, -0.3026]`, ‖h‖=90.21;
   batched: `[-0.4939, -1.0729, -1.7793, -1.4379, 1.3657, 1.0131]`, ‖h‖=99.45.

   The visit-to-visit amplification is *not* by itself a defect signature —
   batched differs from per-8 at every chunk length (different kernels and
   reduction order) and the same cascade happens at 520. What is specific to 512
   is the **entry state**: at the first looped-core visit on GPU0 the 504-chunk
   run is 20x further off (5.12 vs 0.26, 455 vs 0 elements past 0.5) than the
   512-chunk run that produces a correct token, and it also carries a materially
   different global `k_ring`. So the bad state is produced by the batched chunk
   of 504 (0..503) and is then propagated faithfully by the exact 8-token tail.
3. Corroborating: single-GPU at 512 also runs one batched chunk of **504**
   (`prefill_batch_max = 2048`, `chunk = min(2048, 511 & ~7) = 504`) followed by
   an 8-token tail, and it is correct. The 504 chunk therefore is not broken per
   se — the defect is in the **PP2 cross-device batched chunk**, which is a
   different code path (`run_prefill_chunk_batched`, `pp2_engine.zig`) than
   single-GPU `prefill_chunk_batched` (`engine.zig`). That is why 504 fails on
   PP2 batched and passes on single-GPU, and it means the doc's rule
   ("fails iff chunk > 512 and chunk % 256 == 248") is really a PP2-batched rule,
   with the additional 504 case at exactly 512 tokens.

Not reproduced: the "blocks plane count" (1 plane at visit 6, 2 at visit 7) and
`mlp_ring = 0` patterns in the state dump are identical at 520, where the tokens
agree — they are properties of the batched path's staging buffers, not the bug.
Do not chase them.

## Instrument caveat found on the way

`squid5090 kld` **cannot** be used for this comparison, for two independent
reasons (src/main.zig:552-575, src/pp2_engine.zig:774-835):

- it refuses to run without `--pp2` ("this fork has no single-GPU reference path"),
  and
- `capture_kld` prefills with `batch = min(remaining, 8)` and scores each
  position with a **single-token** `run_forward(1, true)`. It never enters
  `run_prefill_chunk_batched`, so a `--pp2` kld run measures the per-8 path only:
  "kld on batched" is impossible, and its last positions are not the batched
  chunk's rows either.

Full logits therefore came from the `SQUID_STATE_DUMP` instrument
(`statedump.addRow`, full 200 058-float row of the last row of the final chunk),
which is identical across the three modes and does not alter token output.

## Recommended reference for parity tests

**Use PP2 per-8 as the PP2 reference, single-GPU as the third opinion, and never
assert token identity at a near-tie.** Concretely:

1. Reference = per-8 (`--pp2` + `SQUID_NO_TC_PREFILL=1`) — same PP2 plumbing,
   same KV/quantisation, comparable bit-for-bit.
2. Pass criterion = full next-token distribution distance at the final position
   (`KL(per8‖cand) < ~0.02` nats and top-20 overlap ≥ 19/20), *not* argmax
   equality. At 512 the per-8/single margin is 0.05 logits, so argmax equality
   is a 50/50 coin and will generate false positives forever.
3. Keep 512 in the sweep, but label it a **near-tie position**: record the
   top-2 margin with the verdict, and treat `|gap| < 0.5` as "tie, any of the
   top-2 accepted".
4. `SQUID_NO_TC_PREFILL` on a single-GPU run is a different thing (it disables
   the TC prefill in `engine.zig`); do not use it to label a PP2 run.

## No fix applied

per-8 is not the outlier, so nothing was changed in `src/`. The batched 504-chunk
state corruption is the prefill-boundary defect already being worked in the
`prefill` worktree; this report supplies its discriminating case (504 fails on
PP2 batched, passes on single-GPU at the same chunk length).

## Artifacts

- Worktree: `/home/abg/Projects/pp2-opt-wt/logits512` (branch `feat/logits512`
  off `p0-gpu-profile`), audit dir `.audit/impl-logits512/`.
- Scripts: `run_one.sh` (idle-gated, retrying runner), `dist_cmp.py` (KL/top-k
  matrix), `state_cmp.py` (per-visit state diff), `state_final.py`, `rowpat.py`.
- Instrumented tree on gpu-host: `/home/user/scratch/logits512/inst` (committed
  `feat/prefill-boundary` = 7db543e + `statedump.zig`; verified diff vs 7db543e
  is instrumentation only — the one functional-looking hunk is
  `SQUID_TC_CHUNK_ALIGN`, env-gated and unset in every run here).
- Evidence checked into the repo: `.audit/impl-logits512/evidence/`
  (`dumps-and-distances.txt` = verbatim top-5/KL outputs for every run,
  `logs/` = full run logs incl. `[state]` lines, `st_*.txt` = per-visit hashes).
- Raw dumps/logs: `/home/user/scratch/logits512/work/{n512_*,n520_*,s512_*,s520_*,kv512_*}.{log,rows.bin,rows.idx,bin,idx}`.
- Upstream `origin/main` 124afb8 was built (`/home/user/scratch/logits512-upstream`,
  `zig build -Doptimize=ReleaseFast -Dcuda-path=/opt/cuda`) but **cannot load on a
  16 GiB card**: `cudaErrorMemoryAllocation` at weight load in `--mode nvfp4` with
  both cards idle, six attempts. It is not usable as a third opinion here; the
  frozen `squid5090-singleGPU-ad59ef8` binary (68014) and the tree's own
  single-GPU path (68014) serve that role.
