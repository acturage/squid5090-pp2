# PP2 optimization programme — working repo (OPT-PLAN)

Fork of `squid5090-pp2-reverse` (branch `reverse-6-12-6`, commit `ad59ef8`), seeded from its
full-history bundle. Work happens here; `~/Projects/squid5090-pp2-reverse` stays read-only.

## Branches

| branch | meaning |
|---|---|
| `main` | clean `ad59ef8` — known-good PP2 reverse (114 tok/s, 1M ctx, greedy parity verified) |
| `wip-iron-live` | iron's *uncommitted* tree frozen at fork time — in-progress batched-prefill port (+287/-82 in `kernels_prefill.cu`, `engine.zig`, `pp2_engine.zig`) |
| `p0-*`, `p1-*`, … | one branch per backlog item; merged only after its acceptance test passes |
| `pp2-opt` | integration branch — never commit straight to `main` |

## Facts established at fork time (verified, not assumed)

- PP2 reverse: 8,872 LOC CUDA over 8 files, 44 `__global__` kernels. It owns its own DSpark
  kernels (`kernels_dspark.cu`, 1,013 LOC) — MTP is switched off in the *engine*
  (`src/main.zig:258` prints "MTP disabled for the correctness prototype", `pp2_engine.zig:123`
  logs `mtp=off`), not absent from CUDA.
- Upstream `squid5090` main (`124afb8`, clone at `~/Projects/forks/squid5090`) is ~13.6k LOC
  CUDA. Symbol-level, PP2 lacks only the vision tower, `p_kv_ring_commit_kernel` and
  `dspark_set_vocab_size_kernel`; the real delta is *inside* shared kernels
  (`kernels_inkling.cu` -1,580, `kernels_prefill.cu` -1,039, `kernels_gemv.cu` -948).
- **PDL is already present** — 45 references to `ProgrammaticStreamSerialization` /
  `pdl_wait` / `pdl_trigger` in `cuda/`. Audit which pairs use it; do not "port" it blindly.
- **No device-property query exists anywhere** (`cudaGetDeviceProperties`, `multiProcessorCount`,
  `l2CacheSize`, `sharedMemPerMultiprocessor` all absent) — every launch geometry is hardcoded
  for a 170-SM 5090. This is P0.
- `--pp2-layout` supports `split_12_12` and `middle12_reverse` (6/12/6). 12/12 is available
  today; 6/12/6-reverse is the live production layout.
- Target hardware: iron, 2× RTX 5060 Ti 16 GB, 36 SMs each, 32 MB L2 each, CUDA 13.4,
  driver 615.78.08, 88 threads, 187 GB RAM. Bench box 128 has an RTX 3060 and no nvcc.

## Priority override (2026-11-27) — batched prefill first

Batched prefill correctness is **P0 and ahead of MTP**. Measured 12.5x (4,096 tokens: 338 -> 4,127
tok/s) but wrong above 752 prompt tokens; details, evidence and the full acceptance bar are in
`docs/PREFILL-FINDING.md`. Order: (1) fix the batched->exact handoff, (2) parity through 4,096,
(3) real 64K fill, (4) extend longctx to PP2, (5) 256K/512K/1M fills, (6) only then make it the
default. MTP restoration and decode fusion resume afterwards.

## Backlog (execute in order; one change per commit, each with an acceptance test)

**P0 — instrument first**
1. `GpuProfile` from `cudaDeviceProp` per device (SMs, L2, regs/SM, smem/SM, smem optin,
   maxThreads/SM, bus width, clock, cc), logged and used to select launch configs.
2. Bench harness: {short decode, 1M decode, 1M prefill} × {mtp off/on} × {eager,graph},
   one command, appends JSONL to `.bench/`.
3. nsys/ncu recipe for the top kernels.
4. Parity harness: greedy token match against the `main` binary.

**P1 — highest leverage**
5. Restore DSpark MTP in PP2: hidden-state taps at visits 5/23/41/48, drafter placement,
   B=2/4/8 verification, adaptive width, exact rejection sampling.
6. Direct FP8/NVFP4 Tensor Core decode kernels (MoE up/down, QKVRG, linear, lm_head), no
   dequant-to-scratch.
7. PDL coverage of the remaining hot producer→consumer pairs.
8. Inkling fusion: 4-message reads, stacked controllers, merge+RMSNorm, sconv+residual+
   attn-residual+norm (with the FP32 pre-norm output mode vLLM needs).

**P2 — 36-SM geometry and long context**
9. Launch-geometry sweep per kernel (MoE down 36/72/108/144; sampler 32/64/96/128; cluster vs
   non-cluster decode attention).
10. Split-K global attention tuned at 64K/256K/512K/1M; Q4 KV fused dequant.
11. Batched prefill (WGEMM 128×128×64 multi-stage + 2D-tiled 4-tap sconv + ring commit),
    starting from `wip-iron-live`.
12. LM head / sampler / Markov head (rank-256, top-K 1024, early exit).

**P3**
13. Continuous batching (per-request KV, rings, conv state, paged global KV).
14. B=16 lookup, L2 evict_first policy, cache/host-transfer tuning.

## Rules for every agent working here

- Work only in `~/Projects/pp2-opt`. The `squid5090-pp2-reverse` and `squid5090-pp2` trees are
  read-only references.
- iron is the measurement host and it is LIVE — read-only ssh, never restart
  `inkling-squid-pp2.service`, never kill processes, never edit
  `/home/iron/Projects/squid5090-pp2-reverse`. Builds on iron go in a copy under
  `/home/iron/scratch/<branch>/`.
- One optimization per commit. Never combine five changes and report "faster".
- Every perf number needs: command, ctx, mode, kv, mtp, temp, tokens, tok/s, parity result.
- Audit output lives in `.audit/<task>/` — nothing else writes there.

## Measurement discipline (learned the hard way, 2026-11-27)

- **A single crash is not evidence.** One panic in `weights.load` was attributed to a merge and
  the merge reverted; three clean re-runs of the same binary then ran at 117.4 tok/s. Reproduce
  any failure 2-3x before bisecting, and prefer testing the merge in place over reverting it.
- **One idle sample is not a free box.** The live service restarts; a run started in the gap
  between restarts collides. Require consecutive idle samples, and treat a foreign
  `squid5090 generate|serve|bench` process as busy even at 2 MiB.
- **A passing parity run is not proof of determinism.** Nine rows of `parity=1` and a
  512-token token-by-token diff still missed a latent PDL race: the same binary produced three
  different token streams under load. Compare `tokens_sha1` across >=3 runs in one result set,
  and treat a single distinct stream as the pass condition.
- **A parity verdict must name its reference.** Rows carry `ref_sha`; failures carry
  `first_diff` and the compared length, because a bare "False" is undebuggable.
- **Peak VRAM that jumps mid-run means contamination.** A row whose GPU peak is ~2x the
  sibling's is someone else's process in the measurement window - drop it, do not average it.
