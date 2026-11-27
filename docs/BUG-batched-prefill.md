# BUG: PP2 batched prefill produces wrong tokens (2-GPU pipeline only)

Status: **open**. Two defects have been observed in this path; one is characterised and gated,
the other is unresolved and is the subject of this brief.

Hand this document to whoever picks it up — it is self-contained.

---

## 1. One-paragraph statement

`squid5090` runs Thinking Machines' Inkling-2-Mini split across 2 GPUs ("PP2", pipeline parallel).
It has two prefill paths: an **exact per-8** path (correct, slow — 8 tokens per iteration through
the decode chain) and a **batched** path (`p_wgemm_kernel` grouped GEMM, ~2048 tokens per chunk,
~6–8x faster). On the **batched** path, the PP2 build produces wrong tokens. The same binary run
**single-GPU** (no `--pp2`) with the same chunk size is correct, and the PP2 **per-8** path is
correct. The corruption is visible in the prefill output **before sampling**, and it gets worse
with prompt length: wrong at 512–2048 unaligned, correct 512–8192 with 256-aligned chunks, and
**wrong again at 16384 and above** (at 65536 the model repeats a single token forever).

The unresolved defect is the one above 8192. Whoever fixes it should also re-check whether the
alignment workaround (below) is a workaround or a coincidence.

---

## 2. Impact

- Batched prefill is 6.3x faster at 4,096 tokens (9,383 -> 1,490 ms) and 7.5x at 8,192
  (18,789 -> 2,489 ms) when it is correct.
- The per-8 path costs ~160 s for a 65,536-token fill. That is the status quo being escaped.
- Current mitigation: a scheduler gate sends any prompt > 8192 tokens back to the per-8 path
  (`pp2_prefill_batched_max_prompt = 8192`, `src/pp2_engine.zig:25,547`). Correct but slow.

---

## 3. Environment

| item | value |
|---|---|
| host | `iron`, 2x RTX 5060 Ti 16 GB (36 SMs each, cc 12.0, 32 MiB L2, 448 GB/s) |
| driver / toolkit | 615.78.08 / CUDA 13.4 |
| zig | 0.17.1 at `/home/user/opt/zig-x86_64-linux-0.17.1/zig` |
| model | `/home/user/models/inkling-2-mini` (NVFP4, 19 GB) |
| layout under test | `--pp2 --pp2-layout reverse` (6/12/6: GPU0 owns layers 6-17, GPU1 owns 0-5 and 18-23); 12:12 also affected |

Binaries (do not overwrite):

| purpose | path | commit |
|---|---|---|
| per-8 reference (PP2) | `/home/user/scratch/feat_prefill-boundary/src/zig-out/bin/squid5090` | 7db543e |
| batched, 256-aligned + gate | `/home/user/scratch/diag_retreat/src/zig-out/bin/squid5090` | 0daed65 |
| single-GPU reference | `/home/user/scratch/p0-gpu-profile-ref/src/zig-out/bin/squid5090` | ad59ef8 |

Branches: `feat/prefill-boundary` (batched port + boundary fix) and `diag/retreat-248`
(alignment + gate) in `~/Projects/pp2-opt-wt/`.

---

## 4. Reproduction

Test prompt must be **non-periodic** — a repeated block masks the bug (see §7).

```bash
python3 -c "
import random; random.seed(99)
ids=[random.randrange(1000,199000) for _ in range(65536)]
for n in (4096,8192,16384,32768):
    open(f'/tmp/rnd{n}.csv','w').write(','.join(map(str,ids[:n])))"
```

Per-8 reference vs batched, both on the same binary:

```bash
B=<batched binary>; M=/home/user/models/inkling-2-mini
C="--tokens-file /tmp/rnd16384.csv --prompt . --raw --mode nvfp4 --kv q4 --ctx 131072 \
   --mtp 0 --temp 0 --max-tokens 2 --embed-host --pp2 --pp2-layout reverse"

SQUID_NO_TC_PREFILL=1 $B generate $M $C   # reference path
$B generate $M $C                          # batched path (remove the 8192 gate to exercise it)
```

Note `--ctx` must exceed `--tokens-file` length or the run refuses (correct behaviour).

---

## 5. Observed

Random prompt, reverse layout, greedy, `--max-tokens 2`:

| prompt | per-8 | batched (aligned, ungated) | verdict |
|---|---|---|---|
| 512 | 220,157 | 220,157 | ok |
| 1,024 | 220,157 | 220,157 | ok |
| 2,048 | 220,157 | 220,157 | ok |
| 4,096 | 257,220 | 257,220 | ok |
| **8,192** | 220,157 | 220,157 | ok |
| **16,384** | 220,157 | 220,68619 | **WRONG** |
| **32,768** | 220,157 | 220,1377 | **WRONG** |
| **65,536** | 220,157,236,94,... | `220, 68051, 68051, 68051, 68051, 68051, 68051, 68051` | **WRONG** |

The 65,536 signature — correct first token, then the same token repeated — is what a corrupted
context looks like; it is not a rounding difference.

Timing at 4,096 tokens for reference: per-8 9,383 ms / batched 1,490 ms.

---

## 6. What is established (with the measurement that establishes it)

1. **The per-8 path is correct.** Token-identical to single-GPU at 752, 1024, 2048, 776, 8192.
2. **The defect is visible in prefill output, not sampling.** At n=512 the logits at the final
   position (index 511) differ *before* any sampling: batched is 2.5–2.8 nats off in every KV
   format (KL(per8||batched) = 0.84–1.0), with a −2.800 rank1−rank2 margin where single-GPU and
   per-8 both have +0.049/+0.260 for the same token. The state entering the final 8-token block is
   **5.12 max-abs off at the first GPU0 core visit** (520-token control: 0.26, zero elements >0.5).
   Evidence: `docs/audit-2026-11-27/logits512.md`.
3. **It is not the chunk shape.** Single-GPU also runs a 504-token chunk at n=512 and is correct.
   So the defect is in PP2's *cross-device* batched chunk, not in a particular tile size.
4. **KV format is irrelevant.** bf16, q4 and fp8 all reproduce identically.
5. **256-aligned chunks fix everything up to 8192** and cost ~500 ms at 4,096 tokens.

---

## 7. Ruled out (do not re-litigate)

| theory | why it is dead |
|---|---|
| `chunk % 256 == 248` residue | retreating 8 tokens (760 -> 752) still fails at n=768, yet chunk 752 **passes** at n=760. Same chunk, different outcome. |
| per-8 also diverges at 512 | withdrawn: 68014 vs 196997 is a near-tie whose argmax flips with KV format (margin −0.018 q4 / −0.164 bf16). Per-8 and single-GPU agree to KL 0.0062. |
| tile-M template boundary (TM=32 vs TM=128 at B=512) | 504 uses TM=32 and fails; alignment fixes sizes on both sides of 512. |
| q4 KV quantisation | all three KV formats fail identically. |
| periodic test-prompt artefacts | the tables above use random prompts. A repeated-block prompt **masks** the bug at some lengths and exposes it at others; it misled two rounds of this investigation. |

---

## 8. Where the code is

| what | where |
|---|---|
| chunk scheduler (batched loop, gate, alignment) | `src/pp2_engine.zig:530-600`, `run_prefill_chunk_batched` at `:741-793` |
| per-device segment execution | `src/engine.zig:1351` `prefill_chunk_batched_segment` |
| cross-device state transfer | `src/pp2_engine.zig:795` `transfer_prefill_state` (3 copies: hidden, residual, blocks) |
| pending MLP post across the boundary | `src/engine.zig:1384,1422,1438,1464` (`prev_mlp_pending`), `:1832-1834` |
| cross-device gating | `release_event` recorded at `src/pp2_engine.zig:792`, waited at `:754` |
| position bookkeeping | `eng.current_position = position` at `src/pp2_engine.zig:762` |
| grouped GEMM | `cuda/kernels_prefill.cu:609` `p_wgemm_kernel`, launcher `:826-841` (grid fixed at `256 * NTILES_N` tiles) |
| short-conv ring + commit | `cuda/kernels_prefill.cu:1346-1350`, `p_sconv_ring_commit_kernel` |

---

## 9. Hypotheses, ranked, each with a discriminating test

**H1 — chunk-to-chunk carry is incomplete (most likely).** The 4-tap FIR conv ring and/or the
residual/block buffers are correct across one boundary but drift across several. Fits the
observation that ≤4 chunks (8,192 tokens) pass and ≥8 chunks fail.
*Test:* at 16,384, compare per-8 vs batched hidden + residual + ring head after chunk 4 and after
chunk 8. If they match at 4 and differ at 8, it is carry, not numerics.

**H2 — a missing cross-device wait (race).** `release_event` is recorded after the final segment
and waited before the next chunk's first segment; if a *second* buffer is read by GPU1 while GPU0
starts writing the next chunk, corruption grows with chunk count.
*Test:* insert `cudaDeviceSynchronize()` between chunks (slow, diagnostic only). If 16,384 becomes
correct, it is a race, and the fix is a second event, not a state fix.

**H3 — position bookkeeping inside a chunk.** `eng.current_position` is set once per chunk at
`:762`; if the segment does not advance it per visit for the batched path, KV writes land at
repeated offsets past a certain count.
*Test:* log `eng.current_position` and the KV write offset per visit for chunk 1 vs chunk 2 at
n=16384; they must advance by exactly `chunk_len`.

**H4 — attention partials not merged per chunk.** Split-K partial buffers may be reused across
chunks without a reset, so later chunks merge stale partials.
*Test:* zero the split buffer between chunks; if 16,384 passes, that is the bug.

---

## 10. Acceptance criteria for a fix

1. Token-identical to the per-8 path at 512, 768, 1,024, 1,536, 2,048, 3,072, 4,096, 8,192,
   **16,384, 32,768, 65,536**, on random non-periodic prompts.
2. Three repeated runs per size produce identical token streams (nondeterminism has already
   burned this project once).
3. Both layouts (`reverse`, `12:12`).
4. 4,096-token prefill stays under ~1.5 s, and 8,192 under ~2.6 s.
5. The 8192 gate may then be raised or removed; until then it stays.
6. A real 1M fill (via `longctx --pp2`) with the `recall` verifier at depths 1K/64K/256K/512K/768K.

---

## 11. Related documents

- `docs/PREFILL-FINDING.md` — measurement history, including the two withdrawn theories
- `docs/audit-2026-11-27/logits512.md` — the three-way 512-token logits comparison
- `docs/audit-2026-11-27/a3-prefill.md` — the port audit (boundary redesign, 302 MB -> 113 MB)
- `tools/bench_pp2.sh` — the harness (parity, peak VRAM, JSONL rows); `tools/pp2_parity.sh`
