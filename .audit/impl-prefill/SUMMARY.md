# impl-prefill — PP2 batched-prefill segment boundary redesign

Branch `feat/prefill-boundary` (worktree `/home/abg/Projects/pp2-opt-wt/prefill`, based on `wip-iron-live`).
Gate: compile-only. **No GPU was run** (iron's two 5060 Ti are held by the live service). Everything below
marked **[S]** is static (file:line) and was verified by a full `zig build` on iron, including nvcc.

Closes audit gaps **A3-08** (302 MB boundary transfer) and **A3-09** (`p_saved`/`p_prior_last` shipped for
nothing), and deletes the cross-device conv-ring hack that A3-08 called out as "a whole class of parity bugs".

---

## 1. The change

### 1.1 Close the pending MLP post on the device that owns it

The wip defers each segment's last MLP post (`post_res`) across the boundary: the consumer runs it on the
*destination* GPU, which forces it to also receive the producer's 8-slot MoE output, its conv ring, and that
layer's conv weights. `record_segment` (the per-8 exact path) already does the opposite — it runs
`mega_mlp_post_next_depth_norm` on the source at `segment_end < visit_count` (`src/engine.zig:2603-2687`) and
ships only `hidden`/`blocks`/`residual`/`attn_in`/`partial`.

`prefill_chunk_batched_segment` now does the same (one `squid_launch_prefill_sconv_post_res` at the segment
end, `src/engine.zig:1838-1881`), and the consumer's first visit is an ordinary visit:

* `prev_mlp_pending` starts `false` for every segment (`src/engine.zig:1384`); the pending-post branch keeps
  only the in-segment case (`vi > segment_begin`).
* The visitor's entry depth-norm was **already** unconditional in this path (`src/engine.zig:1503-1521`) —
  it is not skipped at a boundary either before or after this change, so nothing about the first visit's
  arithmetic moves. What changes is only *where* the post ran.
* The `prelude` capture (`pass 0` at the loop entry) moves to the segment entry as a device-local
  `p_prelude <- p_hidden` copy (`src/engine.zig:1386-1395`), the same mechanism `record_segment` uses at a
  partition entry (`src/engine.zig:2213-2220`). Bytes are identical, so the capture stays exact.
* `capture_prelude` is now `prev_mlp_pending`-gated (`src/engine.zig:1422`) so the single-GPU path
  (`prefill_chunk_batched`, segments `0..48`, `segment_end == 48`) is bit-for-bit unchanged.

### 1.2 Deleted

`p_boundary_ring` / `p_boundary_mlp_sconv_w`: struct fields, both arena allocations
(`src/engine.zig:499-502` before), both VRAM-accounting terms (`:3015-3018` before) and both copies.
Both terms were exact multiples of the 256-B arena alignment, so removing them keeps the pass-1 == pass-2
pairing exact by construction (`assert_exact_fill()`, `src/engine.zig:505`). **162 KiB (165,888 B) of VRAM
freed per owner engine.**

### 1.3 `transfer_prefill_state` shrunk

Now three copies per boundary (`src/pp2_engine.zig:781-810`): `p_hidden`, `p_residual`, `p_blocks`.
Why nothing else is needed:

| buffer | removed because |
|---|---|
| `p_moe_slot_out` | only the pending post reads it, and that no longer runs on the consumer |
| `p_saved`, `p_prior_last` | derived on-device at the loop re-entry, visit 18: `extract_block(p_blocks,4,2,p_saved)` + `rmsnorm(p_hidden,…,p_prior_last)` (`src/engine.zig:1424-1425`); no consumer at begin 42 (`use_prior` is false for `is_loop == false`) |
| `p_boundary_ring` (from `src.mlp_ring[last_visit]`) | the ring is per-visit and updated by whichever device owns that visit (`p_sconv_post_res` + `p_sconv_ring_commit_kernel`); it is now always consumed on the same device that wrote it |
| `p_boundary_mlp_sconv_w` | per-visit weight, always resident on the owner |

(`p_attn_in` / `p_partial` were never in this copy set, for the same reason the deferral was wrong: the
batched consumer recomputes its entry depth-norm unconditionally, so shipping its outputs would have been
dead weight.)

`p_residual` is kept even though both `6:12:6-reverse` boundaries land on block-start layers (`l%6==0`), where
the consumer's attention post ignores its `residual` operand and overwrites it (`p_sconv_post_res_kernel`
`is_boundary` branch, `cuda/kernels_prefill.cu:170-176`). Dropping it would be contractually wrong for any
layout that splits mid-block (and the ablation post kernel reads it), so it stays: −16.7 % is not worth a
layout-coupled invariant. Recorded here as a follow-up, not done.

New instrumentation: `SQUID_PP2_XFER_LOG=1` prints
`[pp2-xfer] chunk=<B> boundaries=<n> per_boundary=<bytes>B per_chunk=<bytes>B` per chunk.

---

## 2. Transfer bytes before / after

Per boundary = `B·HIDDEN·4` × {1 hidden, 4 blocks, 1 residual} after; the "before" rows are the wip's eight
copies. B is the batched chunk size (`>= 32`, `<= 2048`).

| item | before, B=2048 | after, B=2048 |
|---|---:|---:|
| `p_hidden` | 18.87 MB | 18.87 MB |
| `p_blocks` (4 planes) | 75.50 MB | 75.50 MB |
| `p_residual` | 18.87 MB | 18.87 MB |
| `p_moe_slot_out` (8 slots) | 151.00 MB | — |
| `p_saved` | 18.87 MB | — |
| `p_prior_last` | 18.87 MB | — |
| `p_boundary_ring` (16 slots) | 0.15 MB | — |
| `p_boundary_mlp_sconv_w` | 0.02 MB | — |
| **per boundary** | **302.16 MB** (8 copies) | **113.25 MB** (3 copies) |
| **per chunk (2 boundaries)** | **604.31 MB** | **226.49 MB** |

**−62.5 % per chunk, ×2.67 less; 5 fewer `cudaMemcpyPeerAsync` per boundary.** At the audit's 12–13 GB/s
Gen3 ×16 figure that is ≈46–50 ms → ≈17–19 ms of copy per 2048-token chunk (derived, not measured).

Other chunk sizes (per boundary / per chunk):

| B | before | after |
|---:|---:|---:|
| 32 | 4.88 / 9.77 MB | 1.77 / 3.54 MB |
| 56 (the `prompt=62` run's chunk) | 8.42 / 16.85 MB | 3.10 / 6.19 MB |
| 512 | 75.66 / 151.33 MB | 28.31 / 56.62 MB |
| 2048 | 302.16 / 604.31 MB | 113.25 / 226.49 MB |

---

## 3. The standing `peer_copy failed rc=1 … bytes=18432`

**Root cause: the copy size was right; the source *pointer* was out of bounds — a visit index was used as a
layer index.**

```zig
self.peer_copy(dst.p_boundary_mlp_sconv_w.?, self.weights[src.device_id].layers[last_visit].mlp_sconv_w.?, …)
//                                                            ^^^^^^^^^^ last_visit = range.end - 1 = a VISIT (0..47)
```

`last_visit` is the last *visit* of the source range (`range.end - 1`), but `ModelWeights.layers` is
`[constants.layer_count]LayerWeights` = **24** entries (`src/weights.zig:79`). With `6:12:6-reverse`,
`segment_ranges` gives `0..6 | 6..42 | 42..48`, so:

* boundary 0→1: `layers[5]` — == layer 5, **in range**, copy succeeds (this is why the first boundary never
  showed the fault, and why the ring copy at `src.mlp_ring[41]` was also fine — `mlp_ring` *is* visit-indexed);
* boundary 1 (GPU0→GPU1, `range.end - 1 = 41`): `layers[41]` — **17 entries past the end of the `[24]` array**.

Why exactly 18,432 bytes: `sconv_w_bytes = conv_tap_count(4) × hidden_dim(2304) × 2` = **18,432**, and it is
one of only two B-independent sizes in that function (the other is `ring_bytes` = 147,456, which succeeded).
An 18,432-byte request therefore identifies this copy uniquely — it is not a sizeof/stride mismatch of the
buffer, it is a constant-size copy of the right tensor through a wrong base pointer.

Where the OOB read lands (comptime-checked on this build: `@offsetOf(ModelWeights,"layers")=512`,
`@sizeOf(LayerWeights)=1176`, `@sizeOf(ModelWeights)=30000`): `layers[41]` is at +48,728 from `weights[0]`,
and `weights` is `[2]ModelWeights` (`src/pp2_engine.zig:34`), so +48,728 = **+18,728 into `weights[1]`**, i.e.
inside `weights[1].layers[15]` at +576 (176 B past `mlp_sconv_w`, inside `layers[15].ctrl[0]`,
`sizeof(CControllerWeights)=168`). So the value read is not random stack — it is a **valid device pointer that
belongs to GPU1**, handed to `cudaMemcpyPeerAsync(..., srcDevice=0)`. The pointer/device mismatch is exactly
what CUDA reports as `cudaErrorInvalidValue` (1). No CPU dereference happens, which is why it never segfaulted.

**Fixed by deletion**: the copy (and the buffer) no longer exist. If that state is ever needed again, the
correct expression is `self.weights[src.device_id].layers[self.engines[src.device_id].schedule[last_visit].physical_layer].mlp_sconv_w`
— but the redesign removes the need, so `p_boundary_mlp_sconv_w` is gone rather than repaired.

---

## 4. Was the visit-6 `p_moe_slot_out` non-write caused by the deferral?

**No — independent of the deferral, and the cited observation is not evidence of a missing write.**

1. **The write is unconditional.** `squid_launch_prefill_moe_down_h(..., self.p_moe_slot_out, b_i32, stream)`
   is `src/engine.zig:1793-1803`, inside `while (vi < segment_end)`, with no predicate other than being in a
   visit. Its inputs are all device-local for that visit (`p_moe_act_h`, `p_exp_offsets`, `p_sorted_tok/slot/w`,
   `p_route_w`), all produced earlier in the same visit on the same device. Nothing in the boundary deferral
   gates it; the deferral only decides *who runs the post that reads* the buffer.
2. **The kernel that runs at visit 6 in the deferral only *reads* `p_moe_slot_out`.**
   `post_res(src_or_slots = p_moe_slot_out, is_slotted = 1, …)` writes `p_hidden` (and `p_prelude`); the
   buffers it can touch are `out_res`, `pre_tap_out`, `blocks`, `ring`. A hash of `p_moe_slot_out` taken
   around that call is unchanged *by construction* — in the PP2 batched path **and** in the single-GPU batched
   path, whose visit-6 post is the fused mega kernel with the same property (`hidden_out`/`pre_tap_out` only,
   `cuda/kernels_inkling.cu:2311-2380`). A before/after hash around the post is therefore identical in both,
   so it cannot distinguish the paths.
3. **Arena aliasing is impossible for these buffers.** One `cudaMalloc` per engine
   (`src/vram_arena.zig`), monotonic bump pointer, per-allocation
   `assert(aligned_bytes <= capacity - offset)`, and `assert_exact_fill()` (offset == capacity) after pass 2
   (`src/engine.zig:505`). `p_boundary_ring` (147,456 B) and `p_boundary_mlp_sconv_w` (18,432 B) are both
   exact multiples of the 256-B alignment, so they cannot shift a neighbour's offset, and both were carved
   *after* `p_moe_slot_out`. The aliasing hypothesis also predicts corrupted *data* on the 1→0 boundary
   (where all 8 copies returned rc=0), not a skipped write four launches later on the other device.
4. **Two remaining ways to see this artefact, both measurement-side.** Visit 6 executes on GPU0, so a hash of
   GPU1's `p_moe_slot_out` before/after it is unchanged (GPU1's copy is only written at boundary 2); and a
   baseline that is the *per-8* single-GPU path never touches `p_moe_slot_out` at all — `record_segment`'s
   TC down writes `self.moe_down` (`src/engine.zig:2574`, `moe_slotted = 0`, `:2200`). Only the
   single-GPU *batched* path is a comparable reference.

Consequence for this change: the redesign removes `p_moe_slot_out` from the copy set, so no transferred slot
buffer can influence the boundary visit at all. If a real non-write exists it lives inside the GPU0 MoE path
(route/sort or the wgemm dispatch) and is a separate defect; the check that would settle it is
`SQUID_DEBUG_*`-style hashing of `p_moe_slot_out` on **device 0** immediately after `prefill_moe_down_h` with
an explicit `squid_cuda_stream_sync`, compared against the single-GPU batched path at the same chunk.

---

## 5. Verified / not verified

* **[S] Zig typecheck, both modes, locally:**
  `zig build-obj src/main.zig -OReleaseFast -lc -fno-emit-bin` → exit 0;
  `-ODebug` → exit 0 (catches unused locals).
* **[S] Full build incl. CUDA on iron:** `zig build -Doptimize=ReleaseFast -Dcuda-path=/opt/cuda` → exit 0,
  `zig-out/bin/squid5090` 15,796,432 B, `cuobjdump -res-usage`: **368/368 `LOCAL:0`** (no new spills).
  The build was made from sources whose md5 matches this worktree (`engine.zig 963b6ff…`, `pp2_engine.zig
  ff4de38…`).
* **[—] NOT verified: any GPU run.** No greedy-token parity, no timing, no `SQUID_NO_TC_PREFILL` A/B was
  executed; iron's GPUs are held by the live service. The parity gate below is the next step.
* **[—] NOT verified: the MoE non-write itself** (§4) — it needs a run, and it is now out of the copy path.

## 6. Exact commands

Compile (allowed on iron; never a GPU binary):

```bash
# in /home/abg/Projects/pp2-opt-wt/prefill
zig build-obj src/main.zig -OReleaseFast -lc -fno-emit-bin      # typecheck, no CUDA needed

# the harness lives in the main tree; point it at this worktree
cd /home/abg/Projects/pp2-opt
REPO_ROOT=/home/abg/Projects/pp2-opt-wt/prefill ./tools/bench_pp2.sh sync    # -> iron:/home/iron/scratch/feat_prefill-boundary/src
REPO_ROOT=/home/abg/Projects/pp2-opt-wt/prefill ./tools/bench_pp2.sh build
```

(`bench_pp2.sh build` prints `syntax error near unexpected token '('` from its own `cmd_summarize` block
*after* the build succeeds — a pre-existing harness bug in the main tree, unrelated to this branch.)

Parity — same binary, only the prefill path differs (audit §5.2(a)); the batched path always leaves the last
token to the per-8 path, so lengths must straddle the 32-token entry threshold (`src/pp2_engine.zig:532`):

```bash
BIN=/home/iron/scratch/feat_prefill-boundary/src/zig-out/bin/squid5090
M=/home/iron/models/inkling-2-mini
COMMON="--mode nvfp4 --kv q4 --ctx 32768 --mtp 0 --temp 0 --max-tokens 64 --embed-host --pp2 --pp2-layout reverse"
for N in 32 33 39 40 63 64 65 512 2048 2049; do
  python3 -c "import sys;print(','.join(str(1000+i%70000) for i in range($N)))" > /tmp/ids_$N.txt
  SQUID_NO_TC_PREFILL=1 $BIN generate $M --tokens-file /tmp/ids_$N.txt $COMMON > /tmp/base_$N.log 2>&1
  SQUID_PP2_XFER_LOG=1  $BIN generate $M --tokens-file /tmp/ids_$N.txt $COMMON > /tmp/cand_$N.log 2>&1
  diff <(grep '^TOKENS:' /tmp/base_$N.log) <(grep '^TOKENS:' /tmp/cand_$N.log) && echo "parity OK N=$N"
  grep -o '\[pp2-xfer\].*' /tmp/cand_$N.log
done
```

Byte accounting check (expect `per_boundary = B×55296`): `B=512 → 28,311,552`; `B=2048 → 113,246,208`.

Bench (only when the GPUs are free — the harness refuses otherwise):

```bash
cd /home/abg/Projects/pp2-opt
REPO_ROOT=/home/abg/Projects/pp2-opt-wt/prefill ./tools/bench_pp2.sh run --layouts reverse --classes A --runs 3
REPO_ROOT=/home/abg/Projects/pp2-opt-wt/prefill ./tools/bench_pp2.sh run --prefill-ladder 32768,131072,262144
```

Escape hatch: `SQUID_NO_TC_PREFILL=1` still routes every chunk through `record_segment` (untouched,
`src/pp2_engine.zig:532-556`); nothing in this change is reachable on that path.

## 7. Residual risk

1. **`p_residual` transfer is dead on this layout** (§1.3), 18.9 MB per boundary / 37.7 MB per chunk at
   B=2048, but kept as a contract for other layouts.
2. **`p_blocks` is copied as 4 planes always.** Only `segment_initial_block_count(next_begin)` planes are read
   (1 at begin 6, 3 at begin 42). Shrinking it needs per-row strided copies (the layout is
   `blocks[b][plane][c]`), so it was left as one contiguous copy; worth a further 75.5 MB/chunk at B=2048
   (56.6 at boundary 1, 18.9 at boundary 2).
3. **MTP taps.** The close asserts `segment_end` is not an MTP tap target (true for both supported layouts:
   targets 5/23/41, boundaries 6/42 or 12/24/36), and `commit_dspark` is still hard-coded `false` at the PP2
   call site, so A3-11 is unchanged.
4. **Cross-device sconv ring is now impossible by construction** — that is the parity-bug class this removes,
   but it also means a wrong `mlp_ring` index would now show up as a *within-device* error, not a copy error.
