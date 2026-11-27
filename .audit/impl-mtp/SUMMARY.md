# impl-mtp — PP2 drafter path repaired, still off by default

Branch `feat/mtp-restore` (worktree `/home/abg/Projects/pp2-opt-wt/mtp`, based on `p0-gpu-profile`
@ `0744773`). Five commits, one per requested change. **`--mtp 0` remains the default and the only
value the CLI lets through.** Nothing was executed on a GPU: every claim below is compile-verified
(`zig build -Doptimize=ReleaseFast -Dcuda-path=/opt/cuda` on `iron`) plus host-side arithmetic.

| # | commit | what |
|---|---|---|
| 1 | `a89288a` | `cuda/kernels_dspark.cu`: ring slack + 32-aligned Split-K chunk + `active_splits` merge + local-window clamp |
| 4 | `4f4f740` | `src/engine.zig`: `Engine.drafter_ready()`, checked `ds_f_ring` path (no more `.?` panic) |
| 2 | `78b50c4` | `src/{engine,pp2_engine,main}.zig`: real `commit_dspark`, `capture_taps` split, commit ungated from `compute_lm_head` |
| 3 | `04f0b7a` | `src/pp2_engine.zig`: one contiguous tap[1..2] peer copy on the existing GPU0→GPU1 hop |
| 5 | `1e7a0eb` | decision + guard rail: fixed verify width, adaptive `CondTypeSwitch` NOT ported |

(Commit order is 1, 4, 2, 3, 5: item 4 introduces the predicate item 2 and 3 gate on.)

---

## 1 — `a89288a` Split-K ring slack, chunk alignment, `active_splits` (`cuda/kernels_dspark.cu`)

`dspark_global_attn_bulk_splitk_kernel` computed `first = (p > cap) ? (p - cap) : 0`. With MTP the
drafter writes rows ahead of `*d_pos` that may be rejected; at 1M ctx the global drafter ring is
capped at 65,536 (`engine.zig:404-418`), so `p > cap` fires on every long-context run and rejected
drafts were read back as history. Ported upstream (`squid5090 origin/main:cuda/kernels_dspark.cu`):

```
max_win = max(0, cap - MTP_MAX_DRAFTS)          // 7, not 8: see below
first   = (p > max_win) ? (p - max_win) : 0
chunk   = ((total_len + KV_SPLIT_K - 1) / KV_SPLIT_K + 31) & ~31
active  = min(KV_SPLIT_K, (total_len + chunk - 1) / chunk)
```

Three things beyond a literal port:

* **PP2 does not early-return the empty tail splits** (upstream does). It lets
  `run_tc_bulk_splitk`'s own `t_start >= t_end` path publish a neutral `m=-1e30, d=0` partial, so no
  slot can retain a previous launch's partials. The consumer still merges only `active_splits`.
  Both bounds are therefore safe, not just the upstream one.
* Both kernels derive `first`/`chunk`/`active_splits` from three shared `__device__` helpers
  (`dspark_bulk_max_win/chunk/active_splits`), so producer and consumer cannot drift.
* **Local path, same class of bug:** `dspark_block_attn_kernel` scans the BF16 SWA ring inline with
  `slot = t % cap`, `first = p - window`. When `cap == window`, a draft at `p+j` aliases history
  position `p+j-window`, which is inside the scan. Now clamped:
  `win_read = max(0, min(window, cap - MTP_MAX_DRAFTS))`. No-op today (allocation is
  `swa_window_tokens + mtp_block_size_max`, `engine.zig:405`), load-bearing if that slack is dropped.

**Host-side proof of the arithmetic** (Python, no GPU; 4,700+ `(cap, p)` cases across
`cap ∈ {16 … 65536}` and `p` sweeping every ring-wrap boundary):

* producer split ranges tile `[first, p)` exactly — no gap, no overlap, ends on `p`;
* `active_splits` == the number of non-empty splits, always `≤ 64`;
* **`slack = 7` is minimal and sufficient:** with 6 the stale row at `p+6` aliases history; with 7
  nothing does. The stale-row count is at most `W-1 = 7` (8 rows committed, ≥1 accepted), which is
  why upstream's `MTP_MAX_DRAFTS` and not `MTP_MAX_DRAFTS+1` is correct;
* the local clamp is safe for `cap ∈ {window-1 … window+64}`; with one slot less
  (`cap-6`) it aliases.

## 2 — `78b50c4` Real `commit_dspark` through the segment replay

* `PP2Engine.num_drafts` (from `--mtp`, capped at `mtp_draft_count_max`) is the single gate.
  Zeroed after weight load if `engines[1].drafter_ready()` is false (missing `mtp.safetensors`).
* Weight load now passes `load_mtp = num_drafts > 0 and pp2.owns_lm_head(device)` — GPU1 only
  (`weights.zig:116-119`, `has_mtp = load_mtp and sf_mtp.open_file(...)`). Still `false` at `--mtp 0`.
* `record_segment(batch, begin, end, capture_taps, commit_dspark, compute_lm_head)`: the tapped
  visits and the commit live in **different segments** of the same forward, so one flag cannot serve
  both. Segments 0 (`0-5`, GPU1) and 1 (`6-41`, GPU0) capture taps only; segment 2 (`42-47`, GPU1)
  captures tap 3 and commits. `record_target_forward` passes the same value for both, so single-GPU
  capture is unchanged.
* The final post's tap 3 and the `dspark_commit` no longer sit behind `compute_lm_head`. A non-LM
  chunk now commits on its own stream — this is the fix for "PP2 prefill feeds the drafter only its
  last 8 tokens". The unreachable `else if (commit_dspark)` tail is deleted.
* The 36-visit B=1 segment graph is skipped while MTP is on (it was captured with
  `capture_taps=false` and its tap pointers are baked in); `ensure_segment_graph` now takes the flag
  and asserts it is false, so a tap-carrying graph cannot be requested by accident.

## 3 — `04f0b7a` One tap copy

Where each tap is produced (cited in the code):

| tap | visit | owning GPU | written by |
|---|---|---|---|
| 0 | 5 | GPU1 | `engine.zig:2259-2261` — `pre_tap_out` of `squid_launch_mega_mlp_post_next_depth_norm` at visit entry, inside segment 0 |
| 1 | 23 | GPU0 | `engine.zig:2262-2263`, inside segment 1 |
| 2 | 41 | GPU0 | `engine.zig:2264-2265`, inside segment 1 |
| 3 | post-`final_norm` | GPU1 | `engine.zig:2721` — `post_tap_out` of the final post |

Both GPU0 taps precede visit 42, so they ride the GPU0→GPU1 transition that `transfer_state` already
issues and gate-posts with `transition_events[1]`: **one** peer copy of `taps[1..2]`
(`2·B·2304·4` B = 36,864 B at B=2, 147,456 B at B=8) into `dst.taps + 1` row. Guarded on
`next_begin == 42 and mtp`; no second transfer path, no new event, no reordering.
`pp2.transition_payload_bytes` deliberately stays the always-on activation contract (documented).

## 4 — `4f4f740` No more `ds_f_ring.?` panic

`Engine.drafter_ready()` (weights loaded ∧ `ds_f_ring` ∧ all three ctx KV pairs) is the predicate.
`generate_with_hint` resolves `use_mtp` through it with two distinct messages ("no drafter weights"
vs "weights but no buffers") and falls back to plain decode; the non-graph spec loop takes `f_ring`
via a checked unwrap and `break`s with a message instead of panicking. `record_segment` also refuses
to arm taps/commit with a warning when the drafter is not resident, so PP2 cannot arm a null write.

## 5 — `1e7a0eb` Fixed width, no `CondTypeSwitch`

PP2 has no `use_adaptive` / `ensure_adaptive_graphs` / `adaptive_graph_launch` reference and will not
get one: the width re-shapes GPU0's 36-visit segment on a *different* device than the graph the
conditional would live in, and always-B=8 wastes 4 of 8 rows on the device that already owns 36 of
48 visits. Width is fixed per engine build and (later) selected host-side by picking a graph pair.

---

## Why `--mtp 0` is byte-identical to before

Every new branch is `and gate`, and the gate is `num_drafts == 0`, which cannot be non-zero:
`main.zig:269` zeroes `mtp` for `--pp2` before `PP2Engine.init` is called, and `init` only stores
`min(mtp_drafts, 7)`. Concretely, with `num_drafts == 0`:

* `load_mtp = false` on **both** devices → same weight set, same VRAM carve, same `has_dspark=false`,
  so `engine.zig:404-418` allocates nothing extra;
* `run_forward` computes `mtp = false` → `record_segment(..., false, false, compute_lm_head and
  is_last_range)`, i.e. the exact argument list the old hardcoded `false, false, ...`-equivalent call
  produced; `graph_segment` gains only `!mtp == true`;
* in `record_segment`, `capture_taps`/`commit_dspark` are both false → tap writes, tap 3 and
  `dspark_commit` are never reached, and the non-LM early path still `return true`s where it did
  (`if (commit_dspark)` is false inside it);
* `use_mtp` in `generate_with_hint` stays false → spec/draft/verify paths untouched;
* the kernel changes in commit 1 are reachable only from `launch_dspark_draft` /
  `launch_dspark_commit`, which no request can enter;
* `pp2_engine`'s only always-on change is the banner text (`mtp=off` → `mtp=off`, the field is `{s}`
  but renders `off`), and the `[pp2] devices=0,1 layout=…` prefix that `tools/pp2_parity.sh` greps
  is unchanged.

So the token stream is unchanged by construction — no numerics changed on any path the `--mtp 0`
binary can take — not merely "unchanged so far".

---

## What remains before MTP can be switched on

1. **Verify path in PP2** (audit C1/C4) — nothing calls `assemble_verify_tokens` / `spec_verify` /
   the `d_pos` re-H2D to both devices. `generate_with_hint` still decodes B=1 for every step; MTP
   today only *feeds* the drafter. This is the blocker for any speedup.
2. **Per-width segment graphs** (C5) — the 36-visit B=1 graph must be re-captured per verify width
   with tap pointers baked in, or MTP decode silently loses the graph.
3. **VRAM check on GPU1** (C2, audit H5) — the drafter is +275.5 MiB at nvfp4 with the full draft
   vocab. Must be measured on `iron` with the service stopped; not measurable during this task (GPUs
   occupied).
4. **Markov head cost** — PP2's 340-block full-vocab fold is untouched; likely the dominant drafter
   cost (audit H2). Needs a measurement before promising a win.
5. **Rejection sampling for T>0** (C7) — `spec_verify` is greedy-only; `main.zig:328` keeps
   `.default_mtp = 0`, which must stay 0 until the sampler lands.
6. **Lift the CLI gate** (`main.zig:269`) and the PP2 server's `default_mtp` at once, with 1–5 done.
7. `Engine.drafter_ready()` is called per `record_segment`; if MTP is ever enabled with graphs, note
   that graph capture is conditional on host state that is constant for the process — fine, but a
   re-load path would need a re-capture.

## Exact commands

```bash
cd /home/abg/Projects/pp2-opt-wt/mtp

# compile only (CPU-safe, no GPU kernels run)
./tools/bench_pp2.sh sync
./tools/bench_pp2.sh build

# single-GPU vs PP2 greedy token parity at mtp=0 (must PASS unchanged)
./tools/pp2_parity.sh /home/user/models/inkling-2-mini \
  /home/user/Projects/squid5090/bin/squid5090-3ee093c \
  /home/user/scratch/feat_mtp-restore/src/zig-out/bin/squid5090

# byte-identical-to-before gate: reference tokens from the pinned commit, then compare
./tools/bench_pp2.sh ref                 # builds ad59ef8, writes tools/refs/parity_A_<layout>_mtp0.tokens
./tools/bench_pp2.sh run --classes A     # writes .audit/a8-bench/results/<utc>/runs.jsonl
# (run compares each A-class run against that reference and records parity=1|0 in runs.jsonl)

# bench (needs iron idle: the harness refuses while inkling-squid-pp2.service is active
# or either GPU holds >= 1 GiB)
./tools/bench_pp2.sh preflight
./tools/bench_pp2.sh all --classes A,B --layouts reverse --runs 3
```

All of these need the live service stopped — `tools/bench_pp2.sh` deliberately refuses otherwise and
never starts/stops it.

## Riskiest unverified assumption

**That tap 2 is written inside segment 1 (visits 6-41) rather than at the segment boundary that
`entry_norm_precomputed` short-circuits.** The tap copy is only correct if visit 41's entry post runs
on GPU0 before the GPU0→GPU1 transition; if the depth-norm were instead precomputed by GPU0's
segment-end fused kernel *without* the `pre_tap_out` argument, `dst.taps[2]` would hold whatever the
previous forward left there and only the parity test above would catch it.

Read of the code says it is fine — `engine.zig:2310-2315` skips the `prev_mlp_pending` branch only
for `vi == segment_begin` (6 and 42), and the tapped visits 5/23/41 are none of those — but that is a
static read of a control-flow guard, not an execution. Cheap way to retire it: on the first real MTP
run, dump `taps[0..4]` after the forward at two positions and confirm tap 2 changes with the input.

Second, and equally unverified: **`dspark_mix_kernel`'s row indexing matches the copy** — it reads
`taps + (m*B + b)*HIDDEN`, so a `2·B·HIDDEN` copy at offset `1·B·HIDDEN` covers exactly `m=1,2` for
all `b`. True by layout construction, never executed.
