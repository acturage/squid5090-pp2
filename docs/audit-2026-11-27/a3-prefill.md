# A3 — Prefill path audit (PP2 fork `main` vs. iron's `wip-iron-live`, vs. upstream `origin/main`)

Auditor: A3. Date: 2026-11-26.
Repo audited: `/home/abg/Projects/pp2-opt` @ `ad59ef8` (`main`) and branch `wip-iron-live` (uncommitted iron experiment, frozen as a branch at fork time).
Upstream reference: `/home/abg/Projects/forks/squid5090` @ `origin/main` = `124afb8`.
Target: iron, 2× RTX 5060 Ti 16 GB (cc 12.0, 36 SM), CUDA 13.4.

Legend: **[M]** = measured on iron (command/log shown), **[S]** = static fact read from code (file:line), **[H]** = HYPOTHESIS (not verified by execution).

---

## 0. Method / what could actually be executed

| What | Result | Command |
|---|---|---|
| Zig typecheck of `main` | clean | `zig build-obj src/main.zig -OReleaseFast -lc -fno-emit-bin` (zig 0.17.0, tree exported via `git archive main`) |
| Zig typecheck of `wip-iron-live` | **clean** | same, from `git archive wip-iron-live` |
| CUDA compile of the wedit | **not run locally** (no `nvcc` on 128). **[M]** evidence it *did* compile and run on iron: `iron:/tmp/dbg-pp2.log` contains `cublasCreate dev=0 handle=…` / `dev=1`, a line that exists **only** in the wedit's `kernels_prefill.cu` diff | `ssh iron cat /tmp/dbg-pp2.log` |
| Prefill timing, PP2 (wedit binary, layout `6:12:6-reverse`) | **108.38 ms** for `prompt=62` | `iron:/tmp/dbg-pp2.log` |
| Prefill timing, single-GPU `--no-graph` (same 62-token prompt) | **131.52 ms**, identical `TOKENS: 200001` | `iron:/tmp/dbg-single-ng.log` |
| Prefill timing, PP2, `prompt=24` (pure per-8 path) | 93.13 / 91.98 / 106.68 / 106.81 ms over 4 runs | `iron:/tmp/dbg-rev{,2,3,4}.log` |
| Prefill timing, single-GPU, `prompt=24` | 82.81 ms | `iron:/tmp/dbg-base.log` |
| PCIe link | **Gen3 ×16 max** (`pcie.link.gen.max=3`, `width.max=16`); topology `NODE` (no PIX/PHB, no NVLink) | `nvidia-smi --query-gpu=pcie.link.gen.max,pcie.link.width.max --format=csv`; `nvidia-smi topo -m` |
| Service state | `inkling-squid-pp2.service` = **inactive**; no journal available | `systemctl is-active …` |

Nothing was restarted, written or killed on iron; only `cat`/`grep`/`nvidia-smi`/`systemctl` were used.

---

## 1. What PP2 actually does for prefill on `main`

### 1.1 Call path

```
PP2Engine.generate_with_hint            src/pp2_engine.zig:430
  └─ chunk loop                          src/pp2_engine.zig:514-543
       batch = constants.mtp_block_size_max           :517   (= 8, src/constants.zig:41)
       prepare_batch_inputs(tokens[pi..pi+batch])     :524   (src/pp2_engine.zig:615-639)
       run_forward(@intCast(batch), is_final_chunk)   :525   (src/pp2_engine.zig:641-686)
         └─ for each of 3 segments (see 1.4)
              eng.record_segment(batch, begin, end, false, lm_head)   :660-666
         └─ transfer_state(...) per boundary                       :669-678
```

### 1.2 Batch granularity

**8 tokens per forward, always.** `batch = constants.mtp_block_size_max` (`src/pp2_engine.zig:517`), and `mtp_block_size_max = 8` (`src/constants.zig:41`). The only exception is a final chunk of `remaining < 8` (`:516-517`). `record_segment` re-asserts `batch_size >= 1 and batch_size <= constants.mtp_block_size_max` (`src/engine.zig:2097`), i.e. the per-visit path is structurally capped at B=8.

This is the *decode* path re-used for the prompt: the same 48-visit loop, the same 9-ish launches per visit, the same `MOE_MAXM = 8` MoE kernels (`cuda/kernels_gemv.cu:1356`), just with a 8-row `B` instead of 1.

### 1.3 Kernels per 8 tokens (one visit = one physical layer, exact path)

Per visit, in `record_segment` (`src/engine.zig:2139-2630`), for iron's `--mode nvfp4`:

| # | launch | line |
|---|---|---|
| 1 | `mega_mlp_post_next_depth_norm` (prev MLP post **fused with** this visit's depth-norm) *or* `fused_depth_norm` | `src/engine.zig:2250` / `:2282` |
| 2 | `controller_mega_nvfp4` — only on `use_prior` visits (24 of 48) | `src/engine.zig:2328` |
| 3 | `qkvrg_fused` (1 launch; 3× `linear_h` on the non-half-dense path) | `:2369` / `:2371-2377` |
| 4 | `mega_global_sconv_prep_store` (global layer) *or* `mega_local_sconv_prep_store` | `:2381` / `:2406` |
| 5 | `relative_attention_gated` (windowed attn + rel-bias + gate) | `:2425` |
| 6 | `linear_h` (o_proj) | `:2444` |
| 7 | `mega_attn_post_mlp_in` (attn sconv + residual + MLP depth-norm + block commit) | `:2451` |
| 8 | `route_topk_nvfp4` (128-expert top-8) | `:2490` |
| 9 | `moe_gate_up_h` (`moe_up_tc_kernel`, grid `(144, B*8)`) | `:2514` |
| 10 | `moe_down_h` (`moe_down_tc_kernel`, grid `(144)`) | `:2515` |
| 11 | `mega_mlp_post_res` — **only at visits 17 and 29**, where the pending chain is closed inside the segment (`prev_mlp_pending = false`) | `src/engine.zig:2521-2541` |

Count per 8-token chunk **[S, static call-graph count]**: rows 1+3..10 = **9 launches per visit**, +1 on the 24 `use_prior` visits (`48×9 + 24 = 456`), + 2 `mega_mlp_post_res` (visits 17/29) = 458, + `embed_norm` (1), + 2×( `extract_block` + `rmsnorm` ) at the pass-1/pass-2 entries (`:2182-2183`), + on the final chunk only `lm_head_argmax` (2: stage1+stage2, `:2699`) and `inc_pos_and_copy_tok` (1).
→ **≈ 460 host-side kernel launches per 8-token chunk ≈ 57 per token.** A 2048-token prompt = 256 chunks = **≈ 118 000 launches**.

The per-visit kernels are **weight-streaming at B=8**: `moe_up_tc_kernel` launches one CTA per 16 output rows *per (token,slot)* (`dim3((2*INTERMEDIATE)/MOE_TILE, B*TOP_K)`, `cuda/kernels_gemv.cu:1778`) so every routed expert's weights are re-read for each of its ≤8 tokens; `moe_down_tc_kernel`'s grid has **no B dimension at all** (`cuda/kernels_gemv.cu:1788`) — it loops M ≤ 8 tokens inside the CTA (`MOE_MAXM = 8`, `:1356`).

### 1.4 Boundary transfers between GPU0 (layers 6-17, visits 6-41) and GPU1 (layers 0-5, 18-23)

Layout `middle12_reverse` → `segment_ranges` = **3 ranges**, asserted in `src/pp2.zig:84-88`:

| range | visits | device |
|---|---|---|
| 0 | 0..6 (layers 0-5) | GPU1 |
| 1 | 6..42 (layers 6-17 × 3 passes) | GPU0 |
| 2 | 42..48 (layers 18-23) | GPU1 |

Transfers happen in `run_forward` at `src/pp2_engine.zig:669-678` → `transfer_state` (`:688-742`), i.e. **2 boundaries per 8-token chunk**, and they are *copies of activations*, not of KV (each GPU allocates the KV/conv caches only for the visits it owns — `src/engine.zig:384-399` skips `!visit_owned` — so `k_cache[vi]`/`mlp_ring[vi]` are per-visit and per-device).

Copies enqueued on the **source** stream (`:703-712`), signalled to the destination with `transition_events[ri]` (`:739-741`):

| boundary | payload |
|---|---|
| GPU1→GPU0 (next_begin = 6) | `hidden` `:713`, `blocks` `:721`, `residual` `:722`, `attn_in[0]` + `attn_in_h[0]` + `partial` `:728-731` |
| GPU0→GPU1 (next_begin = 42) | same + `saved` + `prior_last` because `src_device == 0` `:717-720` |

Byte cost at B=8 **[S, derived from `constants.hidden_dim = 2304`]**: `state = 8·2304·4 = 73 728 B`, `half = 36 864 B`, `blocks = 8·4·2304·4 = 294 912 B` → **626 688 B** (GPU1→GPU0) and **774 144 B** (GPU0→GPU1) = **1.40 MB per chunk, ~0.175 MB per token**. At B=8 this is noise; at B=2048 it becomes the dominant design constraint (see §2.4).

Readback/back-pressure: both streams wait on `release_event` before the next chunk's H2D (`src/pp2_engine.zig:625`), which is recorded after GPU1's last segment (`:684-685`). **Chunks are therefore fully serialized across the two GPUs** — GPU1 idles while GPU0 runs 36 visits, and vice versa.

### 1.5 Measured cost of the current path **[M]**

* `prompt=24` on PP2 `6:12:6-reverse`: 93.13 / 91.98 / 106.68 / 106.81 ms (3 chunks of 8) → ~31–36 ms per 8 tokens.
* Single-GPU baseline, `--no-graph`: 82.81 ms for the same 24 tokens (27.6 ms/chunk).
* `prompt=62`: 108.38 ms PP2 (wedit, see §2) vs 131.52 ms single-GPU `--no-graph`.

First-chunk effects dominate the small-prompt numbers; treat them as upper bounds on the marginal per-chunk cost. A 2048-token measurement does not exist yet (see §6).

---

## 2. What the uncommitted wedit does (`main..wip-iron-live`)

`git -C /home/abg/Projects/pp2-opt diff --stat main..wip-iron-live`
→ `cuda/kernels_prefill.cu` 40 changed lines, `src/engine.zig` 196, `src/pp2_engine.zig` 133; 3 files, +287/−82.

### 2.1 Inventory

| change | file:line (wip) | what it does |
|---|---|---|
| per-device cuBLAS handles `g_cublas[8]` + `cudaStreamQuery`/`cublasSetStream` diagnostics | `cuda/kernels_prefill.cu:22-56` | fixes "one handle per process" so GPU0 and GPU1 each get a handle; keeps `CUDA_DEFAULT_MATH` |
| richer `cublasGemmEx` failure dump (device/pointer attrs) | `cuda/kernels_prefill.cu:1322-1336` | diagnostic only |
| `pp2_prefill_batch_max = 2048` | `src/pp2_engine.zig:23` | chunk ceiling |
| `warmup_prefill_cublas()` per device after peer-access enable | `src/engine.zig:529-531`, called `src/pp2_engine.zig:105-108` | avoids first-chunk handle creation |
| `warmup` skipped inside `Engine.init` for owner-filtered engines | `src/engine.zig:519` | ditto (handle must be created after both contexts exist) |
| `!SQUID_NO_TC_PREFILL and remaining > 32` fast path | `src/pp2_engine.zig:522-545` | picks `chunk = min(2048, (remaining−1) & ~7)`, honours prefix-checkpoint targets, calls the batched path, else falls through to the per-8 path |
| `run_prefill_chunk_batched` | `src/pp2_engine.zig:720-766` | waits `release_event` on both devices, then per segment calls `prefill_chunk_batched_segment` and `transfer_prefill_state`; records `release_event` on GPU1 |
| `transfer_prefill_state` | `src/pp2_engine.zig:769-811` | 8 `peer_copy` calls per boundary (see §2.4) |
| `peer_copy` now logs then still asserts | `src/pp2_engine.zig:869-891` | diagnostics |
| `p_boundary_ring`, `p_boundary_mlp_sconv_w` fields + arena alloc | `src/engine.zig:293-294`, `:500-501`, VRAM accounting `:3015-3018` | carries the previous visit's MLP conv ring across the device boundary |
| `prefill_chunk_batched` (wip `src/engine.zig:1352`) split into `+ prefill_chunk_batched_segment(start_i, chunk_len, commit_dspark, begin, end)` | `src/engine.zig:1360` | the actual seam: `begin == 0` runs `embed_norm`, `block_count/has_prior` initialised from `pp2.segment_initial_*`, visit loop becomes `begin..end`, `prev_mlp_pending = begin != 0`, `p_boundary_ring` used for `vi == begin`, final norm/DSpark only when `end == 48` |

### 2.2 Does it compile? Is anything stubbed?

* **Zig: compiles.** `zig build-obj src/main.zig -OReleaseFast -lc -fno-emit-bin` on the exported `wip-iron-live` tree exits 0 (same command on `main` also exits 0, so the toolchain is not hiding anything).
* **CUDA: compiled on iron (inferred, strong).** `iron:/tmp/dbg-pp2.log` at 23:46 contains `cublasCreate dev=0 handle=0x343c79c0` / `dev=1 handle=0x3a05f550`; those `fprintf`s exist only in the wedit. **[H]** only the "compiled for sm_120a by nvcc 13.4" step itself was not re-run by me (no nvcc on 128, iron is read-only).
* **No stubs.** There is **no** `@panic`, `unreachable`, `TODO`, `FIXME` or assert-as-placeholder in the added code. `prefill_chunk_batched_segment` is fully defined (`src/engine.zig:1360-1890`), `run_prefill_chunk_batched` and `transfer_prefill_state` are fully defined (`src/pp2_engine.zig:720-811`).
* **It runs.** `iron:/tmp/dbg-pp2.log`: `prompt=62`, and the only `[dbg-entry]` lines are **6 lines, all at `pos=56`, visits 6/12/18/24/36/42** → the first 56 tokens were produced by the batched path and only the 6-token tail went through `record_segment`. `TOKENS: 200001`, identical to the single-GPU run of the same prompt (`iron:/tmp/dbg-single-ng.log`). That is 1 token of parity evidence, nothing more.

### 2.3 Structure of the seam (this part is right)

`prefill_chunk_batched_segment` keeps the single-GPU batched operation order and only changes *which visits a device runs*:

* `begin == 0` → `embed_norm` (`src/engine.zig:1384-1386`); otherwise the input `hidden` arrives by peer copy.
* `block_count` / `has_prior` seeded from `pp2.segment_initial_block_count` / `segment_initial_has_prior` (`:1388-1389`, defs `src/pp2.zig:112-126`, `:257-262`) — same seeding the per-8 path uses (`src/engine.zig:2131-2132`), so the two paths agree on residual-block bookkeeping.
* `prev_mlp_pending = (begin != 0)` (`:1390`): the pending MLP post of the previous visit is executed at `vi == begin` with **`p_boundary_ring` + `p_boundary_mlp_sconv_w`** (`:1429-1458`) instead of `mlp_ring[vi-1]`.
* Final norm / LM-head prep only when `segment_end == 48` (`:1839`).
* `capture_prelude` stays device-local: visit 5's post is written into `p_prelude` by the *consumer* (visit 6, GPU0) — no extra transfer needed (`:1410-1413`, `:1447`).

I checked the boundary bookkeeping against the per-8 path: block commits at `l % 6 == 0` happen in the attn sconv-post in both paths (`:1689-1708` vs `:2451`), the depth-norm precomputation shortcut `pp2.entry_depth_norm_precomputed` is *deliberately not used* by the batched path (it recomputes with the standalone `fused_depth_norm`), so no stale-block dependency. The seam is coherent.

### 2.4 State transfer per chunk (the part that is not right)

`transfer_prefill_state` (`src/pp2_engine.zig:769-811`) copies, per boundary, at chunk size B:

| buffer | bytes at B=2048 | needed? |
|---|---|---|
| `p_hidden` | 18.9 MB | yes |
| `p_blocks` (4 planes) | 75.5 MB | yes |
| `p_residual` | 18.9 MB | yes |
| `p_moe_slot_out` (8 slots) | **151.0 MB** | only because the pending MLP post is deferred to the *destination* |
| `p_saved` | 18.9 MB | not needed on `middle12_reverse` (no cross-pass controller at the boundary) |
| `p_prior_last` | 18.9 MB | not needed (same reason) |
| `p_boundary_ring` | 0.15 MB | yes |
| `p_boundary_mlp_sconv_w` | 0.02 MB | yes |
| **total per boundary** | **302 MB** | |
| **total per chunk (2 boundaries)** | **604 MB** | |

**[S]** derived from `constants.hidden_dim=2304`, `top_k_experts=8`, `sconv_ring_slots=16`, `conv_tap_count=4` (`src/constants.zig:6,26,27,30`).
**[M]** the link is PCIe Gen3 ×16 (15.75 GB/s theoretical, ~12–13 GB/s realistic), topology `NODE` → **≈ 46–50 ms of pure copy per 2048-token chunk**, i.e. on the order of a third of upstream's entire 2048-token prefill budget. At B=512 it is ~115 MB/chunk (~9 ms); at B=256 ~58 MB (~4.6 ms).

Two of those buffers (`p_saved`, `p_prior_last`, 37.8 MB/chunk) are provably unused on this layout, and `p_moe_slot_out` (151 MB) exists only because the wedit chose to *defer* the boundary MLP post instead of *closing* it on the source device — which is exactly what the per-8 path does with `mega_mlp_post_next_depth_norm` (`src/engine.zig:2250`, cf. `src/pp2.zig:128-140`). Closing the pending post at `segment_end` on the source device (4 extra launches) would cut the boundary payload from 302 MB to `hidden + blocks + residual = 113 MB`, and would delete `p_boundary_ring` / `p_boundary_mlp_sconv_w` entirely.

### 2.5 What the wedit does *not* do (design gaps, not stubs)

1. **No LM head in the batched chunk.** `prefill_chunk_batched_segment` ends at the final depth-norm (`src/engine.zig:1839-1890`); `lm_head_argmax` only lives in `record_segment` (`:2699`). The wedit compensates by leaving ≥1 token for the per-8 path (`src/pp2_engine.zig:526-527`). Consequence: every request pays at least one 8-token exact chunk (§1.5: 31–36 ms per 8-token chunk) — a hard TTFT floor and, for ≤32-token prompts, **zero** benefit.
2. **No DSpark/MTP.** `commit_dspark = false` is hard-coded at the call site (`src/pp2_engine.zig:746`), so taps at visits 5/23/41 are never written for batched chunks. Harmless today (MTP is off in PP2, `src/main.zig:258`), fatal for backlog item P1-5.
3. **Inherits three PP2-only kernels that serialize over B** — this is the real blocker, see §3.2 and §3.3.
4. **3:1 compute imbalance + full per-chunk serialization.** GPU0 runs 36 of 48 visits (`src/pp2.zig:84-88`); with the `release_event` gate at every chunk (`src/pp2_engine.zig:625`, `:733`) the two GPUs never overlap, so aggregate utilisation is ≤ 48/(2·36) = 67 % and the theoretical ceiling from software-pipelining two chunks is only `48/36 = 1.33×`. A `split_12_12` layout (24/24 visits, 5 boundaries) would give `48/24 = 2×` pipelined headroom, at 2.5× the transfer count.
5. **No parity gate.** `tools/pp2_parity.sh` compares one greedy prompt against a single-GPU binary *including decode* (`tools/pp2_parity.sh:9-30`, grep at `:28`), has no prefill-path toggle and no KLD. Nothing in the repo compares `SQUID_NO_TC_PREFILL=1` vs unset.
6. **Silent failure mode:** `_ = cuda.squid_cuda_device_enable_peer_access(0,1)` discards the return code (`src/pp2_engine.zig:102-103`). If peer access is unavailable, `cudaMemcpyPeerAsync` silently stages through host memory and the 604 MB/chunk figure above gets ~2× worse. **[H]** — GeForce parts normally cannot do PCIe P2P; nothing in the repo proves the current path is direct.

### 2.6 Verdict — good base?

**Keep the seam, do not keep the transfer design, and re-port the three kernels.** Concretely:

* The *seam* (`prefill_chunk_batched_segment` + `p_boundary_ring` + per-device cuBLAS) cannot be re-ported from upstream — upstream is single-GPU and has no notion of a visit subset. This is genuine, correct, and the only part of the wedit that is hard to reproduce. Value it.
* The *transfer strategy* is worse than the baseline's own trick and should be redesigned (close the pending post at the source: 302 MB → 113 MB, and `p_saved`/`p_prior_last` dropped).
* The *kernels* it drives are the B≤8 PP2 versions; two of them are serial-over-B and will dominate at B=2048 (§3.2). Porting upstream's versions is a prerequisite, not an optimisation.

So: **hybrid, in this order — seam (done) → kernels (port) → transfer (redesign) → pipeline (new).** Re-porting the whole prefill from upstream is impossible without redoing the seam anyway.

---

## 3. The three upstream improvements, in detail, with PP2 status

### 3.1 (a) `B=2048` multi-stage `cp.async` 128×128×64 grouped MoE GEMM

Upstream: `enum class WgemmMode` `origin/main:cuda/kernels_prefill.cu:704`, `WG_TN=128` `:705`, `WG_BK=64` `:706`, `WG_AS=3` `:707`, `WG_NT=256` `:708`, `WgCfg` `:750-767` (`SMEM` formula `:765`, `static_assert(K % WK == 0 && SMEM <= 101376)` `:766`), kernel `p_wgemm_kernel` `:791-1000`, `dispatch_wgemm_tm` `:1013-1032` (TM=32 for B≤512, TM=128 otherwise, grid = `256 * NTILES_N`), launchers `launch_prefill_moe_gate_up_h` `:2470`, `launch_prefill_moe_down_h` `:2493`.

**PP2 status: ported, byte-for-byte, but unreachable at runtime.** PP2 has `WgemmMode` `cuda/kernels_prefill.cu:505`, same constants `:506-508`, identical `WgCfg` `:551-568` (same 101376 assert `:567`), identical kernel `:592`, identical `dispatch_wgemm_tm` `:810-827` (including `cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, SMEM)`), identical launchers `:1454-1479`, identical `p_sort_experts_kernel` (diff vs upstream: no changes). The only delta in the whole family is `wg_cp_async4` missing the zero-fill `src_bytes` operand (harmless: only used for scale loads) and the `uint4` scale read in the MXFP8 inner loop being 4× more SMEM traffic.

The problem is reachability: the only callers are `src/engine.zig:1782` and `:1792` inside `prefill_chunk_batched`, whose only callers are `prefill_range`/`prefill_final_range` (`src/engine.zig:1263`, `:1333`), whose only callers are the **single-GPU** `Engine.generate_with_hint` (`src/engine.zig:1030`, `:1036`). `PP2Engine.generate_with_hint` never calls them (§1.1). **So on `main`, `p_wgemm_kernel` is dead code in the PP2 runtime**, and PP2 prefill runs the B≤8 `moe_up_tc_kernel`/`moe_down_tc_kernel` instead. The wedit is what finally makes it live.

### 3.2 (b) 2D-tiled 576-CTA 4-tap short-conv + separate ring-commit kernel

Upstream:
* `SCONV_T_BLK = 32` `origin/main:cuda/kernels_prefill.cu:268`; `p_sconv_post_res_kernel` `:270-357`, `__launch_bounds__(64)`, **one thread = 4 channels** (`HIDDEN4 = HIDDEN>>2 = 576`, `:287`), weights fetched as two `uint4` loads (`:299-303`); launcher `:2288-2310` → `<<<dim3(9, ty), 64>>>` with `ty = ceil(B/32)` = **576 CTAs at B=2048**, and when `ty > 1` a **separate** `p_sconv_ring_commit_kernel<<<9, 64>>>` `:2302-2304` (kernel `:359-376`) because `(pos0+B-1)&15` aliases `(pos0-1)&15` across CTAs.
* Fused prep-store: `p_local_sconv_prep_store_kernel` `:1385` + `p_kv_ring_commit_kernel` `:1364` launched as `<<<dim3(64,B),128>>>` + `<<<dim3(KV_DIM/256,2),256>>>` (`:2316-2328`); the global variant folds the dynamic K/V conv **into** `p_global_attn_prep_store_kernel` (`:1471`) at `<<<dim3(64,B),128>>>` plus the same ring commit (`:2330-2366`).

**PP2 status: partially ported, and the two hottest pieces are missing.**
* `p_sconv_post_res_kernel` exists (`cuda/kernels_prefill.cu:104-166`) and *is* 2D-tiled (`<<<dim3(9, ty), 256>>>`, `:1320`), but it is the **scalar** variant: `c = blockIdx.x*256 + tid` over `HIDDEN = 2304` (`:112-113`), 4 separate bf16 weight loads (`:120-123`) — 4× the threads and 4× the memory instructions of upstream's `float4` version. Same CTA count (576), so it scales; it is just slower.
* `p_sconv_ring_commit_kernel` exists (`:168-183`, launcher `:1324`).
* **`p_kv_ring_commit_kernel` does not exist in PP2 — confirmed.** `grep -rn "kv_ring_commit" cuda/ src/` → no hits; only `p_sconv_ring_commit_kernel`. (Upstream `:1364`; also flagged in `OPT-PLAN.md:26`.)
* Consequently PP2's local prep path is **three** launches over a *serial-over-B* kernel: `launch_prefill_local_sconv_prep_store` (`:1339-1351`) calls `launch_static_sconv(k_proj)` + `launch_static_sconv(v_proj)` — `static_sconv_kernel` is one thread per channel looping `for (b = 0; b < B; ++b)` (`cuda/kernels_inkling.cu:505-533`, launch `:2544` = `<<<(width+255)/256, 256>>>` = **4 CTAs**) — plus `attn_prep_store_kernel<<<dim3(B,64),128>>>` (`:2559`). At B=2048 that is 4 CTAs each doing 2048 serial iterations, replayed over **8 slices** of 256 tokens (`src/engine.zig:122`, `:1626-1650`).
* The global path is worse: PP2 keeps a **PP2-only** `p_dynamic_sconv_kv_inplace_kernel` (`cuda/kernels_prefill.cu:828-876`) launched as `<<<dim3(KV_DIM/256, 2), 256>>>` = **8 CTAs** with a `for (b = 0; b < B; ++b)` loop and per-token dynamic tap loads (`:843-874`), called once per global visit with the full B (`:1373`). Upstream replaced exactly this with the 2D `p_global_attn_prep_store_kernel`.

So the "576-CTA" win upstream measured (`sconv 70.3 ms → 27.4 ms`, `LEARNINGS.md:149`) **is not present in PP2 for either the local (`4` CTAs) or global (`8` CTAs) prep path** — only for `p_sconv_post_res`, and there in a 4×-dumber form. These two kernels are the single largest blocker to a fast batched prefill on PP2.

### 3.3 (c) native FP8 `cublasLtMatmul` dense prefill

Upstream `launch_prefill_gemm_h` (`origin/main:cuda/kernels_prefill.cu:2221`): if `w.kind == FP8 && B >= 32 && (B&15)==0 && (w.cols&15)==0 && (w.rows&3)==0` → row-wise FP16→E4M3 quantize (`p_quant_f16_to_e4m3_rowwise_kernel` `:74-158`), `cublasLtMatmul` with a cached descriptor/algo (`cache_fp8_algo_entry` `:2112-2180`, cache `:32-37`, 32 MiB workspace `:27`), then a vectorized post-scale (`p_scale_y_fp8_kernel` `:160-180`) and `return`; otherwise the old dequant→`cublasGemmEx` path (`:2262-2287`). Algos are pre-tuned for the four hot shapes `{6552,2048,2304}, {2304,2048,3072}, {1024,2048,2304}, {2048,2048,2304}` in `launch_prefill_warmup_cublas` `:2182-2215`. Measured upstream: `dense_tc 42.7 → 15.9 ms` at B=2048 (`LEARNINGS.md:290`).

**PP2 status: absent.** `launch_prefill_gemm_h` (`cuda/kernels_prefill.cu:1273-1309`) unconditionally dequantizes the weight into `w_f16_scratch` (NVFP4 `:1280-1283`, FP8 `:1284-1287`, BF16 `:1288-1292`) and calls `cublasGemmEx` — i.e. **the whole weight matrix is rewritten to F16 on every single GEMM call**, 3× per visit for QKV + 1× o_proj + 1× router + (global) 2× tap projections. No `cublasLt` in PP2 at all (`grep cublasLt cuda/ src/ build.zig` → nothing), no build.zig link, no quant kernel, no algo cache. The wedit only fixed the *handle* (one per device), which is orthogonal.

Also absent: upstream's newer `p_wgemm_blkscale_kernel` (`:1134`, native `mma.kind::mxf4nvf4` block-scaled MoE, `moe 94.5 → 38.3 ms`, `LEARNINGS.md:291`) — PP2 has no `mxf4nvf4` prefill MoE at all.

---

## 4. Shared-memory budget for a 36-SM `sm_120` part

**Limits I rely on** (NVIDIA *Blackwell Tuning Guide*, CUDA 13.4 archive — matches iron's toolkit):
* shared memory per SM for cc 12.0 = **128 KB**
* max shared memory per thread block for cc 12.0 = **99 KB**
Corroborated in-tree by `static_assert(K % WK == 0 && SMEM <= 101376)` (99 KiB) at `cuda/kernels_prefill.cu:567` = `origin/main:cuda/kernels_prefill.cu:766`.

**What the upstream tile+stages needs** — `WgCfg::SMEM` (`cuda/kernels_prefill.cu:551-568`), recomputed for the shipped configurations:

| fmt | K | TM (tile-M) | A stages | W stages | SMEM | vs 99 KiB |
|---|---|---|---|---|---|---|
| NVFP4 | 2304 | 128 | 3 | 3 | **98 304 B (96.0 KiB)** | fits |
| NVFP4 | 1152 (down) | 128 | 3 | 3 | 89 088 B (87.0 KiB) | fits |
| NVFP4 | 2304 | 32 (B≤512 variant) | 3 | 6 | 92 160 B (90.0 KiB) | fits |
| MXFP8 | 2304 | 128 | 3 | 4 | 99 328 B (97.0 KiB) | fits (250 B of head-room) |
| MXFP8 | 2304 | 32 | 3 | 7 | 93 184 B (91.0 KiB) | fits |

Every upstream configuration fits **and none of them leaves room for a second resident block** (2 × 96 KiB = 192 KiB > 128 KiB). With `__launch_bounds__(WG_NT, 1)` (`cuda/kernels_prefill.cu:592`) this is intentional: **exactly 1 CTA/SM, 8 warps, 12.5 % warp occupancy**, and all latency hiding comes from the 3-stage `cp.async` pipeline. On a 170-SM 5090 that is 170 concurrent CTAs; on a 36-SM 5060 Ti it is **36**. The arithmetic is unchanged; only the wave count is 4.7× larger (up for 128 experts ≈ 18 tiles × 128 = 2304 CTAs ≈ 64 waves — fine).

**Infeasible vs merely slow** (same `WgCfg` algebra):

| config | SMEM | verdict |
|---|---|---|
| TM=128, A-stages=**4** | 114 688 B (112 KiB) | **infeasible** — exceeds the 99 KiB block limit; the `static_assert` fires |
| TM=160 / 192 / 256, 3 stages | 108 / 120 / 144 KiB | **infeasible** |
| WG_TN=256 (any stage count) | ≥ 140 KiB | **infeasible** |
| TM=64, A-stages=4, W=3 | 81 920 B (80 KiB) | feasible (deeper pipeline, half the weight reuse) — *slow*, not illegal |
| TM=32, A-stages=4, W=6 | 96 256 B (94 KiB) | feasible — but 4× the weight traffic per output tile at B=2048 |
| TM=32 at B=2048 | — | *slow*: avg tokens/expert reuse falls from 128 to 32 (`LEARNINGS.md:148`) |
| 2-stage A pipeline | — | *slow on this part specifically*: 1 CTA/SM means nothing else can cover an unhidden `cp.async` wait |

So for the 5060 Ti: **the upstream 128×128×64 / 3-stage / 99 KiB config is the only sane choice, and it is legal**; the interesting degree of freedom is TM (32 vs 128) which trades weight traffic against pipeline depth, and nothing about smem forces a 36-SM-specific retune. What *does* need 36-SM attention is the grid: `grid = 256 * NTILES_N` (`:821`) is a pigeonhole bound tuned for 170 SMs; on 36 SMs a cap at `36 × k` tiles would cut the empty-CTA tail at small expert counts — **[H]**, measure before changing.

One caveat with real teeth: because 96 KiB > 64 KiB of "static" smem, the kernel *must* go through `cudaFuncSetAttribute(MaxDynamicSharedMemorySize, SMEM)`; PP2 already does (`cuda/kernels_prefill.cu:817-818`). Any port of these kernels that drops that line fails at launch with `cudaErrorInvalidValue` — and on a PP2 seam where one device is `set_device`-switched per segment, a failure there is easy to mis-attribute.

---

## 5. Ordered port plan + parity definition

### 5.1 Ordered plan (each step independently shippable, each with a gate)

| # | step | exact seam | why in this order | gate |
|---|---|---|---|---|
| 1 | **Redesign the boundary transfer**: close the pending MLP post on the *source* device at `segment_end != 48` (reuse `squid_launch_prefill_sconv_post_res` + the depth-norm the destination would run), then drop `p_moe_slot_out`/`p_saved`/`p_prior_last` from the copy set | `src/pp2_engine.zig:769-811` (`transfer_prefill_state`), `src/engine.zig:1429-1462` (epilogue), fields `src/engine.zig:293-294` | cuts 302 MB → 113 MB per boundary *before* anything else gets faster; also deletes the cross-device `p_boundary_ring` hack, removing a whole class of parity bugs | transfer bytes logged per chunk; greedy parity |
| 2 | **Port `p_local_sconv_prep_store_kernel` + `p_kv_ring_commit_kernel`** (upstream `:1385`, `:1364`, launcher `:2316-2328`) | new symbol in `cuda/kernels_prefill.cu`, decl `cuda/kernels.hpp:589`, ABI `cuda/cuda_abi.cu:705`, Zig extern `src/cuda.zig`, call site `src/engine.zig:1634-1650` | removes the 4-CTA serial static conv that runs 2× per 256-token slice (8 slices → 16 × 2048-iteration serial loops per visit); the ring-commit kernel is what makes it legal | bit-exact vs per-8 on local layers (see 5.2(a)) |
| 3 | **Port the fused 2D global prep store** (upstream `:1471`, launcher `:2330-2366`) and delete `p_dynamic_sconv_kv_inplace_kernel` | `cuda/kernels_prefill.cu:1353-1388` (launcher), call site `src/engine.zig:1583-1608` | kills the 8-CTA / 2048-iteration kernel on every global visit (8 per chunk); also removes one launch per global visit | as above, global layers |
| 4 | **Vectorize `p_sconv_post_res_kernel` to `float4` / 64 threads** (upstream `:270-357`) | `cuda/kernels_prefill.cu:104-166`, launcher `:1311-1332` | 4× fewer threads and 4× fewer memory instructions on the kernel upstream measured at 26 % of prefill | bit-exact (`exact/bf16` mode) |
| 5 | **Turn on the grouped MoE GEMM** (no port needed — verify wiring only) | `src/engine.zig:1782`, `:1792`; `cuda/kernels_prefill.cu:1454-1479` | already in-tree; only reachability changes once step 1–4 land | tokens/expert ≥ 96 at B=2048 (debug counter) |
| 6 | **Native FP8 `cublasLtMatmul` dense prefill** (upstream `:2226-2258` + `:74-180` + `:2112-2215`, plus `cublasLt` in `build.zig:80-85`) | `cuda/kernels_prefill.cu:1273-1309`, `build.zig` link line | biggest single dense-GEMM win (2.7× upstream) but *lossy* → must come after the correctness gates exist | KLD gate only (5.2b), not token parity |
| 7 | **Chunk-level software pipeline**: double-buffer the activation set so GPU0 starts chunk N+1 while GPU1 finishes chunk N (replace the `release_event` gate at `src/pp2_engine.zig:733` with per-chunk slots) | `src/pp2_engine.zig:720-764`, `:625` | the only way past 67 % aggregate utilisation; ceiling `48/36 = 1.33×` on this layout, `2×` on `split_12_12` | throughput only (no semantic change) |
| 8 | **Layout decision**: if prefill throughput matters more than the thermal argument, evaluate `split_12_12` (24/24) for prefill chunks | `src/pp2.zig:56-88` | 2× pipeline headroom vs 1.33×, at 5 boundaries/chunk instead of 2 | throughput + thermal soak |
| 9 | **Bump `prefill_local_attn_sub` 256 → 2048** with upstream's flash-attn rewrite (`LEARNINGS.md:292`) | `src/engine.zig:122`, `:1626`; local `kv_cap` grows automatically via `swa_window_tokens + prefill_local_attn_sub` at `src/engine.zig:394` (~8.4 MB per local visit per device, ~250 MB on GPU0) | 2.3× attn upstream; last because it changes attention numerics and VRAM | KLD gate + VRAM check |
| 10 | **Parity/KLD harness** | see 5.2 | must exist before step 6/9 | — |

### 5.2 Parity test definition

**(a) Greedy token parity, batched vs per-8 — the primary gate.**

```
# same binary, same weights; only the prefill path differs
SQUID_NO_TC_PREFILL=1 ./squid5090 generate $M --pp2 --pp2-layout 6:12:6-reverse \
    --mode nvfp4 --kv q4 --ctx 32768 --mtp 0 --temp 0 --max-tokens 64 --embed-host > base.log
                ./squid5090 generate $M --pp2 --pp2-layout 6:12:6-reverse \
    --mode nvfp4 --kv q4 --ctx 32768 --mtp 0 --temp 0 --max-tokens 64 --embed-host > cand.log
cmp base.log cand.log    # TOKENS: line must be byte-identical
```
Run it over a prompt set that exercises each chunk boundary the code can take, because the tail always goes through the per-8 path (`src/pp2_engine.zig:526-527`):
* `L = 32, 33, 39, 40` — chunk is 0 or 8 or 32 → mixed/edge
* `L = 63, 64, 65` — one full batched chunk + tail
* `L = 2048, 2049, 4096, 8193` — the 2048 ceiling (`src/pp2_engine.zig:23`) and a non-multiple
* plus the existing `tools/pp2_parity.sh` prompt, extended to assert `--pp2-layout 6:12:6-reverse` (the script currently greps for `split=12:12`, `tools/pp2_parity.sh:28`).

Note what this can and cannot prove: `prefill_chunk_batched_segment` re-derives the entry depth-norm with the 256-thread `fused_depth_norm` instead of the 576-thread fused kernel, which `src/pp2.zig:128-140` documents as *not* bit-exact. So **do not gate on hidden-state equality**; gate on greedy tokens, and treat any hidden-state diff as expected.

**(b) KLD vs BF16 — the accuracy gate (required before step 6 and 9).**

PP2 has no `kld` and no `logits` subcommand (`grep -n "kld" src/main.zig src/server.zig` → nothing); upstream does (`origin/main:src/main.zig:378-525`), and the corpus lives only upstream (`origin/main:tools/kld_corpus.txt`, 527 lines, 7,784 scored positions per `LEARNINGS.md:296`).

```
# 1. reference logits from the exact/BF16 single-GPU build
./squid5090 logits $M --prompt-file tools/kld_corpus.txt --mode exact --kv bf16 --out ref.bin
# 2. candidate: PP2 batched prefill, same weights/quant as production
./squid5090 kld $M --prompt-file tools/kld_corpus.txt --ref ref.bin \
    --pp2 --pp2-layout 6:12:6-reverse --mode nvfp4 --kv q4
# 3. gate
#    mean_KLD <= 0.027  and  top1 >= 94.7%   (nvfp4/q4 reference numbers, LEARNINGS.md:296)
#    and |dPPL| <= 0.01
```
Both subcommands must be ported as part of item 10 (they are ~150 lines each, `origin/main:src/main.zig:378-530`); the corpus file can be copied verbatim from upstream (Apache-2.0, already attributed in `NOTICE`).

**(c) Per-kernel micro-gate (fastest signal while porting 2–4).**

Bit-exactness *is* available for the sconv kernels: with `--mode exact --kv bf16`, `SQUID_NO_TC_PREFILL=1` vs unset must produce identical `attn_ring`/`mlp_ring`/KV bytes after one 8-token chunk. `record_segment` already has `debug_print_entry_state` (`src/engine.zig:2271`) — but note the batched path does **not** call it (grep: only `record_segment`), so the harness needs its own hash dump or must call the same helper from `prefill_chunk_batched_segment`.

---

## 6. Open items I could not close

1. **No 2048-token prefill measurement exists** anywhere I could reach (the logs are all 24/62-token prompts with `gen=1`). The entire B-scaling argument is analytic; the first thing to do after step 1–4 is a 2048/8192-token TTFT run.
2. **P2P support is unproven** on iron (`nvidia-smi topo -m` → `NODE`; `enable_peer_access` return discarded at `src/pp2_engine.zig:102`). `tools/p2p_event_smoke.cu` exists but was not run (would need a GPU process on the live box).
3. **The wedit's `printf` in `get_cublas` calls `cudaStreamQuery` on every GEMM** (`cuda/kernels_prefill.cu:40-44`) — a debug artefact in the hot path, and the `cudaPointerGetAttributes` block in the failure path (`:1322-1336`) is unconditional on failure only. Clean up before any timing claim.
4. `launch_prefill_copy_taps` is scalar in PP2 (`cuda/kernels_prefill.cu:1334-1337`, `total = B*HIDDEN`) vs `float4` upstream (`:2313-2316`) — irrelevant while MTP is off, relevant at step P1-5.

---

## Appendix — commands used

```sh
# code reading
git -C /home/abg/Projects/pp2-opt log --oneline -3
git -C /home/abg/Projects/pp2-opt diff main..wip-iron-live -- cuda/kernels_prefill.cu src/engine.zig src/pp2_engine.zig
git -C /home/abg/Projects/forks/squid5090 show origin/main:cuda/kernels_prefill.cu > /tmp/up_prefill.cu
# compile checks (no CUDA) - export the branch to a scratch tree first
mkdir -p .audit/a3-prefill/wt-wip && git -C /home/abg/Projects/pp2-opt archive wip-iron-live | tar -x -C .audit/a3-prefill/wt-wip
cd .audit/a3-prefill/wt-wip && zig build-obj src/main.zig -OReleaseFast -lc -fno-emit-bin
# symbol diff / symbol absence
grep -rn "kv_ring_commit" cuda/ src/          # → no hits (p_kv_ring_commit_kernel absent)
# iron, read-only
ssh iron 'cat /tmp/dbg-pp2.log; cat /tmp/dbg-single-ng.log; grep -c dbg-entry /tmp/dbg-pp2.log'
ssh iron 'nvidia-smi --query-gpu=pcie.link.gen.max,pcie.link.width.max --format=csv; nvidia-smi topo -m'
ssh iron 'systemctl is-active inkling-squid-pp2.service'
```
