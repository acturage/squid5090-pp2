# A5 — MoE path audit: PP2 fork vs upstream Tensor-Core MoE

**Audited commit: `ad59ef8`** (`PP2: reverse 6/12/6 layout with middle-loop CUDA graph`), the tip of
`squid5090-pp2-reverse` when this audit started. Every `file:line` below was re-read **at `ad59ef8`**
via `git -C /home/abg/Projects/pp2-opt show ad59ef8:<path>`.
The working tree advanced during the audit (`p0-gpu-profile` → `fe6481d` → `2265411`); those commits
touch `cuda/cuda_abi.cu`, `src/engine.zig`, `src/main.zig`, `src/cuda.zig`, docs only, and the four
CUDA MoE sources are still `md5`-identical to `ad59ef8` (verified), so the kernel citations are
unaffected. Where a Zig line number could drift I say "at `ad59ef8`".

Reference: `/home/abg/Projects/forks/squid5090` @ `origin/main` = `124afb8`, cited as `UP:<path>:<line>`.
Target hardware: 2× RTX 5060 Ti 16 GB, 36 SMs / 32 MB L2 each, 448 GB/s, sm_120a, CUDA 13.4.
Paths are relative to `/home/abg/Projects/pp2-opt` unless prefixed `UP:`.

---

## 0. Headline: PP2 did not fork the MoE code — it forked the orchestration

`md5sum` of PP2's CUDA sources against upstream commit `3ee093c` (PP2's merge base — `git log --oneline`
of `main` shows `3ee093c` immediately before the PP2 series):

| file | PP2 `ad59ef8` | upstream `3ee093c` | verdict |
|---|---|---|---|
| `cuda/kernels_gemv.cu` | `591a9e1e…` | `591a9e1e…` | **byte-identical** |
| `cuda/kernels_common.cuh` | `a1311bed…` | `a1311bed…` | **byte-identical** |
| `cuda/kernels_inkling.cu` | `6c8a71d6…` | `6c8a71d6…` | **byte-identical** |
| `cuda/kernels_prefill.cu` | `c4bb81c9…` | `c4bb81c9…` | **byte-identical** |
| `cuda/cuda_abi.cu` | — | — | differs (device props, `cudaSetDevice` wrapper, per-device cublas; no kernel bodies) |

Consequences that drive the rest of this report:

1. PP2 wrote **zero** MoE kernel code. §1 is upstream's *Lever 4-9* era code (pre-`e86da11`);
   §3 is what upstream shipped **after** the fork.
2. PP2's own work is orchestration (`src/pp2.zig`, `src/pp2_engine.zig`, `src/engine.zig`,
   `src/weights.zig`) — and that orchestration currently *disables* the two things this MoE path was
   shaped for: verify batches (§4.0) and the expert-group dispatch list (§2, §4.2).
3. "older variant" in §3 therefore means "upstream changed it in the 10 commits after the fork";
   PP2 did not diverge.

`git diff main..wip-iron-live -- cuda/kernels_prefill.cu` = per-device `cublasHandle` + diagnostics
only; iron's uncommitted experiment contains no MoE change.

---

## 1. Inventory of the PP2 MoE path (decode, per visit)

Constants: `cuda/config.hpp:11` HIDDEN=2304, `:33` NUM_EXPERTS=128, `:34` TOP_K=8,
`:35` INTERMEDIATE=1152, `:45` ROUTE_SCALE=8.0, `:46` GATE_SOFTCAP=4.0, `:47` UP_SOFTCAP=25.0,
`:67` `is_nvfp4_expert_layer` (L0-19 NVFP4, L20-23 MXFP8 in `exact`). Zig mirror:
`src/constants.zig:6,29,30,31`.

### 1.1 Per-visit launch order (mode `nvfp4`, the only mode PP2 runs)

`src/engine.zig:2458` (NVFP4 path) / `:2470` (BF16 path):

```
squid_launch_route_topk_nvfp4 -> route_logits_nvfp4_parallel_kernel + route_select_and_group_kernel   (2 launches)
squid_launch_moe_gate_up_h    -> moe_up_tc_kernel<0>                                                   (1 launch)   :2482
squid_launch_moe_down_h       -> moe_down_tc_kernel<0>                                                 (1 launch)   :2483
```

4 MoE launches per visit × 48 visits = 192 MoE launches/token (96 on GPU0). Upstream's cluster router
is one launch (`UP:cuda/kernels_inkling.cu:2525`, dispatch `:2986-3011`, engine call `:4195-4197`),
i.e. 3 per visit.

### 1.2 Kernel table

| stage | kernel (file:line) | grid × block | regs / smem (measured) | quant + scaling |
|---|---|---|---|---|
| router logits, NVFP4 (hot) | `route_logits_nvfp4_parallel_kernel` `cuda/kernels_inkling.cu:1252-1314` | `dim3(64)`, 32 thr, 2 experts/block, 16 thr/expert, 9 iters (`:2652`) | 78 regs / 0 B | NVFP4 `e2m1x2`, 2 weights/byte (1152 B/row), **E4M3 scale per 16 weights** (144 B/row), one FP32 `gscale` |
| router logits, BF16 (dead in PP2) | `route_logits_parallel_kernel` `:1199-1248` | `<<<64,64>>>` (`:2626`) | 48 regs / 0 B | BF16 weight × FP32 activation |
| top-8 + normalise + group | `route_select_and_group_kernel` `:1317-1426` | `dim3(1)`, `B*32` thr (`:2627`, `:2654`) | 39 regs / 4.5 KB | FP32 logits + bias → `int32 ids[B,8]`, `float w[B,8]`, optional `ExpertGroups` |
| up + gate (fused) | `moe_up_tc_kernel<FMT>` `cuda/kernels_gemv.cu:1438-1515` | `dim3(144, B*8)`, 576 thr = 18 warps (`:1778`) | **54 regs / 10,816 B** | NVFP4 `e2m1x2` + E4M3/16 + **FP32 per-expert** `wfactor[e]` (`:1490`); FP16 activations → `mma.m16n8k16.f32.f16`; FP16 out |
| SwiGLU (in up epilogue) | `:1505-1508` | 64 threads of the same CTA | — | `(4·tanh(g/4)·σ(g)) · (25·tanh(u/25))`, written per (token,slot) at `:1511` |
| down + top-8 accumulation | `moe_down_tc_kernel<FMT>` `:1518-1629` | `dim3(144)`, 576 thr, 2 experts/round (`:1791`) | FMT0 **80 regs / 43,844 B**; FMT1 94 regs / 43,844 B | same quant; slot partials in `ybuf` (`:1533`), summed in fixed k=0..7 order (`:1618-1627`) → FP32 `[B,HIDDEN]` |
| expert grouping (dead in decode) | `build_expert_groups_kernel` `:1321-1347` | `<<<1,1>>>` (`:1772`) | 40 regs / 512 B stack | 64-slot serial dedupe → `ExpertGroups` |

The reg/smem figures are measured, not estimated:
`ssh iron /opt/cuda/bin/cuobjdump --dump-resource-usage /home/user/Projects/squid5090-pp2-reverse/zig-out/bin/squid5090`
→ `moe_up_tc_kernel<0|1>` REG:54 SHARED:10816, `moe_down_tc_kernel<0>` REG:80, `<1>` REG:94,
both SHARED:43844, all four `STACK:0 LOCAL:0` (no spill today).

Quantisation actually handled:

* **Experts, hot path:** NVFP4 `e2m1`, 2 values/byte (`CB = K>>1`), **E4M3 scale per 16 weights**
  (`SB = K>>4`) **plus one FP32 scale per expert** — `eb.expert_scale`, applied as `wfactor[e]`
  (`cuda/kernels_gemv.cu:1490`, `:1607`), built at `src/weights.zig:536-538`. So: per-expert scales,
  not per-tensor.
* **Experts, MXFP8:** `e4m3` + `ue8m0` per 32 (`MoeFrag<1>` `:1364`, `load_mxfp8_chunk32` `:117`).
  Compiled but unreachable in PP2: `src/main.zig:255` requires `--mode nvfp4`, and
  `src/weights.zig:564` converts L20-23 MXFP8 experts to NVFP4 at load.
* **Router:** NVFP4 (PP2) or BF16 (`exact`, unreachable in PP2).
* **Activations:** FP16 in/out of the MoE, FP32 out of down. The MXFP8 variant would additionally
  convert activations FP16→BF16 in `moe_load_x` (`:1389-1400`).

### 1.3 Prefill MoE (also inherited unchanged)

`p_route_topk_only_kernel` `cuda/kernels_prefill.cu:385` → `p_sort_experts_kernel` `:446-497`
(`<<<1,128>>>`, `:1450`) → `p_wgemm_kernel<FMT,MODE,K,TM>` `:593-817`, grid `256 × (2304/128) = 4608`
CTAs (`:821-822`), 256 threads, **SMEM 92,160 B** for `K=2304, TM=32, FMT=0` (from `WgCfg` `:551-567`,
`static_assert SMEM <= 101376`). 8 warps/CTA, 1 CTA/SM ⇒ **8 warps/SM**.
Up applies the same softcapped SwiGLU in the epilogue (`:794-798`); down writes per-slot outputs
`out_slots[token*8+slot]` with plain stores (`:799-807`), reduced later by
`p_sconv_post_res_kernel` (`:104`). Dispatch uses `atomicAdd` (`:463` histogram, `:492` cursor).

---

## 2. Is dispatch zero-atomic and deterministic? Yes for decode — here is the code

Three mechanisms, all in `cuda/kernels_gemv.cu`:

1. **First-slot-wins dedupe.** `:1468-1469`:
   ```cpp
   const uint64_t mask = moe_slot_mask(e, lo, hi);                    // :1431 two __ballot_sync
   if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;     // :1469
   ```
   Each (tile, slot) CTA reads the whole index vector (`lo` = slots 0-31, `hi` = 32-63) and returns
   unless it owns the **lowest** slot for its expert ⇒ no two CTAs ever write the same row ⇒ no
   `atomicAdd` needed.
2. **Private per-slot partials.** `moe_down_tc_kernel` keeps
   `ybuf[TOP_K*MOE_MAXM][MOE_TILE][MOE_MAXM]` (`:1533`), builds the slot→unique map once
   (`:1543-1561`), and each unique expert's block writes only its own slot slice (`:1600-1610`).
3. **Fixed-order reductions.** Final combine `:1618-1627`:
   ```cpp
   for (int k = 0; k < TOP_K; ++k) s = fmaf(ld_dep_f32(wts + sl), ybuf[slot_u[sl]][r][n], s);
   ```
   and the 18-warp up reduction sums `red[ww]` in fixed `ww=0..17` order (`:1484-1493`) before
   `wfactor[e]` is applied (`:1490`).

Zero `atomicAdd` in either MoE kernel — the only atomics in the tree are
`cuda/kernels_prefill.cu:463,492` (prefill sort cursors) and `cuda/kernels_gemv.cu:1259-1260`
(sampling histogram).

Router determinism: tie-break `bi[i] > best || (bi[i]==best && e < best_e)` plus `min`-reduce
(`cuda/kernels_inkling.cu:1345-1372`), normalisation `ROUTE_SCALE/(Σ chosen)` (`:1374`).

**Where nondeterminism does remain:** `p_sort_experts_kernel`'s `atomicAdd` histogram + cursor
(`cuda/kernels_prefill.cu:463,492`) makes the *row order* inside an expert's prefill segment
irreproducible. Values are unaffected (each row is an independent GEMM row; down-mode accumulation
is per-slot at `:799-807`, never cross-row). Non-reproducible layout, reproducible arithmetic.

**Caveat:** the `ExpertGroups` path is only built for `B_CONST > 1`
(`cuda/kernels_inkling.cu:1387-1424`) and decode passes `groups = null` at `src/engine.zig:2458`'s
call (`:2465` region) and `:2470`'s; `self.exp_groups` is allocated (`src/engine.zig:446`) and handed
to `squid_launch_moe_gate_up_h` (`:2482`), where the C side ignores it
(`cuda/kernels_gemv.cu:1777`). The dedupe that actually runs is the in-kernel ballot of item 1.

---

## 3. Upstream delta — kernel bodies diffed, names ignored

Method: brace-matched body extraction + `difflib` per kernel (artifacts in `.audit/a5-moe/work/`).

| upstream item | upstream | PP2 | evidence |
|---|---|---|---|
| `moe_up_tc_kernel` (register-permuted `mma.m16n8k16`) | `UP:cuda/kernels_gemv.cu:2331` | **identical** | 81-line body, 9-line diff, all of it the call form `moe_load_w<FMT,K>(f,…,warp,t)` vs `(f,…,4*warp+t)` = same `c = 4*group+t` address. `decode_nvfp4_chunk32_f16` (PP2 `:128`) is character-identical to UP `:114` |
| `moe_down_tc_kernel` (144-CTA) | `UP:cuda/kernels_gemv.cu:2411` | **identical** | 115-line body, 22-line diff = `const int c = 4*(warp%9)+t` inlined instead of `grp`+`t`. Grid still `HIDDEN/MOE_TILE` = 144 (PP2 `:1791` = UP `:2739`), `MOE_DOWN_PAR=2` both sides |
| `MoeFrag<1>` coalesced `uint4` MXFP8 | `UP:cuda/kernels_gemv.cu:2217-2295` | **equivalent, different shape** — *not* a gap | PP2's `Mxfp8Chunk32{uint4 q0,q1; uint8 s}` + `load_mxfp8_chunk32` (`:104-125`) issues the same 2×16 B per 32-element block at the same `codes + c*32`, i.e. 4×`uint4`+2×`u8` per lane per K-chunk. PP2 is **not** on upstream's old 8×`uint2` variant (`eb89a54`/`fda96e9`); only the scale-multiply call shape differs. Dead code in PP2 anyway (`src/main.zig:255`) |
| single-pass FP16 cluster router | `UP:cuda/kernels_inkling.cu:2525` (`router_cluster_bf16_h_kernel`), `:2369` (BF16 variant), dispatch `:2986-3011` | **absent** | PP2 has no cluster primitives at all: `warp_reduce_scatter` (`UP:cuda/kernels_common.cuh:827`), `block_sum_bcast` (`:853`), `launch_pdl_cluster` (`:881`) are missing from PP2's 685-line `cuda/kernels_common.cuh` (UP's is 906) |
| single-barrier `block_sum_bcast` | `UP:cuda/kernels_common.cuh:853` | **absent** | same; PP2's controllers are either one 1024-thread mega kernel (`cuda/kernels_inkling.cu:1438`) or the 2-launch pair `ctrl_down/up_merge_nvfp4_batched_kernel` (`:2679-2681`), never a single-barrier DSMEM reduction |
| NVFP4 direct-to-TC `cvt.rn.f16x2.e2m1x2` | `UP:cuda/kernels_common.cuh:178-207` | **identical** | PP2 `cuda/kernels_common.cuh:121-163`: same PTX `cvt.rn.f16x2.e2m1x2 %0, b0;`, used by `decode_nvfp4_chunk32_f16` (`cuda/kernels_gemv.cu:128`). Also used in the prefill path (`cuda/kernels_prefill.cu:722`) |
| CUDA 13.4 `L2::evict_first` on streaming loads | `UP:cuda/kernels_common.cuh:32-46, 72-127` | **absent** | PP2 `cuda/kernels_common.cuh:16` still reads "L2::cache_hint is intentionally omitted on CUDA 13.1 due to ptxas 13.1 bug"; loads are plain `ld.global.nc.L1::no_allocate.L2::256B` (`:56`, `:78`). iron runs CUDA 13.4, so the blocker upstream removed no longer applies |
| block-scaled prefill MoE `p_wgemm_blkscale_kernel` | `UP:cuda/kernels_prefill.cu:1135`, dispatch `:2476-2506` | **absent** | PP2 prefill has no `kind::mxf4nvf4`, no `BK=128` 64 B-sector loads, no L2-resident `atomicAdd`; upstream measured `moe: 94.5 → 38.3 ms` (UP:`LEARNINGS.md:291`) |

Score on the six items in the brief: **4 identical/equivalent** (`moe_up_tc`, `moe_down_tc`,
`MoeFrag<1>`, `cvt.rn.f16x2.e2m1x2`), **3 genuinely absent** (cluster router,
`block_sum_bcast`/cluster primitives, `p_wgemm_blkscale`), plus one subtlety: the two "identical"
decode kernels still compile to different SASS because the load primitives they call
(`ld_stream_u4`, `ld_scale_u8`, `ld_scale_u16`) lost the cache policy. Byte-identical C++,
different machine code.

---

## 4. B=1 vs B=8

### 4.0 B>1 is unreachable in PP2 today

* `src/main.zig:259-261`: `if (mtp > 0) { "[pp2] MTP disabled for the correctness prototype"; mtp = 0; }`
* `src/pp2_engine.zig:440`: `_ = num_drafts_in;` — decode is always `run_forward(1, true)` (`:563`),
  and CUDA-graph capture is gated on `batch_size == 1` (`:653`).
* `src/main.zig:255`: `--pp2 requires --mode nvfp4`.

All B>1 code below is live in the tree and exercised by the single-GPU builds
(`ledger.jsonl`: `v6-final-p1-nvfp4-0` 220.3 tok/s → `-3` 372.8 tok/s), but PP2 never runs it.

### 4.1 What changes with B

| kernel | B=1 | B=8 (K=7 verify) |
|---|---|---|
| `route_logits_nvfp4_parallel_kernel<B_CONST>` | 64×32, one accumulator/lane, weight read once per expert (166 KB total) | same grid, 8 accumulators; all 64 blocks now re-read the 8 token rows (≈2.4 MB activations/visit vs 0.3 MB) |
| `route_select_and_group_kernel<B_CONST>` | 1 block × 32 thr; the group branch is compiled out (`if constexpr (B_CONST > 1)` `:1387`) | 1 block × 256 thr; the 64-slot dedupe runs serially on thread 0 (`:1395-1415`) and only writes if `g != null` — PP2 passes null |
| `moe_up_tc_kernel` | grid `(144,8)` = 1152 CTAs; 8 distinct experts ⇒ mask has one bit each; 7 of the mma's 8 `n` columns idle | grid `(144,64)` = **9216 CTAs**, only `U×144` do work (`U`≈36 at `u(8)=4.5`, UP:`LEARNINGS.md:119`); a working CTA serves up to 8 rows through `on = (g<M) && (mask>>8g)&0xff` (`:1472`) |
| `moe_down_tc_kernel` | 144 CTAs, `U=8`, 4 rounds of `MOE_DOWN_PAR=2`, final write by 16 threads | same 144 CTAs (grid does **not** scale with B); `U` up to 64 ⇒ up to 32 rounds; 32 KB `ybuf` fully used; final write by `MOE_TILE*M=128` threads (`:1618`) |

### 4.2 Expert dedupe across the batch: present — but nothing exploits it

Dedupe exists and is exactly the mechanism of §2 item 1: 64-bit ballot `moe_slot_mask`
(`cuda/kernels_gemv.cu:1431`) + first-slot-wins return (`:1469`) in `moe_up_tc_kernel`, and the
unique-list construction (`:1553-1561`) in `moe_down_tc_kernel`. Upstream documents the same
mechanism for the same code (UP:`LEARNINGS.md:17` "zero-atomic deterministic MoE";
`ledger.jsonl` `v4-nvfp4-mtp3` "expert-grouped deduplicated MoE verify"). So "expect none" is wrong
for this code base; what is missing is that nothing *uses* the result:

1. **Grid not compacted** — `launch_moe_gate_up_h` still launches `B*TOP_K` slot CTAs (`:1778`), so at
   B=8, 4032 of 9216 CTAs (44 %) launch and immediately return. The compacted list already exists as
   `ExpertGroups` (`cuda/kernels_inkling.cu:1395-1424`) but decode passes `null`
   (`src/engine.zig:2465`/`:2477` region). **That is where a compacted launch would go** — and
   `self.exp_groups` (`src/engine.zig:446`) is the buffer waiting for it.
2. **Activations not compacted** — the up epilogue writes one INTERMEDIATE vector per (token, slot)
   (`cuda/kernels_gemv.cu:1511`), so a shared expert's activation is materialised once per token.
3. **No dedupe can exist across visits** (each visit has its own experts) **or across the pipeline**
   (PP2 shards by layer, not by expert: `src/pp2.zig:54-61`, `src/weights.zig:383-384`).

---

## 5. 36-SM analysis

All arithmetic. BW = 448 GB/s (vendor spec for 5060 Ti 16 GB). No GPU run was made for this audit —
iron is live and was left idle (service untouched, `inkling-squid-pp2.service` inactive).

### 5.1 Work per token per visit

NVFP4 weight bytes = 0.5 B (e2m1) + 1/16 B (E4M3 per 16) = 0.5625 B/weight.

```
w13/expert = 2304×2304 = 2.986 MB      w2/expert = 2304×1152 = 1.493 MB
8 experts  = 35.83 MB per visit
48 visits  = 1.72 GB per token at B=1  (GPU0 owns 36 → 1.29 GB, GPU1 12 → 0.43 GB)
MACs       = 8·(2304·2304) + 8·(2304·1152) = 63.70 M → 127.4 MFLOP/visit → 6.12 GFLOP/token
router     = 128·2304 = 0.29 MMAC, 166 KB NVFP4
```

Roofline: `35.83 MB / 448 GB/s = 80 µs` per visit ⇒ GPU0's 36 visits = **2.88 ms = 347 tok/s**
ceiling from expert weights alone. Layout sweep with the same formula:

| layout | GPU0 visits | GPU0 MoE floor | ceiling |
|---|---|---|---|
| 6/12/6-reverse (today, `src/pp2.zig:54-61`) | 36 | 2.88 ms | 347 tok/s |
| 12/12 | 24 | 1.92 ms | 521 tok/s |
| 18/30 | 18 | 1.44 ms | 695 tok/s |

**Measured falsification of the naive reading:** the tree's committed P0 measurement
(`2265411`, `BASELINE.md`) ran both layouts on one binary: **113.68 tok/s (reverse) vs 112.36 tok/s
(12:12), i.e. within 1.2 %** (12/12 ran `graphs=off` — no capture path exists for it — so it is not
graph-for-graph comparable, but the gap is far below the 1.5× the bytes predict). Therefore GPU0's
extra 24 visits are **not** bandwidth-limited: the step is latency/occupancy-bound, and moving work
between the two GPUs buys ≈nothing until per-stage time is visible. That is why C0 (measurement)
outranks every "move bytes" idea below.

Anchor: 113.68 tok/s ⇒ step 8.80 ms ⇒ per-visit budget ≈ 244 µs, of which the MoE weight roofline is
80 µs (33 %). Total GPU0 bytes per token (MoE 1.29 GB + dense ≈0.58 GB) ⇒ 4.2 ms at peak, so GPU0
runs at **≈48 % of peak DRAM bandwidth** — half the memory pipe idle, consistent with the 12/12 null
result.

### 5.2 Why the 144-CTA down kernel is exactly 4 waves here (1 on a 5090)

Measured `moe_down_tc_kernel<0>`: 80 regs, 576 threads, 43,844 B smem ⇒
`576 × 80 = 46,080 > 65,536/2`, so **1 CTA/SM** = 18 warps/SM. On 36 SMs ⇒ 36 resident CTAs ⇒
`144/36 = 4.00` waves exactly. On a 170-SM RTX 5090 the same grid is `144 < 170` ⇒ one wave; the
geometry is documented as 5090 tuning (UP:`LEARNINGS.md:135` "144-CTA fused `moe_down_tc_kernel`").
With one CTA per SM, wave *n+1* cannot fill while wave *n* drains, and PDL only overlaps the **next
kernel**, not intra-kernel waves ⇒ 4 ramps of ~6.7 µs each.

For contrast the up kernel: 54 regs ⇒ `65536/(576·54) = 2` CTAs/SM ⇒ 72 resident ⇒
`1152/72 = 16.0` waves at B=1 (exact multiple, no tail), 3.3 µs/wave, 53 µs floor.

### 5.3 Grid shapes that keep 36 SMs fed

`waves = CTAs / (36 × CTAs_per_SM)`; you want 1 wave, or ≥2 CTAs/SM so drain overlaps fill.

| down-kernel shape | thr | regs | smem | CTAs/SM | waves |
|---|---|---|---|---|---|
| today (18 warps, PAR=2) | 576 | 80 | 43.8 KB | 1 | **4.00** |
| + `__launch_bounds__(576,2)` (≤56 regs) | 576 | ≤56 | 43.8 KB | 2 | **2.00** |
| 9 warps, PAR=1, ≤56 regs, ybuf ≤25 KB | 288 | ≤56 | ≤25 KB | 4 | **1.00** |

`ybuf` alone is `64·16·8·4 = 32,768 B` of the 43,844 (`cuda/kernels_gemv.cu:1533`), so the 288-thread
single-wave shape needs it ≤25 KB (e.g. the up kernel's `tile_out[16][9]` style partials, or 8 slots).

Up kernel at B=8: `(144,64)` = 9216 CTAs / 72 = 128 waves, 5184 useful ⇒ ~56 waves of no-ops. Folding
the slot axis into a per-CTA loop (grid `(144,1)`, `U` read from the device-side `ExpertGroups`) gives
**2 waves** at B=8 and 8× fewer CTA launches at B=1 with identical DRAM traffic.

Prefill is the worst-shaped grid on this hardware: 4608 CTAs × 256 threads × 92 KB smem ⇒ 1 CTA/SM,
**8 warps/SM**, `4608/36 = 128` waves.

---

## 6. Ranked MoE changes for 2×36 SM (each ≈ one commit)

Order = expected effect. "Measure" is the *isolation* signal. Nothing here was executed.

**C0 — Decode-stage timing (do first; no perf claim).** Add `SQUID_PROF_DECODE` mirroring the existing
prefill profiler (`src/engine.zig:1357` flag, `:1863` printf `… moe={d:.2}ms`), around route/up/down
inside `record_segment`, plus a per-visit unique-expert count. Justification: iron has **no**
`nsys`/`ncu` (`which nsys ncu` → empty) and the tree has no decode profiler, so every claim below is
unverifiable today; the 12/12 layout null result (§5.1) is exactly the kind of thing this would have
predicted.

**C1 — `__launch_bounds__(576,2)` on `moe_down_tc_kernel`** (`cuda/kernels_gemv.cu:1518`). 4 waves → 2,
18 → 36 warps/SM. Direction: fewer µs/visit at B=1 (latency-bound), same bytes. Risk: spills — the
ledger already contains an occupancy-motivated regression (`v6-neg-halfwarp-gu`: +50 µs at B=1), so
require `STACK:0` after the change and a ≥3-run median. Measure: `cuobjdump --dump-resource-usage`
(must read `REG:<=56`) then `SQUID_PROF_DECODE` down-ms.

**C2 — Single-wave down kernel** (288 thr = 9 warps, `MOE_DOWN_PAR=1`, `ybuf` ≤25 KB,
`cuda/kernels_gemv.cu:1533-1560`). 144 CTAs at 4/SM ⇒ 1.00 wave; keep the fixed k=0..7 sum so
determinism is untouched. Measure: as C1 plus a bit-exact parity check against the old kernel on a
fixed `route_ids` fixture.

**C3 — Compact the up-projection grid** (`cuda/kernels_gemv.cu:1778`): grid `(144,1)`, loop the `U`
unique experts inside the CTA using the `ExpertGroups` the router already builds
(`cuda/kernels_inkling.cu:1395-1424`) — wire it instead of `null` at `src/engine.zig:2465`. Direction:
1152→144 CTAs at B=1, 9216→144 at B=8 (kills ~4000 no-ops/visit). Counter-indication: serialising 8
experts per CTA may cost MLP (see the half-warp regression) — keep the old kernel selectable for A/B.

**C4 — L2 policy on the streaming loads** (`cuda/kernels_common.cuh:56,78` ← UP:same file`:32-46,72-127`):
3 functions, ~25 lines, `createpolicy.fractional.L2::evict_first` + `L2::cache_hint`. iron is CUDA 13.4
so the documented 13.1 `ptxas` bug does not apply. Direction: expert streaming stops thrashing the
32 MB L2 that KV/activations need; expect prefill > decode. Measure: `SQUID_PROF_PREFILL=1` `moe=` ms
and `bench` median.

**C5 — One launch per router instead of two** (fuse `route_logits_nvfp4_parallel_kernel` +
`route_select_and_group_kernel`, `src/engine.zig:2458`; or port UP:`cuda/kernels_inkling.cu:2525`).
Direction: 2 of 4 MoE launches removed per visit (96 → 48 launches/token); today the select kernel is
`<<<1,32>>>` doing 8 serial top-k passes on one warp (`cuda/kernels_inkling.cu:1345-1366`) while 35 SMs
idle. Measure: CUDA-graph node count + `SQUID_PROF_DECODE` route-ms.

**C6 — Prefill MoE, three commits** (matches UP:`LEARNINGS.md:291` `94.5 → 38.3 ms`): (a) replace the
8-slot `out_slots` buffer with L2-resident `atomicAdd` accumulation (`cuda/kernels_prefill.cu:799-807`);
(b) `BK=128` with full 64 B sector loads; (c) block-scaled `mma.kind::mxf4nvf4.block_scale`
(UP:`cuda/kernels_prefill.cu:1135`). Measure: `SQUID_PROF_PREFILL` `moe=` ms at B=512 (whole-chunk
numbers on iron today: 78-190 ms, `[gen] prefill=` in `/tmp/*.log`).

**C7 — Re-enable verify batches** (largest total effect, multi-commit, needs C1-C3):
`src/pp2_engine.zig:440` discards `num_drafts`, `src/main.zig:259` forces mtp=0. At `u(8)=4.5`
(UP:`LEARNINGS.md:119`) expert bytes/token drop **1.78×** (35.83 → 20.16 MB) ⇒ GPU0 floor
2.88 → 1.62 ms; measured on the same lineage on a 5090: 220.3 → 372.8 tok/s (1.69×,
`ledger.jsonl`). Direction: strongly positive **if** the step is byte-bound — which §5.1 says it
currently is not, so treat C0 as the gate for C7, not C1-C3.

**Demoted — pipeline rebalance (`src/pp2.zig:54-61`).** The 347 → 521 tok/s roofline argument for
12/12 is falsified by measurement (113.68 vs 112.36 tok/s, commit `2265411`). Keep as a concurrency
lever only (12/12 leaves GPU1 idle less), not as an MoE lever.

---

## 7. Verification commands (proposed, **not executed** — iron is live)

```bash
# resource usage of the live binary (read-only, safe — this is what §1.2 quotes)
ssh iron /opt/cuda/bin/cuobjdump --dump-resource-usage \
  /home/user/Projects/squid5090-pp2-reverse/zig-out/bin/squid5090 | grep -A1 moe_

# whole-step A/B (bench + --pp2 accepted, src/main.zig usage block)
ssh iron 'cd /home/user/Projects/squid5090-pp2-reverse && ./zig-out/bin/squid5090 bench \
  /home/user/models/inkling-2-mini --pp2 --mode nvfp4 --kv q4 --prompt P1 --max-tokens 256 --runs 6'

# prefill MoE isolation (existing hook: SQUID_PROF_PREFILL -> "moe=<ms>", src/engine.zig:1863)
ssh iron 'cd … && SQUID_PROF_PREFILL=1 ./zig-out/bin/squid5090 generate /home/user/models/inkling-2-mini \
  --pp2 --mode nvfp4 --kv q4 --max-tokens 1 --tokens <512-token csv>'

# decode MoE isolation: needs C0, or a standalone harness in the style of tools/p2p_event_smoke.cu:
#   #include "cuda/kernels_gemv.cu"  -> time launch_moe_gate_up_h/down x10k at B=1 and B=8
#   nvcc -arch=sm_120a -O3 -std=c++17 tools/moe_microbench.cu -o /tmp/moe_bench   # iron only; 128 has no nvcc
```

Prefill caveat: the 78-190 ms chunk times in `/tmp/*.log` are whole-engine; I found no `[prof-prefill]`
lines in iron's logs, so today's prefill MoE split on this box is **unmeasured**.

---

## 8. Limits of this audit

* No GPU execution and no compile: 128 has an RTX 3060 and no `nvcc`; iron is live and read-only.
  §5's numbers are roofline arithmetic from vendor bandwidth plus (a) `cuobjdump` facts from iron's
  existing binary and (b) `/tmp/*.log` + `ledger.jsonl` + `BASELINE.md` measurements. Anything phrased
  "expect" is **HYPOTHESIS**; §5.1-5.3 are arithmetic, not measurements.
* `u(8)=4.5-4.9` is upstream's 5090 measurement (UP:`LEARNINGS.md:119`), not measured here; it is the
  key unknown behind C7, and C0 exists to get it.
* Threads/SM on sm_120 was not queried; every occupancy claim rests only on registers (`65,536`/SM)
  and SMEM (`~100 KB`/SM), which holds for 1536- or 2048-thread SMs alike.
* MXFP8 (`FMT=1`) analysis is correctness-only: that path is dead in PP2 (`src/main.zig:255`).
