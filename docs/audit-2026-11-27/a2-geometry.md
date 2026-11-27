# A2 — CUDA launch geometry & hardcoded hardware constants (PP2 fork)

Audit of `squid5090-pp2-reverse` / `pp2-opt`, every CUDA launch site and every
hardcoded number that encodes a GPU shape.

## 0. Baseline and tree state (read this first)

| item | value |
|---|---|
| audited commit | `ad59ef8` "PP2: reverse 6/12/6 layout with middle-loop CUDA graph" |
| kernel files | `cuda/kernels_{inkling,gemv,prefill,dspark}.cu` — **byte-identical to `ad59ef8`** (`git diff --stat ad59ef8 HEAD -- cuda/ src/` shows only the ABI bridge / Zig side growing) |
| tree during audit | branch was moved to `p0-gpu-profile` while this audit ran: `0868304` (device-prop query + log), then `fe6481d` (gpuid command). All `kernels_*.cu` line numbers below are valid on `ad59ef8`, `0868304` and `fe6481d`; `cuda_abi.cu` numbers are `fe6481d`-based (see the basis note under §1). |
| device under test | `iron`: 2× RTX 5060 Ti, `compute_cap 12.0`, 16311 MiB, 3150 MHz max SM clock (verified `nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.sm`) |
| SM counts used | 170 (RTX 5090) and 36 (RTX 5060 Ti). Both numbers are stated in-repo: `src/cuda.zig:7`, `cuda/cuda_abi.cu:428` |

`nvidia-smi` does **not** report SM count; 36 is taken from the task brief and the
in-repo comment at `src/cuda.zig:7`. A real device query is the only way to make
it authoritative — which is the whole point of §2.

## 1. Method

```bash
grep -c '<<<' cuda/*.cu                         # 101 triple-chevron launches
grep -rn 'launch_pdl(' cuda/*.cu | wc -l        #  36 cudaLaunchKernelEx+PDL launches
grep -rn 'cudaGetDeviceProperties\|multiProcessorCount\|cudaDeviceProp' src/ cuda/ tools/
grep -rn 'Cluster\|cluster\|__cluster_dims__\|cudaFuncAttributeNonPortableClusterSizeAllowed' cuda/ src/ build.zig tools/
```

**Line-number basis.** `kernels_*.cu` citations are identical at `ad59ef8` and at
`fe6481d` (verified byte-identical). `cuda_abi.cu` grows as the P0 work lands: its
launch sites are at 497/524/790 in `ad59ef8`, +53 by `0868304`, +69 by `fe6481d` —
`geometry.csv` uses the **current worktree (`fe6481d`)** numbering, so re-grep if
the ABI bridge changes again.

137 launch sites total, enumerated in `geometry.csv` (one row each), with the
grid/block expressions parsed mechanically from source (`launches.raw.txt` holds
the raw grep snapshot the CSV was generated from).

## 2. Finding 1 — there is no device query. CONFIRMED.

At `ad59ef8`:

```
$ grep -rn 'cudaGetDeviceProperties\|multiProcessorCount\|cudaDeviceProp\|cudaGetDeviceAttribute\|cudaOccupancy' src/ cuda/ tools/
(no output, exit 1)
```

Every one of the 137 launch sites in `geometry.csv` has
`device_props_consulted = NO`. **0 / 137 launches read any device property.**
`build.zig:32` pins `arch=compute_${cuda_arch},code=sm_${cuda_arch}` (default
`120a`), so one binary runs on both 170-SM and 36-SM parts purely by accident of
the geometry constants being "big enough".

### Where the query has to be injected

Three edits, already scaffolded by commit `0868304`:

1. **`cuda/cuda_abi.cu`** — `squid_cuda_gpu_props()` exists at `cuda/cuda_abi.cu:455`
   (not present at `ad59ef8`), calling `cudaGetDeviceProperties` at `cuda/cuda_abi.cu:458`. It calls `cudaGetDeviceProperties`
   once and copies 17 fields. This is the only place in the tree that may call it.
2. **`src/cuda.zig:8`** — `pub const CGpuProps = extern struct` mirrors the C
   struct field-for-field; `pub extern "c" fn squid_cuda_gpu_props` at `src/cuda.zig:117`.
3. **`src/engine.zig:301`** — `pub fn logGpuProfile(device_id: u32)` calls it and
   prints. Called from `src/engine.zig:361` inside `init_owned`.
   `src/pp2_engine.zig:72-86` already loops devices and calls
   `self.engines[device].init_owned(...)` (`src/pp2_engine.zig:79`), passing `device` twice, so PP2 gets one
   profile **per device** for free.

What is still missing: nothing consumes the values. `logGpuProfile` is a `print`
(`src/engine.zig:307-327`), no grid anywhere reads `p.sm_count`.

## 3. Inventory — 137 launch sites, 11 grid classes

| grid_class | sites | meaning |
|---|---:|---|
| `batch_derived` | 32 | `dim3(B,…)` / `grid=B` — scales with tokens, not SMs |
| `problem_size` | 22 | threads-per-element grids (`(n+255)/256`, `(rows+15)/16`) |
| `row_derived` | 22 | linear/GEMV output-row tiling |
| `fixed_small` | 14 | 24–108 CTAs, compiled literals |
| `model_constant` | 13 | `NUM_HEADS`, `NUM_KV_HEADS`, `KV_DIM/256`, `MTP_*` |
| `fixed_tiny` | 10 | 1–3 CTAs (scalar/pos/spec-verify) |
| **`sm_shaped_5090`** | **7** | 680 = 4×170 (`DSPARK_UNEMBED_BLOCKS`) |
| `problem_size(weight-pack)` | 6 | one-time load path, `cuda_abi.cu` |
| **`sm_shaped_5090_structural`** | **6** | 680 / 340 where **scratch stride == grid** |
| **`sm_shaped_splitk`** | **4** | 512 = 8×64 = 170×3+2 |
| `tile_derived` | 1 | 136 = 8×17 (KV local splits, tile-bounded) |

**17 / 137 grid expressions (12.4 %) encode 170 SMs.**

`geometry.csv` columns:
`file, line, launch_api, kernel, grid_expr, block_expr, block_threads, dynamic_smem, grid_class, is_sm_shaped, ctas_at_B1, note, device_props_consulted`.

Notes on the two columns that need care:
- `dynamic_smem` is non-zero for exactly one logical site, `p_wgemm_kernel`
  (`cuda/kernels_prefill.cu:822`, `SMEM` = 82 944…99 328 B depending on
  `FMT`/`K`/`TM`; `WgCfg` at `cuda/kernels_prefill.cu:551-568`).
- `ctas_at_B1` is the CTA count at decode batch B=1 where the grid depends on B;
  blank where it depends on weight dims instead.

## 4. Ranked: grids hardcoded to 5090-shaped numbers

Arithmetic is `waves = ceil(CTAs / (SMs × blocks_per_SM))`; `util = CTAs / (waves × SMs × bpsm)`.
**Occupancy (`bpsm`) is not derivable without a device query** — every bpsm used
below comes from the author's own comment, cited, and is labelled as a comment
claim, not a measurement.

### #1 — `LM_HEAD_BLOCKS = 680` = 4 × 170 (STRUCTURAL, per-token path)

`cuda/kernels_gemv.cu:855`. Launched at `:1728`, `:1732`, `:1737`, `:1740`;
block 192 or 256.

The constant is not just a grid size — it is the **stride of the stage-1 scratch
write and the bound of the stage-2 reduction**:

```c
// cuda/kernels_gemv.cu:1026-1027 and :1169-1170
blk_max_val[b * LM_HEAD_BLOCKS + blockIdx.x] = bv;
blk_max_idx[b * LM_HEAD_BLOCKS + blockIdx.x] = bi;
// cuda/kernels_gemv.cu:1192-1194  (stage 2, grid = dim3(B_CONST))
for (int i = tid; i < LM_HEAD_BLOCKS; i += 256) { … blk_max_val[b * LM_HEAD_BLOCKS + i] … }
```

So changing the launch grid alone is unsound:

| grid vs constant | effect |
|---|---|
| grid **<** `LM_HEAD_BLOCKS` | stage-2 reads `[grid … 679]` never written → stale/garbage logits → **wrong token** |
| grid **>** `LM_HEAD_BLOCKS` | stage-1 writes past the `b`-plane → clobbers the next `b`'s scratch / OOB |
| grid **==** `LM_HEAD_BLOCKS` | only correct case today |

Row/tile iterate by `gridDim.x` (`cuda/kernels_gemv.cu:909` for the B=1 kernel, `:1093`
for the tensor-core kernel), so the *kernel body* is already grid-agnostic — only the scratch index is not.

| card | CTAs | bpsm | waves | util |
|---|---:|---:|---:|---:|
| 5090 (170) | 680 | 1 | 4 | 100 % |
| 5090 (170) | 680 | 4 | 1 | 100 % |
| 5060 Ti (36) | 680 | 1 | 19 | 99.4 % |
| 5060 Ti (36) | 680 | 4 | 5 | 94.4 % |

680 was chosen so that `4 CTAs/SM × 170 SMs` is exactly saturated — this is the
single most literal "5090-shaped" number in the tree (680/170 = 4.0 exactly).
On 36 SMs it costs almost nothing in waves, but it is 4.7× more CTAs than the
card can hold, i.e. pure scheduling overhead. Correct 36-SM value: **144 = 36×4**.

The workspace already reserves headroom: `src/engine.zig:486`
`self.lm_blk_val = self.arena.alloc_many(f32, b_max * 1024)` (mirrored in the planner at
`src/engine.zig:2978`) — **1024 slots per row**, so any `lm_head_blocks ≤ 1024` is
allocation-safe today.

### #2 — `MARKOV_BLOCKS = 340` = 2 × 170 (STRUCTURAL, DSpark only)

`cuda/kernels_dspark.cu:638`, comment: `// 2 blocks/SM (16 rows/block = 5440 concurrent rows -> 0% tail!)`.
Launched at `:991`, `:995`.

Same coupling class: writes `blk_val[blockIdx.x]` (`:736-739`) and
`markov_fold_argmax_stage2_kernel` reduces `for (int i = tid; i < MARKOV_BLOCKS; i += 256)`
(`:756`). The four `blk_*` planes are also carved with `MARKOV_BLOCKS` strides
(`:892-895`). Single CTA kernel, 256 threads.

| card | CTAs | bpsm | waves | util |
|---|---:|---:|---:|---:|
| 5090 | 340 | 1 | 2 | 100 % |
| 5090 | 340 | 2 | 1 | 100 % |
| 5060 Ti | 340 | 2 | 5 | 94.4 % |

Correct 36-SM value: **72 = 36×2**. Grid-stride is `gridDim.x`-based
(`:673` `int tr = gridDim.x * RPB;`), so the body already tolerates any grid —
again only the scratch index and the stage-2 bound are welded to the constant.
Workspace cost is 4 floats+ints per block, carved from
`constants.dspark_workspace_floats = 2_000_000` (`src/constants.zig:51`), so
shrinking is free and growing by Δ costs `4Δ` floats.

### #3 — `KV_SPLIT_K = 64` → 512 CTAs = 170×3 + **2** (MISTUNED ON BOTH CARDS)

`cuda/config.hpp:97`
`constexpr int KV_SPLIT_K = 64; // 8 KV heads x 64 bulk splits = 512 CTAs (3.0 blocks/SM!)`.

512 = 510 + 2. The author targeted exactly 3 resident CTAs/SM on 170 SMs and
overran by two CTAs. Launched at `cuda/kernels_inkling.cu:2573` (`dim3(8,64)`) and
`cuda/kernels_dspark.cu:918/921/924`.

| card | CTAs | bpsm | waves | util | verdict |
|---|---:|---:|---:|---:|---|
| 5090 | 512 | 3 | **2** | **50.2 %** | the +2 spill costs a whole wave |
| 5090 | 512 | 1 | 4 | 75.3 % | |
| 5090 | 512 | 4 | 1 | 75.3 % | |
| 5060 Ti | 512 | 3 | 5 | 94.8 % | |
| 5060 Ti | 512 | 4 | 4 | 88.9 % | |

This is the highest-value site in the list because it is the **worst on the 5090,
and better on the 36-SM card**: at `bpsm = 3` the 5090 runs 2 waves at 50 %
utilisation purely because 512 is 2 more than 510. Any SM-derived formula fixes
both cards. On 36 SMs with bpsm = 4: `36×4/8 = 18` splits → 144 CTAs → 4 waves at 100 %.

`KV_TOTAL_SPLITS = 81` (`cuda/config.hpp:99`) sizes `split_buf`; the merge kernel
must be retargeted with it, so this is a two-line change, not one.

### #4 — `DSPARK_UNEMBED_BLOCKS = 680` = 4 × 170 (soft)

`cuda/kernels_dspark.cu:448`, comment: `// Persistent 680-block SMEM NVFP4 base_logits`.
Sites `:967` (256 thr) and `:968-973` (192 thr, PDL).

Grid-stride safe: `int total_r = gridDim.x * 16;` (`:469`), no scratch indexed by
`blockIdx` outside the kernel. So unlike #1/#2 this one can be changed freely.
V_draft = 200 058 (`cuda/weights.hpp:121`) → 19 iterations/CTA at 680 blocks.
36-SM value: **144 = 36×4**.

### #5 — `ctrl_up_merge` `dim3(36, n_streams)` = 108 CTAs (underfills the 5090, fits 36 exactly)

`cuda/kernels_inkling.cu:2536` (BF16) and `:2680` (NVFP4). The `36` is
`HIDDEN/64 = 2304/64` — a **row split, not an SM count**. Comment at
`cuda/kernels_inkling.cu:408`: `// 36 * 3 = 108 blocks at B=1 -> full RTX 5090 bandwidth!`

| card | CTAs | bpsm | waves | util (SM coverage) |
|---|---:|---:|---:|---:|
| 5090 | 108 | 1 | 1 | **63.5 %** |
| 5060 Ti | 108 | 1 | 3 | **100 %** |
| 5060 Ti | 108 | 3 | 1 | 100 % |

The comment's claim is defensible only because the kernel is HBM-bound
(controller weights ≈ 1.7 MB/stream); as an SM-coverage statement it is false —
108 of 170 SMs is the ceiling. On a 36-SM part the grid is *ideal* (3.0 waves).
**Do not "fix" this to `sm_count`** — the 36 comes from the projection shape.

### #6 — `ctrl_down` `dim3(16, n_streams)` = 48 CTAs / `ctrl_down_nvfp4` `dim3(32, ·)` = 96

`cuda/kernels_inkling.cu:2527-2534` and `:2679`. 16 is a 2304→64 down-projection
split (128-thr blocks), 32 the NVFP4 equivalent.

| grid | 5090 coverage | 5060 Ti |
|---|---:|---:|
| 48 CTAs | 28.2 % | 2 waves @ 66.7 % |
| 96 CTAs | 56.5 % | 3 waves @ 88.9 % |

These are the "16-cell" shapes. They are **projection-derived and must stay**;
the 5090 simply cannot fill from a 64-wide output.

### #7 — `KV_LOCAL_SPLITS = 17` → 136 CTAs (tile-derived, but < 170)

`cuda/config.hpp:98`, comment: `// 17 x 64 = 1088 >= 1024+8 (1 single tile per CTA!)`.
`ceil(1032/64) = 17` — derived from the 1024-token window, not from SMs, and it
happens to land at 136 = 0.8 × 170, i.e. **34 SMs of a 5090 idle in its single
wave** (`cuda/kernels_inkling.cu:2576`). On 36 SMs it is 4 waves at 94.4 %.
Correct to leave alone; the tile bound is real.

### #8 — the real decode problem: `dim3(B)` with 576 threads = **1 CTA**

`cuda/kernels_inkling.cu:2816` and `:2825` (`mega_attn_post_mlp_in`,
`mega_mlp_post_res`, `__launch_bounds__(576)`), plus `:2793` `dim3(B, n_out)`.

At B=1 these launch **one CTA of 576 threads**:

| card | CTAs | waves | util |
|---|---:|---:|---:|
| 5090 (170) | 1 | 1 | **0.6 %** |
| 5060 Ti (36) | 1 | 1 | **2.8 %** |

Not SM-shaped, but it is the largest geometry defect in the file: no SM count can
help, because the grid never grows. Likewise `attn_prep_store dim3(B,64)`
(`:2559`), `mega_*_sconv_prep_store dim3(64,B)` (`:2767/2771/2775/2805`) and
`route_logits_parallel <<<64,64>>>` (`:2626`) cap at 37.6 % of a 5090.
Fixing these is a *decomposition* change (split HIDDEN across CTAs), explicitly
out of scope per the brief — flagged so it is not mistaken for a profile problem.

## 5. Numbers that LOOK SM-shaped but are NOT (do not "profile" these)

Disambiguation to stop a future edit from breaking correctness:

| value | where | what it really is |
|---|---|---|
| 144 | `cuda/kernels_gemv.cu:377` (`NBLK = HIDDEN>>4`), `:1780` `(2*INTERMEDIATE)/MOE_TILE`, `:1793` `HIDDEN/MOE_TILE`, `cuda/kernels_inkling.cu:1267` (`S_STRIDE = HIDDEN>>4`) | 2304/16 row tiles. Coincidence that 144 = 4×36. |
| 576 | `__launch_bounds__(576)` at `cuda/kernels_inkling.cu:1944/2076/2309`, `cuda/kernels_prefill.cu:184`, `MOE_UP_WARPS*32` `cuda/kernels_gemv.cu:1357` | 2304/4 channels ÷ 4 per thread = 18 warps. Not SMs. |
| 96 / 192 | `cuda/kernels_prefill.cu:1399/1405` (`Q_TOK=16→3 warps`, `Q_TOK=32→6 warps`) | attention query-tile warps. |
| 128 | `attn_prep_store` block, `NUM_EXPERTS` | head dim × warps / expert count. |
| 768 | `cuda/cuda_abi.cu:593` | `3 × MTP_MARKOV_RANK`. |
| 2048 | `cuda/cuda_abi.cu:566` `min((n+255)/256, 2048)` | a hard grid cap for the one-shot amax reduction. |
| 101376 | `cuda/kernels_prefill.cu:567` `static_assert(SMEM <= 101376)` | sm_120 max dynamic smem/block (99 KiB) — a **hardcoded device limit** that should be `smem_per_block_optin`. |

## 6. Cluster findings — none exist

```
$ grep -rn 'Cluster\|cluster\|__cluster_dims__\|cudaFuncAttributeNonPortableClusterSizeAllowed\|cooperative' cuda/ src/ build.zig tools/
(no output)
```

- **Zero** `cudaLaunchAttributeClusterDimension` uses. The only launch attribute
  in the entire tree is `cudaLaunchAttributeProgrammaticStreamSerialization`
  (`cuda/kernels_common.cuh:48-53`), set for all 36 `launch_pdl` sites.
- `152`-style "16-cell" phrasing in the brief maps to `grid.x = 16` in
  `ctrl_down_batched_kernel` (`cuda/kernels_inkling.cu:2527`) — a projection
  split, not a thread-block cluster.
- **Nothing breaks or thrashes at cluster size > 8 today, because nothing uses
  clusters.**

Forward-looking risk (§9 marks the GPC arithmetic HYPOTHESIS): the only kernels
that would plausibly want distributed shared memory are exactly the three
persistent reductions — `lm_head_stage1` (680), `markov_fold_argmax_stage1` (340),
`dspark_base_logits` (680). All three do a **cross-CTA reduction through global
memory** (`blk_max_val`, `blk_val`) that a cluster would replace with DSMEM. On a
36-SM GB206-class part, a 16-wide cluster cannot be co-scheduled if the part has
fewer than 16 SMs per GPC (36/3 = 12), so `cudaLaunchKernelEx` would fail
outright rather than thrash; an 8-wide cluster is the portable ceiling and would
force the 340/680 grids down by an order of magnitude. Confirming this requires
`cudaOccupancyMaxPotentialClusterSize` / `cudaDevAttrClusterLaunch` — i.e. the
device query of §2.

## 7. `GpuProfile`: concrete design for this codebase

Fits the existing style: POD struct, one query at init, zero queries per launch,
no kernel-body rewrites.

### 7.1 Where it lives

**`cuda/kernels.hpp`** — next to `ExpertGroups` (`cuda/kernels.hpp:14`), the file's
only shared POD. Extend the existing `CGpuProps`/`squid_cuda_gpu_props` scaffold
rather than inventing a parallel struct:

```cpp
// cuda/kernels.hpp
struct GpuProfile {
    // raw cudaDeviceProp (mirrors src/cuda.zig CGpuProps exactly)
    int32_t sm_count, cc_major, cc_minor;
    int32_t max_threads_per_sm, regs_per_sm;
    int32_t smem_per_sm, smem_per_block_optin;
    int64_t l2_bytes;
    // measured occupancy, filled once via cudaOccupancyMaxActiveBlocksPerMultiprocessor
    int32_t bpsm_lm_head;        // lm_head_stage1_kernel<…,256>, smem 0
    int32_t bpsm_markov;         // markov_fold_argmax_stage1_kernel<2>, 256, smem 0
    int32_t bpsm_unembed;        // dspark_base_logits_nvfp4_kernel, 192, smem
    int32_t bpsm_splitk;         // global_attn_bulk_splitk_kernel, 128, smem 0
    int32_t bpsm_wgemm;          // p_wgemm_kernel, smem = WgCfg::SMEM
    int32_t cluster_max;         // cudaOccupancyMaxPotentialClusterSize
    // derived grid sizes — the only numbers kernels may see
    int32_t lm_head_blocks;      // sm_count * bpsm_lm_head, clamped ≤ 1024
    int32_t markov_blocks;       // sm_count * bpsm_markov
    int32_t unembed_blocks;      // sm_count * bpsm_unembed
    int32_t kv_split_k;          // (sm_count * bpsm_splitk) / NUM_KV_HEADS
};
```

Zig side: rename `CGpuProps` → `GpuProfile` in `src/cuda.zig:8` and append the same
derived ints; `squid_cuda_gpu_props` in `cuda/cuda_abi.cu:449` fills the raw half,
and a new `squid_cuda_finalize_gpu_profile(GpuProfile*)` fills the derived half
(the occupancy calls need the kernel symbols, which live in the `.cu` translation
units, so they must run C++-side). Add
`static_assert(sizeof(GpuProfile) == sizeof(CGpuProps_raw) + …)` or a shared
`#define` header to stop the two definitions drifting.

### 7.2 Ownership — per device, in `Engine`

`Engine` is already per-device: `src/pp2_engine.zig:72-86` loops
`self.engines[device].init_owned(...)` (`:79`), and
`logGpuProfile(device_id)` is already called there (`src/engine.zig:361`).
So: `gpu: cuda.GpuProfile = .{}` becomes a field of `Engine`, filled on the line
after `logGpuProfile(device_id)`. PP2's two cards are identical today but a
heterogeneous pair is legal and this costs nothing.

**Must be filled before graph capture.** `cudaGetDeviceProperties` and the
occupancy APIs are host-synchronising and illegal during stream capture, and this
engine captures the middle loop (commit `ad59ef8`, "middle-loop CUDA graph").
Init is the only safe place — which is also why the profile must be stored, never
re-queried.

### 7.3 How kernels receive it

Three tiers, each matching an existing pattern in the file:

**(a) Host-chosen grid dims → change the launcher signature only.**
`cuda/kernels.hpp` is a flat declaration header; add `const GpuProfile& gpu` to
exactly these nine declarations and nothing else:

| kernels.hpp line | declaration |
|---:|---|
| 44 | `launch_lm_head_argmax` |
| 88 | `launch_moe_gate_up_h` |
| 98 | `launch_moe_down_h` |
| 164 | `launch_controller_merge_batched` |
| 226 | `launch_relative_attention_gated` |
| 269 | `launch_controller_nvfp4_batched` |
| 286 | `launch_controller_mega_nvfp4` |
| 414 | `launch_dspark_commit` |
| 431 | `launch_dspark_draft` |

Kernel bodies are untouched: they already derive strides from `gridDim.x`
(`cuda/kernels_gemv.cu:909,1093`, `cuda/kernels_dspark.cu:469`, `:673`).

**(b) The three structural constants → new scalar kernel arguments.**
This is the minimum edit that makes one kernel serve every SM count, and it is
idiomatic here because these kernels already take runtime `int V` / `int B`:

```c
lm_head_stage1_kernel<B, KIND>(…, int V, int blocks)          // was LM_HEAD_BLOCKS
lm_head_nvfp4_mma_stage1_kernel<B>(…, int V, int blocks)
lm_head_stage2_argmax_kernel(…, int V, int B, int blocks)     // loop bound :1192
markov_fold_argmax_stage1_kernel<KIND>(…, int V, int blocks)
markov_fold_argmax_stage2_kernel(…, int blocks)
```
and replace the four index expressions
(`cuda/kernels_gemv.cu:1026,1027,1169,1170,1193,1194` and
`cuda/kernels_dspark.cu:736-739,756` and the plane carve `:892-895`) with
`blocks`. Nothing else in those kernels moves.

**(c) Symbol fallback for kernels with no scalar slot.**
`__constant__ GpuProfile g_gpu;` written once with `cudaMemcpyToSymbolAsync` from
`squid_cuda_set_device`. Precedent: `SampleConfig` is already a small POD uploaded
to the device (`cuda/config.hpp:89-95`). Use (c) only for values that must be read
inside a kernel without changing its signature; prefer (b) otherwise, because a
`__constant__` read costs a memory op in the hot loop.

### 7.4 "One mathematical kernel, several launch configs"

Do **not** add an SM dimension to the existing `template <int B_CONST>` dispatch
(`cuda/kernels_gemv.cu:1660-1671`, `cuda/kernels_inkling.cu:2620-2640`) — it would
multiply compile time and `.so` size for a number that is uniform per process.
Instead add one host-side helper in `cuda/kernels_common.cuh` beside `launch_pdl`:

```cpp
struct LaunchCfg { int ctas, block, smem; };
// clamp a persistent grid to what the card can hold; identical math on every GPU
inline int grid_for(int work_items, int per_cta, int resident_ctas) {
    int need = (work_items + per_cta - 1) / per_cta;
    return need < resident_ctas ? need : resident_ctas;
}
```

with `resident_ctas = gpu.sm_count * gpu.bpsm_<kernel>`. Then:

| site | today (170) | 36-SM value | formula |
|---|---:|---:|---|
| `lm_head_blocks` | 680 | **144** | `sm_count × 4` |
| `markov_blocks` | 340 | **72** | `sm_count × 2` |
| `unembed_blocks` | 680 | **144** | `sm_count × 4` |
| `kv_split_k` | 64 → 512 CTAs | **18** → 144 CTAs | `(sm_count × 4) / 8` |
| `KV_LOCAL_SPLITS` | 17 | 17 (unchanged) | tile bound, not SM |
| `ctrl_up_merge` 36 / `ctrl_down` 16 | 36 / 16 | unchanged | projection shape |

Same source, same kernel, one binary, two grids.

## 8. Summary table — what a 36-SM profile would pick

| constant | file:line | value | 170-derived? | 36-SM target | risk if changed naively |
|---|---|---:|---|---:|---|
| `LM_HEAD_BLOCKS` | `kernels_gemv.cu:855` | 680 | 4×170 | 144 | **wrong token** (stage-2 bound) / OOB |
| `MARKOV_BLOCKS` | `kernels_dspark.cu:638` | 340 | 2×170 | 72 | **wrong draft** / plane corruption |
| `DSPARK_UNEMBED_BLOCKS` | `kernels_dspark.cu:448` | 680 | 4×170 | 144 | none (grid-stride) |
| `KV_SPLIT_K` | `config.hpp:97` | 64 (512 CTAs) | 170×3+2 | 18 (144 CTAs) | merge must follow `KV_TOTAL_SPLITS` |
| `KV_LOCAL_SPLITS` | `config.hpp:98` | 17 (136 CTAs) | no | 17 | keep |
| `SMEM <= 101376` | `kernels_prefill.cu:567` | 101376 | device limit | `smem_per_block_optin` | compile-time only |

## 9. Verification gaps / HYPOTHESIS

- **HYPOTHESIS** — every wave/utilisation figure assumes the `bpsm` quoted from a
  comment. No occupancy was measured: the bench box (RTX 3060) cannot build
  `sm_120a`, and `iron` is read-only. `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
  in the proposed `squid_cuda_finalize_gpu_profile` is what turns these into facts.
- **HYPOTHESIS** — "36 SMs" is from the brief and `src/cuda.zig:7`, not from a
  device query (`nvidia-smi` does not expose SM count). CC 12.0 / 16 GB / 3150 MHz
  *are* verified (`nvidia-smi --query-gpu`).
- **HYPOTHESIS** — "16 wide clusters impossible on 36 SMs" rests on a 3-GPC × 12-SM
  assumption for GB206. Needs `cudaOccupancyMaxPotentialClusterSize`.
- **HYPOTHESIS** — the p_wgemm `SMEM` values in `geometry.csv` are computed from
  `WgCfg` (`cuda/kernels_prefill.cu:551-568`) by hand-evaluating the constexprs;
  they are not compiler output.
- **Not verified** — that `lm_head_blocks = 144` is *faster* than 680 on a 5060 Ti.
  No perf claim is made; `iron` is live and read-only. The arithmetic only shows
  wave counts are similar (19 waves/99.4 % vs 5 waves/94.4 % at 4× oversubscription),
  so the win is expected to be scheduling overhead, unmeasured.
- **Not audited** — `src/` (Zig) contains no launch geometry; it only sizes
  workspaces (`src/engine.zig:2978`, `src/constants.zig:50-51`) and those are large
  enough for any profile value in §8.

## 10. Reproduction

```bash
cd /home/abg/Projects/pp2-opt
grep -rn 'cudaGetDeviceProperties\|multiProcessorCount\|cudaDeviceProp' src/ cuda/ tools/   # empty at ad59ef8
grep -rn '<<<' cuda/*.cu | wc -l                                                            # 101
grep -rn 'launch_pdl(' cuda/*.cu | grep -v 'inline void launch_pdl' | wc -l                 # 36
grep -rn 'Cluster\|__cluster_dims__' cuda/ src/ build.zig                                   # empty
git show HEAD:cuda/cuda_abi.cu | grep -n '<<<'                                              # abi sites
```
