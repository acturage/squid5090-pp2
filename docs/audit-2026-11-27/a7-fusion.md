# a7-fusion — Kernel-launch sequence and fusion boundaries, PP2 fork

**Subject** `/home/abg/Projects/pp2-opt` @ `main` = **0868304**, re-checked at **2265411**
(other agents committed 0868304 → fe6481d → 2265411 during this audit: `logGpuProfile`
+32 lines, then a one-word change that is net 0 lines, so every `engine.zig` line cite here
is still exact). `cuda/kernels_inkling.cu` is byte-identical to ad59ef8 (2 844 lines).
**Live config** (from the deployed unit `systemd/inkling-squid-pp2.service:11`):
`--mode nvfp4 --kv q4 --ctx 1048576 --embed-host --pp2 --pp2-layout reverse`, B=1, DSpark off
(`src/pp2_engine.zig:123`). Everything below is that path; `exact`/bf16 differences are
called out where they change the count.

Deliverables in this directory: `seq.md` (ordered kernel tables, per-visit and per-token),
`gaps.json` (machine-readable candidates), this file (analysis).

Numbers are **arithmetic from code** (tensor shapes × dtypes × launches). No wall-clock claim
is made without a citation: the one throughput figure quoted (8.80 ms/token) comes from
`BASELINE.md`, which records the executed command and three runs per layout. Anything I could
not pin to code or to that file is labelled HYPOTHESIS.

---

## 1. What one layer visit actually launches

Full tables in `seq.md`. Summary at B=1, nvfp4/q4:

| visit kind | launches | list |
|---|---|---|
| local, no prior (20/token) | **11** | entry-norm → qkvrg → local-sconv-prep-store → local-tail-attn → merge-sink-gate → w_o → attn-post+mlp-in → route×2 → moe-up → moe-down |
| global, no prior (4/token) | **12** | as above + `global_attn_bulk_splitk`; sconv prep is the dynamic-tap global variant |
| local, prior (20/token) | **13** | + 3-stream controller, + 1-stream mlp controller |
| global, prior (4/token) | **14** | ditto |

Per visit the *previous* visit's MLP short-conv + residual + this visit's depth-attention
RMSNorm are already one kernel (`mega_mlp_post_next_depth_norm_kernel`,
`src/engine.zig:2250` → `cuda/kernels_inkling.cu:2310`), and the attention-side equivalent
(`attn_sconv` FIR + residual + RMSNorm + depth attention + MLP-in norm) is one kernel
(`mega_attn_post_mlp_in_kernel`, `cuda/kernels_inkling.cu:1945`, `engine.zig:2451`).
**Four of the six "obvious" fusions in this stack are already done.** A fusion review that
proposes "fuse sconv+residual+RMSNorm" would be re-solving a solved problem — that code is
inlined at `cuda/kernels_inkling.cu:1586` (`sconv_apply_f4`) called from `:1983` (attn side)
and `:2347` (MLP side, `sconv_apply_f4_slotted`).

The remaining decomposition of a local visit is therefore:

```
[entry: mlp_sconv+residual+depthattn+norm]  1 CTA  x 576thr
        │  hidden, attn_in_h
[qkvrg GEMV: Q|R|gate|K|V]                  1075 CTAs x 128thr
        │  qrgs, k_proj, v_proj
[sconv prep + KV store]                     64 CTAs x 128thr
        │  (KV cache)
[tail attention, 17 splits/head]            8x17 CTAs
        │  split_buf
[merge + sink + gate]                       24 CTAs x 128thr
        │  attn_gated_h
[w_o GEMV]                                  576 CTAs x 128thr
        │  o_proj
[attn_sconv+residual+depthattn+norm]        1 CTA x 576thr
        │  mlp_normed_h
[router logits] 64 CTAs -> [top-8 + groups] 1 CTA x 32thr
        │  route_ids, route_w
[moe up 144x8] -> [moe down 144]
```

The alternation **1-CTA → 1000-CTA → 64-CTA → 136-CTA → 24-CTA → 576-CTA → 1-CTA** is the
structural problem: on a 36-SM GPU every one of those shapes is either 1/36 occupied
(1 CTA) or 30× oversubscribed (1075 CTAs), and each transition is a full grid barrier
through global memory.

---

## 2. Launch and byte accounting per token

**Launches: 590/token.** 584 from the 48 visit slots + 2 `mega_mlp_post_res` (visits 17, 29,
`engine.zig:2523`) + 1 final post/output-attn/final-norm (`engine.zig:2640`) + 1 `embed_norm`
(`:2145`) + 2 lm_head stages (`:2699`, `cuda/kernels_gemv.cu:1726-1744`).

Device split for reverse 6/12/6 (`pp2.zig:222-226`): **GPU1 = 138** (visits 0–5, 42–47, plus
embed/final/lm_head), **GPU0 = 452** (visits 6–41). Only the GPU0 middle segment is a CUDA
graph (`src/pp2_engine.zig:653-659`); the 12 outer visits are enqueued one kernel at a time
every token → **138 eager launches/token** (134 visit-chain + `embed_norm` + final post +
2 lm_head stages).

**Intermediate bytes: 45.5 MB/token** (write+read of every activation, B=1, pos ≥ 1024):

| bucket | B/token | share |
|---|---:|---:|
| split_buf (attention partials → merge) | 33 146 880 | 73 % |
| moe_act_h (up → down) | 1 769 472 | 3.9 % |
| qrgs (qkv/r/gate → 3 consumers) | 3 179 520 | 7.0 % |
| k_proj+v_proj → sconv prep | 786 432 | 1.7 % |
| attn_in_h (1.18 M), o_proj / hidden / residual / partial / moe_down (0.88 M each), attn_gated_h (0.59 M), mlp_normed_h (0.44 M) | 6 635 520 | 14.6 % |

Arithmetic: 40 local × 675 904 B + 8 global × 2 310 208 B = 27.04 MB + 18.48 MB = **45.5 MB**
(per-visit ledger reproduced in `seq.md`). `split_buf` is `24 heads × splits × 130 f32`
(`cuda/kernels_common.cuh:309-313`): 17 splits local = 212 160 B; 17 + 64 splits global =
1 010 880 B.

**Measured context** (`BASELINE.md`, iron, 2026-11-27): 113.68 tok/s at ctx 32k, i.e.
**8.80 ms/token** wall time for this exact configuration. Everything below is judged against
that 8.8 ms.

**Calibration against what actually dominates.** KV reads per token: 40 local visits × 1 024
tokens × 2 × 2 048 B (BF16 KV, `engine.zig:2432`) = **167.8 MB**, plus 8 global visits ×
pos × 544 B (Q4: 8 heads × 64 B + 16 f16 scales, `config.hpp:100-102`) = 4.5 MB @1k,
35.7 MB @8k, 142.6 MB @32k, 570 MB @128k. **But activation traffic is not what a token costs.** The MoE expert banks are:
`w13` 2 304×2 304 + `w2` 2 304×1 152 fp4 = 3.98 MB per active expert × 8 top-k =
**31.9 MB per visit**, 1.53 GB/token over 48 visits (`cuda/kernels_gemv.cu:1775-1798`, shapes
from `cuda/config.hpp:33-35`). At 448 GB/s × 2 devices that is ~1.7 ms of the 8.8 ms; the rest
is latency. So the ordering is: expert weights (1 530 MB) ≫ KV (170 MB @1k → 740 MB @128k) ≫
activations (45 MB). **Fusion here buys latency, not bandwidth** — every candidate below is
really about removing a grid-wide barrier or a 1-CTA launch, and the 33 MB split_buf argument
matters because that buffer is re-read by a 24-CTA kernel after a 136-CTA kernel, not because
of HBM.

---

## 3. The four message reads

**Storage / layout.** Three scratch buffers, all f32, stream-major
(`src/engine.zig:440-442`, byte accounting `:2933-2935`):

```
ctrl_msg  [n_streams=3, B, 2304]  f32   stride 9 216 B   (engine.zig:440)
ctrl_cat  [n_streams=3, B, 4608]  f32   stride 18 432 B  (engine.zig:441)
ctrl_d    [n_streams=3, B,   64]  f32   stride 256 B     (engine.zig:442)
```

plus bf16/f16 prefill twins `p_ctrl_msg / p_ctrl_cat_h / p_ctrl_d / p_ctrl_d_h`
(`engine.zig:496-499`). **In the live nvfp4 path these three buffers are never touched** —
`launch_controller_mega_nvfp4` takes no scratch (`cuda/kernels_inkling.cu:2727-2756`), the
message lives in `__shared__ float s_msg[HIDDEN]` (`:1455`). The scratch is only used by the
non-nvfp4 `launch_controller_merge_batched` (`:2502-2539`).

**How each of the 4 reads happens today.** A "message read" is a 2-way depth attention over
`saved` and `prior_last` with that stream's cross-pass query, i.e. each read touches
2 × 9 216 B + the 9 216 B query row:

| message | query row | where |
|---|---|---|
| q | `cross_pass_queries + 2·loc` | `engine.zig:2317` |
| k | `cross_pass_kv_queries + 2·loc` | `engine.zig:2318` |
| v | `cross_pass_kv_queries + 2·loc+1` | `engine.zig:2319` |
| mlp | `cross_pass_queries + 2·loc+1` | `engine.zig:2479` (`cp_q1`, `ctrl[3]` at `:2480`) |

Not 4 kernels and not 4 loads in one kernel: it is **two launches of one kernel with
`grid.y = n_streams`** — `mega_controller_nvfp4_kernel` at `dim3(B,3)` for q/k/v
(`engine.zig:2328`) then `dim3(B,1)` for mlp (`engine.zig:2483`); inside, `s = blockIdx.y`
selects the stream and each CTA re-reads `saved`, `prior_last`, and its query
(`cuda/kernels_inkling.cu:1449-1474`). Each message read is therefore *per-CTA, duplicated*
— 3 CTAs each pull the same 18 432 B of `saved`+`prior_last`. In the non-nvfp4 path it is
8 launches (2 groups × prep-cat/down/up+rmsnorm, `:2524-2538`) with the scratch round-trip
in between; that path costs 4·(9 216 w + 9 216 r) msg + 4·(18 432 w + 18 432 r) cat +
4·(256 w + 256 r) d ≈ **221 KB/visit**, which nvfp4 already eliminated.

**A single fused kernel for all 4 messages is not schedulable.** `mlp_in`, the 4th stream's
input, is produced by the attention post kernel (`engine.zig:2463`, `mega_attn_post_mlp_in`
at `:2451`), which needs this visit's attention output, which needs the q/k/v controllers to
have run. The dependency graph is
`entry → ctrl(q,k,v) → qkv → attn → w_o → attn_post → ctrl(mlp) → route → moe`.
The maximum fusion is **3 + 1**, and 3-in-1 already exists (`grid.y = 3`). What a "4-message
kernel" would have to read/write if the scheduling allowed it:
read 4 × (9 216 saved + 9 216 prior_last + 9 216 query + 9 216 x) = 147 456 B,
write 4 × 9 216 = 36 864 B (or keep in smem and write only the 4 normed outputs).
**Alignment is fine**: every stride (9 216 / 18 432 / 256 B) is a multiple of 256 and of the
128 B L2 sector, so a combined read of the 4 streams is perfect `float4` coalescing across
the stream dimension; nothing needs repacking.

---

## 4. The controller (rank-64 down, forget/gain tanh gates)

Three weight tensors per controller per layer, all read at load time from separate
safetensors entries (`src/weights.zig:340-369`):

| tensor | shape | loader |
|---|---|---|
| `model.llm.layers.L.controllers.{attn,k,v,mlp}.down_weight` | [64, 4608] bf16 | `weights.zig:361` (`upload_bf16`) or `:349` (`pack_linear` → NVFP4) |
| `…​.forget_weight` | [2304, 64] bf16 | `:364` / `:353` |
| `…​.gain_weight` | [2304, 64] bf16 | `:367` / `:357` |

The math, in the nvfp4 mega kernel (`cuda/kernels_inkling.cu:1439-1583`):

```c
// 1. msg = softmax([q·saved, q·prior_last]) · [saved, prior_last]      :1466-1512
//    cat = [ rmsnorm(x) | rmsnorm(msg) ]  → __half s_cat[2*HIDDEN]    :1499,1512
// 2. d[64] = down_w[64,4608] @ cat                                    :1515-1536
//    acc = Σ nvfp4_block16_dot(w8, s_cat) * scale; s_d[r] = h(val)     :1532-1535
// 3. merged = (1 - tanh(forget_w[c]·d)) * x[c] + tanh(gain_w[c]·d) * msg[c]  :1561
// 4. out = rmsnorm(merged) * post_norm                                :1574-1582
```

The bf16 twin is `ctrl_down_batched_kernel` (`:364-404`) + `ctrl_up_merge_batched_kernel`
(`:410-472`, the gate at `:469`) + `batched_rmsnorm_kernel` (`:476-502`) — note the bf16 gate
omits the nvfp4 per-tensor `global_scale` (`:469` vs `:1561`), consistent because bf16
uploads are exact.

**What stacking 4 controllers into one batched GEMM requires.** Not much, and *no weight
repack*, because the 4 controllers are never needed in one kernel:

1. **Pointer array, not contiguity.** The kernels already take `CtrlPtr3` / `CtrlNVFP4Ptr3`
   (`cuda/kernels_inkling.cu:20-24`) and index by `s`/`idx` (`:2517-2523`, `:2741-2753`).
   A 4th slot is a struct change, not a layout change.
2. **Arena order is `d0,f0,g0,d1,f1,g1,d2,f2,g2,d3,f3,g3`** — `weights.zig:344-369` uploads
   down/forget/gain inside the `s_idx` loop, each `alloc_raw`-ed 256-aligned
   (`vram_alignment_bytes = 256`, `src/constants.zig:53`). So the four `down` matrices are
   **not** contiguous, and in nvfp4 mode each is followed by its own scale tensor
   (`pack_linear`, `weights.zig:478-489`). A contiguous `[4,64,4608]` read would need a
   load-time repack — which is already normal practice here: `pack_linear`
   (`weights.zig:452-492`) is a load-time quantise+repack for every dense tensor, and
   `load_expert_bank` repacks expert banks. Adding a `[4,rows,cols]` stack (2.36 MB for
   `down`) is a 10-line change in the existing pass.
3. **The real limitation is CTA count, not layout.** The 3-stream launch is `dim3(1,3)` =
   **3 CTAs of 1024 threads** (`:2754`), and the 1-stream is **1 CTA** (`engine.zig:2483`).
   Three to four CTAs on a 36-SM part is 8–11 % occupancy for a kernel that must stream
   ~295 KB of nvfp4 weights per stream (`down` 147 456 B + `forget` 73 728 + `gain` 73 728).
   Upstream solved exactly this with a **16-CTA thread-block cluster**
   (`git show origin/main:cuda/kernels_inkling.cu | sed -n 2669,2981p`):
   `CTRL_CL = 16`, 144 channels per CTA, `grid = dim3(CTRL_CL * n_streams)` = 48–64 CTAs,
   cluster dim 16, DSMEM barriers, weights prefetched with `cp.async` before `pdl_wait`
   (`:2725-2760`). It takes per-stream pointers, so the non-contiguity above is a non-issue.
   The upstream comment at `origin/main:cuda/kernels_inkling.cu:286` says the batched BF16
   kernels are "superseded by 1-launch 16-CTA cluster".

So: *"4 controllers in one batched GEMM"* is the wrong target. The right target is
**48–64 CTAs instead of 3–4 for the same 2 launches**, which needs the cluster form and a
NVFP4 variant of it (upstream's cluster controller is bf16-only, `:2678`).

---

## 5. sconv / residual / attn-residual / RMSNorm boundaries, and the FP32 pre-norm

**Short convolution (4-tap FIR).** There is no separate sconv kernel in the decode path.
`sconv_apply_f4` (`cuda/kernels_inkling.cu:1586-1616`) is `__device__ __forceinline__` and is
called from `mega_attn_post_mlp_in_kernel` (`:1983`) and `mega_mlp_post_next_depth_norm_kernel`
(`:2347`, slotted variant `:1648-1679`). The tap layout is channel-major
(`sconv_w[c*4 + tap]`, `:1602-1609`), the history is a 16-slot ring at `HIDDEN` stride indexed
`(p-1..p-3) & 15` (`:1594-1601`), and the normaliser differs by layer class: `INV_SQRT_5` for
local layers (4 static taps + `cur`, `:1611`) vs `INV_SQRT_9` for global layers (4 dynamic +
4 static taps + `cur`, `cuda/kernels_inkling.cu:1773` and `:1813`). `static_sconv_kernel` (`:505`),
`dynamic_sconv_kernel` (`:535`), `attn_prep_store_kernel` (`:571`) and
`launch_depth_attn` (`:2483`) are **dead code** in this build — not declared in
`src/cuda.zig` and not called from `src/engine.zig`.

**RMSNorm sites.** Exactly two per visit, both already inside a mega kernel:
`mega_mlp_post_next_depth_norm_kernel` `:2356-2438` and `mega_attn_post_mlp_in_kernel`
`:1996-2005` and `:2052-2069`. `batched_rmsnorm_kernel` (`:476`) is only used by the
non-nvfp4 controller path.

**Is the FP32 pre-norm mix available today? No.** In both megas the pre-norm vector lives in
registers as `float4 v` and is multiplied by `s2 * nw` before the store:
`cuda/kernels_inkling.cu:2405-2438` (the weighted sum `v` at `:2406-2414`, the norm at
`:2420-2437`, and no store of the pre-norm `v`); same in `fused_depth_norm_kernel`
`:233-260` (`s_val[d]` stays in `__shared__`). The only FP32 side-products that *are* stored
are (a) `partial_out` = `rmsnorm(hidden)` **before** depth attention (`:2366-2369`,
`:193-198`) and (b) the f32 `outs` copies. A vLLM-style "return the FP32 mix before norm"
mode therefore needs a new store of `v` in both megas: **+9 216 B write per visit, 442 KB per
token, and 2 × 9 216 B of extra live VRAM per layer** — trivially affordable, but it has to
be added; there is no flag that produces it today.

Related, and free: in the nvfp4 path two f32 buffers are written and never read —
`attn_in[0..2]` on non-prior visits (9 216–27 648 B, `engine.zig:2217/2225-2227`; consumers
read only `attn_in_h`, `engine.zig:2369`), and `mlp_normed` on non-prior visits (9 216 B,
`:2464` makes the half copy the only one passed but `:2463` still passes the f32 target and
the kernel writes it, `cuda/kernels_inkling.cu:2070-2072`). The f32 `attn_in` **is** live at
segment boundaries — it is peer-copied (`src/pp2_engine.zig:729`) — so the skip must be
per-visit, not global. `attn_gated` f32 is already correctly skipped in nvfp4
(`engine.zig:2434` passes `null`).

---

## 6. Ranked fusion candidates

Each candidate lists bytes and launches removed per token. "Parity" is the numerical
constraint: this engine ships a bit-exact greedy-parity gate (see the long comment at
`src/engine.zig:2544-2551`), so any change to a reduction order is a behavioural change and
must be gated.

### F1 — Collapse the decode-attention fan-out into one cluster kernel. **P0**
* bytes 33.15 MB/token (73 % of all intermediate traffic), **104 launches**, and it removes
the barrier between the 136-CTA tail kernel and the 24-CTA merge that currently serialises
every visit
  (4→1 global, 3→1 local: `mega_*_sconv_prep_store` + `global_attn_bulk_splitk` +
  `local_tail_attn_tc` + `attn_merge_sink_gate`, `engine.zig:2381/2406`, `:2425` (dispatch
  `cuda/kernels_inkling.cu:2573-2579`)).
* Boundary type: many:1 reduction over 17 (local) / 81 (global) splits per KV head.
* Parity: **must change reduction order** — the merge today walks `s_begin..s_end` in
  ascending split id, skipping `d<=0` (`:1034-1054`); a DSMEM cluster reduce uses a fixed
  16-way tree. Numerically safe (fp32 partials) but not bit-identical.
* Evidence it is real, not speculative: already implemented in the sibling upstream as
  `attn_cluster_decode_kernel` (`origin/main:cuda/kernels_inkling.cu:3224`), launched as
  `grid = dim3(CS=16, NUM_KV_HEADS=8)`, 256 threads, cluster dim 16 (local: `CS=8`, grid
  8×8), `cudaFuncSetAttributeNonPortableClusterSizeAllowed` (`:4030-4050`), and called from
  `origin/main:src/engine.zig:2539` in place of the four launches.
* Effort: port one kernel + 1 call-site swap. PP2-specific exposure is small: `split_buf` is
  device-local scratch and is never peer-copied (`src/pp2_engine.zig:713-737` copies hidden,
  saved, prior_last, blocks, residual, attn_in, partial only), so the cluster version cannot
  break a cross-device boundary; the only shape caveat is the `pos<1024` early-return
  (`cuda/kernels_inkling.cu:661`) which the cluster kernel must reproduce.

### F2 — Put the two outer segments in CUDA graphs. **P2, bounded value**
* **138 eager launches/token** (`src/pp2_engine.zig:653-659` restricts graph capture to
  `range.begin == 6 and range.end == 42`). Segments 0–6 and 42–48 are also fixed-shape at
  B=1 (`ensure_segment_graph` has no shape precondition beyond the caller's, `engine.zig:2747`).
* Bytes 0. Parity: none (same kernels, same order).
* **Measured upper bound** (`BASELINE.md`, same binary, ctx 32k, 3 runs): 6/12/6 with the
  middle segment graphed = 113.68 tok/s; 12:12 with **graphs off entirely** (all 590 launches
  eager, six segments) = 112.36 tok/s. Six whole segments of eager launches cost 1.2 %, so
  adding the two remaining outer segments to a graph is worth **≤1 %**, not the 10 % an
  "~1.5 µs per launch" estimate suggests. Still worth doing — it is a two-line change
  (`src/pp2_engine.zig:653`) and it removes the asymmetry that forces 12:12 to run
  graph-less — but it is not a P0 and it will not move the needle on its own.

### F3 — Fold the router into the attention-post kernel. **P1**
* 48 launches + 221 KB/token (`mlp_normed_h` write→read, `engine.zig:2490` reads what
  `:2451` wrote).
* Boundary type: 1:1 — `mega_attn_post_mlp_in_kernel` already holds the whole 2 304-vector in
  registers (576 threads × `float4`, `cuda/kernels_inkling.cu:1967`) and already writes the
  half copy (`:2069`); the router needs 128 dots of that same vector
  (`route_logits_nvfp4_parallel_kernel`, `:1254`, 64 CTAs × 32 threads).
* Parity: the router's per-expert dot order must stay lane-strided as in `:1216-1240`, and
  `route_select_and_group_kernel` (`:1319`) must stay a separate dependent launch (it is a
  1-CTA top-8 + `exp_groups` build). So: 2 launches → 2, but the *fused* form makes it
  route-logits-in-`attn_post` + select, still −1 launch per visit.

### F4 — Give K/V their own per-head CTA and fuse the sconv+clip+store in. **P1**
* 48 launches + 786 KB/token (`k_proj`/`v_proj` write→read, `engine.zig:2369` → `:2406`).
* Boundary type: genuine 1:1. `mega_local_sconv_prep_store_kernel` is already exactly one
  128-thread CTA per KV head (`kind_id < 24` = q-clip, `<48` = rel-clip, `<56` = k, `<64` = v,
  `cuda/kernels_inkling.cu:1851-1905`), i.e. blocks 48–63 already own "head h of k" and
  "head h of v". Those 16 CTAs could compute their own 128 rows of the K/V GEMV (each needs
  the full 2 304-half input and 128×2 304 weights) instead of waiting for
  `qkvrg_fused`'s 1075 CTAs.
* Parity: must keep the QK_CLIP factor's 4-warp reduction (`:1882-1887`) and the
  `warp_sum` order of the GEMV (`cuda/kernels_gemv.cu:1690-1693` path). Risk: the K/V GEMV
  currently uses the 17-row MMA tile, changing it to a 128-row/CTA shape changes the fp32
  accumulation order → parity-neutral only for the K/V streams (they are quantised to
  bf16/Q4 anyway, `:1887`), so this one is low-risk.
* Global layers additionally get their dynamic-tap projection for free in the same CTA
  (`cuda/kernels_inkling.cu:1742` and `:1782` already run the 32×2304 `k/v_sconv_proj` matvec
  in-CTA).

### F5 — 16-CTA cluster controller (occupancy, not bytes). **P1**
* 0 bytes, 0 launches; 3 CTAs → 48 CTAs (`dim3(16 * n_streams)`).
* Parity: the down projection is a 64×4608 reduction whose order changes with the row
  split (4 rows/CTA upstream, `origin/main:2669-2676`); gates use `fast_tanh`
  (`cuda/kernels_inkling.cu:2298`, `:1561`) so a 1-ulp change in `d` propagates. This is the
  one fusion where a bit-exact requirement would bite hardest — needs the parity harness
  across ≥53 prompts, not just 1.
* Upstream reference: `controller_cluster_bf16_kernel`, `origin/main:cuda/kernels_inkling.cu:2677`,
  dispatch `:2964-2981` (`CTRL_CL=16`, 256 threads, `CTRL_DYN_SMEM=41 472`, `cp.async`
  weight prefetch before `pdl_wait`).

### F6 — Delete the dead f32 writes in the nvfp4 path. **P2**
* 442 KB/token, 0 launches, zero numerical effect (nothing reads them).
* `attn_in[0..2]` on non-prior visits (`engine.zig:2217`, `:2225-2227` → consumers read only
  `_h`, `:2369`); `mlp_normed` on non-prior visits (`:2463` + `cuda/kernels_inkling.cu:2070`).
* Constraint: `attn_in[0]` **must** still be written on the last visit of a segment
  (peer-copied, `src/pp2_engine.zig:729-731`) and `mlp_normed` on visit 47 (lm_head input,
  `engine.zig:2640`). Pass an explicit "write_f32" flag rather than deleting the store.

### F7 — Fuse MoE up+down per expert. **P2 (high risk)**
* 48 launches + 1.77 MB/token (`moe_act_h` 8 slots × 1152 f16 write+read,
  `engine.zig:2514-2515`).
* Boundary type: many:1 over the 8 top-k slots — `moe_down_tc_kernel` already sums slots in
  registers (`engine.zig:2141`, `cuda/kernels_gemv.cu:1518-1600`) so the *down* side is
  fused; the *up→down* hop needs all 1 152 intermediate columns of one expert in one CTA,
  which collapses 144 CTAs/slot to 1 CTA/slot → 8 CTAs total. That trades a 1.77 MB round
  trip for a ~10× occupancy loss on the largest weight stream in the model
  (8 experts × 1.3 MB fp4 = 10.6 MB/token). Almost certainly a net loss at B=1; listed for
  completeness, do not do it first.

### F8 — Merge + gate + w_o. **P3**
* 48 launches + 590 KB/token (`attn_gated_h` 6 144 write→read, `engine.zig:2444`).
* Boundary type: 24 CTAs (one per head) → 576 CTAs, and w_o's K = 3 072 is the concatenation
  of the 24 heads, so a fused form needs a 24-CTA cluster with a cross-CTA K-reduction *and*
  a second reduction over 2 304 outputs. Upstream did **not** do this (it still launches
  `w_o` separately after `launch_attn_cluster_decode`, `origin/main:src/engine.zig:2539+`).
  Best possible: fold the gate into the F1 cluster and let `w_o` read `attn_gated_h` from L2
  (already the case).

---

## 7. Things this audit did *not* verify (do not treat as findings)

* Any microsecond figure other than the `BASELINE.md` throughput numbers. All launch/byte
  numbers above are arithmetic; F5's occupancy argument is a ratio of CTA counts (3–4 vs 48–64
  on a 36-SM part), not a measurement.
* Whether `attn_cluster_decode` is bit-exact against this fork's merge. Upstream ships it,
  but upstream's parity gate is its own, and PP2 additionally requires *cross-device*
  bit-exactness at the 6/42 boundaries (`src/engine.zig:2544-2551`). The cluster kernel does
  not cross a device boundary, so the risk is contained to within-visit order.
* The prefill path (`cuda/kernels_prefill.cu`, `squid_launch_prefill_*`) — different
  geometry (B up to 2048), different launch set, out of scope here.
* `launch_static_sconv` / `launch_dynamic_sconv` / `launch_attn_prep_store` /
  `launch_depth_attn` are unreferenced from Zig (`src/cuda.zig` has 38 `squid_launch_*`
  externs, none of these four) — dead, safe to delete, but harmless.

## 8. Measurement plan (run on a scratch copy, never on the live service)

```bash
# 1. launch census + graph coverage (no GPU needed)
grep -n "squid_launch_" src/engine.zig | awk -F: '$1>2115 && $1<2740' | wc -l  # launch sites on the per-visit path

# 2. per-kernel time and gap attribution (needs a non-live binary + weights)
ssh iron 'cd ~/scratch/pp2-a7 && nsys profile -t cuda,nvtx --stats=true -o a7 \
  ./zig-out/bin/squid5090 serve ~/models/inkling-2-mini --mode nvfp4 --kv q4 \
  --ctx 4096 --pp2 --pp2-layout reverse --host 127.0.0.1 --port 8099'
# look at: cuda_gpu_kern_sum vs cuda_gpu_mem_time_sum, and the "gap" between
# mega_attn_post_mlp_in and route_logits per visit.

# 3. split_buf share (validates F1's premise that it is L2-resident, not HBM)
#    ncu --metrics lts__t_sectors_srcunit_tex_op_read,l1tex__t_bytes ... on
#    local_tail_attn_tc_kernel + attn_merge_sink_gate_kernel
```
