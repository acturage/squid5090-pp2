# a6 — PDL (programmatic dependent launch) and CUDA graph coverage in the PP2 fork

Repo: `/home/abg/Projects/pp2-opt`, branch `main` = `ad59ef8` ("PP2: reverse 6/12/6 layout with middle-loop CUDA graph").
Reference: `/home/abg/Projects/forks/squid5090` `origin/main` = `124afb8`.
Target: iron, 2× RTX 5060 Ti 16 GB, **36 SMs, 32 MB L2 each**, CUDA 13.4 (`/opt/cuda`), zig 0.17.1.

**Line-number pinning.** All citations are against `ad59ef8`, as specified. While this audit ran, another session advanced HEAD to `2265411` (`P0: measure 6/12/6-reverse vs 12/12 …`), which added +32 lines to `src/engine.zig` after line 296 and +69 lines to `cuda/cuda_abi.cu` after line 423 (`GpuProfile`/`gpuid` work). So on current HEAD, `engine.zig` citations in the `2xxx`/`27xx` range are offset by +32 and `cuda_abi.cu` citations after 423 by +69; `src/pp2_engine.zig` and `cuda/kernels_*.cu` are unchanged by those commits.

Method: static read of the decode path (`src/engine.zig` `record_segment`, `src/pp2_engine.zig`, `cuda/kernels_*.cu`), plus a kernel-level PDL diff against `origin/main`. No runtime measurement was performed by me — iron is under active use by another process (see §7) and I had read-only access. Every perf number quoted below is either from the commit message or is arithmetic shown inline.

---

## 0. The PDL primitive as implemented

`cuda/kernels_common.cuh`:

| line | item |
|---|---|
| 19-23 | `pdl_wait()` → `griddepcontrol.wait` (guarded `__CUDA_ARCH__ >= 900`) |
| 25-34 | `pdl_wait_fenced(uint32_t zero)` → `#pragma unroll 1 for (i=0;i<=zero;++i) griddepcontrol.wait`; called with `zero=0u` everywhere, so it executes exactly one wait but the loop bound is a runtime kernel argument, which stops ptxas hoisting the dependent loads above it |
| 36-40 | `pdl_trigger()` → `griddepcontrol.launch_dependents` |
| 43-53 | `launch_pdl(...)` → `cudaLaunchKernelEx` with `cudaLaunchAttributeProgrammaticStreamSerialization = 1` |

So the attribute is set **on the consumer's launch**, the trigger lives **in the producer's body**, and the wait lives **in the consumer's body**. A pair only overlaps if all three exist. That is the criterion I used for "covered" below.

Note (fact): `pdl_trigger()` is placed **immediately after `pdl_wait()` at the top of every kernel that uses it** — e.g. `cuda/kernels_inkling.cu:2336-2337` (`mega_mlp_post_next_depth_norm_kernel`), `cuda/kernels_gemv.cu:389-390` (`qkvrg_fused_nvfp4_b1_pdl_kernel`), `cuda/kernels_gemv.cu:195-196` (`linear_nvfp4_b1_pdl_kernel`), i.e. **before the dependent input reads even happen** (`ld_dep_u4(x_h…)` is at `cuda/kernels_gemv.cu:399-403`). Consequences in §4.

---

## 1. Every PDL launch site (producer → consumer table)

### 1a. Kernels that carry `griddepcontrol` (PP2 `main`)

| kernel | def | wait | trigger | launched via |
|---|---|---|---|---|
| `attn_merge_sink_gate_kernel` | `cuda/kernels_inkling.cu:1004` | 1012 | 1013 | `launch_pdl` @ `kernels_inkling.cu:2578` |
| `route_logits_nvfp4_parallel_kernel` | `:1253` | 1279 (after 9-chunk weight prefetch, 1251-1278) | 1280 | `launch_pdl` @ `:2652` |
| `route_select_and_group_kernel` | `:1318` | 1332 | 1333 | `launch_pdl` @ `:2627`, `:2654` |
| `mega_global_sconv_prep_store_kernel` | `:1685` | 1710 | 1711 | `launch_pdl` @ `:2767/2771/2775` |
| `mega_local_sconv_prep_store_kernel` | `:1826` | 1843 | 1844 | `launch_pdl` @ `:2805` |
| `mega_attn_post_mlp_in_kernel` | `:1944` | 1968 | 1969 | `launch_pdl` @ `:2816` |
| `mega_mlp_post_res_kernel` | `:2076` | 2093 | 2094 | `launch_pdl` @ `:2825` |
| `mega_mlp_post_next_depth_norm_kernel` | `:2309` | 2336 | 2337 | `launch_pdl` @ `:2793` |
| `linear_nvfp4_b1_pdl_kernel` | `kernels_gemv.cu:171` | 195 | 196 | `launch_pdl` @ `:791/793/798/800` (cols 3072/2304) |
| `linear_nvfp4_mma_kernel` | `:232` | 273 | 274 | `launch_pdl` @ `:807…823` (B>1) |
| `qkvrg_fused_nvfp4_b1_pdl_kernel` | `:339` | 389 | 390 | `launch_pdl` @ `:1680` |
| `qkvrg_fused_nvfp4_mma_kernel` | `:421` | 477 | 478 | `launch_pdl` @ `:1688` |
| `lm_head_stage1_kernel` | `:871` | 887 | 888 | `launch_pdl` @ `:1732` |
| `lm_head_nvfp4_mma_stage1_kernel` | `:1033` | 1059 | 1060 | `launch_pdl` @ `:1728` |
| `lm_head_stage2_argmax_kernel` | `:1176` | 1185 | 1186 | `launch_pdl` @ `:1743` |
| `moe_up_tc_kernel` | `:1438` | 1462 | 1463 | `launch_pdl` @ `:1780/1783` |
| `moe_down_tc_kernel` | `:1518` | 1582 (after W2 round-0 prefetch, 1579-1581) | 1616 (after the MMA loop) | `launch_pdl` @ `:1793/1796` |
| `dspark_base_logits_nvfp4_mma_kernel` | `kernels_dspark.cu:533` | 533 | 534 | `launch_pdl` @ `:968…973` |

Count: 18 kernels, 45 `pdl_*` occurrences in `cuda/` — this matches the 45 the brief states.

### 1b. Decode-hot producer → consumer pairs (B=1, `--mode nvfp4`, `--kv q4`, steady state)

"Attribute" = consumer launched with PSS. "Active" = producer triggers **and** consumer is PSS-launched **and** consumer waits.

| # | producer (kernel @ site) | consumer | attr on consumer | producer triggers | active? |
|---|---|---|---|---|---|
| P1 | `mega_mlp_post_next_depth_norm` @ `engine.zig:2218` (loop) / `:2571` (segment end) / `:2608` (final visit) | `mega_controller_nvfp4` @ `kernels_inkling.cu:2754` | **no** (plain `<<<>>>`) | yes (2337) | **NO** — consumer not PDL-launched, and the controller has no wait |
| P2 | same as P1 (on non-loop visits, no controller) | `qkvrg_fused_nvfp4_b1_pdl_kernel` @ `engine.zig:2337` | yes (`kernels_gemv.cu:1680`) | yes | **YES** |
| P3 | `mega_controller_nvfp4` (2754) | `qkvrg_fused…b1_pdl` (1680) | yes | **no** | **NO** — producer never triggers → consumer starts at completion anyway |
| P4 | `qkvrg_fused…b1_pdl` (1680) | `mega_local/global_sconv_prep_store` @ `engine.zig:2349/2374` | yes (`:2767/2805`) | yes (390) | **YES** |
| P5 | `sconv_prep_store` (2805/2767) | `global_attn_bulk_splitk` @ `kernels_inkling.cu:2573` | **no** (plain) | yes (1711/1844) | **NO** — consumer not PDL-launched |
| P6 | `global_attn_bulk_splitk` (2573) | `local_tail_attn_tc` (2576) | **no** | **no** (no `griddepcontrol` in either) | **NO** |
| P7 | `local_tail_attn_tc` (2576) | `attn_merge_sink_gate` (2578) | yes | **no** | **NO** — attr present but producer never triggers |
| P8 | `attn_merge_sink_gate` (2578) | `linear_nvfp4_b1_pdl_kernel` (w_o) @ `engine.zig:2412` | yes (`:798/800`, cols=2304) | yes (1013) | **YES** |
| P9 | `linear…b1_pdl` (w_o) | `mega_attn_post_mlp_in` @ `engine.zig:2419` | yes (2816) | yes (196) | **YES** |
| P10 | `mega_attn_post_mlp_in` (2816) | `mega_controller_nvfp4` (2754) | **no** | yes (1969) | **NO** |
| P11 | `mega_attn_post_mlp_in` (2816), non-prior visits | `route_logits_nvfp4_parallel` @ `engine.zig:2458` | yes (2652) | yes (1969) | **YES** |
| P12 | `mega_controller_nvfp4` (2754) | `route_logits_nvfp4_parallel` (2652) | yes | **no** | **NO** |
| P13 | `route_logits_nvfp4_parallel` (2652) | `route_select_and_group` (2654) | yes | yes (1280) | **YES** |
| P14 | `route_select_and_group` (2654) | `moe_up_tc` @ `engine.zig:2482` | yes (1780) | yes (1333) | **YES** |
| P15 | `moe_up_tc` (1780) | `moe_down_tc` @ `engine.zig:2483` | yes (1793) | yes (1463) | **YES** — the one place with an explicit prefetch-before-wait comment (`kernels_gemv.cu:1579`) |
| P16 | `moe_down_tc` (1793) | next visit's `mega_mlp_post_next_depth_norm` | yes (2793) | yes (1616) | **YES** (cross-visit link) |
| P17 | `linear_nvfp4_*stage1` (1728/1732) | `lm_head_stage2_argmax` (1743) | yes | yes (888/1060) | **YES** (GPU1 only, once per token) |

Counted per visit: for the 24 `use_prior` visits there are 13 adjacencies, **7 active / 6 inactive**; for the 24 non-prior visits, 11 adjacencies, **9 active / 2 inactive**. Roughly 75-80 % of decode boundaries are genuinely PDL-overlapped; the inactive ones cluster in two places:

* **the message controller** (`mega_controller_nvfp4_kernel`, `kernels_inkling.cu:1438`, launched plainly at `:2754`) — it is the only non-PDL kernel in the middle of the loop and it sits between the depth-norm and `qkvrg` on 24 of 48 visits (P1, P3) and between `attn_post` and the router (P10, P12). That is 4 dead boundaries on half the visits.
* **the split-K attention trio** (`:2573`, `:2576`, `:2578`) — `bulk` and `tail` are plain launches, `merge` is PDL but its producer never triggers (P5-P7). 2 dead boundaries × 48 visits + 1 × 8 full-attention visits.

### 1c. Coverage vs upstream `origin/main` (evidence for the two gaps above)

Kernel-level diff of `pdl_wait`/`pdl_trigger` presence (`origin/main` vs PP2 `main`):

* `cuda/kernels_inkling.cu` — upstream has PDL in 14 kernels, PP2 in 8. Upstream-only, decode-hot: **`global_attn_bulk_splitk_kernel`** and **`local_tail_attn_tc_kernel`** (upstream launches them with `launch_pdl` at `origin/main:cuda/kernels_inkling.cu:4141` and `:4144`; PP2 launches them plain at `:2573`, `:2576`). Remaining upstream-only names (`attn_cluster_decode_kernel`, `controller_cluster_*`, `router_cluster_*`) are newer features absent from PP2's base.
* `cuda/kernels_gemv.cu` — upstream 21 kernels vs PP2 10; upstream-only are FP8 variants (`linear_fp8_*`, `qkvrg_fused_fp8_*`, `lm_head_fp8_*`), the new sampling chain (`lm_head_sample_*`) and `lm_f32_to_f16_pdl_kernel`. **None of these are on PP2's hot path** — the service runs `--mode nvfp4` and greedy argmax (`systemd/inkling-squid-pp2.service`).
* `cuda/kernels_dspark.cu` — upstream 20 kernels vs PP2 1. Irrelevant to PP2: the spec/draft path is dead there (`src/pp2_engine.zig:440` `_ = num_drafts_in;`).

So PP2 is **behind upstream by exactly the attention split-K pair** on the decode hot path, and level otherwise. `mega_controller_nvfp4_kernel` is plain-launched upstream too (`origin/main:cuda/kernels_inkling.cu` has no controller in its `launch_pdl` list) — the controller gap is unexplored upstream as well, so it is an *original* opportunity, not a port.

---

## 2. One layer visit, launch by launch (decode, B=1, nvfp4, q4 KV)

From `src/engine.zig` `record_segment` (def `:2089`, visit loop `:2128-2492`), in issue order. Batch-1 decode only; prefill takes a different path (`record_prefill`).

| # | launch (call site) | kernel | kind | PDL in | PDL out | why |
|---|---|---|---|---|---|---|
| 1 | `:2218` / `:2571` `mega_mlp_post_next_depth_norm` | `kernels_inkling.cu:2309` | PDL, 576 thr, grid `dim3(B,n_out)` = **1-3 CTAs** | yes (2336) | yes (2337) | reads `moe_down` of previous visit + `residual`, `blocks`, writes `hidden`, `attn_in`/`mlp_in` |
| 2 | `:2296` `controller_mega_nvfp4` (only `use_prior`) | `:1438`, grid `dim3(B,3)`, 1024 thr | **plain** | none | none | reads `attn_in`, `saved`, `prior_last`; writes `attn_in` — fully dependent, but not PDL-wrapped |
| 3 | `:2337` `qkvrg_fused` | `kernels_gemv.cu:339` | PDL, 1075 CTAs | yes (389) | yes (390) | weights independent of producer, activations dependent → the textbook PDL case |
| 4 | `:2349/2374` `mega_*_sconv_prep_store` | `kernels_inkling.cu:1685/1826` | PDL, 64 CTAs | yes | yes | reads `qrgs`,`k_proj`,`v_proj` from #3, writes KV cache + `qrgs` |
| 5 | `:2393` `relative_attention_gated` → `kernels_inkling.cu:2573` | `global_attn_bulk_splitk` | **plain**, 24×KV_SPLIT_K CTAs | **no** | **no** | full-attention layers only (8 visits/token) |
| 6 | same call → `:2576` | `local_tail_attn_tc` | **plain** | **no** | **no** | every visit |
| 7 | same call → `:2578` | `attn_merge_sink_gate` | PDL, 24 CTAs | yes (1012) | yes (1013) | producer (#6) has no trigger → attr useless |
| 8 | `:2412` `linear_h(w_o)` | `linear_nvfp4_b1_pdl_kernel<*,9>` | PDL, 288 CTAs | yes (195) | yes (196) | cols=2304 path, `kernels_gemv.cu:798` |
| 9 | `:2419` `mega_attn_post_mlp_in` | `:1944` | PDL, grid `dim3(B)` = **1 CTA**, 576 thr | yes (1968) | yes (1969) | writes `residual`, `blocks`, `mlp_normed(_h)` |
| 10 | `:2451` `controller_mega_nvfp4` (n_streams=1) | `:1438` | **plain** | none | none | same kernel as #2 |
| 11 | `:2458` `route_topk_nvfp4` → `:2652` | `route_logits_nvfp4_parallel` | PDL, 64 CTAs × 32 thr | yes (1279) | yes (1280) | |
| 12 | same → `:2654` | `route_select_and_group` | PDL, **1 CTA** | yes (1332) | yes (1333) | writes `route_ids`,`route_w` |
| 13 | `:2482` `moe_gate_up_h` | `moe_up_tc_kernel<0>` | PDL, `(2*1152/MOE_TILE) × B*8` CTAs | yes (1462) | yes (1463) | |
| 14 | `:2483` `moe_down_h` | `moe_down_tc_kernel<0>` | PDL, `2304/MOE_TILE` CTAs | yes (1582) | yes (1616) | explicit W2 prefetch before the wait (`:1579`) |

Visit kernel count: 10 (non-prior, local layer) / 11 (+bulk attn, global layer) / 12 (prior) / 13 (prior + global).
Whole-token count (48 visits + embed_norm + 2 pass-start `extract_block`+`rmsnorm` + lm_head stage1+2):

```
12×10 + 2 + 24×12 + 4 + 12×10 + 2 = 536  visit kernels
536 + 1 (embed_norm) + 2 (extract+rmsnorm) + 2 (lm_head) ≈ 541 launches/token
```

At the measured 114.66 tok/s that is **8.77 ms/token ≈ 16.2 µs of wall time per kernel launch**.

### Adjacency verdicts (honest version)

* **Covered and genuinely useful (#3→#4, #12→#13, #13→#14, #8→#9, #11→#12, #14→next visit)**: consumer has independent work to do first (weight stream prefetch — `kernels_gemv.cu:165-196` issues all 9 weight/scale chunks before `pdl_wait_fenced`, `:1579-1582` prefetches W2 round 0). That is real overlap: the consumer's prologue runs during the producer's tail.
* **Covered on paper only (#4→#7, merge)**: `attn_merge_sink_gate` sets the attribute but `local_tail_attn_tc` never executes `griddepcontrol.launch_dependents`, so per the PDL contract the dependent grid starts at producer completion. Attribute present, zero effect. Same for `qkvrg` when the predecessor is the controller (#2→#3, #10→#11) and for `route_logits` after the controller.
* **Uncovered (#5, #6, #2, #10)**: not PDL-launched at all. For #5/#6 the fix exists upstream (§1c). For #2/#10 the controller is a 3-CTA × 1024-thread kernel that reads activation data the previous kernel just wrote, so even with PDL the only thing to overlap is its own parameter/weight staging — a real but smaller win than for the 1075-CTA GEMVs.
* **Not eligible**: `moe_down → next visit's depth-norm` is covered; `lm_head_stage2` has nothing after it; `embed_norm` (`kernels_inkling.cu:2469`) is the first kernel of the step and has no producer. The `d2d` copy at `engine.zig:2152-2156` (loop-entry `prelude` snapshot) is a memcpy, not a kernel — PDL cannot fire across it, and it is an `cudaMemcpyAsync` node inside the captured graph.

**Honest caveat that changes how much PDL can buy here.** Every one of these kernels consumes global memory written by its immediate predecessor *only* — there is no compute-only chain in a GEMV-per-visit design. So PDL can never overlap compute with compute except for the consumer's weight prefetch; the maximal legal win is (launch + scheduling latency) + (producer tail while consumer streams weights). That budget is roughly 0.5-1 µs per boundary on this design, i.e. **~0.3-0.5 ms of a 8.77 ms token (3-6 %)**. Upstream's own measurement is consistent: `LEARNINGS.md:97` reports 243.8 → 262.8 tok/s = 4.10 → 3.80 ms/token = **300 µs across ~600 boundaries ≈ 0.5 µs/kernel**, exactly launch-latency-hiding magnitude, not compute overlap.

---

## 3. Graph story

### 3a. Where capture happens

Only two entry points exist in the whole tree (`cuda/cuda_abi.cu`):

* `squid_cuda_graph_begin` → `cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal)` (`cuda_abi.cu:469-471`)
* `squid_cuda_graph_end_instantiate` → `cudaStreamEndCapture` + `cudaGraphInstantiate` + `cudaGraphDestroy(graph)` (`:473-485`)
* launch/destroy: `:483`, `:486`. Zig declarations: `src/cuda.zig:113-116`.

Callers:

| caller | file:line | what is captured |
|---|---|---|
| `ensure_b1_graph` | `src/engine.zig:2703-2709` | **whole decode step** for single-GPU: `record_target_forward(1,false,true)` = visits 0..47 + `inc_pos_and_copy_tok` (one launch) |
| `ensure_segment_graph` | `src/engine.zig:2715-2730` | **one PP2 segment**: `record_segment(1, segment_begin, segment_end, false, false)` |
| `ensure_prefill_b8_graph` | `:2743-2749` | single-GPU prefill chunk, 2 slots |
| `ensure_spec_graph` / draft / verify_b8 | `:2753-2800` | MTP spec path (dead in PP2) |
| `ensure_adaptive_graphs` | `:1035-1041`, `cuda_abi.cu:776-872` | MTP adaptive `{2,4,8}` switch graph |

### 3b. Conditional nodes: yes, but dead in PP2

`cudaGraphCondTypeSwitch` **is** used (`cuda_abi.cu:807`, `cudaGraphNodeTypeConditional` + `cudaGraphConditionalHandleCreate` @ `:784`, branches built with `cudaStreamBeginCaptureToGraph` into `phGraph_out[0..2]` `:825-828`, `cudaGraphSetConditional` in `z_adaptive_select_width_kernel` `cuda_abi.cu:244`). It belongs to the MTP adaptive-width path, which PP2 never reaches: `src/pp2_engine.zig:440` discards `num_drafts_in` and PP2's decode always calls `run_forward(1, true)`. No conditional node is used for PP2's layout/segment choice — that decision is a **host-side `if`** at `pp2_engine.zig:653-664` evaluated every token.

### 3c. What PP2 actually replays

```
pp2_engine.zig:653  const graph_segment = self.use_graphs and batch_size == 1 and
                        pp2.getLayout() == .middle12_reverse and
                        range.device == 0 and range.begin == 6 and range.end == 42;
                    if (graph_segment) { eng.ensure_segment_graph(6,42); eng.launch_segment_graph(); }
                    else { _ = eng.record_segment(...); }
```

* `segment_ranges` yields **3 segments** in reverse layout (`src/pp2.zig:86`) and **6** in the default 12:12 map (`:85`), because 12:12 alternates device every 6 visits.
* So the graph covers **visits 6..41 (36 of 48 = 75 % of visits, ≈406 of 541 launches)**; GPU1's shells `0..6` and `42..48` stay eager, and so do the H2D token/pos uploads (`prepare_batch_inputs` `:615-637`), the back-pressure event wait (`:626`), both peer-copy transitions (`transfer_state` `:693-758`), the `release_event` record (`:685`, and `:118` on the prefill path), the D2H of the next token and the per-token `cudaStreamSynchronize` (`:566-572`). The LM head (`compute_lm_head=true`) lands in the **eager** last segment.
* Per-device: capture is per-engine (each engine owns one `cudaStream_t`), but there is only **one slot**: `segment_graph_exec` + `segment_graph_begin/end` with a hard assert that a second request matches the first (`src/engine.zig:2717-2719`). GPU1 therefore *cannot* hold two segment graphs today — that is a code-shape limit, not a hardware one.
* Escaping capture: `debug_print_entry_state`/`visit_state`/`boundary_state` (`:2054`, `:2037`, `:2085`) do `cudaMemcpy`+sync and would break `cudaStreamCaptureModeGlobal`, but each is gated by `SQUID_DEBUG_*` env vars and returns immediately when unset — capture is legal, confirmed by the commit's "512-token graph and eager runs are byte-identical".

---

## 4. The trigger-placement hazard in the existing PDL code (HYPOTHESIS)

Fact: in every PDL kernel the sequence is `pdl_wait(); pdl_trigger();` at the top, before the kernel reads its dependent input and long before it writes its output (`kernels_inkling.cu:2336-2337` then `:2349` first global load; `kernels_gemv.cu:195-196` then `:399` first `ld_dep_u4`). `moe_down_tc_kernel` is the partial exception: trigger at `:1616`, still *before* its epilogue stores to `out_down` (`:1618+`).

Per the PDL contract, `griddepcontrol.wait` in the consumer is satisfied when the producer executes `launch_dependents` — not necessarily when the producer finishes. So a consumer released at the top of its producer may read producer output that does not exist yet.

Why it nevertheless passes parity (commit message: 512-token byte-identical, and `origin/main` ships the same idiom): most producers launch far more CTAs than 36 SMs / 128-thread blocks can hold (1075 CTAs for `qkvrg`, 64 for the sconv stores), so a dependent CTA can only become resident on an SM freed by a producer CTA that has already retired — i.e. **correctness is being provided by oversubscription, not by the ISA**.

The pattern does *not* hold for the small-grid producers, and these are the ones I would break first:

| producer | grid | consumer | why it matters |
|---|---|---|---|
| `mega_attn_post_mlp_in_kernel` `:1944` | `dim3(B)` = **1 CTA** (`:2816`) | `route_logits_nvfp4_parallel` (64 CTAs) | 35 SMs free the instant the trigger fires → consumer CTAs go resident while the single producer CTA is still computing `mlp_normed` |
| `mega_mlp_post_res_kernel` `:2076` | `dim3(B)` = **1 CTA** (`:2825`) | next `fused_depth_norm`/`mega_mlp_post_next_*` | same |
| `route_select_and_group_kernel` `:1318` | `dim3(1)` = **1 CTA** (`:2654`) | `moe_up_tc` (≥144 CTAs) | consumer reads `route_ids`/`route_w` |
| `attn_merge_sink_gate_kernel` `:1004` | 24 CTAs | `linear_nvfp4_b1_pdl` (288 CTAs) | 12 SMs free |

Since *removing* the early trigger costs at most the 0.5 µs/boundary launch-latency saving (there is no compute overlap to lose on a fully serial chain — §2), the cheap hardening is: keep the PSS attribute and the `pdl_wait`, drop the `pdl_trigger` for the four 1-CTA/24-CTA producers. Net effect should be within noise while removing an ISA-level race. **Confidence: medium** — the mechanism is read from the PTX/PDL contract, not measured; the parity evidence is real but does not distinguish "safe by ISA" from "safe by timing".

---

## 5. Why the graph does not help (ranked hypotheses, with arithmetic)

Measured (commit `ad59ef8`): baseline 114.66, eager PP2 113.36, graph PP2 113.58 tok/s @512 tokens ⇒ graph is **+0.19 %** over eager, i.e. inside noise.

**H1 (leading): launch overhead was already fully hidden behind GPU work, and PDL already collected most of it.**
541 launches × 1.5-3.0 µs of host submit = **0.81-1.62 ms = 9-19 % of the 8.77 ms token** — but that host time runs *concurrently* with the GPU's kernels, and the host is strictly work-generating (no blocking call inside `run_forward`). The GPU never waits on the CPU except at the top of each token, after the per-token `cudaStreamSynchronize` (`pp2_engine.zig:572`) has drained everything. What a graph can still remove is the per-node *device-side* launch setup — and §2/§4 show PDL is already overlapping exactly that class of latency (~0.5 µs/boundary per upstream's own numbers). So graph and PDL are two implementations of the same saving here, and PDL got there first. **Confidence: medium-high.**

**H2: the graph covers only 75 % of the token and none of the barriers.** (Corroborated independently: the new in-repo `BASELINE.md` notes that "12/12 runs with `graphs=off` — the graph capture path is only wired for the 6/12/6 middle loop", and that the newest numbers are 113.68 tok/s reverse vs 112.36 tok/s 12:12 at 32k/32 tokens — still no graph-on/off pair with run-to-run variance.)
36/48 visits (`pp2_engine.zig:653-664`); GPU1's `42..48` segment includes lm_head + argmax and stays eager; the two peer transitions, the H2D token upload, the back-pressure event and the D2H+sync are all outside the graph and therefore still cost host round-trips every token. Even a perfect 300 µs saving inside GPU0's segment would be ~3.4 %, but half the token is untouched. **Confidence: high as a fact, medium as the reason for the miss.**

**H3: the decode loop is latency-bound on the 48-visit serial chain, not on gaps.**
Dense part: 128 routed experts, top-8, so only 1/16 of expert bytes move per token; the whole 19 GB model reads ≈ 1.2 GB/token of active weights. At 8.77 ms that is **~137 GB/s effective** against ~448 GB/s per card — i.e. the machine is at ~30 % of bandwidth, so the limit is the *chain* (48 sequential visits × ~11 dependent kernels), not throughput and not gap-filling. Graphs do not shorten a dependency chain. **Confidence: medium** (derived from the model shape in the brief; the per-visit byte split was not measured).

**H4 (refuted): "boundary transfers dominate".** Reverse layout has 2 transitions. `pp2.zig:92-108` gives `g0→g1 = 6*9216 + 4608 + 36864 = 96,768 B`, `g1→g0 = 2*9216 + 36864 = 55,296 B` ⇒ **152 KB/token**. At an intentionally pessimistic 5 GB/s that is 30 µs = 0.35 % of the token; the cost is really 14 peer-copy launches (6 on G1→G0 at begin 6, 8 on G0→G1 at begin 42, `pp2_engine.zig:713-731`) + 2 event round-trips ≈ 30-50 µs. Not the reason. **Confidence: high (arithmetic).**

**H5 (not supported): graph replay disables PDL inside the captured graph.** I could not verify this either way from source, and the driver records launch attributes as graph node params, so it is likely false. Listed only because it is the one hypothesis that would make graphs *worse*; the measured +0.19 % says graphs are neutral, not harmful. **Confidence: low, labelled HYPOTHESIS.**

Combined prediction if H1+H2+H3 are right: graph gain ≈ (share of token inside the graph) × (per-node gap already ~0) ≈ 0 — which is what was measured. The corollary is important for planning: **do not invest in graphs; the only lever of this class left is to remove the per-token drain (H2's barrier) or shorten the chain (visits per token).**

---

## 6. Cheapest experiments that would confirm it

Profiler availability on iron — verified read-only:

```
$ ssh iron 'which nsys ncu'      → no nsys in (...); no ncu in (...)
$ ls /opt/cuda/bin | grep -iE 'nsys|ncu'   → (nothing; toolkit has nvcc, compute-sanitizer, nvdisasm, …)
$ ls /opt/cuda/include/cupti.h   → present
$ ls /opt/cuda/lib64 | grep cupti → libcupti.so, libcupti.so.13, libcupti.so.2026.3.1, libcupti_static.a
```

So **`nsys`/`ncu` are absent, but CUPTI is installed** — Nsight Systems is not required to get a kernel timeline, only a small host-side shim.

Ranked by cost:

1. **Zero new code, zero risk: re-run the existing binary for statistics.** `--no-graph` already exists (`src/main.zig:128-130`) and the service unit does not pass it (`systemd/inkling-squid-pp2.service` `ExecStart`), so the live service is graph-ON. 3 × 32-token and 3 × 512-token greedy runs, graph on and off, and compare the spread: if the on/off delta is inside run-to-run σ, H1 is confirmed as "nothing to win" rather than "won and lost". Cost: one process start per run, ~20 s each + load time.
2. **`LD_PRELOAD` submit-timing shim (no engine rebuild, no sm_120a device code).** Interpose `cudaLaunchKernelEx`, `cudaGraphLaunch`, `cudaStreamSynchronize`, `cudaMemcpyAsync`; accumulate host time per token and print at exit. This directly tests H1's `541 × ~2 µs` claim and separates "host submit" from "GPU busy". Compiles with plain `gcc` on any x86-64 box (interpose via `dlsym`, no CUDA headers needed to build), so 128 can build it even without nvcc. Needs `LD_PRELOAD` at process start ⇒ one deliberate start of the binary.
3. **CUPTI activity shim (same cost, much more information).** ~200 lines using `cuptiActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL)` → per-kernel start/end gives (a) real inter-kernel gaps, which is the quantity that decides whether a graph could ever help, (b) per-kernel duration to test H3, (c) the size of the per-token drain. Link `-lcupti` from `/opt/cuda/lib64`, also gcc-only. This is the substitute for the missing `nsys`.
4. **Instrumented build (needs a rebuild, allowed for the owner):** time `launch_segment_graph()` vs the eager `record_segment` call site at `pp2_engine.zig:653-664` with `cudaEvent` pairs, and print a per-token host-submit total. Cheapest to interpret, but requires a build.

**Box state observed while auditing (do not disturb):** `systemctl is-active inkling-squid-pp2.service` → `inactive`; no `squid5090` process; GPUs idle at 347 MiB / 2 MiB; **but** a foreign watcher loop is running (`PID 55017: for i in $(seq 1 48); do pgrep -f "squid5090 generate" …`) — someone else is driving `squid5090 generate` on iron right now. No `journalctl` access either (user not in `systemd-journal`/`adm`, `-- No entries --`), so the graph-active log line `[pp2-graph] GPU0 captured visits 6..42` (`src/engine.zig:2729`) could not be recovered from logs; graph-on is inferred from the unit's `ExecStart` having no `--no-graph`.

---

## 7. Ranked, commit-sized items for a 36-SM card

| rank | item | size | why it matters here |
|---|---|---|---|
| 1 | PDL-ify the attention split-K pair: add `pdl_wait_fenced`/`pdl_trigger` to `global_attn_bulk_splitk_kernel` and `local_tail_attn_tc_kernel` and switch their launches at `kernels_inkling.cu:2573/2576` to `launch_pdl` (port of `origin/main:cuda/kernels_inkling.cu:4141/4144`) | ~6 lines, 2 files | 56 launches/token currently unoverlapped, and it lights up `attn_merge`'s existing attribute (today dead). With 36 SMs the attention trio is a large slice of each visit. Upstream already ships it → low risk. |
| 2 | Drop the early `pdl_trigger()` from the four small-grid producers (`mega_attn_post_mlp_in` 1969, `mega_mlp_post_res` 2094, `route_select_and_group` 1333, `attn_merge_sink_gate` 1013) | 4 line deletions | removes an ISA-level race whose only protection is SM oversubscription; expected perf change ≈ 0 by §2's analysis |
| 3 | Kill the per-token drain: pipeline one token (launch forward N+1 before the D2H+sync of token N, or move the sync off the critical path). `pp2_engine.zig:566-572` | ~40 lines + a 1-deep pipeline state | this is the only barrier that makes both graphs *and* PDL look useless; it is worth more than every remaining launch-overhead item combined |
| 4 | Give `mega_controller_nvfp4_kernel` (`kernels_inkling.cu:1438`, plain launch at `:2754`) PDL attribute + wait + trigger, after #2's trigger-placement convention | ~5 lines | 4 dead boundaries on 24 of 48 visits; unexplored upstream too |
| 5 | Graph the two GPU1 shell segments: replace the single `segment_graph_exec` slot with `[3]` slots keyed by `(begin,end)` in `engine.zig:174-176/2715-2740` and relax the `graph_segment` predicate at `pp2_engine.zig:653` to "any device-local segment, batch==1" | ~50 lines | takes capture from 36/48 to 48/48 visits. Only worth doing *after* experiment (1) in §6 shows host submit is not free — otherwise it is another +0.2 % |
| 6 | Delete or guard the MTP graph machinery in PP2 (`adaptive_graph`, `cudaGraphCondTypeSwitch` at `cuda_abi.cu:807`, spec/draft/verify graphs) behind a compile-time flag | deletion | ~350 lines of unreachable code on the PP2 path; it also means the only conditional-node support in the tree is untested on the deployment that ships |
| 7 | Prefill is intentionally eager (`pp2_engine.zig:645` requires `batch_size == 1`) — keep it that way; do not add a prefill graph | no change | prefill at B≤8 is bandwidth-bound per `LEARNINGS.md` levers; a graph buys nothing and adds a shape-keyed capture cache |

---

## Appendix — numbers used, and where they come from

| quantity | value | source |
|---|---|---|
| launches per decode token | ≈541 (536 visit kernels + embed_norm + 2 pass-start + lm_head×2) | derived from `src/engine.zig:2128-2492` per §2 |
| distinct PDL kernels in PP2 | 18 (8 inkling, 10 gemv incl. lm_head, 1 dspark) | §1a |
| `pdl_*` occurrences in `cuda/` | 45 | brief, re-verified by grep |
| active/inactive adjacencies per visit | 7/13 (prior), 9/11 (non-prior) | §1b |
| graph coverage | 36/48 visits, ≈406/541 launches | `pp2_engine.zig:653-664` |
| transition payload (reverse, B=1) | 96,768 B (G0→G1) + 55,296 B (G1→G0) | `pp2.zig:92-108`, arithmetic. Note the `g1_to_g0` formula omits the begin-6 `attn_in`/`attn_in_h`/`partial` copies that `pp2_engine.zig:729-731` does execute, so the real G1→G0 traffic is 55,296+23,040 = 78,336 B; the helper is only referenced by a unit test (`pp2.zig:247`) |
| ms/token at 114.66 tok/s | 8.77 | commit message |
| upstream PDL gain | 243.8 → 262.8 tok/s = 300 µs / ~600 boundaries ≈ 0.5 µs each | `LEARNINGS.md:97` |
| graph vs eager | 113.36 → 113.58 tok/s (+0.19 %) | commit `ad59ef8` |

Everything marked HYPOTHESIS in this report (H1, H3, H5, and the race analysis of §4) is a mechanism inference from source + arithmetic and was **not** measured; §6 lists the experiment that would settle each.
