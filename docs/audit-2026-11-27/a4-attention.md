# A4 — Attention & KV path audit (PP2 fork)

Repo: `/home/abg/Projects/pp2-opt`, audited commit **`ad59ef8`** (`main`, `squid5090-pp2-reverse`).
The working tree is now on a different branch (`p0-gpu-profile`, +32/+11/+24/+69 lines in
`src/engine.zig`, `src/main.zig`, `src/cuda.zig`, `cuda/cuda_abi.cu`), and those diffs are pure
insertions, so working-tree line numbers drift upward after each insertion point. **Every
`file:line` below was read from the audited baseline with
`git -C /home/abg/Projects/pp2-opt show ad59ef8:<path>`, not from the working tree.**
Target: `iron`, 2× RTX 5060 Ti 16 GB, **36 SMs each**, 32 MB L2 each, 448 GB/s each.
Reference: `~/Projects/forks/squid5090` `origin/main` = `124afb8`.

Verification status of every claim below is marked inline:
**[C]** read in code at the cited `file:line` · **[D]** arithmetic derived from code constants
plus live hardware numbers · **[H]** hypothesis / unverified (needs a run I could not perform:
the bench box has no `nvcc` for `sm_120a`, and `iron` is read-only).

Live hardware input (read-only `ssh iron`):
`nvidia-smi --query-gpu=name,memory.total,clocks.max.memory,clocks.current.memory,clocks.current.sm`
→ `RTX 5060 Ti, 16311 MiB, 14001 MHz, 13801 MHz, 2632/240 MHz`, driver `615.78.08`.
Memory clock 14001 MHz × 2 (DDR) × 128 bit / 8 = **448.0 GB/s** per card; GPU1 was idle
(SM clock 240 MHz) at the time of the audit — the service was not touched.

---

## 1. Kernel inventory

### 1.1 Decode path (`cuda/kernels_inkling.cu`)

| # | Kernel | file:line | Grid × Block | split-K? | Partial merge |
|---|---|---|---|---|---|
| D1 | `global_attn_bulk_splitk_kernel<KV_FMT,B>` (full/global attention over `[0, pos-1023)`) | `kernels_inkling.cu:650-679` | `dim3(8 KV heads, 64)` × `64` thr (B≤5) or `128` thr (B≥6) — 512 CTAs | **Yes**, `KV_SPLIT_K = 64` equal token chunks (`config.hpp:97`) | writes `split_buf[m,d,o]` slots `[0,64)` |
| D2 | `local_tail_attn_tc_kernel<KV_FMT,B>` (sliding-window **or** global 1024-token tail) | `kernels_inkling.cu:684-1001` | `dim3(8, 17)` × `128` thr (B≤5) / `256` thr (B≥6) — 136 CTAs, 1 tile of 64 tokens per CTA | Partial (17 tiles), no K-loop inside a CTA | writes slots `[0,17)` when `window>0`, `[64,81)` when `window==0` (`:704`) |
| D3 | `attn_merge_sink_gate_kernel` (FlashDecoding merge + sink + gate) | `kernels_inkling.cu:1004-1058` | `dim3(24 heads, B)` × `128` thr — 24 CTAs at B=1 | n/a (consumer) | online-softmax merge over 81 (global) / 17 (local) partials + sink logit (`:1038-1052`), then `× fast_sigmoid(gate)` (`:1054`) |
| D4 | `relative_attention_gated_inline_kernel<KV_FMT>` | `kernels_inkling.cu:1061-1193` | `dim3(24, B)` × `256` thr | No (warps walk tokens `t += 8`) | in-kernel; dead code when `split_buf != nullptr` (`:2589-2605`) |
| S1 | `mega_global_sconv_prep_store_kernel<KV_FMT>` (Q/R/K clip, V RMSNorm, sconv, KV store) | `kernels_inkling.cu:1685-1821` | `dim3(64, B)` × `128` thr | n/a (producer) | n/a |
| S2 | `mega_local_sconv_prep_store_kernel` (**BF16 only, non-templated**) | `kernels_inkling.cu:1826-1907` | `dim3(64, B)` × `128` thr | n/a | n/a |
| S3 | `attn_prep_store_kernel` (older non-sconv prep+store, BF16 only) | `kernels_inkling.cu:571-649` | `dim3(B, 64)` × `128` | n/a | n/a |

Dispatch: `dispatch_tc_attn_b` (`kernels_inkling.cu:2563-2580`) launches **D1 only when
`window == 0`**, then **always D2**, then **D3** via `launch_pdl`. So a global visit runs
4 attention launches (S1, D1, D2, D3) and a local visit runs 3 (S2, D2, D3).
Per decode token that is `8×4 + 40×3 = 152` attention launches.

There is **no cluster / DSMEM / 1-launch fused decode-attention variant** in PP2 — see §7.

### 1.2 Prefill path (`cuda/kernels_prefill.cu`)

| # | Kernel | file:line | Grid × Block | split-K? | Merge |
|---|---|---|---|---|---|
| P1 | `p_global_attn_prep_store_kernel<KV_FMT>` | `kernels_prefill.cu:877-944` | `dim3(64, B)` × `128` | n/a | n/a |
| P2 | `p_flash_attn_prefill_tc_kernel<KV_FMT,Q_TOK>` | `kernels_prefill.cu:950-1310` | global `dim3(8, ceil(B/32))` × `192`; local `dim3(8, ceil(B/16))` × `96` (`:1390-1413`) | **No** — one CTA walks the whole KV range in 32-token tiles | none: each warp owns 16 queries end-to-end and writes `out_gated_h` directly |
| P3 | `launch_prefill_local_sconv_prep_store` = 2× `static_sconv` + `attn_prep_store` (BF16) | `kernels_prefill.cu:1339-1352` | 3 launches per sub-batch | n/a | n/a |

Consequences of P2's geometry **[D]**: at `B=16` (a 16-token chunk) the global prefill
attention grid is `8 × 1 = 8` CTAs = **0.22 CTA/SM** on a 36-SM card; at `B=512` it is 128
CTAs = 3.6/SM. There is no split over the KV axis, so a long-context chunk with a small
`B` runs attention on ≤8 SMs and streams the whole 1M-token KV through them.

### 1.2a But PP2 never calls the prefill path at all  ← important

`PP2Engine`'s prefill loop feeds the **decode** path in chunks of `mtp_block_size_max = 8`
tokens: `const is_final_chunk = remaining <= constants.mtp_block_size_max; var batch =
if (is_final_chunk) remaining else constants.mtp_block_size_max;` then
`self.run_forward(@intCast(batch), is_final_chunk)` (`pp2_engine.zig:517-530`). `run_forward`
→ `record_segment(batch_size, …)`, i.e. the same eager decode chain as batch-1 (and *not*
the graph, which is gated on `batch_size == 1`, `pp2_engine.zig:653`). The batched prefill
entry point `prefill_chunk_batched` (`engine.zig:1336`) is only reached from
`prefill_range`/`prefill_final_range` (`engine.zig:1253`, `:1293`), which nothing in
`pp2_engine.zig` calls. `PP2-1M.md:33-35` states this deliberately ("PP2 uses the exact
per-8 prefill path").

So under `--pp2`: **P1/P2/P3 are dead code**, prefill attention runs as 512-CTA bulk split-K
with `B=8`, every 8-token chunk re-streams the whole prefix, and each chunk costs ~480 eager
kernel launches (48 visits × ~10). Two structural consequences, both independent of any clock
measurement **[C+D]**:

* **Chunk count.** A 1 M-token prompt becomes **131,072 chunk iterations** instead of 2,048 at
  512-token chunks (or 4,096 at the local path's 256) — 64× the per-chunk state transfers and
  the 2 peer-copy transitions each chunk performs (G1→G0 after visit 5, G0→G1 after visit 41;
  shapes in `pp2.zig:92-109`) and 64× the eager launch chains.
* **KV traffic is unchanged (it is already O(n²)) but is issued at 8-token granularity.**
  `Σ_chunks 8 visits × p × 544 B ≈ 3·10¹⁴ B ≈ 300 TB` for one full 1 M fill ≈ **11 min at
  448 GB/s** of pure global-KV reads, which the batched path pays identically — the batching
  win is on weight traffic, launches and chunk overhead, not on KV bytes.

### 1.3 Partial-buffer layout

`SPLIT_MD_ELEMS = 24·8·KV_TOTAL_SPLITS` (`kernels_common.cuh:309`), `SPLIT_M_OFF=0`,
`SPLIT_D_OFF`, `SPLIT_O_OFF = 2·SPLIT_MD_ELEMS`, `SPLIT_BUF_FLOATS = SPLIT_MD_ELEMS·130`
(`:310-313`). With `KV_TOTAL_SPLITS = 64 + 17 = 81` (`config.hpp:99`) that is
**2,021,760 floats = 7.71 MiB**, allocated as `constants.split_buffer_floats = 2_050_000`
(`constants.zig:50`) = 7.82 MiB. Indexing is `(head·8 + b)·81 + split` (`:452`, `:664`,
`:982`), merge reads the same (`:1023`).
The comment at `kernels_common.cuh:308` still says `KV_TOTAL_SPLITS=65` — **stale** (§8, gap
`a4-12`).

---

## 2. KV layout and the Q4 representation

### 2.1 Formats

`KVFormat { BF16, FP8, Q4 }` (`config.hpp:81-85`), with the byte accounting in
`config.hpp:82-84` and `engine.zig:1978-2003`:

| fmt | element storage | scale storage | bytes/token (1024 dims) | ctx ceiling |
|---|---|---|---|---|
| BF16 | 2 B/elem | — | 2,048 B | 256 K **[H]** (upstream 256 K @ 15.0 GiB, `LEARNINGS §1`) |
| FP8 | E4M3 1 B/elem | 1 FP16 per **(token, kv head)** → 8/token | 1,040 B | 448 K **[C]** (`config.hpp:83`) |
| Q4 | packed INT4, 0.5 B/elem | 1 FP16 per **(token, kv head, 64-dim group)** → 16/token | 544 B | 1 M **[C]** (`config.hpp:84`) |

**[C]** `engine.zig:362-363`: the KV format is chosen **per visit** —
`const vfmt = if (is_glob) kv_format else .bf16;`. Local visits are therefore *always* BF16
regardless of `--kv`; only the 8 global visits are FP8/Q4.

### 2.2 Q4 packing, group size, scales, alignment

Quantise+store: `store_kv_head_128<KV_FMT>` (`kernels_common.cuh:316-350`).

* group size **64**, 2 groups per 128-dim head (`config.hpp:100-101`, `constants.zig:47-49`);
* per-group scale `sc = max(|amax|)/7` clamped `≥1e-8`, stored as **FP16** in
  `k_scale[slot·16 + h·2 + g]` (`:341-342`) — 16 scales/token, layout `[slot][kvh][group]`;
* value quantised to `q = clamp(rint(v/sc), -7, 7) + 7 ∈ [0,14]`, i.e. signed INT4 with a
  **+7 bias**; the clamp is symmetric at ±7 so nibble code 15 is never emitted (15 levels of
  the 16, matching the upstream writer comment `config.hpp:84` "signed INT4 [-7..7]");
* packing: low nibble = even dim, high nibble = odd dim, written only by even threads:
  `cache[slot·512 + h·64 + (tid>>1)] = q | (q_odd<<4)` (`:344-348`). One 128-dim head is
  **64 B**, one token is **512 B**, so every head and every token is 64 B-aligned; loads are
  `uint32_t` (`:405`) i.e. 8 dims per thread, 16 sub-loads per token per head.

No padding, no separate alignment field: alignment follows from `KV_DIM/2 = 512 B/token` and
`h·64` head stride.

### 2.3 Where dequantisation happens — fused, no scratch buffer

* **Fused inside the attention kernels.** `load_kv_8elems_h2x4<2>` (`kernels_common.cuh:404-417`)
  unpacks 8 nibbles per `uint32` load straight into `__half2` in registers with an FP16
  magic-bias trick: `(0x6400|n)` = `1024+n`, then `__hsub2(·, 1031)` = `n−7`, then `__hmul2(·, scale)`.
  The tensor-core pipelines therefore materialise **FP16 in SMEM** (`s_k`/`s_v`
  `__half[32][136]`, `:513-514`), never a global BF16/Q4 copy.
* `load_kv_4elems<2>` (`:371-377`) does the same with plain float math for the scalar
  fallback kernel.
* Prefill attention uses the same two loaders (`kernels_prefill.cu:1085-1087`).

Upstream records this exact two-step form as the *corrected* one — the fused
`HFMA2 −1031·sc` variant regressed `fp8/q4` KLD `0.0094 → 0.0112` and was reverted
(`origin/main:LEARNINGS.md`, Lever 18, "Negative Prefill Experiments"). **PP2 already
matches the corrected form.**

### 2.4 Does any path materialise a BF16 KV copy?

**No global path does.** There is no dequant-to-scratch kernel and no `kv_scratch`/`bf16_kv`
buffer anywhere in `src/` or `cuda/` (grep for `kv_scratch|bf16_kv|kv_host|to_host` returns
nothing in the PP2 tree). The complete set of KV writers is:
`store_kv_head_128` (S1, P1, Q4/FP8/BF16), `mega_local_sconv_prep_store_kernel`
(`kernels_inkling.cu:1887`, `:1905`), `attn_prep_store_kernel` (`:571-649`).

**But there is one BF16 KV *materialisation* by construction**, and it is worth naming
because it silently fixes the dtype of 40 of 48 visits:
`mega_local_sconv_prep_store_kernel(float*, …, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, …)`
(`kernels_inkling.cu:1837-1838`) is **not templated on `KV_FMT`** and stores
`__float2bfloat16(val·factor)` unconditionally (`:1887`, `:1905`); the prefill equivalent
passes `is_global=false` into the BF16-only `attn_prep_store_kernel`
(`kernels_prefill.cu:1344-1351`) and the engine passes `.bf16` as the format
(`engine.zig:2400`, `:1616`). So local KV is a natively-materialised BF16 cache — not a copy
of something else, but it does mean **local visits can never be FP8/Q4 without a new kernel**
(gap `a4-06`). Cost: 40 visits × 1024 tokens × 1024 dims × 2 B × 2 (K+V) = 168 MB/token read
at full window, vs 84 MB if it were Q4.

---

## 3. The 1M-context path

### 3.1 Indexing a 1M KV cache

`kv_cap[vi] = context_tokens_max` for global visits (`engine.zig:362-365`), so at
`--ctx 1048576` each global visit gets a ring of exactly 2²⁰ slots. Slot selection is
`slot = (t0 + t_loc) % kv_cap` (`kernels_common.cuh:540`, `kernels_inkling.cu:774`, `:933`,
`kernels_prefill.cu:1085`) — with `pos < cap` there is never a wrap, so it behaves as a flat
array, but `kv_cap` is a runtime value so the modulo compiles to a real integer division in
the innermost tile loop (gap `a4-11`).

Split of work over a 1M context **[C+D]**, for one global visit at `pos0 = 1048575`:

| region | tokens | kernel | CTAs | tokens/CTA |
|---|---|---|---|---|
| `[0, pos-1023)` (bulk) | 1,047,552 | D1 | 8 × 64 = 512 | ≈ 16,368 |
| last 1024 (+B) | 1,024 | D2 | 8 × 17 = 136 | 64 |
| merge | — | D3 | 24 | — |

So the **split count is a compile-time constant 64** that does *not* scale with context, and
`rel_bias` is not applied beyond `dist = 1024` at all (`REL_EXTENT`, `config.hpp:29`), which
is what makes the bulk path a pure tensor-core FlashAttention with no bias work.

Bytes per global visit at 1M: `1,048,576 × 544 B = 570 MB` **[D]**; 8 visits = **4.56 GB per
generated token**. At 448 GB/s that is **10.2 ms/token** of pure KV streaming for the pair
(see §5 for the per-device split), i.e. a ≈95 tok/s ceiling at 1M before any GEMM work.
For comparison upstream measured 96.1 tok/s at 1M on one RTX 5090
(`ledger.jsonl`, `v7c-longctx-q4-1m`) — the coincidence is a good sanity check on the
roofline, not a measurement of PP2.

### 3.2 What `--kv-host` does, and whether PP2 has it

Upstream branch `kv-host` = 2 commits (`819b498 Add --kv-host: pin global KV in host RAM for
million-token context on 16 GB cards`). **[C]** from `git show 819b498`:

* adds `PinnedKVArena` (host `cudaMallocHost` + `cudaHostGetDevicePointer`), `Engine.kv_on_host`;
* `alloc_kv_pair(..., to_host)` routes **global** K/V **and their scales** into that arena,
  i.e. the 8 global KV caches become zero-copy **host** memory that kernels dereference
  through the mapped device pointer (`--kv-host` semantics);
* subtracts those bytes from the VRAM arena (`total_runtime_bytes - global_kv_host_bytes`),
  prints `[kv] Global KV pinned in zero-copy host RAM (host=… GiB, extra VRAM=0.0 MiB)`;
* auto-enables for `ctx > 524_288` together with `--embed-host` (`main.zig` in that commit).

**PP2 does not have it.** `grep -rn "kv_host|kvHost|to_host|kv_scratch"` over `src/ cuda/`
returns nothing; `Engine.alloc_kv_pair` (`engine.zig:1968-2003`) has no `to_host` parameter and
always takes from `self.arena`; `main.zig:206-208` only sets `embed_on_host = true` for
`ctx > 524_288`, and `--pp2` sets `embed_on_host = true` unconditionally (`main.zig:266`) with
no KV equivalent. All 8 global KV caches stay in VRAM, split across the two cards (§5). The
*primitives* are already in the PP2 ABI — `squid_cuda_malloc_host_pinned(mapped=1)` and
`squid_cuda_host_get_device_pointer` (`cuda/cuda_abi.cu:399-406`, declared `src/cuda.zig:83-85`)
and they are already used for the embed table (`weights.zig:200-206`), so porting
`PinnedKVArena` is a small, low-risk change, not new plumbing. That is consistent with PP2's
own claim of proving 1M
("1M-token context capacity proven", `git log`), and PP2-1M.md's measured
`12.2 / 12.7 GiB` peak — but that document describes the **12/12** layout
(`PP2-1M.md:11-17`), not the reverse layout that `main` now defaults to (§5.3).

---

## 4. The local path (40 of 48 visits)

### 4.1 Ring buffer: size and dtype

* Window `SWA_WINDOW = REL_EXTENT = 1024` (`config.hpp:29-30`, `constants.zig:24-25`).
* Capacity per local visit `cap = 1024 + prefill_local_attn_sub = 1280` slots
  (`engine.zig:362`, `:2886`; `prefill_local_attn_sub = 256` at `engine.zig:122`).
* dtype **BF16** (2 B/elem), K and V separate: `cap × 1024 × 2 B = 2.62 MB` each,
  **5.24 MB per local visit** (`engine.zig:1979-1984`, `vfmt = .bf16` at `:363`).
* The 4-tap short-conv state is a **separate** F32 ring of 16 slots
  (`sconv_ring_slots = 16`, `constants.zig:27`; `k_ring`/`v_ring` at
  `kernels_inkling.cu:1877`, `:1895`, indexed `(p & 15)`) — that is the conv history, not the
  attention KV.
* Ring wrap: `slot = p % kv_cap` with `kv_cap = 1280` — deliberately non-power-of-2, so the
  modulo is a real division here too (gap `a4-11`).

### 4.2 Relative bias + attention sinks

Relative bias is a rank-16 factorisation: `R[h,16]` per query head plus a shared
`rel_proj[16, 1024]` table, bias `= R[h,:]·rel_proj[:, dist]` for `dist < 1024`, else 0.

* Decode (D2): R is loaded into `s_r[Q_CNT][16]` (`kernels_inkling.cu:748-755`), the needed
  slice of `rel_proj` is transposed into `s_rp[72][16]` for the tile's distance span
  (`:757-766`), and the dot product is applied with `__hmul2`/`__hfma2` pairs after the
  tensor-core QK^T (`:865-888`). Masking (causal + window) is fused into the same lambda
  (`:866-868`). `s_rp` is bounded by `64 + B_max − 1 = 71 ≤ 72`, so it cannot overflow.
* Sink: a learned per-head logit carried in the `qrgs` projection output
  (`QRGS_STRIDE = 3072+384+3072+24 = 6552`, `config.hpp`/`kernels_inkling.cu:1018`), read as
  `sink_logit = qrgs_b[Q_DIM+R_DIM+Q_DIM+h]` (`:1021`). It is folded into the merge as a
  virtual candidate: `g_m = max(sink, …)`, `g_d = exp(sink − g_m) + Σ …` (`:1038-1052`).
  Prefill does the same by initialising `m0 = sink`, `d0 = 1.0`
  (`kernels_prefill.cu:1008-1027`).
* Gate: `out = (g_o/g_d) · fast_sigmoid(gate_p[tid])` (`kernels_inkling.cu:1054`), where
  `gate_p` is the third 3072-wide block of `qrgs`.

### 4.3 Per-visit cost structure and launch dominance

| visit kind | launches | count/token | notes |
|---|---|---|---|
| local (40) | S2 + D2 + D3 = 3 | 120 | S2 also does Q/R clip + V RMSNorm + 4-tap sconv |
| global (8) | S1 + D1 + D2 + D3 = 4 | 32 | D2 handles the last-1024 tail |
| **total** | | **152** | ≈30 % of the ~500 launches a token needs |

The launch-count leader is **`attn_merge_sink_gate_kernel` (D3): 48 launches/token**, i.e. one
per visit, and it is also the *smallest* launch — `dim3(24, B)` = **24 CTAs of 128 threads =
0.67 CTA/SM** on a 36-SM card, reading 17 partials (local) or 81 partials (global) per block.
Among the per-visit kernels it is the only one present on **every** visit; D2 is present on all
48 too but *inside* the local visit's 3-launch chain rather than as an extra.

Local-path CTA supply: `dim3(8, 17) = 136` CTAs of 128 threads at B=1, 20.7 KB SMEM
(`kernels_inkling.cu:736-746`) → 4 CTAs/SM at the codebase's own 100 KB/SM assumption
(comment at `:736`) → 144 slots → **1 wave at 94 % fill [D]**. The local grid is therefore
already well quantised on 36 SMs; its cost is *launch latency and the serialised
prep→attend→merge chain*, not CTA starvation. That matters for §6.

---

## 5. Cross-GPU reality of the reverse 6/12/6 layout

### 5.1 Ownership map

`pp2.device_for_layer` (`pp2.zig:54-62`): `middle12_reverse` ⇒ **GPU0 = layers 6..17**,
**GPU1 = layers 0..5 and 18..23**. Visit schedule from `constants.build_visit_schedule`
(`config.hpp:112-128` / `constants.zig:114-157`); asserted counts in `pp2.zig:217-236`
(`globals {6,2}`, `locals {30,10}`).

Per-visit ownership — **each visit's KV is written and read by exactly one GPU**, no
duplication, no cross-device KV traffic:

| visits | layers | pass | GPU | global visits | local visits |
|---|---|---|---|---|---|
| 0–4 | 0–4 | prelude | **1** | – | 5 |
| 5 | 5 | prelude | **1** | **L5** | – |
| 6–10 | 6–10 | 0 | **0** | – | 5 |
| 11 | 11 | 0 | **0** | **L11** | – |
| 12–16 | 12–16 | 0 | **0** | – | 5 |
| 17 | 17 | 0 | **0** | **L17** | – |
| 18–22 | 6–10 | 1 | **0** | – | 5 |
| 23 | 11 | 1 | **0** | **L11** | – |
| 24–28 | 12–16 | 1 | **0** | – | 5 |
| 29 | 17 | 1 | **0** | **L17** | – |
| 30–34 | 6–10 | 2 | **0** | – | 5 |
| 35 | 11 | 2 | **0** | **L11** | – |
| 36–40 | 12–16 | 2 | **0** | – | 5 |
| 41 | 17 | 2 | **0** | **L17** | – |
| 42–46 | 18–22 | coda | **1** | – | 5 |
| 47 | 23 | coda | **1** | **L23** | – |
| **Σ** | | | | **6 on GPU0, 2 on GPU1** | **30 on GPU0, 10 on GPU1** |

Allocation follows the same predicate: `compute_runtime_vram_bytes`/`init` **skip**
visits the device does not own (`engine.zig:355-359`, `:2879-2884`), so a non-owning GPU
never allocates that visit's `k_cache`, `v_cache`, `k_scale`, or sconv rings. `transfer_state`
(`pp2_engine.zig:688-750`) copies only hidden/saved/prior_last/blocks/residual/attn_in/partial
— **no KV is ever copied across PCIe**.

### 5.2 What that means for split-K tuning

* `split_buf` is per-`Engine` (`engine.zig:389`), i.e. per device. `KV_SPLIT_K` is a single
  compile-time constant shared by both devices even though GPU0 runs 6 global visits and
  GPU1 runs 2 — the constant cannot be tuned per device (gap `a4-01`).
* Attention work is **sequential across devices**: `run_forward` walks the three segments in
  order (GPU1 → GPU0 → GPU1, `pp2_engine.zig:641-679`) with no micro-batching, so the two
  cards' HBM bandwidths **add in time, not in parallel** **[C+D]**. At 1M that means
  GPU0 7.9 ms + GPU1 2.6 ms = 10.6 ms/token, not `max(…)`.
* Consequence: PP2's 2 cards give *no* KV-bandwidth speedup over one card at long context;
  they buy capacity (8 global KV caches don't fit on one 16 GB card) and ~1.33× on the
  GEMM-heavy part (GPU0 does 36/48 of the visits, GPU1 idles 75 % of each token).

### 5.3 Memory asymmetry (the reverse layout's hidden cost)

Global KV at `--ctx 1048576`, Q4 **[D]**:

| | per visit | count | total |
|---|---|---|---|
| GPU0 (6 global visits) | 1.0625 GiB | 6 | **6.38 GiB** |
| GPU1 (2 global visits) | 1.0625 GiB | 2 | **2.13 GiB** |

plus local KV `30 × 5 MB = 147 MB` (GPU0) / `10 × 5 MB = 49 MB` (GPU1), plus the split weights
(6.59 / 6.83 GiB per `PP2-1M.md:16`). GPU0 therefore carries ≈**13.2 GiB** at 1M and GPU1
≈9.1 GiB. It fits (that is why 1M was provable), but the headroom sits entirely on the wrong
card, and GPU0 is also the hot card in the reverse layout (the "thermal-direction reverse" of
6/12/6, `pp2.zig:58-60`). This is the single strongest argument for porting `--kv-host`
(§3.2) to PP2 — pinning *GPU0's* 6 global caches in host RAM would free 6.4 GiB on the
constrained card for free **[H: host-DRAM read bandwidth at 1M is then the limiter — needs a
measurement]**.

---

## 6. Ranked optimization list for a 36-SM card (with the arithmetic)

**Priority order** (by expected effect on the two cards, from the analysis above):
1. **R4** — PP2 prefill uses 8-token chunks and never calls the batched prefill path (§1.2a):
   the only change here measured in *orders of magnitude* for TTFT.
2. **R1** — segment serialization: at 1M the pair's KV floor is `Σ_devices`, not `max(…)`.
3. **R2 + R3** — re-derive `KV_SPLIT_K` for 36 SMs (currently a copied 5090 constant) and
   raise the partial-buffer ceiling that blocks it.
4. **R5/R6/a4-17** — launch-count work: fold the 48 merges, restore PDL, graph-capture the
   two GPU1 shells.
5. **R9/R10/R7/R11** — local KV format, L2 hints, modulo, hygiene.

Assumptions used in the arithmetic: 36 SMs/card, 448 GB/s/card (from the live memory clock),
100 KB usable SMEM/SM (the figure PP2's own comments assume, `kernels_common.cuh:422`,
`kernels_inkling.cu:736`), one batch-1 token, Q4 global KV at 1M unless stated.

### R1 — Fix the PP2 serialization before tuning any split (biggest lever) — [H] needs a run
At 1M the pair's floor is `Σ_devices KV_bytes/BW` = 10.6 ms/token (§5.2). Any split-K work
inside a device can only move the *third* digit. Ranked first because it dominates everything
below: the honest ceiling is ≈95 tok/s at 1M and ≈1,440 tok/s at 32 K, and no attention-kernel
change alters that; only overlapping GPU0's and GPU1's segments (2-token pipeline:
forward token *n+1*'s prelude on GPU1 while GPU0 finishes token *n*) or moving global KV to
host/one card does.

### R2 — Re-derive `KV_SPLIT_K` from measured occupancy, not from the 5090
`config.hpp:97`: `KV_SPLIT_K = 64 // 8 KV heads x 64 bulk splits = 512 CTAs (3.0 blocks/SM!)`
— "3.0 blocks/SM" is `512/170`, i.e. **the constant was chosen for RTX 5090's 170 SMs**. On
36 SMs the same 512 CTAs are 14.2 CTAs/SM, far beyond any occupancy limit, so wave
quantisation reappears:

| `KV_SPLIT_K` | CTAs | waves @5 blk/SM (R=180) | util | waves @13 blk/SM (R=468) | util |
|---|---|---|---|---|---|
| 45 | 360 | 2 | 100 % | 1 | 77 % |
| 58 | 464 | 3 | 86 % | **1** | **99 %** |
| 64 (today) | 512 | 3 | 95 % | 2 | **55 %** |
| 67 | 536 | 3 | **99 %** | 2 | 57 % |
| 80 | 640 | 4 | 89 % | 2 | 68 % |

Selection rule: `S_bulk = k·R/8` with `R = 36 × blocks_per_SM(S)` and `k` the wave count you
want; i.e. **S must make `8·S` a multiple of `R`**, and `chunk = ceil((pos−1023)/S) ≥ 32`
(`TILE_T`, `kernels_common.cuh:533`) so the last tile is not wasted. Saturation floor from
Little's law: `BW × latency = 448 GB/s × 800 ns ≈ 350 KB` in flight; a bulk CTA holds
≈2 KB (2 warps × 32 lanes × 16 B × 2 arrays) up to ≈16 KB with the unrolled load loop, so
**22–180 CTAs already saturate** — every row above clears that, which is why the decision is
purely wave quantisation. **Measure `blocks_per_SM` first** — one line, no source change:
`cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, global_attn_bulk_splitk_kernel<2,1>, 64, 0)`
(smem is static here so the dynamic term is 0). With smem 17.4 KB/CTA the answer is 5 at
100 KB/SM and 13 at 228 KB/SM; with `o[16][4]` + `q_reg[8][4]` the register file may cap it
lower. If the answer is ≥12, `KV_SPLIT_K = 64` is wasting ~45 % of the kernel at 1M and
`58` is the drop-in fix (same 8·S=464 shape as the local path's 136 = 8×17).

### R3 — Raise the partial-buffer ceiling *before* changing any split
`SPLIT_BUF_FLOATS = 24·8·S·130` (`kernels_common.cuh:313`) with `S = KV_SPLIT_K + 17`:
`S=81 → 2,021,760` floats, and `constants.split_buffer_floats = 2_050_000`
(`constants.zig:50`) ⇒ **max total splits = 82, i.e. max `KV_SPLIT_K` = 65**. Any retune is
blocked until this grows:

| total splits | floats | MiB | fits 2.05 M? |
|---|---|---|---|
| 81 (today) | 2,021,760 | 7.71 | yes |
| 82 (hard cap) | 2,046,720 | 7.81 | yes (28,240 floats spare) |
| 113 (96+17) | 2,820,480 | 10.76 | **no** |
| 145 (128+17) | 3,619,200 | 13.81 | **no** |

Cost of raising it is trivial (8 → 14 MiB of a 32 MB L2-sized scratch), but note it is
*per device* VRAM in the arena (`engine.zig:389`), and GPU0 is the tight card at 1M (§5.3) —
so budget it against the 2 GiB headroom, not against 16 GB.

### R4 — Make PP2 use the batched prefill path it already contains (biggest single win, prefill)
Under `--pp2` every non-final prefill chunk is **8 tokens** (`pp2_engine.zig:517-520`), so
prefill runs through the decode kernels: 48 visits × ~480 eager launches per chunk,
O(n²) KV re-reads, `p_flash_attn_prefill_tc_kernel` never called (§1.2a). A 1M fill costs
≈272 TB of global KV traffic **[D]** ≈10 min at 448 GB/s before any weight traffic. Routing
PP2 prefill through `prefill_chunk_batched` at 256–512-token chunks (the engine already has
it, plus `launch_prefill_global_sconv_prep_store` / `launch_prefill_flash_attn_tc`, and the
per-visit ownership split already works for any `B`) is the lever — not the prefill kernel's
own geometry.
Then, *for that path*, P2's missing KV split matters: grid `8 × ceil(B/32)` with no split over
the KV axis (`kernels_prefill.cu:1390-1413`) gives `B=512 → 128 CTAs (3.6/SM)`, `B≤32 → 8 CTAs
(0.22/SM)`. Adding a split over tiles with the existing FlashDecoding merge (D1/D3 machinery)
would put 260–320 CTAs on the card at long context. `PP2-1M.md:33-35` already warns that
filling 1M "can take a very long time"; these two items are the mechanical reason.

### R4b — `prefill_local_attn_sub` 256 → 2048 (once prefill is batched)
`engine.zig:122` holds the 5090-era 256 while upstream moved to 2048
(`origin/main:LEARNINGS.md:290`): 8× fewer local sub-batch launches, i.e. 8× fewer
`static_sconv` + `attn_prep_store` + flash-attn triples per local visit. Local KV capacity
becomes 1024+2048 = 3072 slots (5.24 → 12.6 MB per visit × 40 = 503 MB, still trivial).

### R5 — Fold the merge into the consumer (48 tiny launches/token)
`attn_merge_sink_gate_kernel` is 24 CTAs × 128 thr = **0.67 CTA/SM**, launched 48×/token,
and its only output is `attn_gated[_h]`, which the next kernel (`o_proj` GEMV,
`engine.zig:2412-2414`) reads in exactly the same `[B, 3072]` layout. Fusing merge+sink+gate
into the `o_proj` GEMV prologue removes 48 launches/token and one full
`[B,3072]` write+read round trip. Partial-buffer bytes touched at 1M:
40·17·512 B + 8·81·512 B ≈ **0.66 MB/token** — negligible bytes, but 48 × ~2–4 µs of
launch/teardown on a card whose whole 32 K-context attention budget is only ≈0.69 ms
(§6 R1 roofline).
Second-order: give it a `blockIdx.z` over visits (one launch for all 48) if the fusion is
too invasive.

### R6 — Re-enable PDL across the attention chain (currently a no-op) 
`dispatch_tc_attn_b` (`kernels_inkling.cu:2563-2580`) launches D1/D2 with plain `<<<>>>` and
only D3 through `launch_pdl`. Because `global_attn_bulk_splitk_kernel` /
`local_tail_attn_tc_kernel` never call `pdl_wait()`, the `pdl_trigger()` that
`mega_*_sconv_prep_store_kernel` executes at entry (`kernels_inkling.cu:1710-1711`,
`:1843-1844`) buys nothing: the stream still serialises prep → attention → merge.
Making D1/D2 PDL-launched with `pdl_wait()` after the *independent* prologue (Q/R/M load and
rel_proj staging happen before any KV is needed) would overlap the sconv+clip work with KV
loading. Note the KV *store* is what attention depends on, so the trigger point must stay
after the stores — the current early trigger is correct for a dependent that waits, but would
be a race for a dependent that does not. **[H: gain unknown; the two kernels are similar
length, so 0–15 % of the attention chain]**

### R7 — Drop the runtime modulo in the KV access path
`slot = (t0 + t_loc) % kv_cap` sits in the innermost load loop of D1, D2 and P2
(`kernels_common.cuh:540`, `kernels_inkling.cu:774`, `:933`, `kernels_prefill.cu:1085`) with a
runtime `kv_cap`. 512 modulo ops per tile per CTA at 1M. Upstream explicitly lists
"zero-modulo KV slot indexing" as part of its Lever-18 prefill win
(`origin/main:LEARNINGS.md`). Fix: compute `slot = t` and only wrap when `t >= kv_cap`
(`if (t >= cap) t -= cap;` in the outer loop, since the tile advance is ≤32).
Effect: ALU-only, but it is on the critical path of every KV load issue **[H: few %]**.

### R8 — Local path: leave the CTA count alone, cut the launches instead
`KV_LOCAL_SPLITS = 17` gives 136 CTAs = 4 CTAs/SM at 20.7 KB SMEM, i.e. **1 wave at 94 %**
already. Halving the tile to 32 tokens (33 splits, 264 CTAs) would force 2 waves and gain
nothing; the local path's problem is the 3-launch chain, not parallelism. The only real
local lever is R5/R6 (fewer launches, PDL overlap), plus optionally Q4 local KV (R9).

### R9 — Let local KV be FP8/Q4
Local KV is hard BF16 (§2.4). 40 visits × 1024 tokens × 1024 dims × 2 B × 2 = **168 MB/token**
read at full window; Q4 would halve it to 88 MB → ≈0.18 ms/token at 448 GB/s, and 2.0 MB/visit
→ 2.6 MB/visit of VRAM. Requires templating `mega_local_sconv_prep_store_kernel` on `KV_FMT`
so the store honours the format the reader already supports (`load_kv_8elems_h2x4<KV_FMT>` is
already used by D2 for both cases, `kernels_inkling.cu:776`, `:935`). All other plumbing
(`alloc_kv_pair`, `vfmt`) already accepts a per-visit format (`engine.zig:363`).
Accuracy: upstream measured `exact/q4` KLD 0.0078 on 7,784 tokens — a real but small cost,
and it would now apply to 40 visits instead of 8, so this needs a KLD gate, not a guess.

### R10 — L2 policy hints
`kernels_common.cuh:16` says "L2::cache_hint is intentionally omitted on CUDA 13.1 due to a
ptxas 13.1 bug". `iron` runs CUDA 13.4 (`driver 615.78.08`, `/opt/cuda`), where upstream now
uses `createpolicy.fractional.L2::evict_first` on exactly the KV/scale loads
(`origin/main:cuda/kernels_common.cuh:25-28`, `83-125`). KV is read once per visit per token,
so `evict_first` stops it from evicting weights/activations in the 32 MB L2. Cheap, low risk,
**but it must be re-measured, not assumed** — at 1M nothing is L2-resident anyway, and at
short context the win may be noise **[H]**.

### R11 — Documentation/hygiene items
`SPLIT_MD_ELEMS` comment claims `KV_TOTAL_SPLITS=65` (`kernels_common.cuh:308`) while
`config.hpp:99` says 81 — the number is used for the buffer size, so a future reader
"fixing" the comment to 65 would silently shrink the buffer to 1.15 M floats and corrupt
every global merge. Also `relative_attention_gated_inline_kernel` (`:1061-1193`) is
unreachable in practice (`split_buf` is always passed — `engine.zig:2401`, `:1185`, `:2775`,
`:2810`) yet re-implements the merge with a *different* stride
(`(h·MAX_VERIFY_B + b)·KV_SPLIT_K`, `:1157`) — dead code with divergent indexing is a trap.

---

## 7. What upstream has that PP2 is missing

| upstream feature | commit / file | PP2 status |
|---|---|---|
| **1-launch cluster decode attention** `attn_cluster_decode_kernel<M,FULL,KV_FMT,CS>` — fuses sconv + Q/R/K clip + V RMSNorm + KV store + ring commit + attention + cluster DSMEM barrier/reduction + sink + gate into **1 launch/visit** (from 4), `2.25×` decode-attention time on a 5090 | `eb89a54` (Lever 18); `origin/main:LEARNINGS.md:287-288` | **Missing.** PP2 uses 3–4 launches/visit (§1). Porting needs care: clusters are sized per GPC, and PP2's bulk grid is 512 CTAs on 36 SMs, so a 16-CTA global cluster would be 32 clusters — the win here is launch fusion + PDL overlap, not DSMEM reduction. |
| **`--kv-host`** (global KV in pinned host RAM) | `819b498` on branch `kv-host` | **Missing** (§3.2). Highest value of the three for PP2 because of the 6-vs-2 asymmetry (§5.3). |
| **L2 `evict_first` policy** on KV/scale loads | `124afb8` "CUDA 13.4 L2 hints"; `origin/main:cuda/kernels_common.cuh:25-28` | **Missing**, and the comment at `kernels_common.cuh:16` says why (it was a 13.1 ptxas bug; iron is 13.4). |
| **FP8 KV** | old (Lever 7a, `KVFormat::FP8`) | **Present** for global (`store_kv_head_128<1>`, `load_kv_*<1>`), **absent** for local (hard BF16, §2.4) — same as upstream. |
| Prefill attention upgrades: `prefill_local_attn_sub 512→2048`, `cp.async` 2-stage + BF16 MMA, reversed-causal `blockIdx.y`, zero-modulo slots, `exp2f`, unified 32-key softmax, `uint4` interior rel-bias fast path (`attn_sub 32.2→14.0 ms`) | `eb89a54` (Lever 18); `origin/main:LEARNINGS.md:290` | **Missing.** PP2 has `prefill_local_attn_sub = 256` (`engine.zig:122`) vs upstream 2048 → 8× more local sub-batch launches; its prefill kernel uses `expf` (`kernels_prefill.cu`) and `% kv_cap`. |
| Blackwell `sm_120a` block-scaled prefill MMA (`p_wgemm_blkscale_kernel`), FP8 `cublasLt` prefill | `eb89a54` | Out of scope here (A-audit for GEMM), but it is the other half of upstream's 1.9× prefill. |
| Corrected Q4 unpack (exact `__hmul2(__hsub2(u,1031), sc)`, not fused HFMA2) | Lever 18 negative result | **PP2 already correct** (`kernels_common.cuh:409-416`). |

---

## 8. Hypotheses I could not settle (state them as such)

1. **`blocks_per_SM` for D1/D2 on sm_120.** The whole R2 decision hinges on it. PP2's comments
   assume 100 KB/SM; consumer Blackwell is reported at 128 KB unified L1/SMEM
   (chipsandcheese) to 228 KB (datacenter tuning guide) — the numbers disagree for GB20x, and
   I could not compile a probe for `sm_120a` here. **This is the first thing to measure.**
2. **All R-series gains.** No counter or timing data for PP2's attention kernels exists in the
   repo (the only timings are single-5090 numbers in `ledger.jsonl` and `LEARNINGS.md`). Every
   "X % faster" above is either arithmetic or upstream's measurement, never PP2's.
3. **Thermals of the reverse layout.** `pp2.zig:58-60` calls it the "thermal-direction reverse";
   I did not verify any temperature data, and putting 6 of 8 global KV caches on the hot card
   is an inference from the ownership map, not a measurement.
4. **Whether 1M actually holds on the reverse layout.** `PP2-1M.md` measured `12.2/12.7 GiB`
   for **12/12** (4 global visits per card). My 13.2/9.1 GiB for reverse is computed from
   `engine.zig:362-365` + `config.hpp:81-85` + `PP2-1M.md:16` weights, not read off a live
   process. The service was serving; I did not query its VRAM (it would be read-only, but a
   wrong-tool reading of a live 1M instance could be misleading).

---

## 9. Commands used / to run

Read-only evidence gathered here:

```sh
git -C ~/Projects/pp2-opt log --oneline -3                 # ad59ef8
grep -n "__global__" cuda/kernels_inkling.cu cuda/kernels_prefill.cu
git -C ~/Projects/forks/squid5090 log --oneline kv-host    # 819b498
git -C ~/Projects/forks/squid5090 show 819b498             # --kv-host diff
ssh iron 'nvidia-smi --query-gpu=name,memory.total,clocks.max.memory,clocks.current.memory,clocks.current.sm --format=csv'
```

To turn §8.1 and every R-item into a measurement (needs a build host with CUDA 13.4 for
`sm_120a`; `iron` itself is read-only for this audit):

```sh
# occupancy (one throwaway .cu, no engine changes)
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, global_attn_bulk_splitk_kernel<2,1>, 64, 0);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, local_tail_attn_tc_kernel<2,1>, 128, 0);
# per-kernel time, decoded at ctx = 8k / 32k / 256k / 1M, B=1, --kv q4
nsys profile --stats=true -t cuda ./zig-out/bin/squid5090 generate <model> --tokens <32> \
  --ctx 1048576 --mode nvfp4 --kv q4 --pp2 --pp2-layout reverse --no-graph
# the four kernels to watch: mega_{global,local}_sconv_prep_store, global_attn_bulk_splitk,
#                            local_tail_attn_tc, attn_merge_sink_gate
```

A/B for R2: `-DKV_SPLIT_K` is a `constexpr` in `config.hpp:97` — rebuild with 58 and 67 and
compare `global_attn_bulk_splitk_kernel` time at 1M; the split_buf ceiling (R3) is not hit by
either (58+17=75, 67+17=84 → **84 > 82, so 67 also needs `split_buffer_floats ≥ 2.19 M`**).
