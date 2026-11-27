# A1 — MTP / DSpark speculative-decoding state of the PP2 fork

**Snapshot.** `pp2-opt` @ `0868304` ("P0: query cudaDeviceProp per device…"), branch `main`.
HEAD moved from `ad59ef8` → `0868304` → `fe6481d` *while this audit ran* (parallel P0 work), so
**every PP2 line number below is for commit `0868304`** — check them with
`git show 0868304:<path> | sed -n '<line>p'`. Drift to `fe6481d` for the files I cite:
`src/main.zig` (inserts at :6 and :158 → cited lines+11), `cuda/cuda_abi.cu` (inserts at :449 and
:471 → cited lines ≥471 shift +16), `src/engine.zig` (one line rewritten at :301, no shift), and
**no change at all** in `cuda/kernels_dspark.cu`, `cuda/kernels.hpp`, `src/pp2_engine.zig`,
`src/constants.zig`, `src/pp2.zig`, `src/weights.zig` — i.e. every file carrying the MTP findings.
Upstream reference: `squid5090` `origin/main` = `124afb8`.
No source was modified by me. Nothing was executed on `iron` (read-only `nvidia-smi` / `ps` only),
so **no performance number in this report is measured by me**; every perf statement is either
code-derived (byte counts, launch geometry) or labelled HYPOTHESIS.

---

## Q1 — DSpark inventory: `cuda/kernels_dspark.cu` (PP2 1,013 LOC / 15 device kernels vs upstream 1,647 LOC / 24 device kernels)

`cuda/kernels_dspark.cu` **is compiled** (`build.zig:53`) — it is dead-but-live code, not a stub.

| # | Kernel | PP2 | upstream | role | verdict |
|---|---|---|---|---|---|
| 1 | `dspark_mix_kernel` | 10–61 | 12–82 | 4 taps → 3 layer inputs + markov `f`; RMSNorm × dflare | **lags**: 256 thr, scalar loop, SMEM `buf[HIDDEN]`, float-only out. Upstream: 576 thr, `float4`, no SMEM, PDL prefetch, extra `out_mix_h` half path |
| 2 | `dspark_store_ctx_kv_kernel<KV_FMT>` | 65–115 | 86–140 | K-norm + NeoX RoPE + store ctx K/V (BF16/FP8/Q4) | **lags**: no PDL, `k_norm` re-read per thread instead of prefetch |
| 3 | `dspark_init_block_kernel` | 118–155 | 143–187 | row0 = `embed_norm(anchor)`, rows 1–7 = `mask_embed` | **lags**: 256 thr scalar vs 576 thr `float4` |
| 4 | `dspark_block_qk_rope_kernel` | 159–196 | 191–231 | per-head Q/K RMSNorm + RoPE on 8 rows | **lags** (PDL/prefetch only) |
| 5 | `dspark_rmsnorm_h_kernel` | 199–228 | 234–274 | F32→`__half` norm feeding `launch_linear_h` | **lags**: 256 thr scalar vs 576 thr `float4` |
| 6 | `dspark_global_attn_bulk_splitk_kernel<KV_FMT>` | 232–256 | 278–308 | TC Split-K FlashDecoding over global ctx KV | **lags + stale semantics**: no `cap − MTP_MAX_DRAFTS` ring slack (see MTP-09), no 32-aligned chunk, no PDL |
| 7 | `dspark_local_attn_bulk_splitk_kernel` | — | 314–338 | TC Split-K over the ≤1024 BF16 SWA window | **missing** in PP2 |
| 8 | `dspark_block_attn_kernel` | 261–379 | 343–438 | 8 bidirectional block rows + merge ctx partials | **lags**: PP2 still scans BF16 SWA context inline (289–311) and unconditionally merges all `KV_SPLIT_K`=64 partials (`#pragma unroll` 349–372) even for local layers; upstream merges only `active_splits` |
| 9 | `dspark_swiglu_kernel` | 382–393 | 441–454 | SwiGLU (+half out) | **matches** modulo PDL |
| 10 | `markov_rnn_proj_kernel` | 398–445 | 459–508 | rank-256 Markov RNN projection, 24×128 | **matches** modulo PDL/prefetch |
| 11 | `dspark_gather_shortlist_kernel<KIND>` | — | 512–563 | copy rows main-unembed → `unembed_draft` (FP8/NVFP4/BF16) | **missing** |
| 12 | `dspark_set_vocab_size_kernel` | — | 565–567 | publish new `d_draft_vocab_size` | **missing** |
| 13 | `dspark_base_logits_nvfp4_kernel<K>` | 450–505 | 572–627 | base logits `unembed_draft @ normed_h` | **lags**: static `V`, `fold_b` folded in (498–502) vs upstream dynamic `*d_active_v` (588) and `fold_b` moved to the candidate stage |
| 14 | `dspark_base_logits_nvfp4_mma_kernel<K>` | 509–636 | 629–753 | same, TC `mma.m16n8k16`, K=2..7 | **lags** (same two points) |
| 15 | `dspark_base_logits_fp8_b1_kernel` | — | 756–799 | FP8 draft unembed, K=1 | **missing** (PP2 is nvfp4-only, `main.zig:254`) |
| 16 | `dspark_base_logits_fp8_mma_kernel<K>` | — | 802–903 | FP8 draft unembed, K=2..7 | **missing** |
| 17 | `dspark_topk_hist_hi/lo/collect/gather` (4) | — | 970–1122 | radix Top-K 1024 over base logits | **missing** |
| 18 | `markov_fold_argmax_stage1_kernel<KIND>` | 640–741 | — | full-vocab `fold_w` scan + argmax + exact confidence, 340 blocks | **unique to PP2** (upstream deleted it) |
| 19 | `markov_fold_argmax_stage2_kernel` | 743–797 | — | block reduce, `draft_vocab_ids` remap | **unique to PP2** |
| 20 | `markov_cand1024_logits_kernel` | — | 1125–1169 | exact BF16 fold over 1024 candidates | **missing** |
| 21 | `markov_cand1024_pick_kernel` | — | 1172–1360 | greedy **or** top-p/top-k Gumbel-Max + `q(v)` writeback + `is_delta` | **missing** |
| 22 | `copy_f_prev_zero_state_kernel` | 799–808 | 1362–1373 | `f_prev` from ring, zero RNN state | **matches** modulo PDL |
| 23 | `spec_verify_kernel` | 810–836 | 1375–1401 | greedy accept / bonus token, `d_pos += n_acc` | **identical** — upstream never improved it (see Q4) |
| L1 | `launch_dspark_commit` | 840–866 | 1405–1438 | mix → 3× `w_kv_ctx` → store ctx KV | **lags**: no half `scratch_mix_h` reuse, no PDL |
| L2 | `launch_dspark_gather_shortlist` | — | 1440–1471 | dynamic shortlist entry point | **missing** |
| L3 | `launch_dspark_draft` | 868–1003 | 1473–1637 | 3 layers + Markov loop | **lags**: full-vocab fold (heavy), no `sample_cfg` / `out_draft_probs` / `out_draft_q_sel` / `is_delta` |
| L4 | `launch_spec_verify` | 1005–1011 | 1639–1645 | wrapper | **identical** |

**Net:** PP2 is a pre-Lever-5 drafter (one-pass full-vocab Markov fold, no shortlist, no top-K
radix, no sampling outputs, no FP8 draft path) with a *better-preserved* exactness path, and it
never received upstream's PDL/`float4` rewrite of the shared kernels. Two of PP2's kernels
(`markov_fold_argmax_stage1/2`) no longer exist upstream at all, so porting upstream's drafter is
a **replace**, not a merge, for the Markov head.

---

## Q2 — Where MTP is switched off, and precisely what must be re-enabled

### Off-switches (all verified)

| what | line | code |
|---|---|---|
| CLI gate | `src/main.zig:258–261` | `if (mtp > 0) { print("[pp2] MTP disabled for the correctness prototype"); mtp = 0; }` |
| default request width | `src/main.zig:312` | PP2 server config `.default_mtp = 0` (non-PP2 branch uses `mtp`, `:327`) |
| weight load skipped | `src/pp2_engine.zig:75` | `weights[device].load(model_directory, quant_mode, false /*load_mtp*/, …)` — third arg is `load_mtp` (`weights.zig:96`), so `has_mtp` is false (`weights.zig:119`) and `load_dspark` is never called (`weights.zig:388–399`) |
| banner | `src/pp2_engine.zig:123` | `"… mtp=off graphs={s}"` |
| request width ignored | `src/pp2_engine.zig:440` | `_ = num_drafts_in;` |
| commit disabled | `src/pp2_engine.zig:660–666` | `record_segment(batch_size, range.begin, range.end, false, compute_lm_head and is_last_range)` — 4th arg `commit_dspark = false` is hardcoded |
| design note | `src/pp2_engine.zig:10–11` | "MTP is intentionally disabled in this prototype." |

`PP2Engine` has **no** spec/adaptive branch at all: `use_adaptive`, `ensure_spec_graph`,
`ensure_adaptive_graphs`, `spec_graph_exec`, `d_drafts` are only referenced from `Engine`
(`src/engine.zig:166–168`, `1067–1076`, `2785–2894`).

### Machinery that must be re-enabled (single-GPU code that already exists in-tree)

**(a) Drafter weight loading.** `weights.zig:116–119` (`/mtp.safetensors`, `has_mtp`), `weights.zig:388–399`
(call), `weights.zig:578–736` (body: `fuse_alpha` softmax over 4×4, `mask_embed`, `markov_w1`
[201024,256], `rnn_proj` split into `w_sp/w_h/w_f` via `cuda_abi.cu:576–581`, folded Markov
`fold_b`/`fold_w` via `cuda_abi.cu:582–589`, 3 × `w_qkv/w_o/w_gu/w_down/w_kv_ctx`).
Drafter KV/workspace: `src/engine.zig:404–418` (3 ctx KV pairs, gated on `has_dspark`),
`src/engine.zig:485` (`ds_ws`, `constants.dspark_workspace_floats` = 2.0 M floats = 7.63 MiB),
`src/engine.zig:2925–2950` (VRAM accounting).
**Trap:** `ds_f_ring` is only allocated when `has_dspark` (`engine.zig:404–418`) but the commit/draft
paths unconditionally unwrap it (`engine.zig:1218`, `2658`, `2808` → `.?`). Turning `commit_dspark`
on before `load_mtp` gives a Zig panic, not an error message.

**(b) Taps at visits 5 / 23 / 41 / 48.** `constants.mtp_target_visits = .{5,23,41,48}` (`constants.zig:44`).
- taps 0–2 are written by the *entry* depth-norm fusion at `engine.zig:2192–2197`, i.e. via
  `pre_tap_out` of `mega_mlp_post_next_depth_norm` (`engine.zig:2215–2248`, param declared
  `kernels.hpp:331`) — the hidden **entering** the visit.
- tap 3 is `post_tap_out` of the final post (`engine.zig:2648`, param `kernels.hpp:332`) — the
  **post-`final_norm`** activation (LM-head input). Visit 48 is out of range (`visit_count = 48`),
  so the 4th tap is structurally the end-of-model hidden, not a visit.
- Prefill taps use a separate path: `engine.zig:1420` (`tap_slot`) + `1449`
  `squid_launch_prefill_copy_taps`, and the per-8-token-sub-slice commit at `engine.zig:1867–1893`.

**(c) Verify paths B = 2 / 4 / 8.** `MAX_VERIFY_B = 8` (`kernels.hpp:12`), `mtp_block_size_max = 8`
(`constants.zig:41`), `mtp_draft_count_max = 7` (`constants.zig:42`).
`spec_graph_exec[1..7]` (`engine.zig:166`), `ensure_spec_graph` (`2785–2819`): draft → `assemble_verify_tokens`
(`cuda_abi.cu:219–224`, launches `num_drafts+1` threads) → `record_target_forward(batch=W+1, commit=true, lm=true)`
(`2815`) → `spec_verify` (`2816`). Non-graph path: `engine.zig:1196–1227`. Host accept loop:
`engine.zig:1229–1251` (`h_num_accepted`, `current_position += n_acc`).

**(d) Adaptive width {2,4,8}.** `spec_threshold` (`main.zig:42`, `engine.zig:191`), decision kernel
`z_adaptive_select_width_kernel` (`cuda_abi.cu:226–245`: `n_conf ≤1 → B=2`, `≤3 → B=4`, else `B=8`),
switch node `cudaGraphCondTypeSwitch`, `p.conditional.size = 3` (`cuda_abi.cu:870–871`),
per-branch capture `engine.zig:2885–2891`, launch `engine.zig:1142`, overlapped next draft
`engine.zig:1145–1146`.

**(e) Rejection sampling.** **Not "re-enable" — PP2 has never had it.** Evidence:
`launch_lm_head_argmax` has no draft/probability arguments (`kernels.hpp:44–54`); `spec_verify_kernel`
is pure greedy `tp == draft[i]` (`kernels_dspark.cu:820–829`); `launch_dspark_draft` has no
`sample_cfg`/`out_draft_probs`/`q_sel` output (`kernels_dspark.cu:868–873`). Upstream's
Leviathan/Chen accept + residual resample lives in the **LM-head sampler**
(`origin/main:cuda/kernels_gemv.cu:2022–2095`, `qx`/`u_acc` accept, `log(p−q)` Gumbel residual),
fed by `markov_cand1024_pick_kernel`'s sparse `q(v)` (`origin/main:cuda/kernels_dspark.cu:1326–1332`).

---

## Q3 — What in PP2 is structurally hostile to a drafter

### Ownership map (reverse `6/12/6`)

`pp2.zig:60` (`device_for_layer`): GPU1 owns physical layers 0–5 and 18–23; GPU0 owns 6–17.
Segment schedule (`pp2.zig:64–90`, 3 segments): **visits 0–5 → dev 1**, **6–41 → dev 0**,
**42–47 → dev 1**. So GPU0 executes **36 of 48 visits**, GPU1 only **12** — GPU1 is idle roughly
two thirds of every decode step (HYPOTHESIS on wall-clock, exact on visit count: `constants.zig:8`,
`pp2.zig:84–88`).

### Where each tap is written

| tap | visit | physical layer / pass | owning device | written by |
|---|---|---|---|---|
| 0 | 5 | layer 5, prelude | **GPU1 (dev 1)** | entry post of visit 4, inside segment 0 (`engine.zig:2192`) |
| 1 | 23 | layer 11, pass 1 (`6 + (23−18)`) | **GPU0 (dev 0)** | mid-segment entry post (`engine.zig:2194`) |
| 2 | 41 | layer 17, pass 2 | **GPU0 (dev 0)** | entry post of the segment's **last** visit (`engine.zig:2196`) |
| 3 | 48 (end) | post-`final_norm` | **GPU1 (dev 1)** | final post (`engine.zig:2648`) |

Consequence: `dspark_mix_kernel` reads all four taps as one `[4, B, HIDDEN]` block
(`kernels_dspark.cu:29–32`), so the committing device needs **all four** resident. With the drafter
on GPU1 (the only sensible host: `embed` is GPU1-only — `pp2.zig:149–157`; `unembed`/`final_norm`
are GPU1-only — `pp2.zig:161–163`; and `unembed_draft` aliases `self.unembed` when the draft vocab
is not pruned — `weights.zig:666`):
**one peer copy of taps[1..2] (contiguous, `2·B·2304·4` B): 36,864 B at B=2, 147,456 B at B=8**
(byte counts computed from `constants.zig:6` and `engine.zig:482`). It rides the existing
GPU0→GPU1 transition (`pp2_engine.zig:688–742`, event-ordered peer copies on the source stream,
`pp2_engine.zig:721`/`739–741`) because both taps are produced before visit 42 begins — **no extra
synchronisation, no extra latency**, ~11 µs at PCIe 4.0 x8 (HYPOTHESIS, bandwidth not measured).
A copy in the other direction (drafter on GPU0) would need 2 taps *and* `embed` *and* the LM head,
so GPU1 is the only workable drafter owner.

### Hostilities (in severity order)

1. **The tap split itself is benign; the mix fusion is not.** `dspark_commit` is glued to the tail of
   the 48-visit forward (`engine.zig:2644–2698`) and depends on tap 3, which only exists after the
   *last* visit on GPU1. So commit cannot overlap the GPU1 tail segment (6 visits) the way single-GPU
   overlaps it with `lm_head_argmax` (`engine.zig:2646–2681`, fork/join on `aux_stream`). The
   drafter's ~0.4 ms single-GPU cost (upstream `LEARNINGS.md` Lever 4, unmeasured here) sits on the
   critical path unless it is pipelined **one step ahead onto the next step's GPU0 segment**, which is
   the one real overlap opportunity PP2 has and single-GPU does not.
2. **`record_segment` asserts single-device ownership of every visit it executes**
   (`engine.zig:2100–2105`) and taps are captured only when `commit_dspark` is true (`engine.zig:2192`).
   The 36-visit middle segment is one captured CUDA graph with `commit_dspark=false`
   (`pp2_engine.zig:653–657` → `engine.zig:2757`). Enabling taps there means **re-capturing that graph
   per verify width** (3 more graphs on GPU0) with the tap pointers baked in, and every extra graph
   is 36 visits of launch nodes.
3. **Prefill never commits.** `run_forward(batch, is_final_chunk)` passes `compute_lm_head` as the
   gate (`pp2_engine.zig:665`) and `dspark_commit` also sits behind `if (!compute_lm_head) return true`
   (`engine.zig:2642`). PP2 prefills in ≤8-token chunks (`pp2_engine.zig:516–517`), so only the last
   chunk of the prompt would ever populate the drafter's ctx KV → the drafter would attend an almost
   empty history on any prompt longer than 8 tokens. **This alone makes naive MTP "work" but be useless.**
4. **`d_pos` is host-driven in PP2, device-driven in single-GPU.** PP2 H2D's `d_pos` on both devices
   before every forward (`pp2_engine.zig:606–611`, `632–637`) and increments `current_position` on the
   host (`pp2_engine.zig:575`); there is no `inc_pos` kernel in the PP2 path, whereas the single-GPU
   spec path relies on `spec_verify_kernel` doing `*d_pos += n_acc` (`kernels_dspark.cu:825,834`) plus
   `squid_launch_inc_pos_and_copy_tok` inside the B=1 graph (`engine.zig:2739`). A verify step must
   therefore re-H2D `d_pos` to *both* devices after the accept count is known — one extra host
   round-trip per step that single-GPU does not pay.
5. **No `dspark_set_vocab_size` / shortlist / top-K machinery**, so the Markov head is the 340-block
   full-vocab fold (`kernels_dspark.cu:638`, `991`) over `draft_vocab_size` rows — 200,058 rows when
   no external `/draft_vocab_32k.bin` exists in the model dir (`weights.zig:861–899`). Upstream's
   equivalent is 1,024 candidates (`origin/main:cuda/kernels_dspark.cu:1602–1635`). HYPOTHESIS: PP2's
   Markov stage is several× slower; not measured on `iron`.
6. **Greedy-only verification.** With `T > 0` (`pp2_engine.zig:275–280` sets real sampling params,
   `main.zig:41` defaults serve to `mtp=7`) the greedy `spec_verify` would bias the output
   distribution. MTP at T>0 needs the Lever-14 sampler port first.
7. **Rollback correctness of the global ctx ring.** PP2's `dspark_global_attn_bulk_splitk_kernel`
   clamps at `first = p > cap ? p − cap : 0` (`kernels_dspark.cu:246–247`), i.e. it will read the
   `MTP_MAX_DRAFTS` rejected-but-written slots at `p..p+6` as valid history once `p > cap`. Upstream
   reserves slack (`origin/main:cuda/kernels_dspark.cu:294–297`). At 1 M ctx PP2 caps the drafter's
   global ring at 65,536 (`engine.zig:407–412`), so this fires on every long-context MTP run — a
   silent quality bug, and the cheapest thing to fix.
8. **Adaptive `{2,4,8}` cannot be a single graph in PP2.** `cudaGraphCondTypeSwitch` lives inside one
   device's graph (`cuda_abi.cu:867–880`), but the width decides the **shape of GPU0's 36-visit
   segment**, which is a different device and a different graph. The host would have to observe
   `d_chosen_width` (an extra sync) before launching GPU0, or run B=8 always and discard rows —
   and since GPU0 owns 36/48 visits, always-B=8 wastes 4/8 of the bottleneck device on a B=4 step.
   Recommendation: **fixed width (start B=4), adapt across steps by changing which pre-captured graph
   pair the host launches** — no `CondTypeSwitch` needed.

---

## Q4 — What upstream has that PP2 lacks (per item)

| item | upstream | PP2 | status |
|---|---|---|---|
| `dspark_set_vocab_size_kernel` | `cuda/kernels_dspark.cu:565–567`; used `1449–1453` | not present (grep: no match in `cuda/`) | **absent** |
| `draft_vocab_cap` + device `d_draft_vocab_size` fields in the ABI struct | `origin/main:src/cuda.zig:76–78` | `src/cuda.zig:80–99` has `draft_vocab_size`/`draft_vocab_ids` only — no cap, no device pointer | **absent** |
| dynamic shortlist gather | `cuda/kernels_dspark.cu:512–563`, `launch…:1440–1471`, ABI `origin/main:cuda/cuda_abi.cu:890–903` | none; `pp2-opt/cuda/cuda_abi.cu` has no `gather_shortlist` symbol | **absent** |
| embedded 32K draft shortlist | `origin/main:src/draft_shortlist.bin` (262,144 B = 65,536 ranked ids, `git ls-tree`), `@embedFile` at `origin/main:src/weights.zig:975`, selection `977–1024`, `.gitignore:21` negates it | no `src/draft_shortlist.bin`; `try_load_draft_vocab` only reads an external `/draft_vocab_32k.bin` (`src/weights.zig:861–899`) | **absent** (external file, not embedded) |
| `cudaGraphCondTypeSwitch` adaptive {2,4,8} | `origin/main:cuda/cuda_abi.cu:791–898`, kernel `226–245`, engine `origin/main:src/engine.zig:2826–2902` | **present and complete**: `pp2-opt/cuda/cuda_abi.cu:219–245`, `837–898` (`p.conditional.size = 3`, `870–871`), `src/engine.zig:2821–2894` | **present but unreachable** from `PP2Engine` |
| prompt-lookup B=8 verify graph | `PromptLookupIndex` + `verify_b8_graph_exec` (`origin/main:src/engine.zig:188`, capture `2862–2870`, hit path `1256`) | `PromptLookupIndex` (`pp2-opt/src/engine.zig:35–113`), `use_prompt_lookup` (`:287`), `verify_b8_graph_exec` (`:168`), capture `2853–2861`, hit path `1132` | **present but unreachable** from `PP2Engine`; PP2 sets `.default_mtp = 0` (`main.zig:312`) so the server never enters it |
| rejection sampling (Leviathan/Chen) | `origin/main:cuda/kernels_gemv.cu:2022–2095` (`lm_head_sample_verify_resid_kernel`), wired `2636–2706`; draft-side `q(v)` in `origin/main:cuda/kernels_dspark.cu:1172–1360`; `spec_verify_kernel` itself is still greedy (`1375–1401`) | `kernels_gemv.cu:1747–1765` `launch_lm_head_argmax` has no draft args (`kernels.hpp:44–54`); no `q(v)`/`is_delta` anywhere | **absent** |
| FP8 draft unembed + dynamic active-V | `kernels_dspark.cu:756–799`, `802–903`, dynamic V `588`/`654` | nvfp4-only (`main.zig:254`), static V (`kernels_dspark.cu:959–979`) | **absent / not needed while PP2 is nvfp4-only** |
| PDL + `float4`/576-thread rewrite of every shared drafter kernel | `kernels_dspark.cu:12,86,143,191,234,278,314,343,441,459,1362` | 256-thread scalar versions | **lags** |

---

## Q5 — Ordered implementation plan (one commit each, riskiest unknown first)

Numbers: `+X MiB` are exact byte sums from `constants.zig` + `weights.zig:1012–1041`; none are measured.

**C0 — Port the drafter's correctness-critical deltas (no wiring). `P1`, low risk, unblocks C4.**
Port `origin/main:cuda/kernels_dspark.cu:294–297` ring slack, dynamic `active_splits` merge
(`343–438`), `dspark_local_attn_bulk_splitk_kernel` (`314–338`) and the dynamic-V `d_active_v`
plumbing (`588`, `654`) into PP2's file, keeping PP2's `markov_fold_argmax_stage1/2` as the Markov
head and no shortlist. Pure kernel deltas — provably dead code until C3/C4 flip `commit_dspark`.

**C1 — RISKIEST UNKNOWN, retired first: cross-device verify with *host-supplied* drafts. `P0`.**
No drafter, no weights, no kernels: reuse `PromptLookupIndex` (`engine.zig:35–113`) as the draft
source and add `PP2Engine.verify_once(drafts[W-1], W)`: `assemble_verify_tokens` (`cuda_abi.cu:219`)
→ `run_forward(W)` → `spec_verify` (`cuda_abi.cu:926–929`) on GPU1 → host reads `n_acc` → advance
`current_position` on **both** devices' `d_pos` by `n_acc`. This is the commit that answers the only
question that can kill the project: *does a 2-device, 3-segment, event-gated forward at B=2..8 accept
the same tokens and roll back the same rings as single-GPU?* Everything else (drafter, adaptive width,
rejection sampling) is porting work with known answers. Note B≤8 shapes are **already proven** in PP2
prefill (`pp2_engine.zig:514–543` feeds `run_forward` up to 8 tokens), so this is bookkeeping, not
numerics.
Exit criteria: identical token stream vs `--mtp 0` for a 512-token greedy rollout with a forced
verify width of 8 on every step (accept rate may be ~1, correctness must be exact).

**C2 — Drafter weights on GPU1 only. `P1`.**
`load_mtp = pp2.owns_lm_head(owner)` (`pp2.zig:161–163`), pass `true` at `pp2_engine.zig:75`;
assert `has_dspark` on device 0 is false and gate every `ds_f_ring.?`/`ds_k_cache.{}` unwrap
(`engine.zig:1218`, `2658`, `2808`) on `w.dspark.loaded != 0`.
VRAM: **+275.5 MiB** at nvfp4 with full draft vocab (`markov_w1` alone is 98.2 MiB,
`weights.zig:1017`); +292.5 MiB if the 32K shortlist is used instead (the shortlist costs *more*
VRAM at nvfp4 because `unembed_draft` stops aliasing `self.unembed` — `weights.zig:666`). GPU1 holds
only 12 of 48 visits, so it should have the headroom; **this must be checked on `iron` before C2
lands**. HYPOTHESIS: PP2's per-device footprint was not measurable during this audit — the service was
`inactive`, and GPU0's 15,107/16,311 MiB belonged to an unrelated transient
`squid5090 generate --mtp 0` PID observed at 23:47.

**C3 — Commit at B=1 with the tap peer copy. `P0`.**
`commit_dspark = true` for the last segment (`pp2_engine.zig:660`), plus engine-side: capture taps
0–2 for the *owners* that produce them (`engine.zig:2192`), and make prefill chunks commit too —
either pass `compute_lm_head=true` for commit only (split the flag; `engine.zig:2642` currently
conflates them) or hoist `dspark_commit` out from behind it. Add the GPU0→GPU1 tap copy to
`transfer_state` (`pp2_engine.zig:713–735`), guarded on `next_begin == 42`.
Validate: draft tokens bit-identical to the single-GPU build for the same prompt/position.

**C4 — Verify at a fixed B=4 with the real drafter, no graphs. `P1`.**
Host sequence per step: `dspark_commit(gpu1) ∥ lm_head` → `dspark_draft(gpu1)` →
`verify(W=4)` via C1's path. Asserts on `n_acc ∈ [1, W]`. This is the first end-to-end MTP number;
measure tokens/step and accept rate with `--mtp 4 --spec-threshold 0` and record the command in the
commit message.

**C5 — Graph capture per width on both devices. `P1`.**
`ensure_segment_graph` (`engine.zig:2747–2762`) is single-width today (`pp2_engine.zig:653–656`
requires `batch_size == 1`). Extend to `(begin, end, batch)` slots; capture GPU0's 36-visit segment
with `commit_dspark=true` for each width. Risk: 36-visit graphs × 3 widths × baked tap pointers;
watch graph memory and capture time. Keep B=1 graph untouched so the MTP-off path cannot regress.

**C6 — Pipelined draft (the actual win). `P1`.**
Launch step N+1's `dspark_draft` on GPU1 immediately after `spec_verify` of step N, concurrently with
GPU0's next 36-visit segment. This is the only place PP2 can beat single-GPU MTP, because GPU1 is
otherwise idle (`pp2.zig:84–88`: 12 vs 36 visits). Requires `d_pos` for the draft to be the *post-accept*
position — which `spec_verify_kernel` already writes (`kernels_dspark.cu:825`), so enqueue the draft
behind the same stream and skip the host round-trip. Exit: ≥1.3× tokens/s vs B=1, or revert.

**C7 — Rejection sampling for T>0. `P2`, largest port.**
Port `lm_head_sample_verify_resid_kernel` (`origin/main:cuda/kernels_gemv.cu:2022–2095`) and its
`inv_draft_vocab` inverse map, plus `markov_cand1024_pick_kernel`'s sparse `q(v)` writeback
(`origin/main:cuda/kernels_dspark.cu:1246–1332`) and `out_draft_q_sel`/`is_delta` (prompt-lookup
drafts are delta distributions → `is_delta=1`, `origin/main:LEARNINGS.md:141–146`). This replaces PP2's
Markov head wholesale (stage1/2 die here), so it is a *replace*, and it must land before the server
exposes MTP at T>0 (`main.zig:312` is currently 0, so T>0 MTP is already unreachable — do not "fix"
`default_mtp` before C7).

**C8 — Shortlist + top-K 1024 (perf). `P2`.**
`dspark_set_vocab_size_kernel`, `dspark_gather_shortlist_kernel`, `draft_vocab_cap`/`d_draft_vocab_size`
in `CDsparkWeights` (`cuda.zig:80–99`) and `@embedFile("draft_shortlist.bin")`. Only after C7, since
C7 already needs the top-K path.

**Do not do:** `cudaGraphCondTypeSwitch` adaptive width (structurally wrong for 2 devices, see Q3.8);
GPU0-side drafter (needs `embed` + LM head + 2 taps *and* loses the idle-GPU overlap).

---

## Verification commands used (all read-only)

```
git -C pp2-opt log --oneline -3 ; git -C pp2-opt rev-parse --short HEAD      # 0868304
git -C forks/squid5090 show origin/main:cuda/kernels_dspark.cu | wc -l       # 1647
grep -n '__global__' pp2-opt/cuda/kernels_dspark.cu                          # 15 hits
ssh iron 'nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv'  # 15107/16311 & 5/16311 MiB
ssh iron 'systemctl is-active inkling-squid-pp2.service'                     # inactive
```

## HYPOTHESES (not verified in code or on hardware)

- H1: GPU1's idle 12-vs-36 visit share (C6) converts into ≥1.3× tokens/s. No measurement.
- H2: PP2's 340-block full-vocab Markov fold is several× slower than upstream's 1024-candidate path.
- H3: 36-visit × 3-width graph capture fits (graph memory / capture latency unknown for
  `sm_120a` + CUDA 13.4).
- H4: the tap peer copy costs ~11 µs (PCIe 4.0 x8 assumption, never measured on `iron`).
- H5: GPU1 has ≥300 MiB free under the reverse layout. Unmeasured; see C2.
