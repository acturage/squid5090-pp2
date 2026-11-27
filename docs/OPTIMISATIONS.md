# Optimisation ledger

Source: the eight audits in `docs/audit-2026-11-27/`, deduped to 124 items (`docs/opt-backlog.json`). One commit per item where possible; every
item marked `done` carries its commit. Items marked with a branch are owned by that worktree.

| id | pri | audit | file:line | what | status |
|---|---|---|---|---|---|
| OPT-001 | P0 | a1-mtp | `src/pp2_engine.zig:660` | dspark_commit hardcoded false in PP2 segment replay | done 78b50c4 (merged 7b31980) |
| OPT-002 | P0 | a1-mtp | `src/engine.zig:2642` | dspark_commit is gated behind compute_lm_head, so PP2 prefill never populates drafter KV | done 78b50c4 (merged 7b31980) |
| OPT-003 | P0 | a1-mtp | `src/pp2_engine.zig:688` | No tap transfer between devices; taps 1/2 live on GPU0, commit needs all 4 | done 04f0b7a (merged 7b31980) |
| OPT-004 | P0 | a1-mtp | `cuda/kernels_dspark.cu:246` | Drafter ctx ring reads rejected draft tokens as history at long context | done a89288a (merged 7b31980) |
| OPT-005 | P0 | a2-geometry | `cuda/kernels_gemv.cu:855` | LM_HEAD_BLOCKS=680 is a 4x170 grid and the stride of the argmax scratch | done a25b240 (merged 457d7e9) - runtime 288 |
| OPT-006 | P0 | a2-geometry | `cuda/kernels_dspark.cu:638` | MARKOV_BLOCKS=340 is a 2x170 grid coupled to four scratch planes and the stage-2 bound | done a25b240 (merged 457d7e9) - runtime 216 |
| OPT-007 | P0 | a2-geometry | `cuda/cuda_abi.cu:455` | Zero device queries at the audited baseline; 0 of 137 launch sites consult any device property | feat/geometry-runtime |
| OPT-008 | P0 | a3-prefill | `src/pp2_engine.zig:517` | PP2 prefill runs the per-8 exact path; the in-tree batched prefill is unreachable | **P0 - top priority, see docs/PREFILL-FINDING.md** |
| OPT-009 | P0 | a3-prefill | `src/engine.zig:2139` | ~460 host-side kernel launches per 8-token chunk (57 per token) | **P0 - top priority, see docs/PREFILL-FINDING.md** |
| OPT-010 | P0 | a3-prefill | `cuda/kernels_prefill.cu:828` | Global-layer dynamic short-conv is an 8-CTA kernel serial over B | feat/prefill-boundary |
| OPT-011 | P0 | a3-prefill | `cuda/kernels_inkling.cu:505` | Local-layer static K/V short-conv is a 4-CTA kernel serial over B, run twice per 256-token slice | feat/prefill-boundary |
| OPT-012 | P0 | a3-prefill | `cuda/kernels_prefill.cu:1339` | p_kv_ring_commit_kernel is absent from PP2 (confirmed) - blocks 2D-tiling the prep-store | feat/prefill-boundary |
| OPT-013 | P0 | a3-prefill | `src/pp2_engine.zig:795` | wedit transfers 302 MB per device boundary by deferring the boundary MLP post | done 2 commits on feat/prefill-boundary (held for staged test) |
| OPT-014 | P0 | a3-prefill | `tools/pp2_parity.sh:28` | No parity gate for the prefill path, and pp2_parity.sh asserts the wrong layout | feat/prefill-boundary |
| OPT-015 | P0 | a4-attention | `src/pp2_engine.zig:641` | PP2 segments run strictly in series, so the two cards' KV bandwidth never adds in parallel | feat/attn-splits |
| OPT-016 | P0 | a4-attention | `src/pp2_engine.zig:517` | PP2 prefill is fed in 8-token chunks through the decode kernels; the batched prefill path (and its attention)  | feat/attn-splits |
| OPT-017 | P0 | a5-moe | `src/engine.zig:1357` | No decode-stage profiler: MoE cost per visit is unmeasurable on iron | feat/moe-batch-efficiency |
| OPT-018 | P0 | a5-moe | `src/pp2_engine.zig:440` | Verify batches (B=K+1) are hard-disabled in PP2, so the M=8 MoE shape is never used | feat/moe-batch-efficiency |
| OPT-019 | P0 | a7-fusion | `src/engine.zig:2425` | Collapse the 3/4-launch decode attention chain into one cluster kernel | (wave 3) |
| OPT-020 | P0 | a8-bench | `tools/pp2_parity.sh:28` | Parity gate greps a log marker that ad59ef8 deleted, so it always fails before comparing tokens | feat/quality-harness |
| OPT-021 | P0 | a8-bench | `src/main.zig:517` | PP2 has no KLD/logits quality metric: kld, logits, --prompt-file, --ref and tools/kld_corpus.txt were all drop | feat/quality-harness |
| OPT-022 | P0 | a8-bench | `src/main.zig:246` | 1M prefill and 1M decode are unmeasured on PP2 because longctx refuses --pp2 and no real filled-context run ex | done ff3f113 (merged 528ef38) - longctx --pp2 + recall verifier |
| OPT-023 | P0 | a8-bench | `PP2-1M.md:17` | Published 1M peak VRAM (12.2/12.7 GiB) is the 12/12 number; the reverse layout needs 14,404 MiB | done 21231ba (merged 23f7811) |
| OPT-024 | P0 | a8-bench | `src/main.zig:258` | MTP is force-disabled under --pp2, so every 'mtp on' comparison row is a request, not a measurement | feat/quality-harness |
| OPT-025 | P1 | a1-mtp | `src/main.zig:258` | PP2 forces MTP off at CLI parse | feat/mtp-restore |
| OPT-026 | P1 | a1-mtp | `src/pp2_engine.zig:75` | Drafter weights never loaded in PP2 | feat/mtp-restore |
| OPT-027 | P1 | a1-mtp | `src/pp2_engine.zig:440` | num_drafts_in silently ignored by PP2Engine | feat/mtp-restore |
| OPT-028 | P1 | a1-mtp | `src/engine.zig:2192` | Tap capture only exists on the commit_dspark path and is per-device interleaved | feat/mtp-restore |
| OPT-029 | P1 | a1-mtp | `src/engine.zig:2747` | No spec/verify graph in PP2; segment graph is B=1 only | feat/mtp-restore |
| OPT-030 | P1 | a1-mtp | `src/pp2_engine.zig:606` | d_pos is host-driven in PP2, so each verify step needs an extra H2D on both devices | feat/mtp-restore |
| OPT-031 | P1 | a1-mtp | `src/pp2_engine.zig:553` | Prefix cache appends fed tokens, not accepted tokens | feat/mtp-restore |
| OPT-032 | P1 | a2-geometry | `cuda/config.hpp:97` | KV_SPLIT_K=64 yields 512 CTAs = 170*3+2, which costs a full wave on a 5090 and is better tuned for a 36-SM par | feat/geometry-runtime |
| OPT-033 | P1 | a2-geometry | `cuda/kernels_dspark.cu:448` | DSPARK_UNEMBED_BLOCKS=680 is a 4x170 grid (grid-stride, safe to change) | feat/geometry-runtime |
| OPT-034 | P1 | a2-geometry | `cuda/kernels_inkling.cu:2816` | mega_* kernels launch one 576-thread CTA at decode batch B=1 | feat/geometry-runtime |
| OPT-035 | P1 | a2-geometry | `cuda/kernels.hpp:44` | The nine launcher declarations that must carry GpuProfile are all in kernels.hpp | feat/geometry-runtime |
| OPT-036 | P1 | a3-prefill | `cuda/kernels_prefill.cu:104` | p_sconv_post_res_kernel is the scalar variant: 4x threads, 4x memory instructions | feat/prefill-boundary |
| OPT-037 | P1 | a3-prefill | `cuda/kernels_prefill.cu:1273` | Every dense prefill GEMM dequantizes the full weight matrix to F16 first; no native FP8 cublasLt path | feat/prefill-boundary |
| OPT-038 | P1 | a3-prefill | `src/pp2_engine.zig:526` | Batched chunks have no LM head, so every request pays one 8-token exact chunk | feat/prefill-boundary |
| OPT-039 | P1 | a3-prefill | `src/pp2_engine.zig:733` | Chunks are fully serialised across both GPUs and the reverse layout is 3:1 imbalanced | feat/prefill-boundary |
| OPT-040 | P1 | a3-prefill | `src/main.zig:257` | KLD harness and corpus are absent from PP2 | feat/prefill-boundary |
| OPT-041 | P1 | a3-prefill | `src/pp2_engine.zig:102` | Peer-access enable result is discarded, so a host-staged fallback is invisible | feat/prefill-boundary |
| OPT-042 | P1 | a3-prefill | `src/engine.zig:2271` | The batched path skips debug_print_entry_state, so per-visit states cannot be diffed against the per-8 path | feat/prefill-boundary |
| OPT-043 | P1 | a4-attention | `cuda/config.hpp:97` | KV_SPLIT_K=64 is inherited from the 170-SM RTX 5090 and is unquantised for 36 SMs | done 738de32 on feat/attn-splits (S=22) - held, changes numerics |
| OPT-044 | P1 | a4-attention | `src/constants.zig:50` | Partial buffer hard-caps total split count at 82, blocking any split-K retune | done 24de62c on feat/attn-splits (7.71->3.71 MiB) - held |
| OPT-045 | P1 | a4-attention | `cuda/kernels_prefill.cu:1390` | Prefill attention has no KV split: grid is 8 x ceil(B/Q_TOK) CTAs | decided: no change - B=2048 is 512 CTAs = 7.1 waves, attn is 2.6-5% of prefill |
| OPT-046 | P1 | a5-moe | `cuda/kernels_gemv.cu:1518` | moe_down_tc_kernel is register-limited to 1 CTA/SM, so 144 CTAs = exactly 4 waves on 36 SMs | feat/moe-batch-efficiency |
| OPT-047 | P1 | a5-moe | `cuda/kernels_gemv.cu:1778` | Up-projection grid is not compacted: B*TOP_K slot CTAs, 44% launch-and-return at B=8 | done c766a6c (merged 88418ec) |
| OPT-048 | P1 | a5-moe | `src/engine.zig:2458` | ExpertGroups is allocated and passed but never populated on the decode path | done 5defbaf (merged 88418ec) |
| OPT-049 | P1 | a6-pdl-graphs | `cuda/kernels_inkling.cu:2573` | Attention split-K pair is not PDL-launched, so attn_merge's PDL attribute is dead | done 28cc98a - ported, then found racy, fixed with waits |
| OPT-050 | P1 | a6-pdl-graphs | `cuda/kernels_gemv.cu:196` | PDL trigger fires at kernel head, before the kernel reads its input or writes its output (ISA-level race) | done 28cc98a - audited; attention pair fixed, 36 other sites safe |
| OPT-051 | P1 | a6-pdl-graphs | `src/pp2_engine.zig:566` | Per-token D2H + full stream sync is a hard pipeline drain; it is why graphs and PDL cannot show a gain | feat/attn-splits |
| OPT-052 | P1 | a6-pdl-graphs | `cuda/cuda_abi.cu:470` | No profiler on iron: nsys/ncu absent, so the graph no-op cannot be attributed without a CUPTI shim | feat/attn-splits |
| OPT-053 | P1 | a7-fusion | `src/engine.zig:2490` | Fold route_logits into mega_attn_post_mlp_in (48 launches + 221 KB/token) | (wave 3) |
| OPT-054 | P1 | a7-fusion | `src/engine.zig:2369` | Give K/V their own per-head CTA and fuse the sconv+clip+KV-store in (48 launches + 786 KB/token) | (wave 3) |
| OPT-055 | P1 | a7-fusion | `cuda/kernels_inkling.cu:2754` | Replace the 3-CTA/1-CTA controller launches with a 16-CTA-per-stream cluster (occupancy, 0 bytes) | (wave 3) |
| OPT-056 | P1 | a8-bench | `src/main.zig:229` | --tokens-file reads into a fixed 8 MiB buffer and silently truncates longer prompts | done 7480887 (merged 23f7811) |
| OPT-057 | P1 | a8-bench | `src/pp2_engine.zig:444` | A prompt >= ctx returns zeroed stats with exit 0, so a failed 1M run looks like a successful empty one | done b82b1f6 (merged 23f7811) |
| OPT-058 | P1 | a8-bench | `src/engine.zig:22` | No TTFT field anywhere: prefill_ms is the only first-token timing and decode_ms excludes token 1 | done 0cb9c40 (merged 23f7811) |
| OPT-059 | P1 | a8-bench | `src/main.zig:383` | bench warmup double-prefills and only the last run's prefill is printed | done 2d9cd76 (merged 23f7811) |
| OPT-060 | P1 | a8-bench | `BASELINE.md:63` | No machine-readable results and no provenance: BASELINE.md cites a SOURCE-INFO file that does not exist | feat/quality-harness |
| OPT-061 | P1 | a8-bench | `src/pp2_engine.zig:123` | PP2 prints no VRAM accounting of its own, so every memory claim is external and un-repeatable | done e21d347 (merged 23f7811) |
| OPT-062 | P1 | a8-bench | `/proc/driver/nvidia/params:17` | ncu is installed but admin-only (RmProfilingAdminOnly=1) and nsys is absent, so the profiling recipe cannot ru | feat/quality-harness |
| OPT-063 | P2 | a1-mtp | `src/main.zig:312` | PP2 server advertises default_mtp=0 | feat/mtp-restore |
| OPT-064 | P2 | a1-mtp | `cuda/kernels_dspark.cu:638` | Markov head is a full-vocab 340-block fold; upstream uses radix top-K 1024 | feat/mtp-restore |
| OPT-065 | P2 | a1-mtp | `cuda/kernels_dspark.cu:1` | No dynamic draft shortlist plumbing (set_vocab_size / gather / cap fields) | feat/mtp-restore |
| OPT-066 | P2 | a1-mtp | `src/weights.zig:861` | Draft shortlist is an external file, not embedded | feat/mtp-restore |
| OPT-067 | P2 | a1-mtp | `src/cuda/kernels_dspark.cu:820` | Greedy-only spec_verify; no rejection sampling anywhere in PP2 | feat/mtp-restore |
| OPT-068 | P2 | a1-mtp | `src/engine.zig:2885` | Adaptive {2,4,8} CondTypeSwitch is unreachable and structurally wrong for 2 devices | feat/mtp-restore |
| OPT-069 | P2 | a1-mtp | `cuda/kernels_dspark.cu:10` | Shared drafter kernels never got the PDL/float4 rewrite | feat/mtp-restore |
| OPT-070 | P2 | a1-mtp | `cuda/kernels_dspark.cu:289` | Local-layer DSpark attention still scans BF16 SWA inline and merges all 64 splits | feat/mtp-restore |
| OPT-071 | P2 | a1-mtp | `cuda/kernels_dspark.cu:959` | Drafter KV base logits use a static V and fold_b, blocking dynamic shortlist | feat/mtp-restore |
| OPT-072 | P2 | a2-geometry | `cuda/kernels_prefill.cu:567` | static_assert(SMEM <= 101376) hardcodes the sm_120 opt-in shared-memory limit | feat/geometry-runtime |
| OPT-073 | P2 | a2-geometry | `cuda/kernels_common.cuh:48` | No cluster launch support anywhere, and no cluster capability query | feat/geometry-runtime |
| OPT-074 | P2 | a2-geometry | `cuda/kernels_inkling.cu:2536` | ctrl_up_merge grid dim3(36,n_streams)=108 CTAs cannot fill a 170-SM card; the 36 is HIDDEN/64, not an SM count | feat/geometry-runtime |
| OPT-075 | P2 | a2-geometry | `cuda/kernels_inkling.cu:2527` | ctrl_down / ctrl_down_nvfp4 grids (16 and 32 per stream) use at most 28% / 56% of a 5090 | feat/geometry-runtime |
| OPT-076 | P2 | a2-geometry | `cuda/config.hpp:98` | KV_LOCAL_SPLITS=17 gives 136 CTAs, fewer than the 170 SMs of the card it was tuned on | feat/geometry-runtime |
| OPT-077 | P2 | a3-prefill | `src/pp2_engine.zig:796` | wedit copies p_saved and p_prior_last on every boundary although nothing consumes them in 6/12/6-reverse | feat/prefill-boundary |
| OPT-078 | P2 | a3-prefill | `src/pp2_engine.zig:746` | wedit hard-codes commit_dspark=false, so MTP taps are never written for batched chunks | feat/prefill-boundary |
| OPT-079 | P2 | a3-prefill | `src/engine.zig:122` | prefill_local_attn_sub is 256 vs upstream's 2048, so local attention launches 8x per visit | feat/prefill-boundary |
| OPT-080 | P2 | a3-prefill | `cuda/kernels_prefill.cu:821` | MoE grouped-GEMM grid is a 170-SM pigeonhole bound (256 tiles) reused unchanged on 36 SMs | feat/prefill-boundary |
| OPT-081 | P2 | a3-prefill | `cuda/kernels_prefill.cu:40` | get_cublas does a cudaStreamQuery plus two fprintf-able status checks on every GEMM | feat/prefill-boundary |
| OPT-082 | P2 | a3-prefill | `cuda/kernels_prefill.cu:1334` | launch_prefill_copy_taps is scalar (one element per thread) vs upstream float4 | feat/prefill-boundary |
| OPT-083 | P2 | a3-prefill | `cuda/kernels_prefill.cu:521` | wedit's wgemm still has upstream's uint4 scale read and missing cp.async zero-fill source size | feat/prefill-boundary |
| OPT-084 | P2 | a4-attention | `src/engine.zig:122` | prefill_local_attn_sub = 256 vs upstream 2048 -> 8x more local sub-batch launches | feat/attn-splits |
| OPT-085 | P2 | a4-attention | `cuda/kernels_inkling.cu:2563` | No 1-launch cluster/fused decode attention; 3-4 launches per visit, PDL chain broken | feat/attn-splits |
| OPT-086 | P2 | a4-attention | `cuda/kernels_inkling.cu:1837` | Local KV is hard-wired BF16: 40 of 48 visits can never use FP8/Q4 | feat/attn-splits |
| OPT-087 | P2 | a4-attention | `cuda/kernels_inkling.cu:1004` | attn_merge_sink_gate_kernel is 24 CTAs (0.67 CTA/SM) and runs 48x per token | feat/attn-splits |
| OPT-088 | P2 | a4-attention | `cuda/kernels_inkling.cu:2573` | PDL is inert across the attention chain: bulk/tail kernels are not PDL-launched | done 34e0678 (PDL pair ported) |
| OPT-089 | P2 | a4-attention | `src/main.zig:206` | PP2 lacks --kv-host; the reverse layout puts 6.38 GiB of global KV on the constrained card | feat/attn-splits |
| OPT-090 | P2 | a4-attention | `PP2-1M.md:13` | PP2-1M.md documents the 12/12 VRAM budget, not the reverse layout main now defaults to | feat/attn-splits |
| OPT-091 | P2 | a4-attention | `src/pp2_engine.zig:653` | Only GPU0's 36-visit middle segment is CUDA-graph captured; GPU1's two shells relaunch ~120 kernels/token eage | feat/attn-splits |
| OPT-092 | P2 | a5-moe | `cuda/kernels_gemv.cu:1533` | Single-wave down kernel: 288 threads, MOE_DOWN_PAR=1, ybuf shrunk below 25 KB | feat/moe-batch-efficiency |
| OPT-093 | P2 | a5-moe | `cuda/kernels_common.cuh:56` | Streaming weight loads lost the CUDA 13.4 L2::evict_first policy | feat/moe-batch-efficiency |
| OPT-094 | P2 | a5-moe | `cuda/kernels_prefill.cu:593` | Prefill MoE lacks the Blackwell block-scaled MMA path (upstream measured 2.47x) | feat/moe-batch-efficiency |
| OPT-095 | P2 | a6-pdl-graphs | `cuda/kernels_inkling.cu:2754` | Message controller is the only non-PDL kernel inside the repeated loop, killing 4 boundaries on 24 of 48 visit | feat/attn-splits |
| OPT-096 | P2 | a6-pdl-graphs | `src/pp2_engine.zig:653` | PP2 graphs only GPU0's middle segment: 36 of 48 visits captured, and only one graph slot exists per device | feat/attn-splits |
| OPT-097 | P2 | a6-pdl-graphs | `src/pp2_engine.zig:653` | PDL launch-latency saving and CUDA-graph launch-latency saving are the same budget; measured +0.19% is the exp | feat/attn-splits |
| OPT-098 | P2 | a7-fusion | `src/pp2_engine.zig:653` | Capture segments 0-6 and 42-48 in CUDA graphs (138 eager launches/token) | (wave 3) |
| OPT-099 | P2 | a7-fusion | `src/engine.zig:2217` | Stop writing f32 attn_in and f32 mlp_normed on non-prior NVFP4 visits (442 KB/token, free) | (wave 3) |
| OPT-100 | P2 | a7-fusion | `cuda/kernels_inkling.cu:2405` | No way to obtain the FP32 pre-norm mix (vLLM parity mode) — add an explicit store | (wave 3) |
| OPT-101 | P2 | a7-fusion | `src/engine.zig:2514` | MoE up->down round trip is 1.77 MB/token; fusing it costs 144 CTAs -> 8, do not do it first | (wave 3) |
| OPT-102 | P2 | a8-bench | `PLAN.md:74` | No needle/recall corpus or expected answers are checked in, so retrieval claims cannot be reproduced | feat/quality-harness |
| OPT-103 | P2 | a8-bench | `nvidia-smi:1` | Clocks are unlocked and persistence mode is off, so identical commands can differ run to run | feat/quality-harness |
| OPT-104 | P2 | a8-bench | `tools/pp2_parity.sh:7` | The parity oracle is a 16 GiB-incompatible single-GPU binary, so 1M parity has no definition | feat/quality-harness |
| OPT-105 | P2 | a8-bench | `src/main.zig:402` | tok_s excludes the first generated token, so it disagrees with any end-to-end throughput a reader computes | feat/quality-harness |
| OPT-106 | P3 | a2-geometry | `cuda/kernels_prefill.cu:1397` | p_flash_attn '1 wave' comments are 128-CTA claims, not 170-SM claims | feat/geometry-runtime |
| OPT-107 | P3 | a2-geometry | `cuda/kernels_inkling.cu:2559` | attn_prep_store and the mega sconv/prep kernels cap at 64 CTAs at B=1 | feat/geometry-runtime |
| OPT-108 | P3 | a4-attention | `cuda/kernels_common.cuh:540` | Runtime modulo in the innermost KV slot calculation | feat/attn-splits |
| OPT-109 | P3 | a4-attention | `cuda/kernels_common.cuh:16` | No L2 evict_first policy hints on KV/scale loads (CUDA 13.1 note is stale for iron's 13.4) | done 4b3a3ed (marker accepts layout=) |
| OPT-110 | P3 | a4-attention | `cuda/kernels_common.cuh:308` | Stale SPLIT_MD_ELEMS comment says KV_TOTAL_SPLITS=65 while the real value is 81 | feat/attn-splits |
| OPT-111 | P3 | a4-attention | `cuda/kernels_inkling.cu:1061` | Dead inline attention fallback duplicates the merge math with a different split stride | feat/attn-splits |
| OPT-112 | P3 | a5-moe | `cuda/kernels_inkling.cu:2652` | Router costs two launches per visit; the select kernel runs on one warp | feat/moe-batch-efficiency |
| OPT-113 | P3 | a5-moe | `cuda/kernels_prefill.cu:821` | Prefill MoE grid is 4608 CTAs at 8 warps/SM (1 CTA/SM, 128 waves) | feat/moe-batch-efficiency |
| OPT-114 | P3 | a6-pdl-graphs | `cuda/cuda_abi.cu:807` | Conditional-node graph support (cudaGraphCondTypeSwitch) is built but unreachable on the PP2 path | feat/attn-splits |
| OPT-115 | P3 | a6-pdl-graphs | `src/pp2.zig:92` | Boundary peer transfers are negligible (152 KB/token), so 'transfers dominate' is not the reason graphs fail | feat/attn-splits |
| OPT-116 | P3 | a6-pdl-graphs | `cuda/cuda_abi.cu:470` | Graph capture mode is Global, which forbids any other stream work during capture on the multi-stream PP2 engin | feat/attn-splits |
| OPT-117 | P3 | a7-fusion | `src/engine.zig:2444` | attn_gated_h -> w_o boundary needs a 24-CTA cluster; upstream left it unfused | (wave 3) |
| OPT-118 | P3 | a7-fusion | `cuda/kernels_inkling.cu:505` | Four decode-path kernels are dead code (static_sconv, dynamic_sconv, attn_prep_store, depth_attn) | (wave 3) |
| OPT-119 | P3 | a7-fusion | `src/engine.zig:2036` | Env-gated debug hashes would break graph capture if ever enabled on the live unit | (wave 3) |
| OPT-120 | P4 | a5-moe | `cuda/kernels_prefill.cu:492` | Prefill expert dispatch uses atomicAdd cursors: reproducible values, irreproducible row order | feat/moe-batch-efficiency |
| OPT-121 | P4 | a5-moe | `cuda/kernels_common.cuh:56` | No thread-block-cluster primitives, so upstream's cluster router/controller cannot be ported as-is | feat/moe-batch-efficiency |
| OPT-122 | P4 | a5-moe | `cuda/kernels_gemv.cu:1364` | MXFP8 expert path (FMT=1) is compiled but unreachable; it is also not the old 8x uint2 variant | feat/moe-batch-efficiency |
| OPT-123 | P5 | a5-moe | `cuda/kernels_gemv.cu:1472` | At B=1 the TC MoE wastes 7 of 8 mma n-columns and reads only 20.7 KB per CTA | feat/moe-batch-efficiency |
| OPT-124 | P5 | a5-moe | `src/pp2.zig:54` | Pipeline layout is not an MoE lever: 12/12 vs 6/12/6-reverse differs by 1.2% measured | feat/moe-batch-efficiency |
