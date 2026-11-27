#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

namespace squid {

// Pinned Inkling-2-Mini text + DSpark MTP geometry constants
constexpr int HIDDEN = 2304;
constexpr int NUM_LAYERS = 24;
constexpr int NUM_VISITS = 48;
constexpr int LOOP_START = 6;
constexpr int LOOP_END = 18;
constexpr int LOOP_PASSES = 3;
constexpr int BLOCK_LAYERS = 6;
constexpr int GATE_RANK = 64;

constexpr int NUM_HEADS = 24;
constexpr int NUM_KV_HEADS = 8;
constexpr int HEAD_DIM = 128;
constexpr int Q_DIM = NUM_HEADS * HEAD_DIM;     // 3072
constexpr int KV_DIM = NUM_KV_HEADS * HEAD_DIM; // 1024
constexpr int GQA_RATIO = NUM_HEADS / NUM_KV_HEADS; // 3

constexpr int D_REL = 16;
constexpr int R_DIM = NUM_HEADS * D_REL;        // 384
constexpr int REL_EXTENT = 1024;
constexpr int SWA_WINDOW = 1024;
constexpr int CONV_TAPS = 4;

constexpr int NUM_EXPERTS = 128;
constexpr int TOP_K = 8;
constexpr int INTERMEDIATE = 1152;
constexpr int VOCAB_PADDED = 201024;
constexpr int VOCAB_UNPADDED = 200058;
constexpr int EOS_TOKEN = 200006;

constexpr float RMS_EPS = 1e-6f;
constexpr float QK_CLIP = 22.627416997969522f;
constexpr float REL_CLIP = 8.0f;
constexpr int LOG_SCALE_FLOOR = 8192;
constexpr float LOG_SCALE_ALPHA = 0.1f;
constexpr float ROUTE_SCALE = 8.0f;
constexpr float GATE_SOFTCAP = 4.0f;
constexpr float UP_SOFTCAP = 25.0f;
constexpr float FINAL_SOFTCAP = 30.0f;
constexpr float INV_SQRT_HEAD_DIM = 0.08838834764831845f; // 1/sqrt(128)
constexpr float INV_SQRT_HIDDEN = 0.020833333333333332f;  // 1/sqrt(2304) = 1/48
constexpr float INV_SQRT_5 = 0.4472135954999579f;         // 1/sqrt(5)
constexpr float INV_SQRT_9 = 0.3333333333333333f;         // 1/sqrt(9)

// DSpark MTP constants
constexpr int MTP_LAYERS = 3;
constexpr int MTP_INTERMEDIATE = 9216;
constexpr int MTP_BLOCK_SIZE = 8; // anchor + 7 drafts
constexpr int MTP_MAX_DRAFTS = 7;
constexpr int MTP_MARKOV_RANK = 256;
constexpr float MTP_ROPE_THETA = 1000000.0f;
constexpr int MTP_TARGET_VISITS[4] = {5, 23, 41, 48};

constexpr bool is_global_layer(int physical_layer) {
    return (physical_layer + 1) % BLOCK_LAYERS == 0; // 5, 11, 17, 23
}

constexpr bool is_nvfp4_expert_layer(int physical_layer) {
    return physical_layer < 20; // 0..19 are NVFP4, 20..23 are MXFP8
}

constexpr bool is_mtp_local_layer(int l) {
    return l == 0 || l == 2;
}

enum class QuantMode {
    Exact, // Official checkpoint: NVFP4 L0-19, MXFP8 L20-23, BF16 dense & LM head
    FP8,   // Official experts + FP8 E4M3 dense attention & LM head
    NVFP4  // Aggressive all-NVFP4: L0-23 experts, dense attention, LM head, DSpark
};

enum class KVFormat {
    BF16 = 0, // 2.000 B/elem (exact parity)
    FP8  = 1, // 1.016 B/elem (E4M3 + per-head FP16 scale -> up to 448K context)
    Q4   = 2  // 0.531 B/elem (signed INT4 [-7..7] + group-64 FP16 scale -> up to 1M context!)
};

// Device-resident sampling config (uploaded via H2D before generate; zero graph rebuild!)
// inv_temp == 0.0f => pure greedy argmax with zero extra memory traffic.
struct SampleConfig {
    float inv_temp;
    float top_p;
    int32_t top_k;
    uint32_t pad;
    uint64_t seed;
};

// ---------------------------------------------------------------------------
// FlashDecoding split-K geometry (attention partial buffer).
//
// The bulk (full/global) attention kernel is launched as dim3(NUM_KV_HEADS, S): 8 KV
// heads x S KV-chunk splits. S was a compile-time 64 inherited from the 170-SM RTX 5090
// (8*64 = 512 CTAs = 3.0 blocks/SM there); on a 36-SM 5060 Ti that is 14.2 CTAs/SM, i.e.
// several waves of a kernel that only needs one. S is therefore a RUNTIME value chosen
// from the queried SM count (choose_kv_split_k), and nothing here may assume it.
// Historical compile-time bulk split count, kept only as the seed value for
// choose_kv_split_k() until the count is derived from the SM count.
constexpr int KV_SPLIT_K = 64;
constexpr int KV_LOCAL_SPLITS = 17; // 17 x 64 = 1088 >= 1024+8 (1 single tile per CTA!)
// Sanity bound on the runtime choice (asserted at init; not a buffer size).
constexpr int KV_SPLIT_K_MAX = 128;

// One split slot of the partial buffer, per (query head, batch row):
//   m = online-softmax max (1 float), d = softmax denominator (1 float),
//   o = unnormalised numerator over HEAD_DIM (128 floats)  -> 2 + HEAD_DIM = 130 floats.
constexpr int SPLIT_SLOT_FLOATS = 2 + HEAD_DIM;

// Partial-buffer size in floats for a bulk split count of `split_k`:
//   rows  = NUM_HEADS * MTP_BLOCK_SIZE (24 query heads x 8 batch rows == MAX_VERIFY_B,
//           the deepest row index the merge walks),
//   slots = split_k (bulk) + KV_LOCAL_SPLITS (local SWA / global tail),
// and the three regions (all m, all d, all o) are each rows*slots floats with o
// carrying the extra HEAD_DIM factor.  Sizing is always derived from this function so
// the Zig arena allocation and the C kernel indexing cannot drift apart.
constexpr size_t split_buf_floats_for(int split_k) {
    return (size_t)NUM_HEADS * MTP_BLOCK_SIZE * (size_t)(split_k + KV_LOCAL_SPLITS) * SPLIT_SLOT_FLOATS;
}

// Implemented in kernels_inkling.cu (needs the bulk kernel's measured blocks/SM).
int choose_kv_split_k(int sm_count);
constexpr int KV_Q4_GROUP = 64;  // 2 groups per 128-dim head
constexpr int KV_Q4_GROUPS_PER_HEAD = HEAD_DIM / KV_Q4_GROUP; // 2
constexpr int KV_Q4_SCALES_PER_TOK = NUM_KV_HEADS * KV_Q4_GROUPS_PER_HEAD; // 16

struct VisitInfo {
    int visit_idx;
    int physical_layer;
    int pass;   // 0 for prelude/coda, 0..2 for loop
    bool is_loop;
    bool is_global;
};

inline void build_visit_schedule(VisitInfo out[NUM_VISITS]) {
    int idx = 0;
    for (int l = 0; l < LOOP_START; ++l) {
        out[idx] = {idx, l, 0, false, is_global_layer(l)};
        idx++;
    }
    for (int p = 0; p < LOOP_PASSES; ++p) {
        for (int l = LOOP_START; l < LOOP_END; ++l) {
            out[idx] = {idx, l, p, true, is_global_layer(l)};
            idx++;
        }
    }
    for (int l = LOOP_END; l < NUM_LAYERS; ++l) {
        out[idx] = {idx, l, 0, false, is_global_layer(l)};
        idx++;
    }
}

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err__ = (call);                                                       \
        if (err__ != cudaSuccess) {                                                       \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,              \
                    cudaGetErrorString(err__));                                           \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

} // namespace squid
