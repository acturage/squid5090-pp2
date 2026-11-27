// MoE up/down parity gate — verifies the compacted (list-chunked) up-projection
// grid against the token-at-a-time path, bit for bit, without a reference binary.
//
// COMPILE (allowed on iron while the GPUs are held; nvcc is CPU work):
//   /opt/cuda/bin/nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17
//       -I cuda tools/moe_parity.cu -o /tmp/moe_parity
//   (note: -arch=sm_120a silently targets compute_120, where ptxas rejects
//    cvt.f16x2.e2m1x2 — the -gencode form is required.)
// RUN (only when the cards are free — this allocates ~0.6 GB and launches):
//   /tmp/moe_parity
//
// What it proves, all by memcmp of raw bits:
//   1. batch independence / dedupe safety: at B=MAX_VERIFY_B (8) the batch
//      out_down must equal, bit for bit, the concatenation of 8 single-token
//      (B=1) runs of the same token with the same routing. The batch path takes
//      the deduped expert list (U <= 64 unique entries, shared weight reads);
//      the B=1 path takes the trivial u==slot list. Equal bits means the
//      dedupe/scatter mapping did not move any value.
//   2. up-projection scatter: every out_act_h[(token,slot)] row at B rows must
//      equal the same row from that token's B=1 run.
//   3. rerun determinism: two identical B=8 launches agree bit for bit.
//
// The routing fixture is deliberately overlap-heavy (a 20-expert pool, so many
// tokens share experts) and is identical for both paths.

#include "kernels_gemv.cu"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace squid;

namespace {

uint32_t g_seed = 0x12345678u;
uint32_t next_u32() {                       // xorshift32, deterministic fixture
    g_seed ^= g_seed << 13; g_seed ^= g_seed >> 17; g_seed ^= g_seed << 5;
    return g_seed;
}

// e4m3 bytes kept in [0x30,0x3f] so no NaN/Inf scale can appear; e2m1 nibbles
// have no NaN encoding at all, so arbitrary weight bytes are safe.
uint8_t safe_scale() { return uint8_t(0x30u + (next_u32() & 0x0fu)); }

struct Buf {
    void* p = nullptr;
    size_t n = 0;
    void alloc(size_t bytes) {
        n = bytes;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            printf("FATAL cudaMalloc(%zu)\n", bytes);
            exit(2);
        }
    }
    ~Buf() { if (p) cudaFree(p); }
};

// Fill an ExpertBank for NVFP4: data [E, rows, cols/2], scales [E, rows, cols/16].
void make_bank(ExpertBank& eb, int rows, int cols, std::vector<uint8_t>& d,
               std::vector<uint8_t>& s, std::vector<float>& gs) {
    const size_t cb = size_t(rows) * (cols / 2), sb = size_t(rows) * (cols / 16);
    d.resize(size_t(NUM_EXPERTS) * cb);
    s.resize(size_t(NUM_EXPERTS) * sb);
    gs.resize(NUM_EXPERTS);
    for (auto& b : d) b = uint8_t(next_u32());
    for (auto& b : s) b = safe_scale();
    for (auto& f : gs) f = 0.5f + 0.5f * float(next_u32() & 0xff) / 255.0f;
    eb.is_nvfp4 = true; eb.n_experts = NUM_EXPERTS; eb.rows = rows; eb.cols = cols;
}

int fails = 0;
void expect_eq(const char* what, const void* a, const void* b, size_t bytes, int ctx) {
    if (memcmp(a, b, bytes) == 0) return;
    const uint8_t* pa = static_cast<const uint8_t*>(a);
    const uint8_t* pb = static_cast<const uint8_t*>(b);
    size_t first = 0, nmis = 0;
    for (size_t k = 0; k < bytes; ++k) {
        if (pa[k] != pb[k]) { if (!nmis) first = k; ++nmis; }
    }
    printf("  FAIL %s ctx=%d bytes=%zu bytes_mismatched=%zu first_byte=%zu (+%zu)\n",
           what, ctx, bytes, nmis, first, first % 4);
    ++fails;
}

} // namespace

int main() {
    printf("moe_parity: HIDDEN=%d INTERMEDIATE=%d TOP_K=%d NUM_EXPERTS=%d\n",
           HIDDEN, INTERMEDIATE, TOP_K, NUM_EXPERTS);
    ExpertBank w13, w2;
    std::vector<uint8_t> d13, s13, d2, s2;
    std::vector<float> g13, g2;
    make_bank(w13, 2 * INTERMEDIATE, HIDDEN, d13, s13, g13);
    make_bank(w2, HIDDEN, INTERMEDIATE, d2, s2, g2);

    Buf bw13, bs13, bg13, bw2, bs2, bg2;
    bw13.alloc(d13.size()); bs13.alloc(s13.size()); bg13.alloc(g13.size() * 4);
    bw2.alloc(d2.size());  bs2.alloc(s2.size());  bg2.alloc(g2.size() * 4);
    cudaMemcpy(bw13.p, d13.data(), d13.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(bs13.p, s13.data(), s13.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(bg13.p, g13.data(), g13.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(bw2.p, d2.data(), d2.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(bs2.p, s2.data(), s2.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(bg2.p, g2.data(), g2.size() * 4, cudaMemcpyHostToDevice);
    w13.data = static_cast<uint8_t*>(bw13.p); w13.scales = static_cast<uint8_t*>(bs13.p);
    w13.expert_scale = static_cast<float*>(bg13.p);
    w2.data = static_cast<uint8_t*>(bw2.p);   w2.scales = static_cast<uint8_t*>(bs2.p);
    w2.expert_scale = static_cast<float*>(bg2.p);

    // Routing fixture: 20-expert pool => heavy cross-token overlap, 8 distinct
    // experts per token (top-k can never repeat one for a token).
    const int pool[20] = {3, 5, 7, 11, 19, 23, 42, 64, 77, 88,
                          99, 101, 120, 127, 15, 31, 63, 95, 111, 13};
    int32_t ids[MAX_VERIFY_B][TOP_K];
    float   wts[MAX_VERIFY_B][TOP_K];
    for (int t = 0; t < MAX_VERIFY_B; ++t) {
        for (int k = 0; k < TOP_K; ++k) {
            ids[t][k] = pool[(3 * t + k) % 20];
            wts[t][k] = 0.25f + 0.125f * float((t * TOP_K + k) % 7);
        }
    }
    int uniq = 0;
    {
        bool seen[NUM_EXPERTS] = {false};
        for (int t = 0; t < MAX_VERIFY_B; ++t)
            for (int k = 0; k < TOP_K; ++k) if (!seen[ids[t][k]]) { seen[ids[t][k]] = true; ++uniq; }
    }
    printf("fixture: B=%d slots=%d unique_experts=%d\n", MAX_VERIFY_B, MAX_VERIFY_B * TOP_K, uniq);

    // Activations: one [HIDDEN] FP16 row per candidate token.
    std::vector<__half> xh(size_t(MAX_VERIFY_B) * HIDDEN);
    for (auto& v : xh) v = __float2half(0.01f * float(int(next_u32() & 0x1ff) - 256) / 128.0f);
    Buf bx; bx.alloc(xh.size() * 2);
    cudaMemcpy(bx.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);

    Buf bids; bids.alloc(sizeof(ids)); cudaMemcpy(bids.p, ids, sizeof(ids), cudaMemcpyHostToDevice);
    Buf bwts; bwts.alloc(sizeof(wts)); cudaMemcpy(bwts.p, wts, sizeof(wts), cudaMemcpyHostToDevice);

    const size_t nact = size_t(MAX_VERIFY_B) * TOP_K * INTERMEDIATE;
    const size_t ndn  = size_t(MAX_VERIFY_B) * HIDDEN;
    std::vector<__half> h_act_b(nact), h_act_1(TOP_K * INTERMEDIATE);
    std::vector<float>  h_dn_b(ndn),  h_dn_1(HIDDEN), h_dn_b2(ndn);
    Buf bact, bact1, bdn, bdn1, bdn2;
    bact.alloc(nact * 2); bact1.alloc(TOP_K * INTERMEDIATE * 2);
    bdn.alloc(ndn * 4);   bdn1.alloc(HIDDEN * 4);   bdn2.alloc(ndn * 4);

    const __half* dx = static_cast<const __half*>(bx.p);
    const int32_t* dids = static_cast<const int32_t*>(bids.p);
    const float* dwts = static_cast<const float*>(bwts.p);
    cudaStream_t s = nullptr;

    // ---- B = MAX_VERIFY_B, run twice (determinism) ----
    launch_moe_gate_up_h(w13, dx, dids, static_cast<__half*>(bact.p), MAX_VERIFY_B, s);
    launch_moe_down_h(w2, static_cast<const __half*>(bact.p), dids, dwts,
                      static_cast<float*>(bdn.p), MAX_VERIFY_B, s, true);
    launch_moe_gate_up_h(w13, dx, dids, static_cast<__half*>(bact.p), MAX_VERIFY_B, s);
    launch_moe_down_h(w2, static_cast<const __half*>(bact.p), dids, dwts,
                      static_cast<float*>(bdn2.p), MAX_VERIFY_B, s, true);
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("FATAL kernel error: %s\n", cudaGetErrorString(cudaGetLastError())); return 2; }
    cudaMemcpy(h_act_b.data(), bact.p, nact * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dn_b.data(), bdn.p, ndn * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dn_b2.data(), bdn2.p, ndn * 4, cudaMemcpyDeviceToHost);
    expect_eq("rerun determinism (B=8 out_down)", h_dn_b.data(), h_dn_b2.data(), ndn * 4, MAX_VERIFY_B);

    // ---- per-token B = 1 reference ----
    for (int t = 0; t < MAX_VERIFY_B; ++t) {
        const int M = 1;
        launch_moe_gate_up_h(w13, dx + size_t(t) * HIDDEN, dids + t * TOP_K,
                             static_cast<__half*>(bact1.p), M, s);
        launch_moe_down_h(w2, static_cast<const __half*>(bact1.p), dids + t * TOP_K,
                          dwts + t * TOP_K, static_cast<float*>(bdn1.p), M, s, true);
        if (cudaDeviceSynchronize() != cudaSuccess) { printf("FATAL kernel error (t=%d): %s\n", t, cudaGetErrorString(cudaGetLastError())); return 2; }
        cudaMemcpy(h_act_1.data(), bact1.p, TOP_K * INTERMEDIATE * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dn_1.data(), bdn1.p, HIDDEN * 4, cudaMemcpyDeviceToHost);

        // down: this token's HIDDEN floats, batch vs single-token
        expect_eq("down B=8 vs B=1", h_dn_b.data() + size_t(t) * HIDDEN, h_dn_1.data(), HIDDEN * 4, t);
        // up: every (token,slot) row of the batch scatter
        for (int k = 0; k < TOP_K; ++k) {
            const size_t off_b = (size_t(t) * TOP_K + k) * INTERMEDIATE;
            const size_t off_1 = size_t(k) * INTERMEDIATE;
            expect_eq("up B=8 vs B=1", h_act_b.data() + off_b, h_act_1.data() + off_1,
                      INTERMEDIATE * 2, t * TOP_K + k);
        }
    }

    const int ctas = (2 * INTERMEDIATE / 16) * TOP_K;
    printf("up grid = (%d, %d) = %d CTAs (old geometry at B=%d was %d)\n",
           2 * INTERMEDIATE / 16, TOP_K, ctas, MAX_VERIFY_B, ctas * MAX_VERIFY_B);
    if (fails) { printf("RESULT: FAIL (%d)\n", fails); return 1; }
    printf("RESULT: PASS\n");
    return 0;
}
