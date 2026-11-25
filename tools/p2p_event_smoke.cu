#include <cuda_runtime.h>
#include <cstdio>

#define CHECK(expr) do { cudaError_t e=(expr); if(e!=cudaSuccess){ std::printf("FAIL %s -> %d %s\n", #expr, (int)e, cudaGetErrorString(e)); return 1; } } while(0)

int main() {
    float *a=nullptr,*b=nullptr;
    cudaStream_t s0=nullptr,s1=nullptr;
    cudaEvent_t ev=nullptr,ev2=nullptr;
    CHECK(cudaSetDevice(0));
    CHECK(cudaStreamCreateWithFlags(&s0,cudaStreamNonBlocking));
    CHECK(cudaMalloc(&a,4));
    CHECK(cudaMemset(a,0x7f,4));
    CHECK(cudaEventCreateWithFlags(&ev,cudaEventDisableTiming));
    CHECK(cudaEventCreateWithFlags(&ev2,cudaEventDisableTiming));
    CHECK(cudaEventRecord(ev,s0));

    CHECK(cudaSetDevice(1));
    CHECK(cudaStreamCreateWithFlags(&s1,cudaStreamNonBlocking));
    CHECK(cudaMalloc(&b,4));
    CHECK(cudaStreamWaitEvent(s1,ev));
    CHECK(cudaEventRecord(ev2,s1));
    CHECK(cudaMemcpyPeerAsync(b,1,a,0,4,s1));
    CHECK(cudaStreamSynchronize(s1));

    float h=0;
    CHECK(cudaMemcpy(&h,b,4,cudaMemcpyDeviceToHost));
    std::printf("PASS cross-device event + peer copy, byte=%f\n",h);
    return 0;
}
