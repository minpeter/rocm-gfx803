// soabench: Cycles-like SoA path-state copy over many separately allocated buffers (README "Root-Cause Analysis: Why
// the 10.1 Runtime Was Slower"). With ROCm 10.1 from Schaka/rocm-gfx803 (fragment allocator off) 1 MB buffers read 2x slower than on 6.4.4.
// Build: hipcc -DDEVICE --genco --offload-arch=gfx803 -mcode-object-version=4 -O3 tests/soabench.hip -o soa.co
//        hipcc -O2 tests/soabench.hip -o tests/soabench && tests/soabench soa.co   (HOLD=<s> pauses after allocating)
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unistd.h>

#ifdef DEVICE
extern "C" __global__ void __launch_bounds__(1024) soacopy(float *const *src, float *const *dst, int nb, int n, int stride) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int j = (int)(((long long)i * stride) % n);  // permuted read index (compaction gathers)
  for (int b = 0; b < nb; b++) dst[b][i] = src[b][j];
}
#else
#define CK(x) do { hipError_t e = (x); if (e) { printf("%s: %s\n", #x, hipGetErrorString(e)); exit(1); } } while (0)
int main(int argc, char **argv) {
  hipModule_t m; hipFunction_t f;
  CK(hipModuleLoad(&m, argv[1])); CK(hipModuleGetFunction(&f, m, "soacopy"));
  for (size_t sz : {(size_t)1 << 20, (size_t)4 << 20, (size_t)16 << 20}) {
    int nb = (int)(((size_t)512 << 20) / sz); if (nb > 128) nb = 128;
    int n = (int)(sz / 4);
    std::vector<float *> hs(nb), hd(nb);
    for (int b = 0; b < nb; b++) { CK(hipMalloc(&hs[b], sz)); CK(hipMalloc(&hd[b], sz)); CK(hipMemset(hs[b], 0, sz)); }
    if (sz == ((size_t)1 << 20)) {
      auto al = [](void *p) { unsigned long long v = (unsigned long long)p; int k = 0; while (k < 40 && !(v & (1ull << k))) k++; return k; };
      printf("1MB ptrs:"); for (int b = 0; b < 6; b++) printf(" %p(a%d)", (void *)hs[b], al(hs[b])); printf("\n");
      if (getenv("HOLD")) { printf("HOLD %d\n", getpid()); fflush(stdout); sleep(atoi(getenv("HOLD"))); }
    }
    float **ds, **dd; CK(hipMalloc(&ds, nb * 8)); CK(hipMalloc(&dd, nb * 8));
    CK(hipMemcpy(ds, hs.data(), nb * 8, hipMemcpyHostToDevice)); CK(hipMemcpy(dd, hd.data(), nb * 8, hipMemcpyHostToDevice));
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    for (int stride : {1, 7919}) {
      void *a[] = {&ds, &dd, &nb, &n, &stride};
      CK(hipModuleLaunchKernel(f, (n + 1023) / 1024, 1, 1, 1024, 1, 1, 0, 0, a, 0));
      hipEventRecord(e0);
      for (int r = 0; r < 10; r++) CK(hipModuleLaunchKernel(f, (n + 1023) / 1024, 1, 1, 1024, 1, 1, 0, 0, a, 0));
      hipEventRecord(e1); hipEventSynchronize(e1); float ms; hipEventElapsedTime(&ms, e0, e1);
      printf("buf %5zu KB x %3d  stride %4d  %.1f GB/s\n", sz >> 10, nb, stride, 10.0 * 2 * nb * (double)sz / ms / 1e6);
    }
    for (int b = 0; b < nb; b++) { hipFree(hs[b]); hipFree(hd[b]); }
    hipFree(ds); hipFree(dd);
  }
}
#endif
