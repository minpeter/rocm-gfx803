// membench: time one code object on two HIP runtimes (used to compare ROCm 6.4.4 and 10.1, README "Root-Cause
// Analysis: Why the 10.1 Runtime Was Slower"). Kernels: stream copy, 8 KB-per-lane scratch, code-object global reads, random reads over 256 KB-64 MB,
// float/int atomics. Prints allocation alignment; HOLD=<s> pauses after allocating (inspect amdgpu_vm_info).
// Build: hipcc -DDEVICE --genco --offload-arch=gfx803 -mcode-object-version=4 -O3 tests/membench.hip -o mb.co
//        hipcc -O2 tests/membench.hip -o tests/membench && tests/membench mb.co
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unistd.h>

#ifdef DEVICE
extern "C" __global__ void __launch_bounds__(1024) atomf(float *buf, int iters) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  for (int k = 0; k < iters; k++) atomicAdd(&buf[(t * 7 + k * 131) & ((1 << 22) - 1)], 1.0f);
}
extern "C" __global__ void __launch_bounds__(1024) atomi(unsigned *ctr, int iters) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  for (int k = 0; k < iters; k++) atomicAdd(&ctr[(t + k) & 63], 1u);
}
extern "C" __global__ void __launch_bounds__(1024) randr(const float *buf, unsigned mask, float *out, int iters) {
  unsigned t = blockIdx.x * blockDim.x + threadIdx.x, x = t * 2654435761u; float acc = 0;
  for (int k = 0; k < iters; k++) { x = x * 1664525u + 1013904223u; acc += buf[(x >> 8) & mask]; }
  out[t] = acc;
}
struct P { float v[4096]; };
extern "C" __device__ P gparams;
P gparams;
extern "C" __global__ void __launch_bounds__(1024) globk(float *out, int iters) {
  int t = blockIdx.x * blockDim.x + threadIdx.x; float acc = 0;
  for (int k = 0; k < iters; k++) acc += gparams.v[(t * 13 + k * 97) & 4095];
  out[t] = acc;
}
extern "C" __global__ void __launch_bounds__(1024) copyk(const float4 *__restrict__ a, float4 *__restrict__ b, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) b[i] = a[i];
}
extern "C" __global__ void __launch_bounds__(1024) scratchk(const int *__restrict__ idx, float *out, int iters) {
  volatile float priv[2048];  // 8 KB per lane in scratch
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = 0; i < 2048; i += 16) priv[i] = t + i;
  float acc = 0;
  for (int k = 0; k < iters; k++) {
    int j = idx[(t + k) & 4095] & 2047;
    acc += priv[j];
    priv[(j * 7) & 2047] = acc;
  }
  out[t] = acc;
}
#else
#define CK(x) do { hipError_t e = (x); if (e) { printf("%s: %s\n", #x, hipGetErrorString(e)); exit(1); } } while (0)
int main(int argc, char **argv) {
  hipModule_t m; hipFunction_t fc, fs;
  CK(hipModuleLoad(&m, argv[1]));
  CK(hipModuleGetFunction(&fc, m, "copyk"));
  CK(hipModuleGetFunction(&fs, m, "scratchk"));
  hipFunction_t fa, fi; CK(hipModuleGetFunction(&fa, m, "atomf")); CK(hipModuleGetFunction(&fi, m, "atomi"));
  float *abuf; CK(hipMalloc(&abuf, (1 << 22) * 4)); unsigned *ctr; CK(hipMalloc(&ctr, 256));
  hipFunction_t fr; CK(hipModuleGetFunction(&fr, m, "randr"));
  hipFunction_t fg; CK(hipModuleGetFunction(&fg, m, "globk"));
  hipDeviceptr_t gp; size_t gsz; CK(hipModuleGetGlobal(&gp, &gsz, m, "gparams"));
  hipPointerAttribute_t pa; CK(hipPointerGetAttributes(&pa, (void *)gp));
  printf("gparams %p size %zu memoryType %d (1 host, 2 device)  isManaged %d\n", (void *)gp, gsz, (int)pa.type, pa.isManaged);
  size_t n = (1ull << 30) / 16;
  float4 *a, *b; CK(hipMalloc(&a, n * 16)); CK(hipMalloc(&b, n * 16));
  CK(hipMemset(a, 1, n * 16));
  {
    void *p8; CK(hipMalloc(&p8, 8u << 20)); void *p64; CK(hipMalloc(&p64, 64u << 20));
    auto al = [](void *p) { unsigned long long v = (unsigned long long)p; int k = 0; while (k < 40 && !(v & (1ull << k))) k++; return k; };
    if (getenv("HOLD")) { printf("HOLD %d\n", getpid()); fflush(stdout); sleep(atoi(getenv("HOLD"))); }
    printf("align log2: a(1G)=%d b(1G)=%d 8M=%d 64M=%d  a=%p\n", al(a), al(b), al(p8), al(p64), (void *)a);
  }
  int *idx; float *out; int threads = 36 * 1024 * 8;
  std::vector<int> h(4096); for (int i = 0; i < 4096; i++) h[i] = rand();
  CK(hipMalloc(&idx, 4096 * 4)); CK(hipMemcpy(idx, h.data(), 4096 * 4, hipMemcpyHostToDevice));
  CK(hipMalloc(&out, threads * 4));
  hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
  for (int rep = 0; rep < 3; rep++) {
    void *ac[] = {&a, &b, &n}; float ms;
    hipEventRecord(e0);
    for (int i = 0; i < 10; i++) CK(hipModuleLaunchKernel(fc, 36 * 16, 1, 1, 1024, 1, 1, 0, 0, ac, 0));
    hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1);
    printf("copy    %.1f GB/s\n", 10 * 2.0 * n * 16 / ms / 1e6);
    int iters = 4000; void *as[] = {&idx, &out, &iters};
    hipEventRecord(e0);
    for (int i = 0; i < 5; i++) CK(hipModuleLaunchKernel(fs, threads / 1024, 1, 1, 1024, 1, 1, 0, 0, as, 0));
    hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1);
    printf("scratch %.1f ms/launch\n", ms / 5);
    int gi = 20000; void *ag[] = {&out, &gi};
    hipEventRecord(e0);
    for (int i = 0; i < 5; i++) CK(hipModuleLaunchKernel(fg, threads / 1024, 1, 1, 1024, 1, 1, 0, 0, ag, 0));
    hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1);
    printf("global  %.1f ms/launch\n", ms / 5);
    for (unsigned kb : {256u, 1024u, 4096u, 65536u}) {
      unsigned mask = kb * 256 - 1; int ri = 200; void *ar[] = {&a, &mask, &out, &ri};
      hipEventRecord(e0);
      for (int i = 0; i < 5; i++) CK(hipModuleLaunchKernel(fr, threads / 1024, 1, 1, 1024, 1, 1, 0, 0, ar, 0));
      hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1);
      printf("rand %6u KB %.2f ms/launch\n", kb, ms / 5);
    }
    int ai = 200; void *aa[] = {&abuf, &ai};
    hipEventRecord(e0);
    for (int i = 0; i < 5; i++) CK(hipModuleLaunchKernel(fa, threads / 1024, 1, 1, 1024, 1, 1, 0, 0, aa, 0));
    hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1);
    printf("atomf   %.1f ms/launch\n", ms / 5);
    int ii = 20; void *ai2[] = {&ctr, &ii};
    hipEventRecord(e0);
    for (int i = 0; i < 5; i++) CK(hipModuleLaunchKernel(fi, threads / 1024, 1, 1, 1024, 1, 1, 0, 0, ai2, 0));
    hipEventRecord(e1); hipEventSynchronize(e1); hipEventElapsedTime(&ms, e0, e1);
    printf("atomi   %.1f ms/launch\n", ms / 5);
  }
}
#endif
