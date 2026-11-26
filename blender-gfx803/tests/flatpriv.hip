// gfx803 has no private-aperture registers: turning a private (scratch) pointer into a generic/flat pointer needs the
// aperture from the queue descriptor. Cycles passes ccl_private structs (ShaderData, closures) through generic
// pointers, so test exactly that: a noinline function writes through a generic pointer into a private array.
// Build: hipcc --offload-arch=gfx803 -O2 flatpriv.hip -o flatpriv [-mcode-object-version=4|5]
#include <hip/hip_runtime.h>
#include <cstdio>

__device__ __noinline__ void fill(int *p, int n, int v)
{
  for (int i = 0; i < n; i++) p[i] = v + i;
}

__device__ __noinline__ int sum(const int *p, int n)
{
  int s = 0;
  for (int i = 0; i < n; i++) s += p[i];
  return s;
}

__global__ void k(int *out, int n)
{
  int buf[64];
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  int m = 16 + (t & 31);
  fill(buf, m, t);
  out[t] = sum(buf, m);
}

int main()
{
  const int threads = 4096;
  int *d;
  hipMalloc(&d, threads * sizeof(int));
  k<<<threads / 256, 256>>>(d, threads);
  hipError_t e = hipDeviceSynchronize();
  int h[threads];
  hipMemcpy(h, d, sizeof(h), hipMemcpyDeviceToHost);
  int bad = 0;
  for (int t = 0; t < threads; t++) {
    int m = 16 + (t & 31);
    bad += h[t] != m * t + m * (m - 1) / 2;
  }
  std::printf("flat->private: %s, bad=%d\n", hipGetErrorString(e), bad);
  return 0;
}
