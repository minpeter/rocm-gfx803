// Smoke test for HIP on gfx803: device properties, a kernel launch, device atomics, and a GPU write to host-mapped
// memory (the path that needs PCIe atomics / KFD signals). Build: hipcc --offload-arch=gfx803 smoke.hip -o smoke
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

#define CHECK(x)                                                                                    \
  do {                                                                                              \
    hipError_t e = (x);                                                                             \
    if (e != hipSuccess) {                                                                          \
      std::printf("FAIL %s: %s\n", #x, hipGetErrorString(e));                                       \
      return 1;                                                                                     \
    }                                                                                               \
  } while (0)

__global__ void saxpy(int n, float a, const float *x, float *y, unsigned int *count)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    y[i] = a * x[i] + y[i];
    atomicAdd(count, 1u);
  }
}

__global__ void host_flag(volatile int *flag) { *flag = 42; }

int main()
{
  int n_dev = 0;
  CHECK(hipGetDeviceCount(&n_dev));
  hipDeviceProp_t p;
  CHECK(hipGetDeviceProperties(&p, 0));
  std::printf("devices=%d name=%s arch=%s cc=%d.%d CUs=%d vram=%zu MiB\n", n_dev, p.name, p.gcnArchName, p.major,
              p.minor, p.multiProcessorCount, p.totalGlobalMem >> 20);

  const int n = 1 << 20;
  std::vector<float> x(n, 1.0f), y(n, 2.0f);
  float *dx, *dy;
  unsigned int *dc, hc = 0;
  CHECK(hipMalloc(&dx, n * sizeof(float)));
  CHECK(hipMalloc(&dy, n * sizeof(float)));
  CHECK(hipMalloc(&dc, sizeof(unsigned int)));
  CHECK(hipMemcpy(dx, x.data(), n * sizeof(float), hipMemcpyHostToDevice));
  CHECK(hipMemcpy(dy, y.data(), n * sizeof(float), hipMemcpyHostToDevice));
  CHECK(hipMemset(dc, 0, sizeof(unsigned int)));
  saxpy<<<(n + 255) / 256, 256>>>(n, 3.0f, dx, dy, dc);
  CHECK(hipGetLastError());
  CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(y.data(), dy, n * sizeof(float), hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(&hc, dc, sizeof(unsigned int), hipMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < n; i++) bad += (y[i] != 5.0f);
  std::printf("saxpy bad=%d atomic_count=%u (expect 0 / %d)\n", bad, hc, n);

  int *hflag;
  CHECK(hipHostMalloc(&hflag, sizeof(int), hipHostMallocMapped));
  *hflag = 0;
  int *dflag;
  CHECK(hipHostGetDevicePointer((void **)&dflag, hflag, 0));
  host_flag<<<1, 1>>>(dflag);
  CHECK(hipDeviceSynchronize());
  std::printf("host-mapped write=%d (expect 42)\n", *hflag);
  std::printf((bad == 0 && hc == (unsigned)n && *hflag == 42) ? "SMOKE OK\n" : "SMOKE FAIL\n");
  return 0;
}
