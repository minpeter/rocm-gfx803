// Does a kernel with a large private (scratch) array run on gfx803? Cycles' shade_surface needs ~7.9 KB per lane.
// Build: hipcc --offload-arch=gfx803 -O2 scratch.hip -o scratch ; run: ./scratch <bytes_per_lane> <threads>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

template<int N> __global__ void priv(int *out, int seed)
{
  volatile int buf[N / 4];  // volatile: keep it in scratch, not registers
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = 0; i < N / 4; i++) buf[i] = i ^ seed ^ t;
  int s = 0;
  for (int i = 0; i < N / 4; i += 7) s += buf[(i * 31 + t) % (N / 4)];
  out[t] = s;
}

template<int N> int run(int threads)
{
  int *d;
  hipMalloc(&d, threads * sizeof(int));
  priv<N><<<(threads + 255) / 256, 256>>>(d, 1234);
  hipError_t e = hipDeviceSynchronize();
  std::printf("private %6d B/lane x %d threads: %s\n", N, threads, hipGetErrorString(e));
  hipFree(d);
  return e != hipSuccess;
}

int main(int argc, char **argv)
{
  int threads = argc > 1 ? atoi(argv[1]) : 1 << 20;
  run<1024>(threads);
  run<4096>(threads);
  run<8192>(threads);
  run<16384>(threads);
  return 0;
}
