/* libamdhip64 shim that lets Blender Cycles accept pre-RDNA AMD GPUs (gfx803 Polaris).
 *
 * Cycles (intern/cycles/device/hip/util.h) only enumerates devices whose compute capability major is >= 10 (RDNA).
 * On Linux it then compiles its kernels at runtime with hipcc for the device's gcnArchName (here gfx803), so lifting
 * that one check is all the official Blender binary needs. hipew dlopen()s "libamdhip64.so" first, so this shim is
 * built under that file name (with its own soname) and placed first on LD_LIBRARY_PATH; it links the real
 * libamdhip64.so.6, so every other symbol hipew looks up through the shim's handle resolves to the real runtime.
 * Only hipDeviceGetAttribute(ComputeCapabilityMajor) is changed: the real value is reported as
 * HIPSHIM_REPORT_MAJOR (default 10) when it is lower. The real arch string is untouched, so kernels are still
 * compiled for the real ISA.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

#include <hip/hip_runtime_api.h>

typedef hipError_t (*attr_fn)(int *, hipDeviceAttribute_t, int);

hipError_t hipDeviceGetAttribute(int *value, hipDeviceAttribute_t attr, int device)
{
  static attr_fn real = NULL;
  if (!real) {
    real = (attr_fn)dlsym(RTLD_NEXT, "hipDeviceGetAttribute");
    if (!real) {
      fprintf(stderr, "hipshim: real hipDeviceGetAttribute not found\n");
      return hipErrorNotInitialized;
    }
  }
  hipError_t e = real(value, attr, device);
  if (e == hipSuccess && attr == hipDeviceAttributeComputeCapabilityMajor) {
    const char *s = getenv("HIPSHIM_REPORT_MAJOR");
    const int major = s ? atoi(s) : 10;
    if (*value < major) {
      static int logged = 0;
      if (!logged++) {
        fprintf(stderr, "hipshim: device %d compute capability major %d reported as %d\n", device, *value, major);
      }
      *value = major;
    }
  }
  return e;
}

/* ROCm 6.4's hipModuleOccupancyMaxPotentialBlockSize ignores the kernel's __launch_bounds__ (max flat work-group
 * size) and suggests 1024 threads; Cycles launches with that and the runtime then rejects the launch ("Launch params
 * (1024) are larger than launch bounds (512)"). Clamp the suggestion to the kernel's real maximum so kernels can be
 * built with smaller blocks (more VGPRs per thread, see scripts/tune_kernels.py). */
typedef hipError_t (*occ_fn)(int *, int *, hipFunction_t, size_t, int);
typedef hipError_t (*fattr_fn)(int *, hipFunction_attribute, hipFunction_t);

hipError_t hipModuleOccupancyMaxPotentialBlockSize(int *gridSize, int *blockSize, hipFunction_t f,
                                                   size_t dynSharedMemPerBlk, int blockSizeLimit)
{
  static occ_fn real = NULL;
  static fattr_fn attr = NULL;
  if (!real) {
    real = (occ_fn)dlsym(RTLD_NEXT, "hipModuleOccupancyMaxPotentialBlockSize");
    attr = (fattr_fn)dlsym(RTLD_NEXT, "hipFuncGetAttribute");
    if (!real) {
      return hipErrorNotInitialized;
    }
  }
  hipError_t e = real(gridSize, blockSize, f, dynSharedMemPerBlk, blockSizeLimit);
  int max_threads = 0;
  if (e == hipSuccess && attr && attr(&max_threads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f) == hipSuccess &&
      max_threads > 0 && *blockSize > max_threads)
  {
    *gridSize = (int)((long long)*gridSize * *blockSize / max_threads);
    *blockSize = max_threads;
  }
  return e;
}
