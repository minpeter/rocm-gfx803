#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <string.h>
#include <hip/hip_runtime_api.h>

#ifndef ROCM_HIP_LIB
#  define ROCM_HIP_LIB "/opt/rocm-6.4.4/lib/libamdhip64.so.6"
#endif

typedef hipError_t (*pfn_hipDeviceGetAttribute)(int *pi, hipDeviceAttribute_t attr, int deviceId);
typedef hipError_t (*pfn_hipDeviceComputeCapability)(int *major, int *minor, hipDevice_t device);
typedef hipError_t (*pfn_hipGetDevicePropertiesR0600)(hipDeviceProp_t *prop, int deviceId);
typedef hipError_t (*pfn_hipModuleOccupancyMaxPotentialBlockSize)(
    int *gridSize, int *blockSize, hipFunction_t f, size_t dynSharedMemPerBlk, int blockSizeLimit);
typedef hipError_t (*pfn_hipModuleOccupancyMaxActiveBlocksPerMultiprocessor)(
    int *numBlocks, hipFunction_t f, int blockSize, size_t dynSharedMemPerBlk);
typedef hipError_t (*pfn_hipFuncGetAttribute)(int *value, hipFunction_attribute attrib, hipFunction_t hfunc);
typedef hipError_t (*pfn_hipCtxGetDevice)(hipDevice_t *device);

static pthread_once_t init_once = PTHREAD_ONCE_INIT;
static void *real_hip_handle = NULL;
static pfn_hipDeviceGetAttribute real_hipDeviceGetAttribute = NULL;
static pfn_hipDeviceComputeCapability real_hipDeviceComputeCapability = NULL;
static pfn_hipGetDevicePropertiesR0600 real_hipGetDevicePropertiesR0600 = NULL;
static pfn_hipModuleOccupancyMaxPotentialBlockSize real_hipModuleOccupancyMaxPotentialBlockSize = NULL;
static pfn_hipModuleOccupancyMaxActiveBlocksPerMultiprocessor real_hipModuleOccupancyMaxActiveBlocksPerMultiprocessor = NULL;
static pfn_hipFuncGetAttribute real_hipFuncGetAttribute = NULL;
static pfn_hipCtxGetDevice real_hipCtxGetDevice = NULL;

static void init_real_hip(void) {
    real_hip_handle = dlopen(ROCM_HIP_LIB, RTLD_NOW | RTLD_LOCAL);
    if (real_hip_handle) {
        real_hipDeviceGetAttribute = (pfn_hipDeviceGetAttribute)dlsym(real_hip_handle, "hipDeviceGetAttribute");
        real_hipDeviceComputeCapability = (pfn_hipDeviceComputeCapability)dlsym(real_hip_handle, "hipDeviceComputeCapability");
        real_hipGetDevicePropertiesR0600 = (pfn_hipGetDevicePropertiesR0600)dlsym(real_hip_handle, "hipGetDevicePropertiesR0600");
        real_hipModuleOccupancyMaxPotentialBlockSize =
            (pfn_hipModuleOccupancyMaxPotentialBlockSize)dlsym(real_hip_handle, "hipModuleOccupancyMaxPotentialBlockSize");
        real_hipModuleOccupancyMaxActiveBlocksPerMultiprocessor =
            (pfn_hipModuleOccupancyMaxActiveBlocksPerMultiprocessor)dlsym(
                real_hip_handle, "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor");
        real_hipFuncGetAttribute = (pfn_hipFuncGetAttribute)dlsym(real_hip_handle, "hipFuncGetAttribute");
        real_hipCtxGetDevice = (pfn_hipCtxGetDevice)dlsym(real_hip_handle, "hipCtxGetDevice");
    }
}

static int is_gfx803_device(int deviceId) {
    if (!real_hipGetDevicePropertiesR0600) {
        return 0;
    }
    hipDeviceProp_t prop;
    memset(&prop, 0, sizeof(prop));
    if (real_hipGetDevicePropertiesR0600(&prop, deviceId) != hipSuccess) {
        return 0;
    }
    return strncmp(prop.gcnArchName, "gfx803", 6) == 0 &&
           (prop.gcnArchName[6] == '\0' || prop.gcnArchName[6] == ':');
}

hipError_t hipDeviceGetAttribute(int *pi, hipDeviceAttribute_t attr, int deviceId) {
    pthread_once(&init_once, init_real_hip);
    if (!real_hipDeviceGetAttribute) {
        return hipErrorNotInitialized;
    }
    hipError_t err = real_hipDeviceGetAttribute(pi, attr, deviceId);
    if (err == hipSuccess && pi != NULL &&
        attr == hipDeviceAttributeComputeCapabilityMajor &&
        *pi == 8 && is_gfx803_device(deviceId)) {
        /* Report major=10 (keeping minor=0 and real gcnArchName="gfx803") so Blender Cycles
         * accepts gfx803 while keeping HIP-RT (RDNA2+) and GPU OIDN cleanly disabled. */
        *pi = 10;
    }
    return err;
}

hipError_t hipDeviceComputeCapability(int *major, int *minor, hipDevice_t device) {
    pthread_once(&init_once, init_real_hip);
    if (!real_hipDeviceComputeCapability) {
        return hipErrorNotInitialized;
    }
    hipError_t err = real_hipDeviceComputeCapability(major, minor, device);
    if (err == hipSuccess && major != NULL && *major == 8 && is_gfx803_device((int)device)) {
        *major = 10;
    }
    return err;
}

hipError_t hipModuleOccupancyMaxPotentialBlockSize(
    int *gridSize, int *blockSize, hipFunction_t f, size_t dynSharedMemPerBlk, int blockSizeLimit) {
    pthread_once(&init_once, init_real_hip);
    if (!real_hipModuleOccupancyMaxPotentialBlockSize) {
        return hipErrorNotInitialized;
    }

    int max_threads = 0;
    if (real_hipFuncGetAttribute &&
        real_hipFuncGetAttribute(&max_threads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f) == hipSuccess &&
        max_threads > 0) {
        if (blockSizeLimit <= 0 || blockSizeLimit > max_threads) {
            blockSizeLimit = max_threads;
        }
    }

    hipError_t err = real_hipModuleOccupancyMaxPotentialBlockSize(
        gridSize, blockSize, f, dynSharedMemPerBlk, blockSizeLimit);

    /* ROCm 6.4 can still ignore blockSizeLimit on gfx803; clamp and recompute gridSize consistently. */
    if (err == hipSuccess && blockSize != NULL && max_threads > 0 && *blockSize > max_threads) {
        *blockSize = max_threads;
        if (gridSize != NULL && real_hipModuleOccupancyMaxActiveBlocksPerMultiprocessor &&
            real_hipDeviceGetAttribute) {
            int active_blocks = 0;
            if (real_hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
                    &active_blocks, f, *blockSize, dynSharedMemPerBlk) == hipSuccess &&
                active_blocks > 0) {
                hipDevice_t dev = 0;
                int cu_count = 0;
                if (real_hipCtxGetDevice && real_hipCtxGetDevice(&dev) != hipSuccess) {
                    dev = 0;
                }
                if (real_hipDeviceGetAttribute(
                        &cu_count, hipDeviceAttributeMultiprocessorCount, (int)dev) == hipSuccess &&
                    cu_count > 0) {
                    *gridSize = active_blocks * cu_count;
                }
            }
        }
    }
    return err;
}
