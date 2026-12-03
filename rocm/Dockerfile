# syntax=docker/dockerfile:1.7
# Turnkey ROCm 10.1 + PyTorch 2.14 image for AMD Polaris (gfx803: RX 470/480/570/580/590).
# Layers on top of Schaka/rocm-gfx803 to add:
#   1. Restored r800 addrlib libhsa-runtime64.so (imageSupport=1, maxTex2D=16384)
#   2. gfx803_ops with zero-overhead lazy autoload (fixes torch.topk page-0 VM fault + deform_conv2d + chunked_sdpa)
#   3. Preconfigured gfx803 env vars (SGEMM shim, Linux 7.0 H2D guard, /opt/venv/bin on PATH)
#
# Build from repository root:
#   docker build -f rocm/Dockerfile -t ghcr.io/minpeter/rocm-gfx803:latest .

# Pinned to Schaka ROCm 10.1 PR #13 digest (8a28235d / ROCM_SYSTEMS_REF=7da43026: native Linux 7.0
# h2d-staged-copy, D2H non-zero offset fix; live-verified torch 2.14.0+gitd70fd61, ORT 1.29.0, MIGraphX 2.18.0)
# so future latest-gfx803 moves to ROCm 10.2 cannot silently break the r800 ROCr build. Override via --build-arg BASE_IMAGE=...
ARG BASE_IMAGE=ghcr.io/schaka/rocm-migraphx-ort-torch-builder:rocm10.1-gfx803-pr13@sha256:e4f59cf9d0280700b14530a5ffe9fc541ce3ec049de49bb5ac4ee24e701d08f1
ARG ROCM_SYSTEMS_REF=7da43026e4f2ef7600433c38c820732f7a205d22
ARG FORK_REV=8a28235d7fa75af099e465285d166fa6fa36e137

FROM ${BASE_IMAGE} AS rocr-builder

ARG ROCM_SYSTEMS_REF
ARG FORK_REV

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

COPY rocm/rocr-r800-addrlib.patch /tmp/rocr-r800-addrlib.patch

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake git libdrm-dev libelf-dev libnuma-dev ninja-build pkg-config xxd \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /tmp/rocr-build && cd /tmp/rocr-build \
    && git clone -q --filter=blob:none --no-checkout https://github.com/ROCm/rocm-systems.git src10 \
    && git -C src10 sparse-checkout set --cone projects/rocr-runtime projects/clr \
    && git -C src10 checkout -q "${ROCM_SYSTEMS_REF}" \
    && git clone -q --filter=blob:none --no-checkout https://github.com/ROCm/ROCR-Runtime.git src6 \
    && git -C src6 sparse-checkout set --cone runtime/hsa-runtime/image/addrlib/src/r800 \
    && git -C src6 checkout -q rocm-6.4.4 \
    && git clone -q --filter=blob:none https://github.com/Schaka/rocm-gfx803.git fork \
    && git -C fork checkout -q "${FORK_REV}" \
    && for p in hsa-agent-rejects-legacy-doorbell opencl-gfx8-hardcoded-rejection sdma-doorbell-missing-sfence \
                va-reuse-defer va-reuse-defer-mapping va-reuse-defer-noremap pinned-release-system-scope \
                graph-replay-batch-chunk-deadlock d2h-staged-copy d2h-null-dsthost h2d-staged-copy \
                aql-ring-queue-full-workaround gfx803-tc-invalidate-acquire-mem; do \
         sh "fork/patches/rocm-systems/${p}.sh" /tmp/rocr-build/src10; \
       done \
    && cp -r src6/runtime/hsa-runtime/image/addrlib/src/r800 \
         src10/projects/rocr-runtime/runtime/hsa-runtime/image/addrlib/src/r800 \
    && git -C /tmp/rocr-build/src10 apply --check /tmp/rocr-r800-addrlib.patch \
    && git -C /tmp/rocr-build/src10 apply /tmp/rocr-r800-addrlib.patch \
    && cmake -S src10/projects/rocr-runtime -B /tmp/rocr-build/build -G Ninja \
         -DCMAKE_INSTALL_PREFIX=/opt/rocr-r800 \
         -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_PREFIX_PATH=/opt/rocm \
         -DCMAKE_C_COMPILER=gcc \
         -DCMAKE_CXX_COMPILER=g++ \
    && cmake --build /tmp/rocr-build/build -j"$(nproc)" \
    && cmake --install /tmp/rocr-build/build \
    && rm -rf /tmp/rocr-build /tmp/rocr-r800-addrlib.patch

# Also compile our standalone MIT 4-tier (Tier-0 GEMV + Split-K + Tier-1/2/3) zero-spill v_mac_f32
# unified FP32 SGEMM + FP16 HGEMM shim (up to 4.33 TFLOPS FP16 / 4.00 TFLOPS FP32, 192.5 GB/s GEMV)
COPY rocm/sgemm-shim/gfx803_sgemm_shim.hip /tmp/gfx803_sgemm_shim.hip
RUN /opt/rocm/bin/hipcc -O3 -Wall -Wextra -fPIC -shared --offload-arch=gfx803 \
      -I/opt/rocm/include /tmp/gfx803_sgemm_shim.hip \
      -o /opt/rocr-r800/lib/libgfx803_sgemm_shim.so \
      -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lrocblas -ldl \
    && rm -f /tmp/gfx803_sgemm_shim.hip

# And compile our ABI-independent MIT native HIP Wave64 FlashAttention-2/FlashDecoding,
# Wave64 W4A16 INT4 GEMV, and zero-JIT Wave64 Fused Ops kernels (0 spills, 0 v_fma_f32; loaded via ctypes by gfx803_ops)
COPY torch/gfx803_ops/csrc/flash_attn_gfx803.hip /tmp/flash_attn_gfx803.hip
COPY torch/gfx803_ops/csrc/w4a16_gemv_gfx803.hip /tmp/w4a16_gemv_gfx803.hip
COPY torch/gfx803_ops/csrc/fused_ops_gfx803.hip /tmp/fused_ops_gfx803.hip
RUN /opt/rocm/bin/hipcc -O3 -Wall -Wextra -ffp-contract=off -fPIC -shared --offload-arch=gfx803 \
      -I/opt/rocm/include /tmp/flash_attn_gfx803.hip \
      -o /opt/rocr-r800/lib/libgfx803_flash_attn.so \
      -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
    && /opt/rocm/bin/hipcc -O3 -Wall -Wextra -ffp-contract=off -fPIC -shared --offload-arch=gfx803 \
      -I/opt/rocm/include /tmp/w4a16_gemv_gfx803.hip \
      -o /opt/rocr-r800/lib/libgfx803_w4a16.so \
      -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
    && /opt/rocm/bin/hipcc -O3 -Wall -Wextra -ffp-contract=off -fno-hip-fp32-correctly-rounded-divide-sqrt \
      -fPIC -shared --offload-arch=gfx803 \
      -I/opt/rocm/include /tmp/fused_ops_gfx803.hip \
      -o /opt/rocr-r800/lib/libgfx803_fused_ops.so \
      -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
    && rm -f /tmp/flash_attn_gfx803.hip /tmp/w4a16_gemv_gfx803.hip /tmp/fused_ops_gfx803.hip

FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.source="https://github.com/minpeter/rocm-gfx803" \
      org.opencontainers.image.description="Turnkey ROCm 10.1 (native Linux 7.0 h2d-staged-copy) + PyTorch 2.14 + r800 addrlib (imageSupport=1) + gfx803_ops (crash-free torch.topk) for AMD Polaris (gfx803)" \
      org.opencontainers.image.licenses="MIT"

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

# 1. Install r800-restored libhsa-runtime64.so and all 4 zero-spill v_mac_f32 Polaris HIP libraries
COPY --from=rocr-builder /opt/rocr-r800/lib/libhsa-runtime64.so* /opt/rocr-r800/lib/
COPY --from=rocr-builder /opt/rocr-r800/lib/libgfx803_sgemm_shim.so /opt/rocr-r800/lib/libgfx803_sgemm_shim.so
COPY --from=rocr-builder /opt/rocr-r800/lib/libgfx803_flash_attn.so /opt/rocr-r800/lib/libgfx803_flash_attn.so
COPY --from=rocr-builder /opt/rocr-r800/lib/libgfx803_w4a16.so /opt/rocr-r800/lib/libgfx803_w4a16.so
COPY --from=rocr-builder /opt/rocr-r800/lib/libgfx803_fused_ops.so /opt/rocr-r800/lib/libgfx803_fused_ops.so

# 1b. Pre-bake RX 570 (gfx803_32) MIOpen FindDB (1,449 tuned shapes; symlink gfx803_36 for 36-CU RX 480/580/590)
COPY rocm/miopen-db/gfx803_32.HIP.fdb.txt /tmp/gfx803_32.HIP.fdb.txt
RUN for dbdir in /opt/rocm/share/miopen/db /opt/rocm/core-*/share/miopen/db; do \
      if [ -d "$dbdir" ]; then \
        cp /tmp/gfx803_32.HIP.fdb.txt "$dbdir/gfx803_32.HIP.fdb.txt"; \
        ln -sf gfx803_32.HIP.fdb.txt "$dbdir/gfx803_36.HIP.fdb.txt"; \
      fi; \
    done \
    && rm -f /tmp/gfx803_32.HIP.fdb.txt

# 2. Install gfx803_ops into /opt/venv with a zero-overhead lazy post-import hook
COPY torch/pyproject.toml /tmp/gfx803_ops_src/pyproject.toml
COPY torch/README.md /tmp/gfx803_ops_src/README.md
COPY torch/_gfx803_ops_autoload.py /tmp/gfx803_ops_src/_gfx803_ops_autoload.py
COPY torch/gfx803_ops /tmp/gfx803_ops_src/gfx803_ops
RUN /opt/venv/bin/pip install --no-deps --no-build-isolation /tmp/gfx803_ops_src \
    && SITE_PKG="$(/opt/venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    && printf '%s\n' 'import _gfx803_ops_autoload; _gfx803_ops_autoload.install_hook()' > "${SITE_PKG}/zzz_gfx803_ops.pth" \
    && rm -rf /tmp/gfx803_ops_src

# 3. Bundle the verification helper inside the image
COPY rocm/verify-gfx803.sh /usr/local/bin/verify-gfx803
RUN chmod +x /usr/local/bin/verify-gfx803

ENV PATH="/opt/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    ROCM_PATH="/opt/rocm" \
    HSA_OVERRIDE_GFX_VERSION="8.0.3" \
    ROC_ENABLE_PRE_VEGA="1" \
    TORCH_BLAS_PREFER_HIPBLASLT="0" \
    GPU_PINNED_MIN_XFER_SIZE="4096" \
    GFX803_OPS_AUTOLOAD="1" \
    LD_LIBRARY_PATH="/opt/rocr-r800/lib:/opt/rocm/lib" \
    LD_PRELOAD="/opt/rocr-r800/lib/libgfx803_sgemm_shim.so"

CMD ["/bin/bash"]
