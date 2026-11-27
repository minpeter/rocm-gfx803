# Blender 5.2.2 LTS `gfx803` (Workstation / Ubuntu 26.04.1)

Ubuntu 26.04.1 LTS(`workstation`, 커널 7.0, 시스템 ROCm 7.1 공존 환경)의 **Blender 5.2.2 LTS**에서 **래퍼 스크립트나 `LD_LIBRARY_PATH` 없이** AMD Radeon RX 570(`gfx803`, 8GB VRAM)으로 Cycles HIP 및 EEVEE를 렌더링하기 위한 구성입니다.

기존 `llm-lab` VM 구성(`../README.md`)과 달리, Blender 공식 바이너리의 `DT_RUNPATH: [$ORIGIN/lib]`를 활용해 `$ORIGIN/lib/libamdhip64.so` 심(shim) + 사전 컴파일된 COV4 커널(`kernel_gfx803.fatbin.zst`) + OIDN HIP 플러그인 격리만으로 어떤 진입 경로(`blender`, BlenderMCP, 데스크톱 런처, 서브프로세스)에서 실행해도 자동 동작합니다.

## 파일 구성

| 파일 | 설명 |
|---|---|
| `hip_gfx803_shim.c` | `$ORIGIN/lib/libamdhip64.so` 심 소스. `/opt/rocm-6.4.4` 고정 바인딩, `gfx803` 전용 `major 8 → 10` 보고, `hipModuleOccupancyMaxPotentialBlockSize` `blockSizeLimit` 선행 전달 및 `*gridSize` 일관 재계산 |
| `rebuild_gfx803.sh` | 심 + `kernel_gfx803.fatbin.zst`(`-mcode-object-version=4 -O3`, 256스레드/84 VGPR) 빌드·ELF 회귀 게이트 검증·OIDN ROCm 7.1 플러그인 격리·원자적(`mv -f`) 설치 스크립트 |
| `build_info.txt` | 검증된 Blender 5.2.2 LTS(`d13f752e3b9c`) / ROCm 6.4.4 빌드 메타데이터 및 SHA256 기록 |
| `regression_verify.py` | 32-bit Linear OpenEXR `np.isfinite()` + OIDN 선행 초기화 + `TexCoord`/볼륨/AO/Bevel/SSS/MNEE/Displacement/Hair Motion/Bake 회귀 검증 스크립트 |
| `bench_suite.py` | Cycles HIP vs CPU 및 EEVEE OpenGL vs Vulkan 벤치마크 스크립트 |

> 바이너리 아티팩트(`libamdhip64.so`, `kernel_gfx803.fatbin.zst`)는 레포에 포함하지 않습니다. `rebuild_gfx803.sh`로 3분 내에 재현할 수 있습니다.

## 핵심 해결 사항

1. **LLVM 19 COV5 `gfx803` 페이지-0 폴트 근본 원인 확정 및 해결**
   - ROCm 6.4.4(LLVM 19) 기본 Code Object v5(`amdhsa.version 1.2`)로 `gfx803` 커널을 빌드하면, GCN3에 GFX9+ `src_private_base` 레지스터가 없어 `ccl_device_noinline` 함수(`svm_node_tex_coord`, `volume_estimate_extrema`, `svm_node_closure_bsdf` 등)에서 `implicitarg_ptr` 베이스가 누락되고 아래처럼 0번 페이지를 직접 역참조하는 코드가 생성됩니다:
     ```asm
     s_mov_b64 s[4:5], 0xc0
     s_load_dword s6, s[4:5], 0x0   ; GPU VM fault at page 0
     ```
   - **`-mcode-object-version=4`** (`amdhsa.version 1.1`, ELF ABI v2)로 컴파일하면 HSA `queue_ptr` SGPR(`0x44`)에서 private aperture를 정상 로드하여 `0xc0`/`0xc8` 버그가 **0건**이 됩니다. Blender 원본 소스(`ao.h`, `bevel.h`, `raycast.h` 등)를 수정할 필요가 없습니다.
2. **OIDN 선행 로드 시 시스템 ROCm 7.1 오염 차단**
   - Ubuntu 26.04 시스템에 `libamdhip64.so.7` / `libhsa-runtime64.so.1.18.0`(ROCm 7.1, `gfx803` doorbell 오류로 실패)이 설치되어 있으며, Blender 번들 `libOpenImageDenoise_device_hip.so.2.5.0`이 `libamdhip64.so.7`을 `DT_NEEDED`로 요구합니다.
   - Cycles보다 먼저 OIDN이 초기화되면(예: EEVEE 컴포지터 디노이즈) 시스템 ROCm 7.1 HSA가 프로세스 link-map에 먼저 올라와 Cycles HIP이 CPU로 조용히 폴백합니다.
   - `gfx803`을 어차피 지원하지 않는 `libOpenImageDenoise_device_hip.so*`를 `lib-gfx803/disabled/`로 격리해 초기화 순서와 무관하게 ROCm 7.1 유입을 완전히 차단했습니다.
3. **Polaris(wave64, 4 SIMD/CU) 커널 튜닝**
   - `config.h`만 임시 오버라이드해 `GPU_KERNEL_BLOCK_NUM_THREADS=256`, `GPU_KERNEL_MAX_REGISTERS=84`(3 waves/SIMD)로 컴파일했습니다.
   - `shade_surface` VGPR 스필 `3`개, `shade_volume` VGPR 스필 `56`개, 압축 커널 크기 `961 KiB`.
   - `block_sizes.h`는 원본(1024)을 유지합니다.

## 설치 / 재빌드 방법

Blender 5.2.x를 새로 설치하거나 패치 업데이트한 뒤 한 번 실행하면 됩니다:

```bash
bash blender/workstation-5.2/rebuild_gfx803.sh /home/<USER>/.local/opt/blender-5.2
```

Blender 사용자 설정(`userpref.blend`)에서 Cycles 연산 장치는 **HIP (RX 570 단독, CPU 체크 해제)**, EEVEE 백엔드는 **OpenGL (`radeonsi` ACO)** 를 권장합니다. CLI 헤드리스 강제 지정:

```bash
blender -b scene.blend -E CYCLES -o /path/to/out_#### -f 1 -- --cycles-device HIP
```

## 회귀 검증 및 벤치마크

```bash
# 전체 회귀 테스트 (OIDN 선행 로드, TexCoord, 불균일 볼륨 unbiased/biased, AO/Bevel/SSS, MNEE/Disp/Hair/Motion, Bake)
blender --background --python blender/workstation-5.2/regression_verify.py

# 벤치마크 예시 (960x540 128spp PBR + TexCoord + Glass + SSS)
blender --background --python blender/workstation-5.2/bench_suite.py -- pbr HIP /tmp/pbr_hip.png 128 960 540 false
```

측정 환경: Ubuntu 26.04.1 LTS (커널 `7.0.0-44-generic`), Blender 5.2.2 LTS, ROCm 6.4.4, AMD Ryzen Threadripper PRO 3945WX (12c/24t), AMD Radeon RX 570 8GB (`gfx803`). (백그라운드 배치 렌더 3건 동시 실행 중 측정)

| 시나리오 | CPU (24T) | HIP `gfx803` (COV4 256/84) | 속도비 | CPU 대비 MAE |
|---|---:|---:|---:|---:|
| PBR + `TexCoord` + Glass + SSS (960×540, 128 spp) | 33.01s | **13.03s** | **2.53×** | 0.002 / 255 |
| PBR + `TexCoord` + Glass + SSS Full HD (1920×1080, 64 spp + OIDN) | 81.31s | **36.05s** | **2.26×** | 0.003 / 255 |
| 복합 씬: PBR + 불균일 볼륨 + AO + Bevel (960×540, 64 spp + OIDN) | 34.68s | **21.98s** | **1.58×** | 0.405 / 255 |
| EEVEE 960×540 (64 TAA) | OpenGL `radeonsi`: **1.96s** | Vulkan `radv`: 2.51s | OpenGL 1.28× | — |

## Council Review

Rounds: 2

| Delegate | Round 1 | Round 2 |
| --- | --- | --- |
| Claude Opus 5.5 | 7.5/10 | 9/10 |
| GPT-6.2 Sol | 7/10 | 8.5/10 |
| Gemini 4 Neon | 5.5/10 | 9.5/10 |
