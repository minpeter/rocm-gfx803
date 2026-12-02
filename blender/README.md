# blender-gfx803

Blender Cycles를 HIP으로 AMD Polaris(gfx803: RX 470/480/570/580/590)에서 돌리는 프로젝트입니다. 공식 Blender는 RDNA(gfx10) 이상만 HIP 장치로 받아들이고, ROCm도 gfx803 공식 지원을 끊었습니다. 이 레포는 그 사이의 막힌 곳을 하나씩 풉니다.

> [!IMPORTANT]
> **Active vs. Legacy Stack**
> - **Active (`workstation` / VM 1053, Ubuntu 26.04.1 LTS)**: [`workstation-5.2/README.md`](workstation-5.2/README.md) — **Blender 5.2.2 LTS** zero-wrapper `$ORIGIN/lib/libamdhip64.so` shim, precompiled COV4 (`256` threads / `84` VGPR) kernel, OIDN ROCm 7.1 plugin isolation, Council R1/R2 verified.
> - **Legacy (`llm-lab` / VM 130, Ubuntu 24.04, retired)**: The `scripts/blender-gfx803` wrapper stack documented below is preserved for technical reference (COV5 fault debugging, kernel tuning history, and Open Data benchmarks). Shared ROCm setup/chroot/OCI scripts have moved to [`../rocm/`](../rocm/README.md).

대상 머신 (Legacy 문서 기준): Proxmox VM `llm-lab`(VM 130, Ubuntu 24.04, 커널 6.8) + PowerColor RX 570 8GB 패스스루.

## 진행 상황

| 단계 | 상태 | 내용 |
|---|---|---|
| 1. 커널 KFD가 GPU를 잡게 하기 | 완료 | VM 안의 PCIe 루트포트가 AtomicOps를 알리지 않아 KFD가 `PCI rejects atomics`로 GPU를 버렸음. 원인은 GPU를 HDMI 오디오와 함께(멀티펑션) 넘긴 것: QEMU는 단일 기능 장치일 때만 루트포트에 AtomicOps completer를 켬. `hostpci0: 0000:41:00.0,pcie=1`(함수 .0만)로 바꿔 해결. 호스트 루트포트는 원래 `Routing+ 32bit+ 64bit+` 지원 |
| 2. ROCm 런타임 | 완료 | AMD ROCm 6.4.4 HIP 런타임 + hipcc (`../rocm/setup-rocm.sh`). `rocminfo`에 `gfx803 / AMD Radeon RX 570 Series`. `tests/smoke.hip`(커널 실행, 장치 atomic, 호스트 매핑 메모리 쓰기) 통과 |
| 3. Blender가 장치를 인식 | 완료 | Cycles는 `hipSupportsDevice()`에서 compute capability major >= 10만 받음. `shim/hipshim.c`가 libamdhip64 앞에 끼어 major 값만 10으로 보고. 실제 ISA 이름(gfx803)은 그대로라 커널은 gfx803용으로 컴파일됨 |
| 4. Cycles 커널 컴파일 | 완료 | Linux Cycles는 사전 컴파일 커널이 없으면 hipcc로 런타임 컴파일. gfx803용 컴파일 약 176초, `~/.cache/cycles/kernels`에 캐시 |
| 5. 렌더 | 완료 | hipcc 기본값(코드 오브젝트 v5)으로 만든 커널은 `shade_surface`에서 null 주소 오류. `-mcode-object-version=4`로 컴파일하면 정상. 래퍼가 기본으로 붙임. CPU 렌더와 픽셀 단위로 같은 결과 |

## 사용법 (Legacy `llm-lab` 래퍼 기준)

```sh
bash ../rocm/setup-rocm.sh                       # ROCm 6.4.4 (한 번)
gcc -shared -fPIC -O2 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include shim/hipshim.c -o shim/libamdhip64.so \
  -Wl,-soname,libamdhip64_gfx803_shim.so -Wl,--no-as-needed -L/opt/rocm/lib -l:libamdhip64.so.6 \
  -Wl,-rpath,/opt/rocm/lib -ldl
scripts/blender-gfx803 -b --factory-startup --python tests/list_devices.py     # HIP 'AMD Radeon RX 570 Series'
scripts/blender-gfx803 -b --factory-startup --python tests/render_gpu.py -- --device HIP
scripts/opendata-bench.sh                                                     # Blender Open Data 점수 (아래)
```

`--no-as-needed`가 없으면 링커가 진짜 libamdhip64 의존성을 빼버려서 심을 거친 심볼 조회가 실패합니다.

## 성능 (room-wp26 실제 장면, 756×1008, 128샘플, 디노이즈)

| 장치 | 9846 (실내) | 0161 (외관) |
|---|---|---|
| RX 570 8GB (HIP) | 67.2초 | 23.9초 |
| llm-lab CPU 16스레드 | 148.2초 | 40.0초 |
| 작업 VM CPU (3945WX 24스레드, 이전 기록) | 약 226초 | 약 60초 |

| RX 570 + CPU 동시 (HIP+CPU) | 73.7초 | 24.1초 |

조명 굽기(라이트맵 아틀라스, 물체 339개)와 환경맵:

| 설정 | 굽기 GPU | 굽기 CPU | 환경맵 GPU | 환경맵 CPU |
|---|---|---|---|---|
| 2048px, 64샘플 (전체 단계) | 1,365초 | 876초 | | |
| 1024px, 32샘플 | 352초 | 186초 | 23초 | 44초 |
| 512px, 4샘플 | 248초 | 125초 | 23초 | 43초 |

원인은 GPU가 아니라 Blender 굽기 방식이었음: `bpy.ops.object.bake`는 선택한 물체마다 Cycles 세션을 통째로 새로 만듦(장면 동기화, BVH 빌드, 장치 업로드, 커널 로딩). Cycles 디버그 로그상 물체 하나에 약 0.75초 중 실제 샘플링은 0.03~0.08초이고 나머지는 준비 비용이며, 이 비용이 GPU(장치 업로드)에서 더 큼. room-wp26에서 물체를 임시로 하나로 합쳐 한 번에 굽도록 바꾼 뒤:

| 2048px, 64샘플 | GPU | CPU |
|---|---|---|
| 물체별 굽기 (이전) | 1,365초 | 876초 |
| 합쳐서 한 번에 굽기 | 38초 | 65초 |

결과는 물체별 굽기와 같고(CPU끼리 평균 0.03/255), GPU-CPU 차이는 0.81/255(샘플 노이즈).

GPU와 CPU 결과 차이: 평균 0.15/255 (99퍼센타일 1/255). 첫 실행은 커널 컴파일에 약 3분이 더 들고, 이후에는 캐시를 씁니다.

## Blender Open Data 벤치마크 (`scripts/opendata-bench.sh`)

공식 런처(benchmark-launcher-cli 3.3.0), 공식 Blender 5.0.0 빌드, 공식 벤치마크 스크립트와 장면(monster, junkshop, classroom)을 그대로 쓰고 래퍼의 환경(심, gfx803 커널 컴파일 설정)만 더합니다(`blender-gfx803 --exec`). 점수는 장면별 samples/min의 합이라 [opendata.blender.org](https://opendata.blender.org)의 장치 "Median Score"와 같은 척도입니다. 런처가 받는 가장 새 버전이 5.0.0이라 5.0으로 잽니다. 결과는 제출하지 않았습니다(수정한 환경이라).

```sh
scripts/opendata-bench.sh                      # 래퍼 기본값 (튜닝 커널 + 적응형 컴파일), 장면별 워밍업 1회 + 측정 2회
CYCLES_GFX803_TUNED=0 CYCLES_HIP_ADAPTIVE_COMPILE=0 scripts/opendata-bench.sh   # 공식 빌드와 같은 전체 커널
```

2026-11-11, RX 570 8GB, ROCm 6.4.4 런타임 + 10.1 hipcc, 각 2회 중앙값(samples/min):

| 설정 | monster | junkshop | classroom | **점수** |
|---|---|---|---|---|
| 전체 커널 (공식 빌드와 같은 방식) | 152.00 | 70.37 | 103.97 | **326.3** |
| 　+ `HSA_NO_SCRATCH_RECLAIM=0` | 151.12 | 69.68 | 101.80 | 322.6 |
| 　+ `CYCLES_CONCURRENT_STATES_FACTOR=0.5` | 149.64 | 68.54 | 102.12 | 320.3 |
| 적응형 컴파일, 원본 커널 소스 (`CYCLES_GFX803_TUNED=0`) | 170.61 | 82.05 | 123.21 | **375.9** |
| 적응형 컴파일 + 튜닝 커널 (래퍼 기본값) | 188.26 | 77.40 | 129.80 | **395.5** |

- 기존 Open Data의 RX 570 기록(329.21, 22회)은 Blender 2.9x의 OpenCL 시절 것입니다. 전체 커널로 HIP에서 잰 값(326.3)이 거의 같고, 래퍼 기본값은 약 20% 빠릅니다. 참고로 같은 사이트 중앙값은 RX 6600 966.5, GTX 1080 Ti 859.4, RTX 3060 2,286.5입니다.
- 튜닝 커널은 junkshop에서만 원본보다 6% 느립니다(나머지 +5~10%).
- VRAM: junkshop이 Cycles 기준 최대 4,889MB + 로컬(스크래치) 메모리 약 0.5GB로 8GB 안에 들어갑니다. 전체 커널도 스크래치는 레인당 최대 10.8KB(`shade_volume`)로 적응형(7.1~7.9KB)보다 조금 클 뿐이라 VRAM 문제가 없습니다. 측정 초기에 전체 커널 junkshop이 `HSA_STATUS_ERROR_OUT_OF_RESOURCES`(남은 메모리 88MB)로 죽은 적이 있으나 같은 설정으로 다시 재현되지 않았습니다 `[추정: 그때 다른 GPU 작업이 VRAM을 쓰고 있었음]`.
- 공식 빌드는 `CYCLES_HIP_BINARIES_ARCH`에 RDNA1(gfx1010) 이상만 넣고("Vega 이전은 렌더 결함과 크래시") 모든 기능을 켠 전체 커널을 `hipcc --genco -O3 -ffast-math`로 미리 컴파일합니다. 메모리 관련 특별한 설정은 없고, 상태 배열 크기는 `CYCLES_CONCURRENT_STATES_FACTOR`로만 조절됩니다(위 표에서 0.5배는 속도만 1~2% 떨어뜨림).

### 적응형 컴파일 호환 수정 (`scripts/kernel_compat.py`)

적응형 컴파일은 장면이 쓰는 기능만 켜서 커널을 만듭니다. 공식 빌드는 항상 전체 기능으로만 컴파일하므로, 기능을 끈 조합에서만 드러나는 컴파일 오류가 Blender에 남아 있습니다. 래퍼는 커널 소스 복사본(튜닝/원본 모두)에 아래 수정을 적용합니다. 해당 문자열이 없는 버전에서는 건너뜁니다.

| 수정 | 버전 | 증상 |
|---|---|---|
| `volume_event_enum` | 5.0 | 볼륨 없는 장면: `unknown type name 'VolumeIntegrateEvent'` (5.2처럼 enum을 `#ifdef __VOLUME__` 밖으로) |
| `principled_subsurf_unused` | 5.0 | SSS 없는 장면: `use of undeclared identifier 'data_subsurf'` |
| `volume_state_albedo` | 5.0, 5.2 | 볼륨은 있고 디노이즈 데이터가 없는 장면: `no member named 'albedo' in 'VolumeIntegrateState'` (전체 빌드처럼 멤버를 항상 둠) |

검증: 기능 마스크 65개(전부 끔, 전부 켬, 하나씩 끔, 하나씩 켬, 벤치마크 장면 3개)를 5.0과 5.2에서 각각 컴파일해 모두 통과.

그 밖의 래퍼 수정: Blender는 `CYCLES_HIP_ADAPTIVE_COMPILE` 변수가 있기만 하면(값이 0이어도) 적응형으로 컴파일하므로, 래퍼는 1일 때만 내보냅니다. 이제 `CYCLES_HIP_ADAPTIVE_COMPILE=0`이 실제로 전체 커널을 만듭니다. 커널 소스 복사본은 Blender 설치마다 따로(`~/.cache/cycles-gfx803-src/<tuned|stock>-<버전>-<경로 해시>`) 만들어 버전을 번갈아 써도 서로 다시 만들지 않습니다.

## 디버깅 기록 (단계 5)

- 실패 지점: `AMD_LOG_LEVEL=3 AMD_SERIALIZE_KERNEL=3`로 보면 reset, init_from_camera, intersect_closest, shade_background 등은 정상 실행되고 `shade_surface`에서 `Memory access fault ... on address (nil)`.
- 재질과 무관: 방출(emission)만, 디퓨즈만, Principled 모두 같은 오류. `-O1`(Cycles가 Vega에 쓰는 우회)도 같음.
- 스크래치 크기는 원인 아님: shade_surface는 레인당 7,928B 고정(동적 스택 없음). `tests/scratch.hip`로 16KB/레인까지 정상 확인.
- flat 포인터로 private 메모리 접근도 정상: `tests/flatpriv.hip` (COV4/COV5 모두).
- 단계별 조기 반환(`scripts/bisect_insert.py`, `-DGFX803_STAGE=N`): 셰이더 평가 직후(2)까지 정상, `surface_shader_prepare_closures` 직후(21)부터 오류. 단계 2는 결과에 의존하는 전역 atomic을 남겨 컴파일러가 셰이더 평가를 지우지 못하게 해서 확인.
- 결정적 단서: `amdgpu vm_fault_stop=2`로 폴트 순간 GPU를 멈추고 umr(`-g polaris10@0 -O halt_waves,bits -wa`)로 웨이브 66개를 덤프. 웨이브의 PC와 현재 명령 바이트를 코드 오브젝트에서 찾아(`scripts/map_pcs.py`) 모든 웨이브가 인라인되지 않은 `integrate_surface<1979>` 안에 있음을 확인. 이 함수는 스크래치를 `s33`(프레임 포인터) 기준 큰 오프셋(`0x6aa00` 등)으로 쓰는 비진입(non-kernel) 함수.
- 해결: 코드 오브젝트 v4로 컴파일하면 정상 렌더. (이후 `workstation-5.2` 감사에서 정확한 원인 명령 확정: LLVM 19 COV5가 `src_private_base`가 없는 GCN3 `gfx803`의 `noinline` 함수에서 `implicitarg_ptr` 베이스를 누락해 `s_mov_b64 s[4:5], 0xc0; s_load_dword s6, s[4:5], 0x0`로 0번 페이지를 직접 역참조함. COV4에서는 HSA `queue_ptr` SGPR `0x44`에서 정상 로드.)
- 주의: `vm_fault_stop=2` 상태에서 폴트가 나면 KFD가 GPU를 리셋하고 다음 프로세스가 멈출 수 있음. 실험 후 `sudo modprobe -r amdgpu && sudo modprobe amdgpu`로 정상 모드 복귀.

## GPU 성능 튜닝 기록 (room-wp26 9846, 756×1008, 128샘플)

rocprofv3 커널 시간 비중(적응형 컴파일 기준): `shade_surface` 62%, `intersect_closest` 21%, `intersect_shadow` 9%, `shade_light_nee` 3%. 렌더 중 GPU는 최대 클럭(1250/1750MHz), 사용률 100%, PCIe 8GT/s로 스로틀링 없음. 디노이즈(OIDN, CPU)는 1.9초.

| 시도 | 경로 추적 시간 | 결과 |
|---|---|---|
| 기본 (전체 기능 커널) | 61.8초 | |
| **적응형 컴파일** (`CYCLES_HIP_ADAPTIVE_COMPILE=1`, 래퍼 기본값) | **43.8~44.5초** | **채택**. CPU와 같은 결과(평균 0.15/255) |
| + 클로저 배열 64→16 (`-D__MAX_CLOSURE__=16`) | 44.4초 | 효과 없음 |
| + 블록 512, VGPR 128 | 47.6초 | 느려짐 |
| + 블록 256, VGPR 128 | 46.1초 | 느려짐 |

- 블록/레지스터 실험: Cycles HIP은 `__launch_bounds__(1024, 1)`로 모든 커널이 VGPR 64개로 제한되어 `intersect_shadow`가 34개를 스필함. 설치 소스의 `config.h` 값을 `-D`로 바꿔 시험했지만(이후 `scripts/tune_kernels.py`의 커널별 설정으로 대체), VGPR을 늘려 점유율(occupancy)이 줄어드는 손해가 스필 감소보다 컸음.
- 그 과정에서 찾은 ROCm 6.4 버그: `hipModuleOccupancyMaxPotentialBlockSize`가 커널 launch bounds를 무시하고 1024를 돌려줘서, 블록이 1024보다 작은 커널은 Cycles에서 `Launch failed`. shim이 이 값을 커널 최대 스레드 수로 잘라 줌.
- 런타임·컴파일 옵션 (64샘플, 9846 기준 24.5~25.0초, 측정 오차 ±0.4초). 모두 효과 없음이고 결과 이미지는 기본과 같음:
  - `HIP_FORCE_DEV_KERNARG=1`, `HSA_ENABLE_INTERRUPT=0`, `HSA_ENABLE_SDMA=0`: 커널 실행·동기화 지연은 병목이 아님.
  - `CYCLES_CONCURRENT_STATES_FACTOR` 0.5/2/4: 25.4/24.5/24.9초.
  - 컴파일 옵션: Cycles는 `-O` 없이 hipcc를 부르지만 기본이 `-O3`와 같음(24.8초). `-O2` 28.3초, `-amdgpu-early-inline-all` 26.5초, `-munsafe-fp-atomics`·`-unroll-threshold=600`·`-inline-threshold=100`은 24.7~24.8초.
- 클럭 민감도 (`power_dpm_force_performance_level=manual`): 메모리 1750→1000MHz(-43%)에서 24.8→30.1초(+21%), 코어 1250→1046MHz(-16%)에서 26.5초(+7%). 계산과 메모리 대역폭에 반씩 걸림. 흔한 RX 570 오버클럭(메모리 +10%, 코어 +5%)이면 약 5% 이득으로 추정. 오버클럭은 `amdgpu.ppfeaturemask`의 OverDrive 비트(0x4000)가 꺼져 있어(`0xfff7bfff`) 커널 파라미터 변경과 재부팅이 필요하고, 불안정하면 오류 없이 틀린 픽셀이 나올 수 있어 시도하지 않음.

### 커널 소스 튜닝 (`scripts/tune_kernels.py`, 래퍼 기본값)

래퍼가 설치된 Cycles 커널 소스를 `~/.cache/cycles-gfx803`에 복사해 고치고 `CYCLES_KERNEL_PATH`로 그 사본을 컴파일하게 합니다(스크립트나 Blender 설치가 바뀌면 다시 만듦, `CYCLES_GFX803_TUNED=0`이면 원본 소스). 사본에서는 커널마다 launch bounds(`-DGPU_KT_<커널>=스레드`, `-DGPU_KW_<커널>=SIMD당 최소 wave`)와 함수 인라인(`-DGPU_INLINE_<그룹>`)을 따로 켤 수 있습니다.

원인: 커널 자원(`llvm-readelf --notes`)을 보면 `shade_surface`는 스필이 3개뿐이지만 레인당 스크래치 7.7KB(ShaderData의 클로저 64개)를 쓰고, 교차 커널은 인라인되지 않은 BVH 순회 함수(`ccl_device_noinline`)를 호출합니다. 호출이 있으면 살아 있는 레지스터를 전부 스크래치에 저장했다 되읽고, 커널의 레지스터 한도도 호출되는 함수에 묶여 launch bounds를 바꿔도 점유율이 그대로입니다.

경로 추적 시간 (64샘플, 9846, 같은 회차끼리 번갈아 3회 평균. 회차 간 드리프트가 ±1초 있어 기준도 회차마다 다시 잼):

| 시도 | 시간 | 결과 |
|---|---|---|
| 교차 커널 블록 512 (VGPR 128, 스필 0) | 22.41 → 23.62초 | 느려짐 |
| 교차 커널 블록 256 (VGPR 256) | 22.41 → 22.69초 | 느려짐 |
| BVH 순회 인라인 (`bvh_traversal`) | 22.41 → 21.64초 | 빨라짐 |
| + 교차 커널 SIMD당 wave 5/6/8 (VGPR 48/40/32) | 23.66 / 28.00 / 54.26초 | 스필 폭증으로 느려짐 |
| + `integrate_surface` 인라인 | 21.69 → 20.20초 | 빨라짐 |
| **+ `shader_setup_from_ray` 인라인 (`geom_shader_data`)** | **21.69 → 19.85초 (-8.5%)** | **채택** |
| + 이미지/매핑 노드, BSDF 클로저 노드 인라인 | +1.0초 | 느려짐 |
| + BSDF 샘플링, MIS 평가 인라인 | +0.6 / +1.5초 | 느려짐 |
| + microfacet albedo, light tree pdf 인라인 | -0.2 / +0.1초 | 측정 오차 |
| `HSA_SCRATCH_SINGLE_LIMIT`·`HSA_NO_SCRATCH_THREAD_LIMITER` 등 스크래치 한도 | ±0.3초 | 효과 없음 |

- 결과: 9846·0161·9319 렌더가 원본 커널과 픽셀 단위로 같음(최대 1/255), 라이트맵 굽기도 같음(평균 0.006/255). 9846 렌더 전체 25.9 → 24.4초. 라이트맵 굽기(2048px·64샘플)는 27초로 변화 없음.
- 주의: Cycles 소스의 `shader_setup_from_ray`에는 "HIP on Linux는 컴파일러 버그로 보이는 문제 때문에 noinline 필요"라는 주석이 있습니다. 이 장면들에서는 결과가 같았지만, 다른 기능(모션 블러, 털 등)을 쓰는 장면에서 결과가 이상하면 `CYCLES_GFX803_TUNED=0`으로 비교하세요.
- 위 "디버깅 기록"의 코드 오브젝트 v5 폴트는 인라인되지 않은 `integrate_surface` 안에서 났습니다. 튜닝 커널에서는 이 함수가 커널에 인라인됩니다.

### ROCm 10.1 (Schaka/rocm-gfx803 포크): 컴파일러만 채택 (래퍼 기본값)

[Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803)는 ROCm 7 이후 지워진 gfx7/8 지원을 패치로 되살린 ROCm 10.x 빌드입니다(AI 스택 위주). Docker 이미지(Ubuntu 26.04, glibc 2.43)를 docker 없이 풀어 chroot로 씁니다.

```sh
python3 ../rocm/oci_pull.py schaka/rocm-migraphx-ort-torch-builder latest-gfx803 ~/rocm10/rootfs   # 약 17GB 다운로드, 25GB
../rocm/rocm10-chroot rocminfo        # sudo 필요: /proc /sys /dev $HOME /tmp 바인드 후 호출한 사용자로 실행
```

시험 결과 (64샘플, 경로 추적 시간):

| 구성 | 9846 | 0161 | 9319 | 결과 |
|---|---|---|---|---|
| ROCm 10.1 런타임 + 10.1 컴파일러 (실제 장면) | 실패 | | | 런타임이 gfx803 이미지(텍스처) 지원을 끔(`Image extension queries failed`), Cycles가 텍스처를 못 만듦 |
| 텍스처를 뺀 장면: 6.4.4 런타임 + 6.4.4 컴파일러 | 13.94초 | | | 기준 |
| 텍스처를 뺀 장면: 10.1 런타임 + 10.1 컴파일러 | 14.80초 | | | 느려짐. 포크의 gfx8 캐시 무효화(`CLR_GFX8_TC_INVALIDATE`)를 꺼도 14.78초라 그 비용은 아님 |
| 텍스처를 뺀 장면: 6.4.4 런타임 + 10.1로 컴파일한 커널 | 13.35초 | | | 컴파일러 효과만 따로 보면 빨라짐 |
| **실제 장면: 6.4.4 런타임 + 10.1 컴파일러 (채택)** | **20.65 → 19.62초** | **21.45 → 20.44초** | **6.37 → 5.91초** | **-5~7%** |

- 구성: 런타임은 호스트의 ROCm 6.4.4 그대로, 커널 컴파일만 10.1의 hipcc(AMD clang 24, 6.4.4는 clang 19)로 합니다. 래퍼가 `../rocm/rocm10-bin/hipcc`(chroot 안의 hipcc 호출)를 PATH 앞에 둡니다. 코드 오브젝트 v4라 6.4.4 런타임이 그대로 읽습니다. `CYCLES_GFX803_HIPCC=rocm6`이거나 rootfs가 없으면 6.4.4 hipcc를 씁니다.
- 결과 차이: 9846 평균 0.056/255. 차이 나는 픽셀(4/255 초과)은 9846 26개, 9319 8개, 0161 256개로 전부 얇은 모서리(천장 몰딩, 문틀, 창틀) 위의 부동소수점 반올림 차이입니다. 형태나 밝기 차이는 없습니다.
- 비용: 장면 기능 구성이 바뀐 뒤 첫 컴파일이 약 62초에서 113초로 늘어납니다. 그 뒤로는 캐시를 씁니다.
- 측정 방식: 같은 회차 안에서 6.4.4/10.1을 번갈아 3회씩 쟀습니다. 9846·9319 결과는 위 표와 같습니다.
- 런타임까지 10.1로 옮기지 않은 이유: 텍스처가 안 되고, 텍스처를 빼도 더 느립니다. 6.4.4의 남은 버그(코드 오브젝트 v5 폴트, 블록 크기 질의)는 이미 래퍼·shim으로 피하고 있습니다.
- rootfs 안에서 Blender 자체를 돌리려면(위 런타임 비교) `libsm6 libice6 libgl1`을 chroot 안에 설치해야 합니다. 컴파일러만 쓸 때는 필요 없습니다.
- 마운트: `rocm10-chroot`는 실행마다 새 비공개 마운트 네임스페이스(`unshare -m`, propagation private)를 만들어 그 안에서만 바인드합니다. 명령이 끝나면 함께 사라지고 호스트나 다른 네임스페이스에 남지 않습니다. 이전 버전은 호스트에 바인드해서 systemd 서비스의 비공개 네임스페이스(PrivateTmp/ProtectHome)로 복제됐고, rootfs가 `$HOME` 안에 있어 rbind할 때마다 재귀적으로 불어나 그 네임스페이스들이 `fs.mount-max`(100000)에 닿으면서 새 마운트가 전부 `ENOSPC`로 실패했습니다. 이미 그렇게 됐다면 해당 서비스를 재시작해야 합니다(`ProtectHome` 때문에 그 안에서 경로로 해제할 수 없음).

#### 10.1 런타임이 느린 원인 조사

같은 커널 파일(`cycles_kernel_gfx803_89D8…`, 10.1 컴파일러)을 두 런타임에서 돌리고 rocprofv3 커널 트레이스로 나눠 봤습니다(텍스처 뺀 9846).

| 항목 | 6.4.4 | 10.1 |
|---|---|---|
| 경로 추적 | 12.81초 | 15.20초 |
| 커널 실행 합계 | 12,377ms | 13,866ms |
| 커널 사이 빈 시간 | 428ms (중앙값 10µs) | 1,334ms (중앙값 91µs) |
| `shade_surface` 호출당 중앙값 (278회) | 27.75ms | 33.35ms (+20%) |
| `intersect_closest` / `intersect_shadow` | 8.71 / 6.14ms | 8.94 / 6.22ms |

- 빈 시간: 원인은 스크래치 회수. Cycles가 스크래치를 많이 쓰는 `shade_surface`(레인당 7.1KB)와 적게 쓰는 커널을 번갈아 띄우면, 런타임이 큐의 스크래치를 줄였다 늘리기를 반복합니다. `HSA_NO_SCRATCH_RECLAIM=1`이면 10.1 1,163 → 372ms. 포크의 캐시 무효화를 끄면 753ms. 같은 설정이 6.4.4에서도 빨라서 래퍼 기본값으로 넣었습니다(아래).
- `shade_surface` 등 커널 자체가 느린 원인: **포크가 ROCr의 2MB 블록 서브할당기(fragment allocator)를 기본으로 끔.**
  - 커널별 비율로 실마리를 잡았습니다. 경로 상태(path state) 배열을 많이 쓰는 커널만 느렸습니다: `init_from_camera` 1.30배, `compact_states` 1.20배, `shade_surface` 1.18배. 상태를 거의 안 건드리는 `shade_light_nee`·`sorted_paths_array`·`shade_shadow`는 1.00~1.02배. 디스패치마다 grid 크기는 같고, 일관된 카메라 광선을 처리하는 첫 디스패치는 1.04배, 흩어진 바운스 광선은 1.10~1.20배였습니다.
  - Cycles의 경로 상태는 필드마다 따로 할당한 SoA 배열이라 대부분 0.7~3MB 크기입니다. 이를 흉내 낸 `tests/soabench.hip`(1MB 버퍼 128개에서 흩어 읽어 복사)가 10.1에서 2배 느렸습니다(6.4.4 13.0 대 10.1 6.3GB/s). 4MB 이상 버퍼에서는 차이가 없습니다.
  - 1MB 할당 256개가 6.4.4에서는 2MB BO 128개, 10.1에서는 1MB BO 256개로 잡힙니다(`amdgpu_vm_info`). HIP을 빼고 `hsa_amd_memory_pool_allocate`만 불러도 같고, 풀의 권장 할당 단위(`ALLOC_REC_GRANULE`)가 6.4.4 2MB, 10.1 4KB입니다. 즉 ROCr의 fragment allocator가 10.1에서 꺼져 있습니다.
  - 원인 코드: 포크의 `patches/rocm-systems/va-reuse-defer.patch`가 `HSA_DISABLE_FRAGMENT_ALLOCATOR`의 기본값을 뒤집어 "0"이 아니면 끕니다. PyTorch 캐싱 할당기가 같은 VA를 곧바로 재사용할 때 gfx803에서 옛 데이터가 읽히는 문제의 우회입니다.
  - 영향: 작은 할당이 각자 작은 BO가 되어 2MB 정렬·연속을 잃고, GPU 페이지 테이블 조각(fragment)이 작아져 흩어진 접근에서 TLB 미스가 늘어납니다.
  - 확인: 10.1에서 `HSA_DISABLE_FRAGMENT_ALLOCATOR=0`이면 soabench 13.0GB/s, 커널 시간이 6.4.4와 같아짐(`shade_surface` 합계 6.4.4 7,788ms, 10.1 기본 8,963ms, 10.1+설정 7,792ms. 커널 실행 합계 12,420 대 12,424ms).
  - 남은 차이: 경로 추적 12.66초(6.4.4) 대 12.83초(10.1+두 설정). 커널 사이 빈 시간 250 대 400ms로, 10.1 CLR의 실행당 호스트 오버헤드입니다(포크 캐시 무효화를 꺼도 같음).
- 이전에 배제한 것 (원인이 아니었음): 디스패치 설정 변수 10여 개, 클럭(양쪽 1250/1750MHz), ROCr 스크래치 코드, 장치 정보(`hipGetDeviceProperties`), 단일 버퍼 메모리 성능(`tests/membench.hip`: 스트리밍·스크래치·flat 사설 메모리·전역 변수·atomic·랜덤 읽기). 단일 1GB 버퍼는 두 런타임 모두 2MB 정렬이라 차이가 안 났습니다. gfx803은 rocprofv3 하드웨어 카운터를 지원하지 않습니다(`AGENT_ARCH_NOT_SUPPORTED`).
- 판단: 10.1 런타임은 `HSA_NO_SCRATCH_RECLAIM=1`과 `HSA_DISABLE_FRAGMENT_ALLOCATOR=0`을 주면 6.4.4와 커널 속도가 같습니다. 텍스처를 되살린 뒤 실제 장면 결과는 아래 "ROCm 10.1 런타임 (선택)"에 있습니다. fragment allocator를 다시 켜면 포크가 막아 둔 VA 재사용 문제가 돌아올 수 있으나, Cycles는 렌더 시작 때 한 번 할당하고 끝날 때 해제해서 해당 패턴이 아닙니다 `[INFERENCE]`.

### ROCm 10.1 런타임 (선택, `CYCLES_GFX803_RUNTIME=rocm10`)

텍스처가 안 되던 원인: ROCm 7 이후 ROCr 이미지 확장에서 addrlib의 r800 백엔드(SI/CI/VI용 주소 계산 라이브러리, `siaddrlib`·`ciaddrlib`·`egbaddrlib`)가 지워졌습니다. gfx803의 이미지 매니저(`ImageManagerKv`)는 남아 있지만 주소 라이브러리를 만들지 못해, 이미지 크기 질의가 전부 `HSA_STATUS_ERROR_OUT_OF_RESOURCES`로 실패하고 포크의 CLR이 이미지 지원을 끕니다(`opencl-gfx8-hardcoded-rejection.patch`는 원인 대신 실패를 무시하게만 함).

`../rocm/build-rocr10.sh`가 포크와 같은 rocm-systems 커밋(`7da4302`)에 포크 패치를 같은 순서로 적용하고, ROCm 6.4.4의 r800 백엔드를 되돌려(addrlib 생성 분기, 선언, CMake 소스 목록) ROCr만 다시 빌드합니다. 빌드는 rootfs 안에서 하고(약 1분, rootfs에 `cmake ninja-build pkg-config xxd libdrm-dev libnuma-dev libelf-dev` 필요), 결과는 `~/rocm10/rocr-gfx803`에 설치합니다. rootfs의 `/opt/rocm`은 건드리지 않습니다. HIP 7용 shim도 필요합니다:

```sh
../rocm/rocm10-chroot bash -c "gcc -shared -fPIC -O2 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include shim/hipshim.c \
  -o shim/hip7/libamdhip64.so -Wl,-soname,libamdhip64_gfx803_shim.so -Wl,--no-as-needed -L/opt/rocm/lib \
  -l:libamdhip64.so.7 -Wl,-rpath,/opt/rocm/lib -ldl"
../rocm/build-rocr10.sh
CYCLES_GFX803_RUNTIME=rocm10 scripts/blender-gfx803 -b ...   # rootfs 안에서 실행, sudo 필요
```

결과 (실제 장면, 텍스처 포함, 6.4.4/10.1 번갈아 3회 평균 경로 추적, 컴파일러는 둘 다 10.1):

| 장면 | 6.4.4 런타임 | 10.1 런타임 |
|---|---|---|
| 9846 | 18.93초 | 18.77초 (-0.9%) |
| 9319 | 19.73초 | 19.66초 (-0.4%) |
| 0161 | 5.62초 | 5.52초 (-1.8%) |

- 이미지 질의: 1D/2D/3D/배열/1DB 크기 모두 6.4.4와 같은 값(16384 등)으로 성공.
- 렌더 결과: 9846·9319는 6.4.4와 픽셀 단위로 같음(최대 1/255). 0161은 평균 0.015/255로, 239픽셀이 이전 컴파일러 비교와 같은 얇은 창틀 선 위에서 다릅니다.
- 라이트맵 굽기: 27초로 같음. 같은 환경 안에서 GPU 대 CPU 차이가 0.78/255(6.4.4는 0.79)라 결과가 맞습니다. 다만 rootfs 안(Ubuntu 26.04)에서는 `smart_project`의 UV 배치가 호스트와 달라 라이트맵 이미지를 호스트 것과 직접 비교할 수는 없습니다. 같은 실행에서 나온 GLB와 라이트맵은 서로 맞습니다.
- 기본값은 6.4.4 런타임 그대로: 이득이 1~2%로 작고, 매 실행 sudo가 필요한 chroot와 한 사람이 관리하는 포크 런타임에 기대야 해서입니다. Blender나 OS가 6.4.4를 못 쓰게 되면 이 설정으로 바로 옮길 수 있습니다.

### 스크래치 회수 끄기 (`HSA_NO_SCRATCH_RECLAIM=1`, 래퍼 기본값)

위 조사에서 찾은 설정을 6.4.4 런타임에 적용. 실제 장면, 번갈아 3회 평균 경로 추적 시간:

| 장면 | 기본 | 회수 끄기 |
|---|---|---|
| 9846 | 19.80초 | 19.31초 (-2.5%) |
| 9319 | 20.78초 | 19.96초 (-4.0%) |
| 0161 | 6.04초 | 5.72초 (-5.3%) |

이미지는 픽셀 단위로 같습니다(최대 1/255). 대신 `shade_surface`용 스크래치(최대 약 0.6GB VRAM)가 렌더 내내 잡혀 있습니다.
