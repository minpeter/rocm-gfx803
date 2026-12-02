# torch-gfx803

AMD Polaris(gfx803: RX 470/480/570/580/590)에서 PyTorch 모델을 돌리는 프로젝트입니다. 공식 ROCm/PyTorch 휠은 gfx803을 뺐습니다. 이 레포는 커뮤니티 gfx803 빌드 위에서 CUDA 전용 경로를 하나씩 바꿔 이미지→3D 모델 두 개(Idol, TripoSR)를 돌리고, 둘을 비교합니다.

> [!NOTE]
> **Module Role & Context**: PyTorch 3D inference ops (`gfx803_ops`), model patches, and Idol vs. TripoSR bakeoff on the ROCm 10.1 chroot. Originally developed on the retired Proxmox VM `llm-lab` (VM 130, Ubuntu 24.04). Historical A/B debug and probe scripts from that environment are kept under [`work-scripts/`](work-scripts/). Shared ROCm setup, chroot, and OCI pull utilities live in [`../rocm/`](../rocm/README.md) (`../rocm/rocm10-chroot`, `../rocm/oci_pull.py`).

대상 머신: Proxmox VM `llm-lab`(VM 130, Ubuntu 24.04, 은퇴) + RX 570 8GB 패스스루. GPU 패스스루·KFD·ROCm 런타임 준비는 [`../rocm/README.md`](../rocm/README.md)와 [`../blender/README.md`](../blender/README.md) 1~2단계를 따릅니다.

## 진행 상황

| 단계 | 상태 | 내용 |
|---|---|---|
| 1. gfx803용 PyTorch | 완료 | 소스 빌드 대신 [Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803)의 ROCm 10.1 + torch 2.14(`PYTORCH_ROCM_ARCH=gfx803`로 빌드됨) rootfs를 씀(`../rocm/oci_pull.py`로 내려받고 `../rocm/rocm10-chroot`로 들어감). `get_arch_list()`=`['gfx803']`. matmul·conv가 CPU와 일치(상대오차 2e-6, 4e-7). fp16 2.2 TFLOPS, fp32 1.3 TFLOPS (4096² matmul) |
| 2. 빠진 GPU 연산 | 완료 | 이 빌드의 torchvision에는 `deform_conv2d` GPU 커널이 없음(CPU만). `gfx803_ops`가 `grid_sample` 한 번 + im2col matmul로 구현해 CUDA(HIP) 디스패치 키에 등록. CPU 커널과 최대 상대오차 8e-7 (`tests/test_ops.py`) |
| 3. Idol 포팅 | 완료 | 아래 "Idol" |
| 4. TripoSR 포팅 | 완료 | 아래 "TripoSR" |
| 5. 비교 | 완료 | 아래 "비교 결과" |

SAM 3D Objects는 32GB VRAM이 필요해 8GB 카드에서는 시도하지 않았습니다. Stable Fast 3D는 가중치가 게이트(로그인 + 약관 동의)라 토큰 없이 받을 수 없어 TripoSR(MIT, 게이트 없음)를 직접 메쉬 모델로 골랐습니다.

## 사용법 (ROCm 10.1 chroot 기준)

```sh
python3 ../rocm/oci_pull.py schaka/rocm-migraphx-ort-torch-builder latest-gfx803 ~/rocm10/rootfs   # rootfs (한 번)
scripts/fetch-third-party.sh                                                   # idol-sdk, TripoSR + patches/
../rocm/rocm10-chroot bash scripts/setup-env.sh                                # .venv (rootfs torch를 .pth로 연결)
R="../rocm/rocm10-chroot env PYTHONPATH=$PWD:$PWD/third_party/idol-sdk:$PWD/third_party/TripoSR"
$R .venv/bin/python scripts/fetch-weights.py                                   # HF 토큰 없이
$R .venv/bin/python scripts/convert-dinov3.py $PWD/weights/dinov3-vith16plus   # 기준 출력과 대조
$R .venv/bin/python tests/test_ops.py
$R .venv/bin/python scripts/run_idol.py segment work/out photo.jpg             # work/out/photo/input.png (RGBA)
$R .venv/bin/python scripts/run_idol.py splat $PWD/weights/dinov3-vith16plus work/out photo
$R .venv/bin/python scripts/splat2mesh.py work/out/photo/splat.ply work/out/photo
$R .venv/bin/python scripts/run_triposr.py work/out photo
```

`rocm10-chroot`는 `env -i`로 환경을 비우므로 환경 변수는 `env X=Y`로 넘깁니다. sudo가 필요합니다.

## 환경 (`scripts/setup-env.sh`)

- rootfs의 `/opt/venv`(torch 2.14 gfx803)는 그 자체가 venv라 `--system-site-packages`로는 보이지 않습니다. 새 `.venv`에 `/opt/venv/lib/python3.12/site-packages`를 가리키는 `.pth`를 넣어 연결합니다.
- rootfs의 `pip-constraints.txt`로 torch/torchvision/numpy를 고정해 공식 휠(gfx803 없음)로 바뀌지 않게 합니다. `tensordict`는 정확한 torch 릴리스를 요구해 git 빌드 버전과 맞지 않으므로 `--no-deps`로 설치합니다.

## 가중치 (`scripts/fetch-weights.py`, 토큰 없이)

Idol은 게이트된 인코더 두 개를 씁니다. 공개 사본으로 대신하고 출처를 확인했습니다.

| 원본(게이트) | 대신 쓴 것 | 확인 |
|---|---|---|
| `facebook/dinov3-vith16plus-pretrain-lvd1689m` | `Fanqi-Lin-IR/dinov3_vith16plus`의 Meta 원본 체크포인트 `...-7c1da9a5.pth` | sha256이 파일 이름의 접두사 `7c1da9a5`와 일치. `scripts/convert-dinov3.py`로 transformers 형식 변환 후 transformers 변환 스크립트의 기준 출력과 대조(CLS·패치 토큰 5개 값 오차 2e-4 이내) |
| `black-forest-labs/FLUX.2-dev` `vae/` | `kaiyuyue/FLUX.2-dev-vae` | `config.json`의 git blob id가 원본과 같음(`183bd5fa…`). 가중치 LFS 해시는 게이트 저장소에서 가려져 직접 대조 못 함 `[미확인: 가중치 동일성]` |

## Idol (`patches/idol-sdk.patch`, idol-sdk `4702a7f`)

Idol은 순수 PyTorch이고 커스텀 CUDA 연산이 없습니다. 바꾼 곳:

- `optimize`의 CUDA 전용 부분(`torch.compile`, cuDNN 어텐션, TF32)은 `torch.version.hip`이면 끔. 조건/무조건 패스를 한 배치로 묶는 것만 유지. SDPA는 gfx803에 flash/mem-efficient 커널이 없어 math 경로로 갑니다.
- 인코더: gfx803에는 bf16 하드웨어가 없어 DINOv3와 FLUX.2 VAE를 fp32로. 8GB에 다 못 올리므로(`encoder_offload`) 인코더는 CPU에 두고 인코딩할 때만 GPU로 올리며, 그동안 디노이저·디코더·BiRefNet을 CPU로 내립니다. DINOv3의 4,101토큰 × 20헤드 어텐션 점수 행렬 하나가 fp32로 1.3GB입니다.
- CPU 인코딩은 쓰지 않음: 이 rootfs torch의 CPU 경로로는 DINOv3 한 번에 10분이 넘어도 끝나지 않았습니다(같은 VM의 llama-server가 CPU 12스레드를 씀).
- 로딩 순서: 인코더를 GPU 모델보다 먼저 만듭니다. diffusers가 VAE 로딩 중 `torch.cuda.empty_cache()`를 부르는데, GPU 모델이 캐시 블록을 남긴 뒤면 ROCm 10.1 포크의 `hipFree`가 `sched_yield`만 돌며 돌아오지 않았습니다(py-spy `--native`로 확인, dmesg에 폴트 없음). 단독으로는 재현되지 않습니다.
- 인코더 저장소 이름/서브폴더/dtype을 인자로 받게 함(게이트 사본 대체용).
- BiRefNet(배경 제거)은 `torchvision.ops.deform_conv2d`를 써서 `gfx803_ops`가 필요합니다.
- 어텐션(가장 큰 비용): 디노이저는 잠재 8,192 + 조건 약 8,200 = 약 16,400토큰의 결합 셀프 어텐션을 26블록, 배치 2(가이던스)로 돌립니다. gfx803에는 flash/mem-efficient SDPA 커널이 없고(`No available kernel`), math 경로는 점수 행렬이 34GB라 못 돌립니다. `gfx803_ops.install_sdpa()`가 `F.scaled_dot_product_attention`을 질의 블록 단위 계산으로 바꿉니다.

  | 방식 (B2·H16·L16384·D64 한 번) | 시간 | fp32 대비 오차 |
  |---|---|---|
  | fp32 블록 | 6.6초 | 기준 |
  | fp16 matmul + fp32 softmax | 3.8초 | 7e-4 |
  | **fp16 전부 (채택)** | **2.6초** | 7e-4 |
  | Triton flash attention (직접 작성, 64×32 블록이 최선) | 12.9초 | 5e-4 |

  Triton은 gfx803에서 돌지만 MFMA가 없어 `tl.dot`이 느려(0.17 TFLOPS) 버렸습니다. fp16 블록 방식은 rocBLAS fp16 GEMM(2.2 TFLOPS)을 씁니다.
- fp16 어텐션의 함정: DINOv3는 q/k가 정규화되지 않아 fp16 점수가 넘쳐 특징이 전부 NaN이 됐고, 그대로 50분 샘플링한 결과 카메라가 NaN이었습니다. 지금은 q에 scale을 먼저 곱하고, 블록에 inf가 나오면 그 블록만 fp32로 다시 계산합니다. DINOv3 특징은 fp32와 코사인 1.000, 최대 상대오차 0.55%. `run_idol.py`는 카메라나 가우시안 위치에 NaN이 있으면 멈춥니다.
- 속도: 샘플링 스텝당 약 128초. 기본 50스텝이면 물체당 약 107분이라 비교는 `IDOL_STEPS=25`(물체당 약 54분)로 돌렸습니다. 모델 카드는 "스텝을 줄이면 디테일이 조금 줄어든다"고 합니다. 최대 VRAM 4.3GB.

## 스플랫 → 메쉬 (`scripts/splat2mesh.py`)

- 렌더러: gsplat/diff-gaussian-rasterization은 CUDA 확장이라 순수 PyTorch EWA 스플래팅을 직접 씀습니다. (가우시안, 픽셀) 쌍을 만들어 픽셀·깊이 순으로 정렬하고, 픽셀별 구간 누적합으로 투과율을 구합니다. 합성 구(반지름 0.5) 검사에서 깊이 중앙 오차 0.0076(거리 약 1.5의 0.5%).
- TSDF: 구 위 48개 시점(512px)에서 색·깊이를 렌더해 256³ 복셀에 PyTorch로 융합. 배경 픽셀은 빈 공간으로 깎아(carving) 메쉬가 닫힙니다. 마칭 큐브는 PyMCubes. Open3D 0.20의 `ScalableTSDFVolume`은 올바른 한 시점을 넣어도 아무것도 적분하지 않아 쓰지 않았습니다.
- Poisson(참고용): 불투명도 0.2 넘는 가우시안 중심에, 가장 짧은 축을 법선으로 Open3D screened Poisson(depth 9), 밀도 하위 5% 제거.
- RX 570에서 TSDF 33~42초, Poisson 20~25초.

## 비교 결과 (room-wp26 사진 3장, RX 570)

입력: `public/photos/9227`(전자레인지), `9895`(변기), `9314`(검은 수납장)을 잘라 BiRefNet으로 배경을 지운 RGBA 크롭 하나를 두 모델에 같이 넣음(수납장은 왼쪽 위 프로젝터·선반을 `scripts/clean_mask.py`로 지움). 렌더는 모두 같은 Blender Cycles 조명·카메라(고도 20°), 각 모델 입력 방향을 0°로 돌린 뒤 90°씩 (`bakeoff/finish.sh`).

| 물체 | 메쉬 | 시간(초) | 삼각형 | 닫힘 | IoU(모델 카메라) | IoU(박스 정렬) | IoU(72시점 최적) |
|---|---|---|---|---|---|---|---|
| 전자레인지 | A Idol→TSDF | 3,300 | 1,210,328 | 예 | 0.54 | 0.88 | 0.84 |
| | A' Idol→Poisson | 3,279 | 823,371 | 아니오 | 0.52 | 0.86 | 0.83 |
| | B TripoSR | 15.6 | 190,892 | 아니오 | 0.88 | 0.99 | 0.85 |
| 변기 | A Idol→TSDF | 3,297 | 494,560 | 예 | 0.73 | 0.92 | 0.80 |
| | A' Idol→Poisson | 3,285 | 1,037,648 | 아니오 | 0.74 | 0.91 | 0.80 |
| | B TripoSR | 13.2 | 109,824 | 예 | 0.86 | 0.94 | 0.91 |
| 수납장 | A Idol→TSDF | 3,292 | 874,100 | 예 | 0.62 | 0.93 | 0.95 |
| | A' Idol→Poisson | 3,280 | 1,039,377 | 아니오 | 0.63 | 0.93 | 0.94 |
| | B TripoSR | 13.1 | 148,420 | 아니오 | 0.75 | 0.97 | 0.95 |

시간은 모델 로딩(Idol 18초, TripoSR 12초) 제외. 최대 VRAM: Idol 4.2~4.3GB, TripoSR 2.95GB.

판정(눈으로 턴테이블 비교): 세 물체 모두 Idol→TSDF가 낫습니다. 물체가 바로 서 있고 비율·뒷면이 그럴듯하며 색(스티커, 흰 조작부, 손잡이)이 남습니다. TripoSR은 입력 시점을 고도 0°로 가정해 위에서 찍은 사진의 물체가 기울어지고, 뒷면이 뭉개지며 변기 뚜껑·좌석이 한 덩어리가 됩니다. 반대로 TripoSR은 입력 카메라 좌표계에서 복원해 입력 시점 실루엣은 거의 그대로 맞고(IoU가 더 높음) 200배 빠릅니다. IoU는 보이는 윤곽만 재므로 3D 품질 순위와 반대로 나왔습니다. Idol의 예측 카메라로 본 실루엣은 모양은 맞지만(박스 정렬 0.88~0.93) 크기·위치가 어긋납니다 `[추정: 카메라 반경/시야각 해석 차이]`.

TSDF의 알려진 문제: 전자레인지의 검은 유리문에 흰 구멍 자국, 뒷면에 파인 자국(스플랫이 어둡고 반투명한 부분을 배경으로 깎음). Poisson은 같은 형태에 구멍·얼룩이 더 많고 닫히지 않습니다.

## TripoSR (`patches/TripoSR.patch`, TripoSR `107cefd`)

- 유일한 CUDA 확장 `torchmcubes`를 PyMCubes(CPU)로 바꿈. PyMCubes는 꼭짓점을 배열 인덱스 순서로 돌려주므로 torchmcubes용 축 뒤집기(`[2, 1, 0]`)를 뺐습니다.
- `rembg`는 배경 제거를 할 때만 import(입력은 Idol과 같은 RGBA 크롭).
