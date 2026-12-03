# $50짜리 2017년 AMD RX 570(`gfx803`)에서 4.33 TFLOPS(피크 84.6%), 192.5 GB/s GEMV, 7.99× FlashAttention-2 끌어내기

> **핵심 요약(TL;DR):** 2017년 출시된 AMD Polaris(`gfx803`, GCN4) GPU를 구형 폴백이 아닌 베어메탈 1급 타깃으로 취급해, 클린룸 MIT 라이선스 기반의 **4-Tier `v_mac_f32` GEMM/GEMV/Split-K `LD_PRELOAD` 심(shim)**과 **ABI 독립 네이티브 HIP Wave64 FlashAttention-2 커널**(총 `140`개 커널, **VGPR 스필 `0`건**, **`v_fma_f32` `0`개**)을 직접 구현했습니다. 단 한 장의 $50 Radeon RX 570 8 GiB(32 CU @ 1250 MHz, 이론 피크 5.12 TFLOPS / 224 GB/s)에서 모델 코드 수정 없이 FP16 `4096³ TN` **86.6×**(`0.05 → 4.33 TFLOPS`, **이론 피크의 84.6%**), FP32 `2048³ TN` **`4.00 TFLOPS`**(`3840³` 기준 `4.12 TFLOPS`), LLM 디코드 GEMV **`192.5 GB/s`**(**GDDR5 피크의 85.9%**, PyTorch D2D `clone()`보다 빠름), `L=8192` causal SDPA **`38.2 ms` / `16.0 MiB`**(**7.99× 고속화, VRAM 308× 절감**), 그리고 End-to-End FP16 LLM 학습 **8.46×**(`816.03 → 96.47 ms`) 가속을 실측 달성했습니다.

---

## 1. 하드웨어와 문제의 본질: 왜 순정 ROCm은 Polaris 성능의 80~98%를 버리고 있었는가

중고 시장에서 약 $50 안팎에 구할 수 있는 AMD Radeon RX 570 8 GiB(`gfx803`, Polaris 10 / GCN4)는 150 W 미만 전력으로 동작하면서도 **256-bit GDDR5 8 GiB**를 탑재하고 있습니다. 하드웨어 스펙 자체는 지금 보아도 결코 만만치 않습니다.

| 스펙 | Radeon RX 570 8 GiB (`gfx803`) |
|---|---|
| 아키텍처 / ISA | GCN4 (Polaris 10, `gfx803`) |
| 연산 유닛 & 부스트 클럭 | 32 CU (2,048 스트림 프로세서) @ 1250 MHz |
| 이론 FP32 피크 (`2 × 2048 × 1.25 GHz`) | **5.12 TFLOPS** |
| 메모리 대역폭 (256-bit GDDR5 @ 1750 MHz) | **224 GB/s** *(이 카드에서 PyTorch `clone()` D2D 복사는 `168.5 GB/s` 실측)* |
| Wavefront 폭 | **Wave64 전용** (Wave32 모드 없음) |
| 행렬 / 패킹 연산기 | **MFMA 없음, Tensor Core 없음, `v_pk_fma_f16` 없음, `v_dot4`(`dp4a`) 없음, `v_add3_u32` 없음, 네이티브 BF16 없음** |

Polaris에는 MFMA 행렬 코어, Vega(`gfx900`)부터 도입된 패킹 FP16x2 FMA, 그리고 INT8 `v_dot4` 명령어가 없기 때문에 업스트림 ROCm은 일찌감치 `gfx803` 지원을 중단했습니다. 커뮤니티 기반 ROCm 10.1 포팅([`Schaka/rocm-gfx803`](https://github.com/Schaka/rocm-gfx803)의 핵심 컴파일러/런타임 패치 기반) 위에서도, 기본 수학 라이브러리들은 하드웨어 성능의 **80%에서 최대 98%**를 놀리고 있었습니다.

- **FP16 `4096³ TN` GEMM (순정 rocBLAS):** `0.05 TFLOPS` (`2,745.44 ms`) — **이론 피크의 1.0%**. 가장 잘 나오는 `NN`도 `2.25 TFLOPS`(피크의 43.9%)에 머물렀고 `NT`(`nn.Linear`)는 `1.79 TFLOPS`까지 떨어졌습니다.
- **FP32 `4096³ TN` GEMM (기존 업스트림 심):** `0.17 TFLOPS` (`819.64 ms`) — **이론 피크의 3.3%**. `2048³ NN` 역시 `0.57 TFLOPS`에 묶여 있었습니다.
- **단일 토큰 LLM 디코드 GEMV (`1, 4096 → 4096`, `F.linear`):** `1.220 ms` (**`27.5 GB/s`** — **GDDR5 피크의 12.3%**).
- **작은 `M×N`, 큰 `K` (`64×256×8192` FP16 `NT`):** `0.08 TFLOPS` (`3.24 ms`) — **이론 피크의 1.6%**.
- **장문 컨텍스트 Attention (`B1·H8·L8192·D64` causal FP16):** `gfx803`용 FlashAttention이나 Composable Kernel이 없어 PyTorch가 O(N²) math SDPA로 폴백합니다. 거대한 스코어 행렬을 VRAM에 그대로 펼쳐 **`305.1 ms`**와 **`4,936 MiB`**를 소모합니다 — Attention 호출 한 번에 8 GiB 카드의 절반 이상이 날아가는 셈입니다.

흔히 "MFMA나 `v_pk_fma_f16`이 없는 Polaris는 어쩔 수 없다"고 생각하기 쉽지만, 실측 결과는 달랐습니다. 진짜 병목은 연식이 아니라, 범용 GPU 코드가 매번 빠지는 **4가지 GCN4 마이크로아키텍처 함정**이었습니다.

---

## 전체 아키텍처: 4-Tier GEMM + FlashAttention-2 디스패치 파이프라인

각 함정을 해부하기 전에, 일반 PyTorch 모델이 **모델 코드 수정 없이** 베어메탈 GCN4 커널로 라우팅되는 전체 흐름부터 살펴보겠습니다.

```mermaid
flowchart LR
    PT["PyTorch 모델 (F.linear / torch.mm / bmm / F.scaled_dot_product_attention)"]

    subgraph SHIM["LD_PRELOAD: libgfx803_sgemm_shim.so (124개 커널, 스필 0, v_fma_f32 0)"]
        direction TB
        INT["rocBLAS 인터셉트 (sgemm / hgemm / gemm_ex FP32 & FP16)"]
        T0["Tier 0: Wave64 GEMV / Skinny-GEMM (m<=16 or n<=16) -> 192.5 GB/s"]
        SK["결정론적 2-Pass Split-K (tiles<64, k>=1024) -> 3.34 TFLOPS / 27x"]
        T1["Tier 1: 128x128x16 정렬 (2단 레지스터 DB + L2 스태거) -> 4.33 TFLOPS"]
        T2["Tier 2: 64x64x16 중소형 정렬 (4 waves/SIMD) -> 2.43 TFLOPS"]
        T3["Tier 3: 64x64x16 경계 가드 테일 (비정렬 M/N/K 및 스트라이드)"]
        NEXT["dlsym(RTLD_NEXT) -> 순정 librocblas.so (INT8 / FP64 / BF16)"]
        INT --> T0
        INT --> SK
        INT --> T1
        INT --> T2
        INT --> T3
        INT --> NEXT
    end

    subgraph FA2["ctypes CDLL: libgfx803_flash_attn.so (16개 커널, 스필 0, ABI 독립)"]
        direction TB
        GATE["gfx803_ops SDPA 게이트 (FP16/FP32, 1<=D<=128, GQA, causal, mask, strided)"]
        KFA["Wave64 Split-D FlashAttention-2 (ds_swizzle_b32 + v_exp_f32 + v_mac_f32) -> 7.99x / 16 MiB"]
        FB["폴백: Query-Block Chunked SDPA 또는 PyTorch Math SDPA"]
        GATE --> KFA
        GATE --> FB
    end

    PT -->|"BLAS 호출"| INT
    PT -->|"SDPA 호출"| GATE
```

---

## 2. 비결 #1 — 1/4 속도 `v_fma_f32` 함정 피하기

현대의 거의 모든 CUDA/HIP 최적화 가이드는 정밀도와 처리량을 위해 `fmaf(a, b, acc)` 사용을 권장합니다. 하지만 **소비자용 AMD Polaris(`gfx803`)에서 이 조언은 피크 연산 성능을 정확히 1/4로 깎아먹습니다.**

소비자용 GCN4 실리콘(Ellesmere / Baffin)의 하드웨어 특성은 다음과 같습니다.
- IEEE 754 fused multiply-add(`v_fma_f32`)는 **1/4 속도(quarter-rate)** 로 동작합니다. 타일링, LDS 배치, 점유율을 아무리 완벽히 맞춰도 RX 570은 **~1.27 TFLOPS** 천장에 부딪힙니다.
- 반면 비융합(unfused) 곱셈-누산 명령인 **`v_mac_f32_e32`** (32-bit VOP2 인코딩)는 **풀 레이트(full-rate)** 로 실행되어 1250 MHz 기준 **5.12 TFLOPS** 전체 ALU 처리량을 열어줍니다.

더 까다로운 점은 최신 LLVM/Clang `-O3`가 `acc += a * b`를 임의로 `v_fma_f32`로 축약(FP contraction)할 수 있다는 것입니다. 그래서 우리의 커널([`rocm/sgemm-shim/gfx803_sgemm_shim.hip`](../rocm/sgemm-shim/gfx803_sgemm_shim.hip), [`torch/gfx803_ops/csrc/flash_attn_gfx803.hip`](../torch/gfx803_ops/csrc/flash_attn_gfx803.hip))은 모든 내부 루프에서 `fmaf()` 대신 명시적으로 `acc += a * b`를 사용하고(`-ffp-contract=off` 포함), 빌드마다 GCN4 ISA 디스어셈블리를 전수 감사합니다.

| 바이너리 | 커널 인스턴스 수 | `v_mac_f32` 명령 수 | `v_fma_f32` 명령 수 | VGPR 스필 | 레인당 Scratch 바이트 |
|---|---:|---:|---:|---:|---:|
| [`libgfx803_sgemm_shim.so`](../rocm/sgemm-shim/README.md) | **124** | **11,699** | **0** | **0** | **0** |
| [`libgfx803_flash_attn.so`](../torch/gfx803_ops/csrc/flash_attn_gfx803.hip) | **16** | **4,960** | **0** | **0** | **0** |
| **합계** | **140** | **16,659** | **0** | **0** | **0** |

FP16 GEMM 경로에서도 핵심 통찰이 하나 더 들어갑니다. Polaris에는 패킹 `v_pk_fma_f16`이 없으므로 내부 연산을 FP16으로 억지로 돌려도 ALU 이득이 전혀 없습니다. **대신 FP16은 글로벌 메모리 트래픽과 프리페치 레지스터 압박을 정확히 절반으로 줄여줍니다.** Tier-1 FP16 커널은 행렬당 스레드 1개가 **16바이트 `uint4`(`flat_load_dwordx4`) 단 한 번으로 `__half` 8개를 로드**하고, LDS에 저장할 때 **딱 한 번** `__half → float` 변환(`v_cvt_f32_f16`)을 수행한 뒤, 내부 루프에서는 변환 오버헤드가 0인 뱅크 충돌 없는 `ds_read_b128` + 풀 레이트 `v_mac_f32`를 그대로 돌리고, 에필로그에서 4-half `uint2`(`flat_store_dwordx2`, IEEE RN 반올림 `v_cvt_f16_f32`)로 기록합니다.

---

## 3. 비결 #2 — AMDGPU LLVM 레지스터 호이스팅 제압 & 2의 거듭제곱 `K` L2 뱅크 몰림(Camping) 해소

`v_fma_f32 → v_mac_f32`로 천장을 5.12 TFLOPS까지 올렸더라도, 평범한 `128×128×16` 커널은 GCN4에서 두 개의 벽에 더 부딪힙니다.

### 벽 A: 레지스터 압박과 AMDGPU LLVM 호이스팅 (140개 커널 전체 스필 `0`건)

Polaris SIMD는 스레드당 256 VGPR 풀을 공유하므로, `8×8` 스레드 누산기(`acc[8][8]`만으로 64 VGPR)를 쓰는 `128×128` 타일이 **2 waves/SIMD (8 waves/CU)** 점유율을 유지하려면 커널 전체가 **128 VGPR 이하**에 들어가야 합니다. 만약 LLVM이 `k = 0..15` 내부 루프를 자동으로 풀면(unroll), 명령어 스케줄러가 `ds_read_b128` 로드를 루프 상단으로 과도하게 끌어올려(hoisting) 라이브 레인지가 128 VGPR을 초과하고 느린 스크래치 메모리로 스필(spill)이 발생합니다.

`mma_8x8_k16_pipelined`([`rocm/sgemm-shim/gfx803_sgemm_shim.hip:94-177`](../rocm/sgemm-shim/gfx803_sgemm_shim.hip))는 **`#pragma unroll 1`** 과 **`__builtin_amdgcn_sched_barrier(0)`으로 고정한 명시적 2단 레지스터 프래그먼트 더블버퍼링(`kk += 2`)** 으로 이 문제를 정면 돌파합니다.

```cpp
// 2단 레지스터 더블버퍼링 (kk += 2, 내부 스텝 분기 0):
// kk+1의 ds_read_b128 4개를 kk의 v_mac_f32 64개(256 사이클)와 완전히 중첩.
#pragma unroll 1
for (int kk = 0; kk < 14; kk += 2) {
  const float4 ra0_b = *reinterpret_cast<const float4*>(pAs);
  const float4 rb0_b = *reinterpret_cast<const float4*>(pBs);
  const float4 ra1_b = *reinterpret_cast<const float4*>(pAs + 32);
  const float4 rb1_b = *reinterpret_cast<const float4*>(pBs + 32);
  pAs += stride_a;
  pBs += stride_b;
  __builtin_amdgcn_sched_barrier(0);
  mma_8x8_subtiled(acc, ra0_a, ra1_a, rb0_a, rb1_a);
  __builtin_amdgcn_sched_barrier(0);
  ra0_a = *reinterpret_cast<const float4*>(pAs);
  rb0_a = *reinterpret_cast<const float4*>(pBs);
  ra1_a = *reinterpret_cast<const float4*>(pAs + 32);
  rb1_a = *reinterpret_cast<const float4*>(pBs + 32);
  pAs += stride_a;
  pBs += stride_b;
  __builtin_amdgcn_sched_barrier(0);
  mma_8x8_subtiled(acc, ra0_b, ra1_b, rb0_b, rb1_b);
  __builtin_amdgcn_sched_barrier(0);
}
```

이 패턴이 GCN4에서 완벽하게 먹히는 이유는 다음과 같습니다.
- **`#pragma unroll 1`** 이 LLVM의 과도한 루프 전개와 로드 호이스팅을 원천 차단합니다.
- **`__builtin_amdgcn_sched_barrier(0)`** 가 정확한 파이프라인 창을 고정해, `kk+1` 단계의 `ds_read_b128` 4개가 `kk` 단계의 `v_mac_f32` 64개(256 사이클) 뒤에서 비동기 실행되며 LDS 지연 시간을 완벽히 은폐합니다.
- **4×4 서브타일 순서(`ra0*rb0`, `ra1*rb0`, `ra0*rb1`, `ra1*rb1`)** 로 `s_waitcnt lgkmcnt` 스톨을 최소화합니다.
- 슬라이스 인덱스 레지스터가 추가로 필요한 FP32 Split-K에서는 `FullDoubleBuf=false` 변형(16 VGPR 대신 12 VGPR 더블버퍼링)으로 **125 VGPR 이하, 스필 0건**을 지켜냅니다.
- `-Rpass-analysis=kernel-resource-usage` 검증 결과, Tier-1은 **FP16 `122–125` VGPR**, **FP32 `122–128` VGPR**, 더블버퍼링 **`32,768 B` LDS**(K-타일당 `__syncthreads()` 1회), `2 waves/SIMD`(`8 waves/CU`), `SWIZZLE_M = 8` L2 워크그룹 스위즐링을 유지하며 **124개 GEMM 커널 전체에서 스필 0건**을 달성했습니다.

### 벽 B: 2의 거듭제곱 `K`에서의 L2 뱅크 / GDDR5 채널 몰림(Camping)

Polaris는 16개 L2 캐시 뱅크 / GDDR5 채널을 **256바이트 단위**로 인터리빙합니다. 트랜스포머에서 흔한 2의 거듭제곱 `K`(`512`, `1024`, `2048`, `4096`, `8192`)의 `K`-스트라이드 레이아웃(`TransA || !TransB` — PyTorch의 핵심인 `NT` `nn.Linear`와 `TN` 가중치 그래디언트 GEMM 포함)에서는 모든 워크그룹이 `k = 0`부터 동시에 시작하며 **L2 뱅크 0번에만 집중 포화(bank camping)** 를 일으키고 나머지 15개 뱅크는 놀게 됩니다.

각 워크그룹의 시작 K-타일을 **`(bx & 15) * 4` (FP32)** 또는 **`(bx & 15) * 8` (FP16)** — 정확히 **256바이트 L2 뱅크 스트라이드**만큼 어긋나게 배치(staggering)하면, 같은 `bx`를 공유하는 블록끼리 동일한 K-타일 위상을 유지해 L2 `A`-행렬 재사용률은 100% 지키면서도 16개 L2 뱅크 전체로 트래픽을 고르게 분산할 수 있습니다. 이 기법 하나로 `512³ NT` 성능이 **+83%** 뛰었고, 레지스터 파이프라이닝과 결합해 `4096³ FP16 TN`에서 **86.6×** 가속을 달성했습니다.

#### RX 570 실측 중·대형 GEMM 벤치마크 (`cuda.Event`, 클럭 워밍업 완료)

| 형상(Shape) | 레이아웃 | Dtype | 기존 베이스라인 *(rocBLAS FP16 / 업스트림 심 FP32)* | **클린룸 MIT 심** | 5.12 TF 대비 | 가속 배수 |
|---|---|---|---:|---:|---:|---:|
| **`4096³`** | `TN` | FP16 | `0.05 TFLOPS` (`2,745.44 ms`) | **`4.32–4.33 TFLOPS`** (`31.76 ms`) | **84.6%** | **86.6×** |
| **`4096³`** | `NN` | FP16 | `2.25 TFLOPS` (`61.12 ms`) | **`4.19–4.26 TFLOPS`** (`32.28 ms`) | **83.2%** | **1.89×** |
| **`4096³`** | `NT` (`nn.Linear`) | FP16 | `1.79 TFLOPS` (`76.57 ms`) | **`4.20 TFLOPS`** (`32.69 ms`) | **82.0%** | **2.35×** |
| **`4096³`** | `TT` | FP16 | `1.39 TFLOPS` (`98.55 ms`) | **`4.19 TFLOPS`** (`32.80 ms`) | **81.8%** | **3.01×** |
| **`2048³`** | `TN` | FP16 | `0.13 TFLOPS` (`137.29 ms`) | **`4.26 TFLOPS`** (`4.03 ms`) | **83.2%** | **34.1×** |
| **`bmm(12,1024,64)`** | `NT` (SDPA) | FP16 | `1.67 TFLOPS` (`0.96 ms`) | **`3.66 TFLOPS`** (`0.44 ms`) | **71.5%** | **2.19×** |
| **`2048³`** | `TN` | FP32 | `0.60 TFLOPS` (`28.84 ms`) | **`4.00 TFLOPS`** (`4.29 ms`) | **78.1%** | **6.7×** |
| **`4096³`** | `NN` | FP32 | `0.23 TFLOPS` (`610.04 ms`) | **`3.78 TFLOPS`** (`36.37 ms`) | **73.8%** | **16.4×** |
| **`4096³`** | `TN` | FP32 | `0.17 TFLOPS` (`819.64 ms`) | **`3.52 TFLOPS`** *(`3840³` `4.12 TF`)* | **68.8%** *(80.5%)* | **20.0×+** |

---

## 4. 비결 #3 — Tier-0 Wave64 LLM 디코드 GEMV (`192.5 GB/s`, 피크 85.9%) & 결정론적 2-Pass Split-K (`27×`)

`4096³` TFLOPS가 프리필과 학습을 책임진다면, **자가회귀(autoregressive) LLM 토큰 생성(`M = 1..16`)은 100% 메모리 대역폭 바운드**입니다. `M = 1` 프로젝션(`X[1, 4096] @ W[11008, 4096]^T`)을 `64×64`나 `128×128` GEMM 타일에 넣으면 **출력 타일의 최대 98%가 낭비**되고 메모리 병합(coalescing)이 무너지면서 순정 rocBLAS가 **`25.9–38.2 GB/s`** 에 주저앉습니다.

### Tier-0 Wave64 Skinny-GEMM / 디코드 GEMV (`m <= 16` 또는 `n <= 16`)

`m <= 16`과 `n <= 16` 양쪽 축을 모두 정규화(출력 스트라이드 스왑)하고 4가지 전치 레이아웃과 배치 디코드 어텐션(`batch_count >= 1`)까지 포괄하는 전용 Wave64 패밀리를 설계했습니다.

1. **Row 패밀리 (`TA_big == true`, 예: PyTorch `F.linear` / `nn.Linear` 디코드 `X[B,K] @ W[O,K]^T`):**
   - Wave64의 **64개 레인 전체를 `K`축으로 선형 병합**해 **16바이트 `uint4`(512 `__half` = 스텝당 1,024 B)** 또는 **`float4`(256 `float` = 스텝당 1,024 B)** 로 스트리밍 로드하며, L2 뱅크 청크 스태거링(`(stagger_src & 15) % num_chunks`)을 적용합니다.
   - 멀티 토큰 디코드 배치(`B = 5..16`)에서는 워크그룹 내 4개 웨이브가 활성화 청크 `B`를 **LDS(`8–16 KB`)** 에 청크당 1회 협력 스테이징하여 16 KB L1D 스래싱을 없애고 L2 `B`-트래픽을 **4×** 줄입니다.
   - `K` 루프 종료 시 **6단계 Wave64 `__shfl_down` 리덕션**(`32, 16, 8, 4, 2, 1`)으로 LDS 동기화 없이 레지스터 안에서 내적을 마무리합니다.
2. **Col 패밀리 (`TA_big == false`, 예: `NN` 디코드 `X[B,K] @ W[K,O]`):**
   - `M_big` 축으로 64개 레인을 병합하고 `K`축으로 4개 웨이브 + Split-K를 배치해 32개 CU 전체를 포화시킵니다.

그 결과 **FP16 `191.7 GB/s`**, **FP32 `192.5 GB/s`** — **224 GB/s GDDR5 이론 대역폭의 85.9%**(이 카드에서 PyTorch `clone()` D2D 복사 대역폭 `168.5 GB/s`보다도 빠른 수치)를 달성했습니다.

| 디코드 형상 (`B, K → O`) | Dtype / 레이아웃 | 순정 rocBLAS | **Tier-0 Wave64 심** | 실효 대역폭 | 가속 배수 |
|---|---|---:|---:|---:|---:|
| **`1, 2048 → 5504`** | FP16 `F.linear` | `0.870 ms` (`25.9 GB/s`) | **`0.128 ms`** | **`176.0 GB/s`** | **6.8×** |
| **`1, 4096 → 4096`** | FP16 `F.linear` | `1.220 ms` (`27.5 GB/s`) | **`0.183 ms`** | **`183.4 GB/s`** | **6.7×** |
| **`1, 4096 → 11008`** | FP16 `F.linear` | `2.359 ms` (`38.2 GB/s`) | **`0.471 ms`** | **`191.7 GB/s`** | **5.0×** |
| **`4, 4096 → 4096`** | FP16 `F.linear` | `1.224 ms` (`27.5 GB/s`) | **`0.192 ms`** | **`174.8 GB/s`** | **6.4×** |
| **`1, 512 → 1536`** | FP16 `F.linear` | `0.163 ms` (`9.7 GB/s`) | **`0.017 ms`** | **`91.3 GB/s`** | **9.6×** |
| **`1, 4096 → 11008`** | FP32 `F.linear` | `5.560 ms` *(이전 심)* | **`0.937 ms`** | **`192.5 GB/s`** | **5.9×** *(이전 심 대비)* |
| **`1, 4096 → 4096`** | FP32 `X @ W` (`NN`) | `1.348 ms` *(이전 심)* | **`0.349 ms`** | **`192.4 GB/s`** | **3.9×** *(이전 심 대비)* |

### 결정론적 2-Pass Split-K (`batch_count == 1`, `k >= 1024`, `tiles_m * tiles_n < 64`)

작은 배치 역전파나 긴 컨텍스트 투영(`64×256×8192` 등)에서는 `128×128` 타일이 **워크그룹을 단 2개만 생성**해 32 CU 중 30 CU가 완전히 놀게 됩니다.

우리의 **결정론적 2-Pass Split-K**는 `K`를 `S`개 슬라이스(Tier-1 `128×128` 최대 64블록, Tier-2 `64×64` 최대 128블록)로 분할해 스레드·멀티스트림 안전하게 지연 할당되는 FP32 워크스페이스(최대 `16 MiB`, `atexit` 해제)에 부분합 `[S, m, n]`을 기록하고, 병합된 `vec4` Pass-2 리덕션 커널로 `alpha`/`beta` 적용 및 FP16/FP32 변환을 수행합니다. `atomicAdd`를 쓰지 않으므로 **비트 단위 결정론(bitwise determinism)** 과 임의의 `alpha`/`beta`, `C != D`를 완벽히 보장합니다.

| 형상 (`M×N×K`) | Dtype | 순정 rocBLAS (`NN` / `NT`) | **Split-K 심 (`NN` / `NT`)** | 가속 배수 |
|---|---|---:|---:|---:|
| **`64×256×8192`** | FP16 | `0.12` / `0.08 TF` (`2.20` / `3.24 ms`) | **`2.18`** / **`2.15 TF`** (`0.123` / `0.125 ms`) | **18.2× – 26.9×** |
| **`128×128×8192`** | FP16 | `0.11` / `0.13 TF` (`2.47` / `2.02 ms`) | **`2.01`** / **`1.97 TF`** (`0.133` / `0.136 ms`) | **15.2× – 18.3×** |
| **`128×256×8192`** | FP16 | `0.27` / `0.32 TF` (`1.99` / `1.70 ms`) | **`2.78`** / **`2.73 TF`** (`0.193` / `0.197 ms`) | **8.5× – 10.3×** |
| **`256×256×8192`** | FP16 | `0.50` / `0.60 TF` (`2.13` / `1.80 ms`) | **`3.30`** / **`3.24 TF`** (`0.325` / `0.332 ms`) | **5.4× – 6.6×** |
| **`256×512×4096`** | FP16 | `1.09` / `1.12 TF` (`0.99` / `0.95 ms`) | **`3.34`** / **`3.28 TF`** (`0.322` / `0.327 ms`) | **2.9× – 3.1×** |
| **`256×512×4096`** | FP32 | `1.64` / `1.61 TF` *(이전 심)* | **`3.16`** / **`3.08 TF`** (`0.340` / `0.348 ms`) | **1.9×** *(이전 심 대비)* |

---

## 5. 비결 #4 — 클린룸 ABI 독립 네이티브 HIP Wave64 FlashAttention-2 (`7.99×` 고속화, VRAM `308×` 절감)

4.33 TFLOPS GEMM을 확보해도 PyTorch가 `[B, H, L, L]` 어텐션 스코어 행렬(`L = 8192`에서 `4,936 MiB`)을 그대로 생성하면 8 GiB 카드에서는 곧바로 OOM이나 극심한 속도 저하에 걸립니다. 기존 FlashAttention-2나 Composable Kernel은 MFMA/Wave32를 전제로 하며 `libtorch` C++ ABI에 강하게 결합되어 PyTorch 버전이 바뀔 때마다 재컴파일해야 했습니다.

그래서 우리는 **`libtorch` 의존성이 0인 272 KB 클린룸 MIT HIP 공유 라이브러리(`libgfx803_flash_attn.so`)** ([`torch/gfx803_ops/csrc/flash_attn_gfx803.hip`](../torch/gfx803_ops/csrc/flash_attn_gfx803.hip))를 작성했습니다. Python 래퍼([`torch/gfx803_ops/_flash_attn.py`](../torch/gfx803_ops/_flash_attn.py))가 `ctypes.CDLL`로 직접 로드해 원시 디바이스 포인터와 `torch.cuda.current_stream().cuda_stream`만 전달하므로, **단 하나의 `.so` 파일이 PyTorch 2.14, 2.15, 2.16+ 전체에서 재컴파일 없이 그대로 동작합니다.**

### GCN4 Wave64 Split-`D` 커널의 설계 핵심

1. **Split-`D` Wave64 협력 타일링 (`G ∈ {4, 8}`, `Br = 64`):**
   - 4개의 제로-스필 템플릿(`D_PAD ∈ {32, 64, 96, 128}`)으로 임의의 헤드 차원 `1 ≤ D ≤ 128`을 모두 처리합니다(`D ≤ 64`는 `G = 4`, `128` 스레드, `4.5–8.5 KB` LDS; `64 < D ≤ 128`은 `G = 8`, `256` 스레드, `12.5–16.5 KB` LDS).
   - 스레드당 **2개 쿼리 행**(`q0`, `q1`)과 **2개 출력 누산기**(`o0`, `o1`)를 FP32 레지스터에 상주시켜, 뱅크 충돌 방지 패딩(`D_PAD + 4`)이 적용된 `K_lds`/`V_lds`의 `ds_read_b128` 1회당 **`v_mac_f32` 8회**(ALU-to-LDS 비율 2×)를 공급합니다.
   - 워크그룹 공통 64비트 포인터는 `__builtin_amdgcn_readfirstlane`으로 SGPR에 밀어 넣어 전체 KV 루프 동안 VGPR 소모를 **0**으로 만들었습니다.
2. **단일 명령 `ds_swizzle_b32` 리덕션 (`ds_bpermute` `0`개):**
   - `G ∈ {4, 8}` 덕분에 `XOR_MASK ∈ {1, 2, 4}` 버터플라이 리덕션이 Wave64의 각 32-레인 절반 내부에 엄격히 머뭅니다. `shfl_xor_swizzle<XOR_MASK>`가 단일 GCN4 명령 **`ds_swizzle_b32`**(`pattern = 0x1F | (XOR_MASK << 10)`)를 생성하며, ISA 감사 결과 16개 커널 전체에서 **`ds_swizzle_b32` `496`개, `ds_bpermute` `0`개**를 확인했습니다.
3. **하드웨어 초월함수 & 엄격한 FP32 온라인 소프트맥스:**
   - 지수 연산은 단일 명령 **`v_exp_f32_e32`**(`__builtin_amdgcn_exp2f`), 역수는 **`v_rcp_f32`** + `v_fma_f32` 없는 Newton-Raphson 1회 정제를 사용하며, 완전 마스킹된 행도 `NaN` 대신 `0.0f`를 출력하는 분기 없는(branchless) FP32 온라인 소프트맥스를 구현했습니다.
   - **GQA(`Hq % Hkv == 0`)**, **상삼각 타일 조기 종료(early exit) Causal 마스킹**, 브로드캐스트 가능한 **FP16/FP32 가산 및 `bool`/`uint8` `attn_mask`**, 그리고 `.transpose(1, 2)` 같은 **제로-카피 4D 스트라이드 레이아웃**을 모두 지원합니다.
   - **16개 커널 ISA 전수 감사:** **`4,960 v_mac_f32` / `0 v_fma_f32`**, **`496 ds_swizzle_b32` / `0 ds_bpermute`**, **VGPR/SGPR 스필 `0`건, 스크래치 `0` B/lane**.

#### RX 570 실측 3-Way SDPA 비교 (FP16)

| 어텐션 형상 | PyTorch Math SDPA (`O(N²)`) | Python 청크 SDPA (`gfx803_ops`) | **네이티브 HIP Wave64 FlashAttn-2 (`O(N)`)** | 속도 & VRAM 이득 |
|---|---|---|---|---|
| **`B1·H8·L8192·D64` causal** | `305.1 ms` / `4,936 MiB` | *Math 폴백 (causal 미지원)* | **`38.2 ms` / `16.0 MiB`** (`max_err=4.9e-4`) | **`7.99×` 고속 · VRAM `308×` 절감** |
| **`B1·H8·L8192·D64` non-causal** | `266.4 ms` / `4,712 MiB` | `256 MiB` 예산 *(네이티브 대비 2.09× 느림)* | **`70.4 ms` / `16.0 MiB`** (`1.95 TF`) | **Math 대비 `3.78×` · 청크 대비 `2.09×` · VRAM `294×` 절감** |
| **`B1·H32/8·L4096·D128` GQA causal** | `240.7 ms` / `4,992 MiB` | *Math 폴백 (GQA/causal 미지원)* | **`132.2 ms` / `64.0 MiB`** | **`1.82×` 고속 · VRAM `78×` 절감** |
| **`B2·H12·L2048·D64` non-causal** | `27.8 ms` / `918 MiB` | `256 MiB` 예산 | **`13.0 ms` / `12.0 MiB`** (`1.98 TF`) | **`2.13×` 고속 · VRAM `76×` 절감** |

---

## 6. 실전 End-to-End 효과와 정직한 하드웨어 한계

### 실측 End-to-End PyTorch 성능 향상 (RX 570, 모델 코드 수정 0줄)

| End-to-End 워크로드 | 기존 업스트림 베이스라인 | **통합 심 + FlashAttn-2 + 사전 튜닝 FindDB** | 실측 향상 |
|---|---:|---:|---:|
| **FP16 LLM 트랜스포머 학습** (`fwd+bwd`, `seq=1024, d=2048, ffn=5504` SwiGLU + QKV + SDPA) | `816.03 ms` | **`96.47 ms`** | **`8.46×` 고속** |
| **FP16 LLM 프리필 (`fwd`)** (`seq=1024, d=2048, ffn=5504`) | `59.08 ms` | **`34.36 ms`** (`29,800 tok/s/layer`) | **`1.72×` 고속** |
| **4-레이어 FP16 트랜스포머 Top-k 디코드** ([`02_transformer_topk_decode.py`](../examples/02_transformer_topk_decode.py), `d=512`, 128 프리필 + 64 top-k(40) 토큰) | `97.0 tok/s` (`658.7 ms`) | **`121.4 tok/s`** (`527.1–538.3 ms`) | **`+25.2%`** |
| **FP16 AMP CNN 학습** ([`01_cnn_amp_training.py`](../examples/01_cnn_amp_training.py)) | `483.0 img/s` | **`502.6 img/s`** | **`+4.1%`** |
| **콜드 스타트 Conv2d / Stable Diffusion UNet** (**1,449개 형상** 사전 튜닝 MIOpen `gfx803_32`/`36` FindDB, [`rocm/miopen-db/`](../rocm/miopen-db/)) | `1,147 ms` *(콜드 탐색 + DB 읽기 불가 경고)* | **`6.64 ms`** *(사전 FindDB 내장, 36-CU RX 480/580/590 심볼릭 링크)* | **콜드 스타트 스톨 완전 해소** |

### 정직한 하드웨어 한계: D2H 대역폭 실측 감사 (`1.55–1.65 GB/s` vs H2D `10.53 GB/s`)

신뢰할 수 있는 성능 엔지니어링이라면 **뚫지 못하는 벽**도 똑같이 투명하게 기록해야 합니다. ROCm 10.1 환경의 RX 570에서 **H2D 전송은 `10.53 GB/s`** 를 찍는 반면, **D2H 리드백은 `1.55–1.65 GB/s`** 에서 천장이 형성됩니다.

ROCm 10.1 CLR 소스(`rocm-systems@7da43026`, `d2h-staged-copy`와 `h2d-staged-copy`가 `rocblit.cpp:71,146`에서 `enablePin = false`를 유지하고 `rocsettings.cpp:40`이 `GPU_STAGING_BUFFER_SIZE` 기본값을 `1 MiB`로 설정)를 감사하고, RX 570에서 `4 / 16 / 64 MiB` 구간(`.cpu()`, 사전 폴트 `copy_()`, `pin_memory=True` `copy_()`)에 대해 A/B 스윕을 직접 돌려 검증한 결과는 다음과 같습니다.

- **`GPU_STAGING_BUFFER_SIZE`를 `8`이나 `16`으로 올리면 오히려 *역효과*가 납니다:** `GPU_FORCE_BLIT_COPY_SIZE=65536` 유무와 무관하게 **D2H(`1.53 → 1.30–1.43 GB/s`)와 H2D(`7.60 → 5.04 GB/s`)가 둘 다 퇴행**합니다. 버퍼가 커지면 H2D 링 파이프라이닝이 깨지고 CPU 캐시를 넘치게 되기 때문입니다.
- **`1.55–1.65 GB/s`가 실제 구조적 한계인 이유:** 단일 청크 `16 MiB` `pin_memory=True` 복사조차 Polaris/VFIO에서 SDMA 행(hang) 방지를 위해 필수인 `HSA_ENABLE_SDMA=0` 조건 아래에서는 비캐시/WC(Write-Combining) 매핑 GTT의 CPU 리드백과 단일 언롤 컴퓨트 블릿 쓰기(`amd_blit_kernel.cpp:86`) 때문에 **`~1.43–1.55 GB/s`** 에 고정됩니다.
- **실무 가이드:** `GPU_STAGING_BUFFER_SIZE`는 건드리지 말고 기본값(`1 MiB`) 그대로 두며, Polaris/VFIO 환경에서 `HSA_ENABLE_SDMA=1`을 절대 켜지 말고, 학습 루프와 토큰 샘플링 상태를 가급적 GPU 메모리에 유지하세요.

---

## 7. 컴퓨트를 넘어서: 단 $50 카드로 완성한 올인원 Polaris 워크스테이션

이 연산 커널들을 돌리는 똑같은 RX 570 8 GiB 한 장은 렌더링, 3D 복원, 음성인식, 가상화 데스크톱까지 아우르는 검증된 실전 워크스테이션으로 동작합니다. `-mcode-object-version=4`(`256/84`, `$ORIGIN/lib` 심, OIDN ROCm 7.1 격리)로 빌드한 **Blender 5.2.2 LTS Cycles HIP**는 박막 간섭(Thin-Film Interference)과 MNEE 광학 커스틱스(1600×900, 176 spp + OIDN)를 **`52.5초`**, 1080p PBR+Glass+SSS를 **`36.05초`** 에 렌더링합니다. PyTorch 없이 작성한 **네이티브 HIP 2DGS/3DGS 트레이너(`hip_3dgs_v3`)** 는 **`760 MiB` 미만 VRAM**으로 `237,444`개 서펠을 `9.41 it/s`(`29.181 dB` ALCC-PSNR, `6.028 MiB` SPZ)로 학습합니다. 커스텀 **Triton Wave64 `Qwen3-ASR`** 엔진은 **`~199 GB/s`**(피크의 ~90%), `B=8` 기준 **실시간의 `14.3–15.4배`** 속도와 17개 한국어 STT 모델 비교 **1위(`2.08%` CER)** 를 기록했습니다. **`PyTorch 2.15.0+gfx803`**(`torchvision 0.29.2`, `torchaudio 2.11.1`)는 네이티브 C++ `torch.topk`, Wave64 `C10_WARP_SIZE=64`, rocBLAS `_int_mm`과 함께 **AMDGPU VM 폴트 `0`건**으로 동작하며, **공유 macOS Tahoe(`macbox`/`reims-vgpu`, Linux 7.0 `udmabuf` mTHP 가드 `ShmemPmdMapped: 0 kB`, 콜드 부팅 `14초`, GlassBench `27.1 fps`, `60 fps / 8000 kbps` VA-API) + 헤드리스 Xwayland Android GPU**까지 이 한 장의 카드 위에서 공존합니다.

### 한 줄 명령으로 바로 재현하기

위에서 설명한 `r800` addrlib(`imageSupport=1`) ROCr 런타임, 124개 커널 MIT GEMM/GEMV/Split-K 심, 16개 커널 ABI 독립 FlashAttention-2 `.so`, 그리고 1,449개 형상 사전 튜닝 MIOpen FindDB는 모두 공개 GHCR 이미지와 무의존 Rust CLI에 기본 내장되어 있습니다.

```bash
# 1. 환경 변수 보일러플레이트 없이 PyTorch 2.14(:latest) 또는 PyTorch 2.15.0+gfx803(:pytorch2.15) 바로 실행
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render \
  ghcr.io/minpeter/rocm-gfx803:pytorch2.15 \
  python -c "import torch; print(torch.cuda.get_device_name(0), torch.__version__, torch.topk(torch.randn(2,4,device='cuda'), 2))"

# 2. 18항목 하드웨어 + ROCm 10.1 + r800 통합 검증 스위트 실행
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render \
  ghcr.io/minpeter/rocm-gfx803:latest verify-gfx803 --check-r800

# 3. 또는 git clone 없는 단일 바이너리 Rust CLI 설치 (로컬 rootfs 자동 인식 / Docker 자동 폴백)
curl -fsSL https://raw.githubusercontent.com/minpeter/rocm-gfx803/main/cli/install.sh | sh
gfx803 doctor --strict && gfx803 perf && gfx803 report
```

*전체 패치별 하드웨어 RCA 원장 및 소스 빌드 맵은 [`docs/GFX803_ENGINEERING_REFERENCE.md`](GFX803_ENGINEERING_REFERENCE.md)에서, [`Schaka/rocm-gfx803`](https://github.com/Schaka/rocm-gfx803) 업스트림 기여용 PR 패키지는 [`docs/UPSTREAM_PR_PACK.md`](UPSTREAM_PR_PACK.md)에서 확인하실 수 있습니다. 영문판: [`docs/HOW_WE_HIT_4_33_TFLOPS_ON_RX570.md`](HOW_WE_HIT_4_33_TFLOPS_ON_RX570.md).*
