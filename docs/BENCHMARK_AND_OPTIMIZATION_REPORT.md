# RTX 3050 4GB Laptop (`10DE:25AB` + `gpu-unlock`) ComfyUI 최적화 종합 리포트

## 1. 하드웨어 및 소프트웨어 환경

- **GPU**: NVIDIA GeForce RTX 3050 4GB Laptop (`0x25AB10DE`, Ampere GA107, 20 SMs, L2 1 MB, 64-bit GDDR6 @ 7001 MHz) + `Zagitta/gpu-unlock` 2×
- **전력/인터페이스**: Dynamic Boost `45W` (실측 지속 중앙값 `44.5~44.9W`), 부하 시 **PCIe Gen4 x4** (실측 Pinned H2D `6.28 GB/s`)
- **VRAM / 시스템**: 가용 VRAM `3,792 MiB`, CPU Intel Core Ultra 7 155H, RAM `30 GiB` + Swap `30 GiB`, 스토리지 **WD_BLACK SN850X 2TB (PCIe Gen4 x4 NVMe, btrfs)**
- **스택**: `ComfyUI 0.44.0`, `PyTorch 2.14.1+cu130`, `Python 3.13.16`, `Triton 3.8.0`, `comfy-kitchen 0.2.41`, `comfy-aimdo 0.6.0`
- **초기 Baseline 실행 옵션**: `--enable-manager --preview-method auto --use-ck-attention --fast fp16_accumulation`

### 45W 전력 제한 하 실측 커널 상한 (Roofline)

| 연산/대역폭 | 스펙 이론치 (2100 MHz) | 45W 실측 커널 상한 | 비고 |
|---|---:|---:|---|
| FP16 GEMM (FP16 acc) | 43.0 TFLOPS | **12.76 TFLOPS** | ~765 MHz / 39~45W |
| BF16 GEMM (FP32 acc) | 21.5 TFLOPS | **13.06~21.33 TFLOPS** | 정사각 4096³ 21.33 TFLOPS |
| INT8 Linear (`ck.int8_linear` + convrot) | 86.0 TOPS | **27.3~28.5 TOPS** | ~930~1087 MHz / 40~45W |
| INT8 Attention (`--use-ck-attention`) | — | **23.9~25.6 TFLOPS** | ~1600 MHz / 33~42W |
| VRAM D2D Bandwidth | 112.0 GB/s | **104.5 GB/s** | 스펙의 93.3% |
| PCIe Gen4 x4 Pinned H2D | 7.88 GB/s | **6.28 GB/s** | 프로토콜 실효 ~90% |

---

## 2. Anima (`976×1296`, 24 steps, CFG 1.0, `res_multistep/simple`) A/B 결과

| 구성 | 모델 | 옵션 | Cold (s) | **Warm (s)** | Steady (s/it) | Baseline 대비 | VRAM Peak |
|---|---|---|---:|---:|---:|---:|---:|
| **Baseline** | FP16 (3.99 GB) | `--use-ck-attention --fast fp16_accumulation` | 64.47 | **59.99** | 2.423 | 1.00× | 3743 MiB |
| `anima_fp16_sdpa` | FP16 | `--use-pytorch-cross-attention --fast fp16_accumulation` | 75.68 | **59.88** | 2.427 | 1.00× | 3775 MiB |
| `anima_fp16_no_fp16acc` | FP16 (BF16 네이티브) | `--use-ck-attention` (**`fp16_acc` 제거**) | 51.38 | **40.45** | 1.603 | **1.48×** | 3645 MiB |
| `anima_fp16_no_fp16acc_sdpa` | FP16 (BF16 네이티브) | `--use-pytorch-cross-attention` | 51.24 | **41.94** | 1.653 | 1.43× | 3677 MiB |
| `anima_fp16_sdpa_compile_inductor` | FP16 (BF16 네이티브) | SDPA + `TorchCompileModel(inductor)` | 218.30 | **208.63** | 8.510 | 0.29× (회귀) | — |
| **`anima_fp16_ext`** | **FP16 (BF16 네이티브)** | **`--use-ck-attention` + 확장** | **49.18** | **40.07** | **1.549** | **1.50×** | 3709 MiB |
| `anima_int8_base` | `int8convrot` (2.53 GB) | `--use-ck-attention --fast fp16_accumulation` | 50.54 | **40.33** | 1.573 | 1.49× | 2587 MiB |
| `anima_int8_sdpa` | `int8convrot` | `--use-pytorch-cross-attention --fast fp16_accumulation` | 60.11 | **38.40** | 1.527 | 1.56× | 3387 MiB |
| `anima_int8_no_fp16acc` | `int8convrot` | `--use-ck-attention` (**`fp16_acc` 제거**) | 38.46 | **29.72** | 1.171 | **2.02×** | 3225 MiB |
| `anima_int8_no_fp16acc_sdpa` | `int8convrot` | `--use-pytorch-cross-attention` | 39.16 | **30.05** | 1.185 | 2.00× | 3289 MiB |
| `anima_int8_sdpa_compile_inductor` | `int8convrot` | SDPA + `TorchCompileModel(inductor)` | 211.40 | **34.91** | 1.192 | 1.72× (미컴파일 대비 저하) | 2835 MiB |
| **`anima_int8_ext`** | **`int8convrot`** | **`--use-ck-attention` + 확장 (exact GELU)** | **38.86** | **28.27** | **1.099** | **2.12×** | **3193 MiB** |
| **`anima_int8_ext_gelutanh`** | **`int8convrot`** | **`--use-ck-attention` + 확장 (`GELU_TANH=1`)** | **36.82** | **27.37** | **1.068** | **2.19×** | **3193 MiB** |

### Anima 핵심 발견
1. **`--fast fp16_accumulation`의 역효과**: `gpu-unlock` 상태에서는 BF16(FP32 acc)이 이미 2× 언락(21.3 TFLOPS)되어 있는 반면, `--fast fp16_accumulation`을 켜면 모델 가중치가 BF16→FP16으로 강제 전환되면서 상대적으로 느린 FP16acc 커널(11~12.8 TFLOPS)을 타게 됩니다. 이를 끄는 것만으로 **FP16 모델 +48%**, **`int8convrot`(27% BF16 레이어 포함) +36%** 빨라졌습니다.
2. **Attention 비교**: BF16 네이티브 경로에서는 `--use-ck-attention`이 SDPA보다 우세(FP16 +3.7%, int8 +1.1%).
3. **`torch.compile` 분석**:
   - `TorchCompileModel(inductor)` + `--use-ck-attention`: `comfy_kitchen.prequantize_int8_attention`의 `__dlpack__(stream=-1)` 호출 때문에 `TorchRuntimeError` 발생.
   - `TorchCompileModel(cudagraphs)`: `cudaMallocAsync`와 충돌(`checkPoolLiveAllocations` 미지원).
   - `TorchCompileModel(inductor)` + SDPA: `disable_dynamic=True`를 강제하므로 FP16(3.99 GB > 3.79 GB VRAM)은 DynamicVRAM이 꺼져 **208.6초(5.1× 저하)**, `int8convrot`도 3분 컴파일 후 Warm **34.91초**(미컴파일 29.72초보다 오히려 5.2초 느림).
4. **확장 커널 융합 효과 및 품질(PSNR/SSIM)**:
   - `ck.adaln` + in-place `rms_rope_split_half_` + `linear_input_act` residual epilogue 적용으로 **exact GELU 기준 `1.171 → 1.099 s/it` (+6.6%, Warm 28.27s)**, PSNR **37.72 dB** / SSIM **0.9986**.
   - `RTX3050_OPT_ANIMA_GELU_TANH=1` 추가 시 **`1.068 s/it` (+9.6%, Warm 27.37s, Baseline 대비 2.19×)**, PSNR **33.62 dB** / SSIM **0.9964**.

---

## 3. Krea2 Hybrid (`1536×1024`, Raw 2 steps CFG 2.5 → Turbo 6 steps CFG 1.0) A/B 결과

| 구성 | 옵션 | Cold (s) | **Warm (s)** | Raw (s) | Turbo (s / med s/it) | Baseline 대비 | Max RSS / Swap | Major Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** | `--use-ck-attention --fast fp16_accumulation` | 116.72 | **88.42** | 36.45 | 49.84 (8.153) | 1.00× | 22.4G / 6.9G | 1,301,407 |
| `krea2_no_fp16acc` | `--use-ck-attention` | 125.44 | **94.68** | 37.41 | 51.96 (8.170) | 0.93× | — / 3.9G | 740,169 |
| `krea2_sdpa_baseline` | SDPA + `--fast fp16_accumulation` | 134.81 | **101.81** | 42.46 | 57.02 (8.510) | 0.87× | — / 6.1G | 522,510 |
| `krea2_no_fp16acc_sdpa` | SDPA | 139.03 | **111.16** | 39.78 | 64.57 (8.430) | 0.80× | — / 4.2G | 127,487 |
| `krea2_fast_disk` | Baseline + `--fast-disk` | 138.09 | **114.46** | 55.22 | 56.95 (8.250) | 0.77× | 14.3G / 4.9G | 505,677 |
| `krea2_disable_pinned` | Baseline + `--disable-pinned-memory` | 112.48 | **88.96** | 36.21 | 50.92 (8.350) | 0.99× | 9.1G / 0.3G | 20,217 |
| `krea2_cache_none` | Baseline + `--cache-none` | 140.49 | **117.26** | 40.09 | 55.79 (8.190) | 0.75× | 20.2G / 7.5G | 229,030 |
| `krea2_disable_smart_mem` | Baseline + `--disable-smart-memory` | 117.60 | **91.99** | — | — | 0.96× | — | — |
| `krea2_fast_disk_nopinned` | Baseline + `--fast-disk --disable-pinned-memory` | 109.69 | **87.34** | 35.60 | 49.94 (8.204) | 1.01× | 8.2G / 0.9G | 48,766 |
| **`krea2_ext`** | **`--use-ck-attention --fast fp16_accumulation --disable-pinned-memory` + 확장** | **96.57** | **76.45** | **30.70** | **43.94 (7.170)** | **1.16× (Cold 1.21×)** | **9.1G / 0.28G** | **10,708** |
| **`krea2_ext_no_fp16acc`** | **`--use-ck-attention --disable-pinned-memory` + 확장 (공용 옵션)** | **96.20** | **78.32** | **30.94** | **44.44 (7.264)** | **1.13× (Cold 1.21×)** | **5.0G / 1.5G** | **36,458** |

### Krea2 핵심 발견
1. **Attention 비교**: `--use-ck-attention`이 SDPA 대비 **+15~17% (13~16초) 압도적 우세**.
2. **메모리 정책 (30 GiB RAM에서 30.6 GB 하이브리드 모델 운용)**:
   - 기본 설정은 15.2 GB Pinned RAM을 선점해 리눅스 페이지 캐시를 고갈시키고, 결과적으로 **6.9 GiB Swap + 130만 회 Major Page Fault**가 발생합니다.
   - `--fast-disk` 단독 적용은 15.2 GB Pinned RAM과 충돌해 오히려 **114.46초로 악화**.
   - **`--disable-pinned-memory` + `--fast-disk` 조합**(확장이 btrfs/WD_BLACK SN850X를 감지해 자동 활성화)은 15 GB를 리눅스 페이지 캐시로 돌려주어 **Cold -7.0초, Warm -1.1초, Swap -87~96%, Major Faults -96~99%** 달성.
3. **확장 커널 융합 효과**:
   - `krea2/model.py`의 5가지 병목(① FP32 캐스트 RMSNorm+AdaLN → `ck.rms_adaln`, ② FP32 캐스트 QKNorm+RoPE → contiguous in-place `ck.rms_rope_`, ③ 48Q/12KV `repeat_interleave(4)` 제거 → 네이티브 GQA `enable_gqa=True`, ④ Triton `fused_silu_mul_inplace` [1.88×] & `fused_sigmoid_mul_inplace`, ⑤ `wo`/`mlp.down` GEMM epilogue `residual` 융합)을 런타임 패치.
   - Turbo 스텝 **`8.153s → 7.170 s/it` (-1.0s/step, +13.7%)**, 전체 Warm **`88.42s → 76.45s` (-11.97s, +15.7%)**, Cold **`116.72s → 96.57s` (-20.15s, +20.9%)**.
   - 45W 순수 GEMM+Attention 이론 하한(`64.3s`) 대비 전체 파이프라인 효율이 **72.7% → 84.1%**까지 상승.
   - 각 단위 커널은 Stock 대비 FP16 1 ULP 이내(`0.000~0.0078`, GQA `0.0`) 수치 일치를 검증했으며, 출력 이미지는 시각적으로 동등한 고품질 일러스트임을 육안 검증 완료(8스텝 high-shift Flow 모델 특성상 1 ULP 차이에 따른 미세 선화 위치 이동으로 픽셀 단위 PSNR은 15.81 dB / GlobalSSIM 0.865).

---

## 4. ComfyUI 확장 인터셉트 가능성 및 아키텍처 결론

**결론: `ComfyUI/` 소스를 단 한 줄도 수정하지 않고, 외부 ComfyUI 확장(`--extra-model-paths-config`)만으로 런타임 연산 인터셉트 및 커널 융합이 완벽하게 가능합니다.**

- **로드 메커니즘**: `ComfyUI/main.py`는 `--extra-model-paths-config`로 지정된 YAML의 `custom_nodes` 경로를 스캔해 임포트합니다.
- **인터셉트 지점**:
  1. `comfy.storage.fast_storage`: btrfs/컨테이너 `/proc/self/mountinfo` 기반 NVMe 자동 판별 (`--disable-pinned-memory` 시 활성).
  2. `comfy.ldm.cosmos.predict2.{Block, FinalLayer, Attention, torch_attention_op}`: Anima 블록 포워드 가로채기.
  3. `comfy.ldm.krea2.model.{SingleStreamBlock, Attention, LastLayer}`: Krea2 블록/어텐션 포워드 가로채기.
- **안전성**: 학습 모드(`in_training`), 비-CUDA 텐서, `timestep_zero_index`, 커스텀 `attn1_patch` 등 예외 경로는 자동으로 ComfyUI 원본 메서드로 폴백합니다.
