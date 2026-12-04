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

### 2-1. Anima FP16 (`anima-aesthetic-v1.1.safetensors`, 3.99 GB) 기준 비교

| 구성 | 옵션 | Cold (s) | **Warm (s)** | Steady (s/it) | FP16 Baseline 대비 | VRAM Peak |
|---|---|---:|---:|---:|---:|---:|
| **FP16 Baseline** | `--use-ck-attention --fast fp16_accumulation` | 64.47 | **59.99** | 2.423 | 1.00× | 3743 MiB |
| `anima_fp16_sdpa` | `--use-pytorch-cross-attention --fast fp16_accumulation` | 75.68 | **59.88** | 2.427 | 1.00× | 3775 MiB |
| `anima_fp16_no_fp16acc` | `--use-ck-attention` (**`fp16_acc` 제거, BF16 네이티브**) | 51.38 | **40.45** | 1.603 | **1.48×** | 3645 MiB |
| `anima_fp16_no_fp16acc_sdpa` | `--use-pytorch-cross-attention` (BF16 네이티브) | 51.24 | **41.94** | 1.653 | 1.43× | 3677 MiB |
| `anima_fp16_sdpa_compile_inductor` | SDPA + `TorchCompileModel(inductor)` | 218.30 | **208.63** | 8.510 | 0.29× (회귀) | — |
| **`anima_fp16_ext`** | **`--use-ck-attention` + 확장** | **49.18** | **40.07** | **1.549** | **1.50×** | 3709 MiB |

### 2-2. Anima `int8convrot` (`anima-aesthetic-v1.1-int8convrot.safetensors`, 2.53 GB) 전용 비교 (`anima_int8_base` = 1.00× 기준)

| 구성 | 옵션 | Cold (s) | **Warm (s)** | Steady (s/it) | **`int8_base` 대비** | FP16 Baseline 대비 | VRAM Peak |
|---|---|---:|---:|---:|---:|---:|---:|
| **`anima_int8_base` (int8 기준)** | `--use-ck-attention --fast fp16_accumulation` | 50.54 | **40.33** | 1.573 | **1.00×** | 1.49× | 2587 MiB |
| `anima_int8_sdpa` | `--use-pytorch-cross-attention --fast fp16_accumulation` | 60.11 | **38.40** | 1.527 | 1.05× | 1.56× | 3387 MiB |
| `anima_int8_no_fp16acc` | `--use-ck-attention` (**`fp16_acc` 제거**) | 38.46 | **29.72** | 1.171 | **1.36×** | 2.02× | 3225 MiB |
| `anima_int8_no_fp16acc_sdpa` | `--use-pytorch-cross-attention` (`fp16_acc` 제거) | 39.16 | **30.05** | 1.185 | 1.34× | 2.00× | 3289 MiB |
| `anima_int8_sdpa_compile_inductor` | SDPA + `TorchCompileModel(inductor)` | 211.40 | **34.91** | 1.192 | 1.16× (미컴파일 대비 저하) | 1.72× | 2835 MiB |
| **`anima_int8_ext` (확장 기본)** | **`--use-ck-attention` + 확장 (exact GELU)** | **38.86** | **28.27** | **1.099** | **1.43×** | **2.12×** | **3193 MiB** |
| **`anima_int8_ext_gelutanh`** | **`--use-ck-attention` + 확장 (`GELU_TANH=1`)** | **36.82** | **27.37** | **1.068** | **1.47×** | **2.19×** | **3193 MiB** |
| `anima_int8_ext_v2` (실험) | 확장 + `COMBINED_LINEAR=1` (exact GELU) | 36.26 | **28.43** | 1.097 | 1.42× (Warm 동등) | 2.11× | 3187 MiB |
| `anima_int8_ext_v2_gelutanh` (실험) | 확장 + `COMBINED_LINEAR=1` + `GELU_TANH=1` | 34.24 | **27.86** | 1.068 | 1.45× (Warm 소폭 저하) | 2.15× | 3187 MiB |

> **왜 `anima_int8_base`(40.33s)와 `anima_fp16_ext`(40.07s)가 비슷해 보였나?**
> `anima_int8_base`는 `--fast fp16_accumulation`이 켜진 상태라 비양자화 BF16 레이어(27%)에서 36% 속도 페널티를 받았고, `anima_fp16_ext`는 `fp16_accumulation`을 끈 상태(BF16 2× 언락)+확장 적용 수치이기 때문입니다. **동일한 옵션 조건**끼리 비교하면 `int8convrot`이 항상 **1.36~1.49× 빠릅니다** (`59.99s vs 40.33s [1.49×]`, `40.45s vs 29.72s [1.36×]`, `40.07s vs 27.37~28.27s [1.42~1.46×]`).
> 또한 `anima_fp16_ext`의 전체 `1.50×` (`59.99 → 40.07s`) 중 대부분(`59.99 → 40.45s`, `1.48×`)은 `fp16_accumulation` CLI 제거 효과이며, 당시 v1 커널 패치만의 추가 단축은 `0.38s` (`0.95%`)입니다. 동일 체크포인트·동일 CLI에서의 순수 확장 가속은 아래 **6절(v2 A/B)**을 참고하세요.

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
| `krea2_ext_v2_fp16acc` (실험) | 확장 + `COMBINED_LINEAR=1` (`fp16_acc` 유지) | 127.90 | **102.85** | — | — (9.290) | 0.86× (4GB VRAM 스톨) | — | — |
| `krea2_ext_v2_unified` (실험) | 확장 + `COMBINED_LINEAR=1` (공용 옵션) | 124.03 | **106.17** | — | — (9.928) | 0.83× (4GB VRAM 스톨) | — | — |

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
4. **`CombinedLinear` + 블록 프리페치 실험 결과 (4GB VRAM 한계)**:
   - 개별 커널 마이크로벤치마크에서는 `wq+wk+wv+gate` 통합이 -1.8초 이득이었으나, 실제 3.8 GB VRAM에서 블록 2개(각 460 MB)를 동시에 핀 고정하고 `gate+up` 통합 출력(406 MB)을 한 번에 잡으면 VBAR 축출·재폴트 스톨이 발생해 GPU 점유율이 `96.8% → 80.5%`, 전력이 `44.6W → 36.1W`로 떨어지며 `76.45s → 102.85s`로 역행했습니다.
   - 따라서 `RTX3050_OPT_COMBINED_LINEAR`는 **기본값 `0`(비활성)**으로 두고(8GB+ GPU용 실험 토글로만 보존), 4GB 환경에서는 레이어 단위 DynamicVRAM + 커널 융합(v1, `76.45s`/`78.32s`)이 최종 최적임을 실측 확정했습니다.

---

## 4. MOSS-Image-heal (`1024×1024`, 16 steps, CFG 3.0, `euler/simple`) A/B 결과

- **모델 구성**: `moss_image_heal_int8_convrot.safetensors` (5.1 GiB, fused QKV, INT8 ConvRot) + `qwen3.5_9b_w4a8_gptq.safetensors` (6.9 GiB) + `flux2-vae.safetensors` (321 MiB)
- **45W Roofline**: 1 패스 `48.50 TFLOPS` (42블록 GEMM `39.57 TF` + Attention `8.93 TF`), 순수 상주 커널 하한 **`1.75 s/pass`**.

| 구성 | 옵션 | Cold (s) | **Warm (s)** | Sampler (s) | Steady (s/it) | 패스당 (s) | Peak RSS | Available RAM(중앙) | Warm Major Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** | `--use-ck-attention --fast fp16_accumulation` | 84.95 | **64.96** | 63.63 | 3.960 | 1.980 | 12.9 GiB | 8.6 GiB | 23 |
| `moss_existing_ext` | 기존 확장 (`moss_patch` 미적용) | 81.15 | **66.14** | 63.86 | 3.977 | 1.989 | 3.3 GiB | 18.5 GiB | 13 |
| **`moss_opt`** | **확장 + `moss_patch` (`te_cache` + `rope_cache` + Triton `fused_situ`)** | **76.06** (`1.12×`) | **63.14** (`1.03×`) | **61.58** | **3.814** (`1.04×`) | **1.907** (하한의 **91.8%**) | **3.2 GiB** | **18.5 GiB** | **4** |
| `moss_sft_bf16_base` | `moss_image_sft_bf16.safetensors` (10.16 GB) Baseline | 144.11 | — | 126.58 | 7.554 | 3.777 | 17.4 GiB | 3.5 GiB | 1,688 (Cold) |
| **`moss_sft_bf16_opt`** | **`moss_image_sft_bf16` + 확장 (`fused_situ` `6.71×` + `te_cache` + `fast_disk`)** | **130.34** (`1.11×`) | — | **112.94** (`1.12×`) | **6.621** (`1.14×`) | **3.311** (`-467 ms/pass`) | **8.5 GiB** | **12.8 GiB** | — |

### MOSS-Image 핵심 발견
1. **구조 검증 (`heal_int8` vs `sft_int8` vs `sft_bf16`)**: `moss_image_heal_int8_convrot`와 `moss_image_sft_int8_convrot`는 757개 텐서 키·dtype·shape **100% 동일(`0 diffs`)**. `moss_image_sft_bf16` 역시 동일한 42블록 `fused_qkv=True` 구조(`0 shape diffs`, 차이는 `int8_convrot`의 `.weight_scale` 168개 / `.comfy_quant` 168개 / `comfy_attention.config` 42개뿐).
2. **기본 ComfyUI 0.44.0의 높은 기본 최적화 수준**: `comfy/ldm/moss_image/model.py`는 이미 `ck.rms_adaln`, `ck.rms_rope_split_half`, `fused_qkv`, `ffn_up_gate`, `linear_input_act(..., "situ")`, 블록 프리페치 + `malloc_graph`를 기본 내장해 INT8 Baseline부터 45W 순수 커널 하한의 88.4%를 달성합니다.
3. **`TextEmbedder` 정확 캐싱 (`moss_patch.py`)**: `timestep`과 무관한 475 MB BF16 `TextEmbedder`의 매 패스 PCIe 스트리밍(~90 ms/pass)을 `torch.equal` + 가중치/LoRA 서명 LRU 캐시로 제거(`max_diff = 0.0`, `cosine = 1.0`). INT8 기준 45W 커널 하한 효율 **88.4% → 91.8%**.
4. **Triton `fused_situ` 커널 (`6.71×` 가속)**: 비양자화 **`moss_image_sft_bf16`**에서 9개 PyTorch 커널로 실행되던 `situ`를 단일 Triton 패스로 융합해 실측 **`7.554 → 6.621 s/it` (`-0.933 s/it`, `1.14×`, `GlobalSSIM 0.9284`)**, Peak RSS **`17.4 → 8.5 GiB`** 달성.

---

## 5. Anima-2.9B & SDXL Anime (일반 $\epsilon$-pred / v-pred / Flow Matching) A/B 결과

### 5-1. `Gazingstars123/Anima-2.9B` (`Anima-2.9B-preview-v1_int8_convrot.safetensors`, 40블록, `1024×1024`, 24st, CFG 4.0, `er_sde/sgm_uniform`)

| 구성 | Cold (s) | **Warm (s)** | Sampler (s) | Steady (s/it) | Baseline 대비 | 화질 일치도 |
|---|---:|---:|---:|---:|---:|---|
| **Baseline** (`--use-ck-attention --fast fp16_accumulation`) | 90.14 | **79.49** | 78.31 | 3.242 | 1.00× | 기준 |
| `anima29b_opt` (커널 융합 + BF16 복원) | 74.74 | **67.08** | 65.87 | 2.711 | 1.19× | GlobalSSIM 0.9271 |
| **`anima29b_opt_kv` (+ Cross-Attn KV 캐시)** | **72.66** | **61.70** | **60.53** | **2.500** | **1.29× (-17.8s)** | `opt` 대비 **PSNR ∞ dB / SSIM 1.0000** |

### 5-2. SDXL Anime 3종 (`1024×1024`, 25 steps, CFG 5.0 / 5.96)

| 모델 (예측 방식) | 모드 | Cold (s) | **Warm (s)** | Steady (s/it) | Baseline 대비 | 화질 일치도 (vs Base) |
|---|---|---:|---:|---:|---:|---|
| **Animagine XL 4.0** ($\epsilon$-pred)<br>`euler_ancestral / normal`, CFG 5.0 | Baseline (`ck-attn + fp16_acc`) | 53.13 | **38.50** | 1.412 | 1.00× | 기준 |
| | Baseline (`SDPA + fp16_acc`) | 50.88 | **38.23** | 1.398 | 1.01× | — |
| | 구 확장 (`sdxl_patch` 전) | 56.68 | **50.49** | 1.842 | 0.76× (역행 발견→수정) | — |
| | **`sdxl_patch` (통합 6G Pinned + `cudnn_bench=1`)** | 78.00* | **33.74** | **1.247** | **1.14× (-4.8s)** | **PSNR 27.15 dB / SSIM 0.9869** |
| | `sdxl_patch` (`cudnn_bench=0`) | **52.43** | **38.41** | **1.361** | 1.04× (스텝당) | — |
| **NoobAI-XL-Vpred-v1.0** (v-pred)<br>`euler / normal`, CFG 5.0, RescaleCFG 0.7 | Baseline | 55.09 | **39.60** | 1.457 | 1.00× | 기준 |
| | **`sdxl_patch` (`cudnn_bench=1`)** | 81.45* | **34.96** | **1.285** | **1.13× (-4.6s)** | **PSNR 40.65 dB / SSIM 0.9985** |
| **nyaflow-xl-alpha** (Flow Matching)<br>`ModelSamplingSD3(2.5)`, `euler/normal`, CFG 5.96 | Baseline | 54.94 | **39.52** | 1.460 | 1.00× | 기준 |
| | **`sdxl_patch` (`cudnn_bench=1`)** | 80.55* | **34.59** | **1.279** | **1.14× (-4.9s)** | **PSNR 24.11 dB / SSIM 0.9763** |

*\*`cudnn.benchmark=True`는 해상도당 첫 1회 약 24.9초의 탐색 비용이 발생하므로, **동일 해상도로 추가 Warm 6장(총 7장째)**부터 손익분기점을 넘어 1.13~1.14× 가속 이득이 누적됩니다. 단발 생성이나 해상도를 자주 바꾸는 환경에서는 `RTX3050_OPT_SDXL_CUDNN_BENCH=0`으로 끌 수 있으며, 활성화 시에도 `UNetModel.forward` 스코프 안에서만 켜고 `finally:`로 복원합니다.*

---

## 6. v2 추가 연산·파이프라인 최적화 (`ComfyUI 0.47.0`, 동일 `--use-ck-attention` A/B)

동일한 실행 인자(`--use-ck-attention`, `fp16_accumulation` 미사용) 조건에서 순수 `rtx3050-comfy-opt` v2 패치만의 가속 폭을 실측했습니다.

### v2 핵심 추가 최적화
1. **Krea 2 `txtfusion + txtmlp` (`793.9 MB`) + `pe_embedder` 비트 일치 LRU 캐시**: 매 패스 ~800 MB PCIe 스트리밍 및 4블록 텍스트 트랜스포머 재계산 제거.
2. **INT8 ConvRot GEMM `K` 차원 에필로그 분기 법칙 적용**:
   - `K <= 4096` (Attention 출력 투영: Anima `2048`, MOSS `3072`, Krea2 `4096`)은 `linear_input_act(..., residual=x, residual_scale=gate)`가 **+7~15% 빠름** → CFG `B=2` (동일 `timestep` 검증)까지 확대 적용.
   - `K >= 8192` (MLP down/layer2: Anima/MOSS `8192`, Krea2 `14336`)은 epilogue residual 사용 시 split-K GEMM 이탈로 **-10~36% 역행** (`Krea2 mlp.down` `-7.05 ms/블록`) → `addcmul_`로 전환하고 Anima MLP는 `linear_input_act(..., "gelu_tanh")` + `addcmul_`로 분리 (`+2.35 ms/블록`).
3. **Cross-Attention KV 캐시 GPU→CPU 동기화 스톨 절감**: `_forward` 진입 시 역순 LRU로 `torch.equal`을 **최대 1~2회(최근 항목 적중 시 1회)**만 수행(Anima 40→1~2회, SDXL 70→1~2회).
4. **Anima Cross-Attention 하이브리드 분기**: `Lk <= 512` Cross-Attention을 FlashAttention-2 SDPA로 라우팅 (`1.08~1.33×` 가속 + BF16/FP16 정밀도 상승).

### v2 실측 A/B 결과 (`RTX3050_OPT_ENABLE=0` vs `1`, 동일 체크포인트·동일 `--use-ck-attention`)

| 모델 (해상도 / 설정) | 기준선 (`OPT=0`) | v2 최적화 (`OPT=1`) | 순수 확장 가속 | 스텝당 기준 추정 단축 *(s/it × 스텝)* |
|---|---:|---:|---:|---|
| **Anima 2.9B INT8** (`1024×1024`, CFG 4.0, `er_sde/sgm_uniform`) | `2.655 s/it` | **`2.376 s/it`** (`2.467` exact) | **`1.118×`** (`1.076×`) | 28스텝 추정: `74.3s → 66.5s` (**-7.8초**) |
| **Anima v1.1 INT8** (`896×1152`, CFG 4.0, `er_sde/simple`) | `1.927 s/it` | **`1.732 s/it`** (`1.784` exact) | **`1.113×`** (`1.080×`) | 30스텝 추정: `57.8s → 52.0s` (**-5.9초**) |
| **Anima v1.1 BF16** (`896×1152`, CFG 4.0, `er_sde/simple`) | `2.667 s/it` | **`2.545 s/it`** (`2.549` exact) | **`1.048×`** (`1.046×`) | 30스텝 추정: `80.0s → 76.4s` (**-3.7초**) |
| **Krea 2 Raw INT8** (`1024×1024`, CFG 5.5, `euler/simple`) | `11.890 s/it` | **`10.436 s/it`** | **`1.139×`** | 28스텝 추정: `332.9s → 292.2s` (**-40.7초**) |
| **MOSS-Image SFT INT8** (`1024×1024`, CFG 2.5, `er_sde/simple`) | `4.878 s/it` | **`4.630 s/it`** | **`1.054×`** | 25스텝 추정: `122.0s → 115.8s` (**-6.2초**) |
| **SDXL Animagine 4.0** (`1024×1024`, CFG 7.0, `euler_a/normal`) | `1.494 s/it` | **`1.295 s/it`** | **`1.154×`** | 28스텝 추정: `41.8s → 36.3s` (**-5.6초**) |

> *위 표의 오른쪽 열은 Warm 샘플러 `s/it` 실측치에 대표 스텝 수를 곱한 순수 샘플링 추정치(Cold 로드/VAE 시간 제외)입니다. v2 배포 기본값은 `RTX3050_OPT_ANIMA_GELU_TANH=1`이며, exact `erf` GELU가 필요하면 `0`으로 전환할 수 있습니다.*

---

## 7. ComfyUI 확장 인터셉트 가능성 및 아키텍처 결론

**결론: `ComfyUI/` 소스를 단 한 줄도 수정하지 않고, 표준 ComfyUI 커스텀 노드(`ComfyUI/custom_nodes/rtx3050-comfy-opt` 또는 ComfyUI-Manager 설치)만으로 런타임 연산 인터셉트 및 커널 융합이 완벽하게 가능합니다.**

- **로드 메커니즘**: `ComfyUI/main.py`는 `custom_nodes` 디렉터리(및 `--extra-model-paths-config`로 추가 등록된 경로)를 스캔해 `prestartup_script.py`(torch 로드 전)와 `__init__.py`(노드 로드 시)를 자동 실행합니다.
- **공개 배포 안전장치**:
  - **하드웨어·CLI 자동 적응(`hw_detect.py`, `config.py`)**: 일반 실행 시에는 사용자 CLI를 건드리지 않고 무손실 기본값(`ANIMA_GELU_TANH=0`, `SDXL_CUDNN_BENCH=0`, 동적 `MAX_PINNED_MEMORY`)으로 동작하며, `--feature-flag rtx3050_opt` 지정 시 RTX 3050 Laptop(`gpu-unlock`) 풀스피드 프리셋이 활성화됩니다.
  - **원본 함수 소스 해시 검증(`patch_guard.py`)**: 교체 대상 ComfyUI 메서드의 `inspect.getsource()` SHA-256 해시를 검증하여 upstream 업데이트로 시그니처나 동작이 바뀐 경우 조용히 덮어쓰지 않고 해당 패치만 안전하게 건너뜁니다.
- **인터셉트 지점**:
  1. `comfy.storage.fast_storage` & `comfy.model_management.MAX_PINNED_MEMORY`: 동적 Pinned 상한(`rtx3050_opt` 시 5.2 GiB) + btrfs/컨테이너 NVMe `fast_disk` 자동 판별.
  2. `comfy.ldm.cosmos.predict2.{Block, FinalLayer, Attention, torch_attention_op, VideoRopePosition3DEmb}`: Anima / Anima-2.9B 커널 융합 + Cross-Attn KV/RoPE 캐시.
  3. `comfy.ldm.krea2.model.{SingleStreamBlock, Attention, LastLayer, SingleStreamDiT}`: Krea2 커널 융합 + 네이티브 GQA + 텍스트/PE 캐시.
  4. `comfy.ldm.moss_image.model.{Block, MOSSImage.rope, TextEmbedder.forward, situ}` & `comfy.ops.INPUT_ACT_EAGER["situ"]`: MOSS-Image 캐싱, Triton `situ` 융합 및 `proj["o"]` residual 퓨전.
  5. `comfy.ldm.modules.diffusionmodules.openaimodel.UNetModel` & `comfy.ldm.modules.attention.{GEGLU, CrossAttention}`: SDXL 스코프 `fp16_acc`/benchmark, Triton `GEGLU`, 하이브리드 어텐션, Cross-Attn KV 캐시.
  6. `comfy.sd.VAE.decode`: 2D VAE OOM 이력 기반 Tiled Decode 직행.
- **안전성**: 학습 모드(`in_training`), 비-CUDA 텐서, `timestep_zero_index`, 커스텀 `attn1_patch` 등 예외 경로는 자동으로 ComfyUI 원본 메서드로 폴백합니다.

---

## 8. 최종 3-Way 풀 End-to-End 벤치마크 (`vanilla_sdpa` vs `ck_only` vs `full_opt`)

최종 버전(`rtx3050-comfy-opt` + `ComfyUI 0.47.0`)에서 **CLIP 인코딩 → 모델 로드 → 풀 KSampler → 실제 VAE 디코드 → PNG 저장**까지 전 과정을 독립 서브프로세스로 실행하여 3가지 모드를 직접 비교했습니다 (`scripts/bench_3way_e2e.py`, 시드 `20261202`, 원시 데이터: `benchmarks/final_3way_e2e.json`):

1. **`vanilla_sdpa`**: 최적화 미적용 (`RTX3050_OPT_ENABLE=0`, 기본 PyTorch SDPA `attention_pytorch`)
2. **`ck_only`**: ComfyUI `--use-ck-attention`만 단독 적용 (`RTX3050_OPT_ENABLE=0`, `attention_comfy_kitchen_int8`)
3. **`full_opt`**: `rtx3050-comfy-opt` + `--use-ck-attention` 전체 적용 (`RTX3050_OPT_ENABLE=1`, `attention_comfy_kitchen_int8` + 하이브리드 SDPA 라우팅)

### 8.1 생성 시간 / 피크 RAM (`VmHWM`) / 피크 VRAM 비교

| 모델 (해상도 / 스텝 / 설정) | 모드 | 총 E2E (s) | KSampler (s) | Steady `s/it` | VAE (s) | 피크 RAM (GiB) | 피크 VRAM (MiB) | `full_opt` 가속 (E2E / `s/it`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **SDXL Animagine 4.0 FP16**<br>`1024×1024`, 28st, CFG 7.0, `euler_a/normal` | `vanilla_sdpa` | 54.30 | 41.71 | 1.482 | 2.07 | 13.97 | 2,553 | 기준 |
| | `ck_only` | 50.57 | 41.97 | 1.492 | 2.06 | 13.97 | 2,553 | vs `ck`: **1.09×** / **1.15×** |
| | **`full_opt`** | **46.43** | **36.87** | **1.298** | 2.08 | 13.97 | **2,550** | vs `vanilla`: **1.17×** / **1.14×** |
| **Anima v1.1 INT8**<br>`896×1152`, 24st, CFG 4.0, `er_sde/simple` | `vanilla_sdpa` | 59.84 | 51.30 | 2.047 | 2.21 | 5.03 | 2,472 | 기준 |
| | `ck_only` | 58.47 | 51.10 | 2.054 | 1.75 | 5.09 | 2,473 | vs `ck`: **1.14×** / **1.15×** |
| | **`full_opt`** | **51.38** | **44.80** | **1.785** | **1.70** | 5.11 | 2,684 | vs `vanilla`: **1.16×** / **1.15×** |
| **Anima 2.9B INT8**<br>`1024×1024`, 20st, CFG 4.0, `er_sde/sgm_uniform` | `vanilla_sdpa` | 64.78 | 56.87 | 2.714 | 2.17 | 5.47 | 2,473 | 기준 |
| | `ck_only` | 63.71 | 56.84 | 2.737 | 1.82 | 5.49 | 2,473 | vs `ck`: **1.13×** / **1.16×** |
| | **`full_opt`** | **56.57** | **49.49** | **2.359** | **1.75** | 5.52 | 2,747 | vs `vanilla`: **1.15×** / **1.15×** |
| **MOSS-Image SFT INT8**<br>`1024×1024`, 20st, CFG 2.5, `er_sde/simple` | `vanilla_sdpa` | 136.16 | 112.33 | 4.988 | 2.67 | 13.73 | 1,910 | 기준 |
| | `ck_only` | 144.00 | 121.07 | 4.927 | 2.58 | 13.47 | 1,910 | vs `ck`: **1.13×** / **1.06×** |
| | **`full_opt`** | **127.13** | **106.27** | **4.657** | **2.45** | **12.16** | 1,940 | vs `vanilla`: **1.07×** / **1.07×** |
| **Krea 2 Raw INT8**<br>`1024×1024`, 16st, CFG 5.5, `euler/simple` | `vanilla_sdpa` | 242.71 | 216.00 | 11.737 | 13.97 | 14.29 | 2,801 | 기준 |
| | `ck_only` | 227.77 | 212.27 | 11.523 | 3.29 | 14.76 | 2,801 | vs `ck`: **1.21×** / **1.13×** |
| | **`full_opt`** | **187.56** | **172.72** | **10.234** | **3.15** | 18.61 | **2,729** | vs `vanilla`: **1.29×** / **1.15×** |

- **RAM 패턴 해설**:
  - **MOSS-Image**는 `full_opt`에서 피크 RAM이 **13.73 → 12.16 GiB (-1.57 GiB)** 로 오히려 줄어듭니다 (`TextEmbedder` CPU 재할당/오프로드 오버헤드 및 fast_disk 스트리밍 절감 효과).
  - **Krea 2 Raw (16B)** 는 `full_opt`에서 `MAX_PINNED_MEMORY=5.2 GiB` 풀 활용으로 피크 RAM이 `14.29 → 18.61 GiB` (+4.32 GiB) 증가하는 대신, 첫 스텝 로드(`39.98s → 19.35s`)와 전체 E2E 시간을 **-55.15초 (1.29×)** 단축하고 피크 VRAM도 `2,801 → 2,729 MiB`로 오히려 줄입니다.
  - **SDXL / Anima v1.1 / Anima 2.9B**는 피크 RAM 증가가 **+0.00 ~ +0.08 GiB**로 사실상 동일합니다.

### 8.2 최종 출력 PNG 이미지 차이 비교 (`PSNR` / `11×11 Windowed SSIM` / `Global SSIM` / `MAE`)

| 모델 | 비교 쌍 | PSNR (dB) | Windowed SSIM | Global SSIM | MAE (`/255`) | MaxDiff | `>8/255` 픽셀 비율 |
|---|---|---:|---:|---:|---:|---:|---:|
| **SDXL Animagine 4.0** | `full_opt` vs `vanilla_sdpa` | **23.95** | **0.8260** | **0.9780** | **8.24** | 235 | 25.75% |
| | `full_opt` vs `ck_only` | 24.14 | 0.8224 | 0.9791 | 8.12 | 242 | 25.64% |
| | `ck_only` vs `vanilla_sdpa` | 22.89 | 0.7854 | 0.9719 | 9.56 | 243 | 30.45% |
| **Anima v1.1 INT8** | `full_opt` vs `vanilla_sdpa` | **22.52** | **0.8780** | **0.9667** | **8.09** | 246 | 20.98% |
| | `full_opt` vs `ck_only` | 17.74 | 0.7429 | 0.9018 | 15.10 | 252 | 32.52% |
| | `ck_only` vs `vanilla_sdpa` | 17.84 | 0.7523 | 0.9032 | 14.97 | 252 | 32.94% |
| **Anima 2.9B INT8** | `full_opt` vs `vanilla_sdpa` | **24.62** | **0.9057** | **0.9826** | **6.46** | 240 | 18.21% |
| | `full_opt` vs `ck_only` | 25.34 | 0.9007 | 0.9854 | 6.20 | 242 | 18.05% |
| | `ck_only` vs `vanilla_sdpa` | 24.42 | 0.8930 | 0.9818 | 6.74 | 235 | 18.39% |
| **MOSS-Image SFT INT8** | `full_opt` vs `vanilla_sdpa` | **28.51** | **0.9515** | **0.9853** | **4.69** | 182 | 12.45% |
| | `full_opt` vs `ck_only` | 26.53 | 0.9408 | 0.9773 | 5.69 | 204 | 14.21% |
| | `ck_only` vs `vanilla_sdpa` | 27.73 | 0.9503 | 0.9820 | 4.71 | 202 | 12.75% |
| **Krea 2 Raw INT8** | `full_opt` vs `vanilla_sdpa` | 22.99 | 0.7793 | 0.9715 | 8.71 | 229 | 26.75% |
| | `full_opt` vs `ck_only` | 22.90 | 0.8024 | 0.9710 | 8.61 | 247 | 26.78% |
| | `ck_only` vs `vanilla_sdpa` | 23.81 | 0.8046 | 0.9766 | 7.99 | 241 | 25.14% |

- **이미지 품질 핵심 발견**:
  1. `vanilla_sdpa` 대비 이미지 변화의 주원인은 `--use-ck-attention`의 **INT8 SageAttention 양자화 오차**입니다(`ck_only vs vanilla_sdpa` 자체가 PSNR `17.8~27.7 dB`, Global SSIM `0.903~0.982`).
  2. **SDXL / Anima v1.1 / Anima 2.9B / MOSS-Image 4개 모델 모두에서 `full_opt`가 `ck_only`보다 오히려 `vanilla_sdpa`(비양자화 원본)에 더 가깝습니다!** 특히 Anima v1.1에서는 `ck_only` 대비 `full_opt`가 `PSNR 17.84 → 22.52 dB`, `WinSSIM 0.7523 → 0.8780`, `MAE 14.97 → 8.09/255`로 원본 충실도가 크게 회복됩니다. 이는 본 확장의 **하이브리드 어텐션 분기**가 Cross-Attention(`Lk <= 512`)과 소형 시퀀스 어텐션을 INT8 SageAttention 대신 정밀한 FP16/BF16 FlashAttention-2 SDPA로 라우팅하기 때문입니다.
  3. **Krea 2 Raw** 역시 `full_opt`와 `ck_only`의 원본 대비 차이가 `PSNR 22.99 vs 23.81 dB`, `Global SSIM 0.9715 vs 0.9766`으로 동등한 수준이며 전체 구도·색감·노출 분포(`mean 71.1 vs 71.3`)가 일치합니다.

---

## 9. SnapRef 저VRAM 실측 (RTX 3050 4GB)

가용 VRAM `3.70 GiB`, 시스템 RAM `30.9 GiB` 환경에서 측정했습니다.

### 9.1 SnapRef Moss (`96c759c`)

- **참조 인코딩** — `snapref_moss_v1_pre1.safetensors`, `720×720` 참조 2장(`4,050` 토큰, 42개 레이어). 인코딩 VRAM 피크가 **약 `4.27 GiB` (OOM) → `330.2 MiB`**로 줄었으며, 인코딩 종료 후 기준선으로 복귀했습니다. 레이어별 K/V 스트리밍 피크는 **`93.9 MiB`**였습니다.
- **ComfyUI 28스텝 생성** — 참조 1장, `isnetis` 배경 제거, 약 `1,062~1,080` 키, K/V 약 `523~532 MB`, `rogues=0`. `malloc_graph` 기록 중에는 `proj["o"]` 잔차 융합을 우회해 in-place 갱신을 유지합니다.

| 모델 | 샘플링 (s/it) | 참조 인코딩 (s) | E2E (s) |
|---|---:|---:|---:|
| MOSS-Image INT8 ConvRot | **4.16~4.18** | 2.1~3.9 | 128.9~136.1 |
| MOSS-Image SFT BF16 (`9.7 GB`, `fast_disk=True`) | 7.07 | 6.9 | — |

### 9.2 SnapRef Anima (`a5a817c`)

`832×1216` 참조, `snapref_v2a.safetensors`, 28스텝 생성 결과입니다.

| 모델 | 샘플링 A/B (s/it) | 최적화 적용 시간 |
|---|---:|---|
| Anima base v1.0 BF16 (`3988 MB`) | 약 2.91~2.95 → **2.75~2.81** | E2E `82.6 s` |
| Anima aesthetic v1.1 INT8 ConvRot (`2526 MB`) | 2.12 (`generic`) → **2.07** (`--feature-flag rtx3050_opt`) | KSampler `57 s`, E2E `61.7 s` |

**Anima base v1.0 BF16 독립 8스텝 A/B**

| 설정 | 샘플링 (s/it) | 피크 VRAM (MiB) |
|---|---:|---:|
| stock | 2.962 | — |
| `rtx3050_opt`, K/V 예산 `1100 MiB` | **2.910** | 1588 |
| `rtx3050_opt`, K/V 예산 `500 MiB` (CPU 오프로드) | 2.996 | **1025.5** |

`500 MiB` 설정의 피크 VRAM은 `1100 MiB` 설정 대비 약 `563 MiB` 줄었으며 결과는 비트 단위로 일치했습니다.
