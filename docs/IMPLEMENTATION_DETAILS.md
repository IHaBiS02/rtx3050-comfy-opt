# `rtx3050-comfy-opt` 코드별 구현 상세 및 설계 이유

이 문서는 `rtx3050-comfy-opt` 확장의 각 파일·함수별로 **어떤 병목이나 버그 때문에 만들었는지(원인)**, **왜 지금의 구조로 구현했는지(설계 이유)**, 그리고 **실험 후 기각한 대안과 안전 폴백 조건**을 정리한 기술 문서입니다.

모든 패치는 **ComfyUI 원본 소스(`ComfyUI/`)를 단 한 줄도 수정하지 않고**, ComfyUI-Manager 표준 커스텀 노드 진입점(`prestartup_script.py`, `__init__.py`)을 통해 런타임에 적용됩니다.

---

## 0. 대상 하드웨어 병목 요약 (설계의 전제)

이 확장의 모든 설계는 **RTX 3050 4GB Laptop (`0x25AB10DE` + `Zagitta/gpu-unlock` 2×)** 실측 Roofline에 근거합니다.

| 자원 | 실측 상한 | 설계에 미친 핵심 제약 |
|---|---:|---|
| **VRAM** | `3,792 MiB` | 대형 모델(Anima 4GB, MOSS 5.1GB, SDXL 5.1GB, Krea2 14GB)이 VRAM을 초과하므로 **DynamicVRAM(VBAR) 스트리밍과 피크 활성 메모리 절감**이 최우선 |
| **VRAM 대역폭** | `104.5 GB/s` (64-bit GDDR6) | Elementwise 체인(Norm, AdaLN, RoPE, SwiGLU, SiTU, Residual)의 중간 텐서 읽기/쓰기가 속도를 크게 깎음 → **커널 융합·in-place 연산**이 큰 효과 |
| **PCIe Gen4 x4** | `6.28 GB/s` (Pinned H2D) | 불필요한 가중치 재전송(예: MOSS `TextEmbedder` 475 MB)이나 블록 단위 과잉 프리페치가 즉시 스톨로 직결 |
| **연산 (45W TDP)** | INT8 `28 TOPS`, BF16 `21.3 TFLOPS`, FP16(fp16acc) `12.8 TFLOPS` | `gpu-unlock` 환경에서는 **BF16(FP32 누적)이 FP16(FP16 누적)보다 빠르거나 동등**하며, INT8 ConvRot은 BF16 대비 ~1.5× 빠름 |
| **시스템 RAM / 스토리지** | `30 GiB RAM` + Gen4 NVMe (`btrfs`) | 14~28 GB 모델을 Pinned RAM에 잠그면 OS 페이지 캐시가 고갈되어 스왑 스레싱 발생 |

---

## 1. `prestartup_script.py` — `torch` 로드 전 CLI 인자 자동 보정

### 인터셉트 지점
- ComfyUI `main.py`는 `torch`와 `comfy.model_management`를 임포트하기 **전에** 각 커스텀 노드의 `prestartup_script.py`를 실행합니다.
- 이 시점에 `comfy.cli_args.args`를 직접 수정합니다.

### 원인 & 이렇게 구현한 이유
1. **`--fast fp16_accumulation` 자동 제거 (`RTX3050_OPT_DISABLE_FP16_ACC=1`)**
   - **원인**: `comfyui-launch`에 `--fast fp16_accumulation`이 켜져 있으면 ComfyUI가 BF16 모델(Anima 등)을 FP16으로 강제 전환하고 FP16 누적 GEMM을 호출합니다. `gpu-unlock` RTX 3050에서는 BF16(FP32 누적)이 이미 2× 언락(21.3 TFLOPS)되어 있는 반면 FP16 누적 커널은 12.8 TFLOPS에 머물러 **Anima FP16이 48%, INT8(비양자화 27% 레이어)이 36% 느려지는 역효과**가 발생했습니다.
   - **구현 이유**: 사용자가 실행 스크립트를 고치지 않아도 `args.fast.discard(PerformanceFeature.Fp16Accumulation)`로 자동 해제해 BF16 네이티브 경로를 복원합니다. (`model_management`가 임포트되기 전이어야 `ALLOW_FP16_ACCUMULATION` 설정에 반영되므로 반드시 `prestartup_script.py` 단계에서 처리해야 합니다.)
2. **Pinned RAM 5.2 GiB 상한 캡 + 파일 크기 기반 `fast_disk` (`storage_patch.py`, `RTX3050_OPT_MAX_PINNED_GB=5.2`)**
   - **원인**: 리눅스 30 GiB RAM + 30 GiB Swap 환경에서 ComfyUI 기본 공식(`model_management.py:1651`)은 `MAX_PINNED_MEMORY = 26 GiB`를 할당해 Krea2/MOSS 실행 시 OS 페이지 캐시를 고갈시켰습니다. 반대로 `--disable-pinned-memory`를 전역으로 켜면(0 GiB) Krea2/MOSS는 쾌적하지만, 매 스텝 2.2 GB를 1.2초 만에 스트리밍해야 하는 **SDXL은 PCIe H2D 대역폭이 6.28 → 3.2 GB/s로 떨어지며 GPU 점유율이 `98.3% → 81.5%`로 하락(`1.24 → 1.43 s/it`)**했습니다.
   - **구현 이유**: `MAX_PINNED_MEMORY`를 **`5.2 GiB`**로 상한 캡하고, `btrfs` NVMe `fast_disk=True`를 **파일 크기 `>= 7.2 GB` (`Qwen3.5-9B`, `MOSS SFT BF16`, `Krea2 Raw/Turbo`)에만 자동 활성화**했습니다. 그 결과 SDXL(`6.5~7.1 GB`, UNet `4.9 GB`)은 6.28 GB/s Pinned DMA를 유지해 **`33.7s` (`1.247 s/it`)**를 달성하면서도, Krea2/MOSS 대형 모델은 OS 페이지 캐시로 스트리밍되어 스왑 폭주 없이 공존합니다. (극단적으로 낮은 RSS가 필요하면 `RTX3050_OPT_DISABLE_PINNED=1`로 전면 비활성도 가능)
3. **`--use-ck-attention` 자동 활성 (`RTX3050_OPT_AUTO_CK_ATTN=1`)**
   - **원인**: Krea2/MOSS-Image의 긴 시퀀스(`L = 4096~6144`, `head_dim = 128`)에서 `comfy-kitchen` INT8 어텐션이 PyTorch SDPA 대비 **+15~23%** 빠릅니다.
   - **구현 이유**: 사용자가 다른 어텐션 플래그(`--use-pytorch-cross-attention`, `--use-sage-attention` 등)를 명시하지 않은 경우에만 기본으로 켭니다.

---

## 2. `rtx3050_opt/storage_patch.py` — Linux `btrfs`/컨테이너 NVMe `fast_disk` 버그 수정

### 인터셉트 지점
- `comfy.storage.fast_storage(path)` 함수를 래핑(monkey-patch)합니다.

### 원인
- ComfyUI 내장 `comfy.storage.fast_storage(path)`는 `os.stat(path).st_dev`로 장치 번호(`major:minor`)를 얻어 `/sys/dev/block/{major}:{minor}`에서 NVMe 고속 SSD 여부를 판별합니다.
- 하지만 **Linux `btrfs` 서브볼륨(및 Distrobox/Podman/Docker 컨테이너 마운트)** 환경에서는 커널이 가상 장치 번호 **`major = 0`**을 반환합니다. `/sys/dev/block/0:XX`는 존재하지 않으므로, 고속 PCIe Gen4 NVMe(WD_BLACK SN850X)인데도 `fast_storage()`가 `None`(`fast_disk=False`)을 반환하는 버그가 있었습니다.

### 이렇게 구현한 이유
1. **원본 우선 호출**: 먼저 ComfyUI 원본 `orig_fast_storage(path)`를 호출해 정상 판별(`ext4` 등)이면 그대로 반환합니다.
2. **`/proc/self/mountinfo` 역추적 (`_resolve_mount_source`)**: 원본이 `None`을 반환한 경우에만 `/proc/self/mountinfo`에서 가장 긴 prefix 매칭 마운트 포인트의 실제 블록 장치(`/dev/nvme1n1p2` 등)를 찾고, ComfyUI 자체 `_physical_block_devices` / `_fast_nvme` 로직을 재사용해 고속 NVMe 여부를 판별합니다.
3. **`DISABLE_PINNED_MEMORY` 조건부 가드 (핵심 A/B 발견)**:
   - 실측 결과, Pinned RAM이 켜진 상태에서 `fast_disk=True`만 켜면 15 GB Pinned RAM이 페이지 캐시를 굶겨 Krea2가 **`88.4s → 114.5s`로 오히려 악화**되었습니다.
   - 따라서 `mm.DISABLE_PINNED_MEMORY`가 `True`일 때(또는 `RTX3050_OPT_FORCE_FAST_DISK=1` 명시 시)에만 `btrfs` NVMe를 `fast_disk=True`로 반환하도록 안전장치를 두었습니다.
4. **OS 호환성**: `platform.system() != "Linux"`면 설치를 건너뛰어 Windows/macOS의 ComfyUI 네이티브 감지 로직을 건드리지 않습니다.

---

## 3. `rtx3050_opt/triton_kernels.py` — 64-bit GDDR6 대역폭 절감용 커스텀 Triton 커널

### 원인
- RTX 3050 Laptop의 64-bit GDDR6(`104.5 GB/s`)에서 PyTorch의 분리된 elementwise 연산 체인은 중간 텐서를 VRAM에 쓰고 다시 읽느라 큰 시간을 낭비합니다.
  - Krea2 SwiGLU `F.silu(gate).mul_(up)`: 203 MB 텐서를 두 번 읽고 쓰며 203 MB 추가 할당.
  - Krea2 Gated Attention `out * F.sigmoid(gate)`: 76 MB 텐서를 두 번 읽고 쓰며 추가 할당.
  - MOSS-Image `situ(hidden, gate)`: `(4*tanh(g/4)*sigmoid(g)) * (25*tanh(h/25))`가 **9개의 개별 PyTorch 커널**로 쪼개져 블록당 13.1 ms 소모.

### 이렇게 구현한 이유
1. **`_silu_mul_inplace_kernel` (`fused_silu_mul_inplace`)**:
   - `gate`와 `up`을 FP32로 한 번 로드 → `silu(g) * u` 계산 → `gate` 버퍼에 **in-place** 저장.
   - 추가 할당 `0`, 메모리 트래픽 절반(실측 **`1.88×` 가속**).
2. **`_sigmoid_mul_inplace_kernel` & `_sigmoid_mul_inplace_2d_kernel` (`fused_sigmoid_mul_inplace`)**:
   - `out = out * sigmoid(gate)`를 단일 패스 in-place로 처리.
   - `CombinedLinear` 활성화 시 `gate`가 `qkvg.split(..., dim=-1)`로 인해 비연속(strided) 뷰가 되더라도 `.contiguous()` 복사(95 MB)를 만들지 않도록 **2D strided 커널**을 함께 구현했습니다.
3. **`_situ_two_kernel` & `_situ_packed_kernel` (`fused_situ`, `fused_situ_packed`)**:
   - `tl.extra.cuda.libdevice.tanh`와 `tl.sigmoid`를 FP32 레지스터 안에서 단일 패스로 계산.
   - packed `[hidden | gate]` 버전은 `chunk(2, dim=-1)` 복사 없이 행(row) 오프셋으로 양쪽을 동시에 읽어 **PyTorch eager 대비 `6.71×` 가속 (`13.06 ms → 1.95 ms`)**.
4. **안전 폴백**: Triton 미설치, CPU 텐서, 비표준 stride 등 조건 미충족 시 자동으로 PyTorch 구현으로 폴백합니다.

---

## 4. `rtx3050_opt/anima_patch.py` — Anima / Cosmos-Predict2 DiT 커널 융합

### 인터셉트 지점
- `comfy.ldm.cosmos.predict2.{Block.forward, FinalLayer.forward, Attention.__init__, Attention.compute_qkv, torch_attention_op, MiniTrainDIT._forward}`

### 원인 & 이렇게 구현한 이유
1. **`ck.adaln` 융합 (`Block.forward`, `FinalLayer.forward`)**:
   - **원인**: 원본은 `LayerNorm(x) * (1 + scale) + shift`를 3~4개의 별도 커널과 중간 텐서로 실행했습니다.
   - **구현 이유**: `comfy_kitchen.adaln` 단일 CUDA 커널로 대체해 Self-Attn / Cross-Attn / MLP / FinalLayer 전체의 정규화+변조 메모리 트래픽을 3× 줄였습니다.
2. **In-place `ck.rms_rope_split_half_` (`Attention.compute_qkv`)**:
   - **원인**: 원본 QK-Norm + RoPE가 새 텐서를 매번 할당하고 복사했습니다.
   - **구현 이유**: 추론 시 연속 텐서 Q/K에 대해 `ck.rms_rope_split_half_` in-place 커널을 사용해 할당과 쓰기를 절반으로 줄였습니다(`CombinedLinear` 시에는 split 뷰용 `rms_rope_split_half1_` 분기 지원).
3. **선택적 GEMM 에필로그 잔차 융합 & `K` 차원 분기 법칙**:
   - **원인**: RTX 3050 INT8 ConvRot GEMM 마이크로벤치마크 결과, **`K <= 4096`** (`self_attn.output_proj` / `cross_attn.output_proj`, `K=2048`)에서는 `linear_input_act(..., residual=x, residual_scale=gate)`가 `+0.47 ms/블록`(`1.114×`) 빠르지만, **`K >= 8192`** (`mlp.layer2`, `K=8192`)에서는 epilogue residual 추가 시 split-K GEMM에서 이탈해 **`-1.96 ms/블록` 역행**합니다.
   - **구현 이유**:
     - `MiniTrainDIT._forward` 진입 시 `timesteps` 동일성(`uniform_t`)을 1회 검증해 **`B=1`뿐만 아니라 CFG 배치 `B=2`에서도** `self_attn` / `cross_attn`에 GEMM residual 퓨전을 활성화합니다.
     - `mlp.layer2` (`K=8192`)에는 `residual=`을 넘기지 않고 `linear_input_act(layer2, h, "gelu_tanh")` + `x_flat.addcmul_(...)` 조합을 사용해 **`+2.35 ms/블록` (`13.27 → 10.93 ms`)** 가속합니다(`RTX3050_OPT_ANIMA_GELU_TANH=0`으로 exact `erf` GELU 전환 가능).
4. **하이브리드 어텐션 분기 (`RTX3050_OPT_ANIMA_HYBRID_ATTN=1`) & Zero-overhead `.transpose()` (`fast_torch_attention_op`)**:
   - **원인**: Anima Cross-Attention (`Lq=4096`, `Lk <= 512`)에서 PyTorch FlashAttention-2 SDPA가 `ck_int8`보다 **`1.08~1.33×` 빠르면서** INT8 양자화 오차도 없습니다.
   - **구현 이유**: `Lk <= 512 and Lk != Lq`인 Cross-Attention은 `attention_pytorch`로 자동 라우팅하고, 대형 Self-Attention(`4096×4096`)만 `ck_int8`를 유지합니다.
5. **동기화 없는 Cross-Attention `(k, v)` 비트 완전 일치 LRU 캐시 (`RTX3050_OPT_ANIMA_CACHE_KV=1`)**:
   - **원인**: 블록마다 `torch.equal()`을 호출하면 패스당 28~40회 CUDA 스트림 동기화(`cudaStreamSynchronize`)가 발생해 CPU 커널 룩어헤드와 비동기 `offload_stream`이 끊깁니다.
   - **구현 이유**: `MiniTrainDIT._forward` 최상단에서 역순 LRU로 `context`를 조회(빈 캐시 0회, 최근 항목 적중 1회, 두 번째 후보까지 비교 시 최대 2회)해 정수 ID(`_rtx3050_ctx_id`)를 부여하고, 각 블록은 `k_input is ctx_ref` 확인 후 O(1) 딕셔너리 조회만 수행합니다(스톨 40→0~2회, `PSNR = ∞ dB`).
6. **확장성**: 블록 수(`num_blocks`)를 하드코딩하지 않으므로 28블록 Anima-2B(`1.113×`)뿐 아니라 **40블록 `Anima-2.9B`(`1.118×`)에도 자동 적용**됩니다.

---

## 5. `rtx3050_opt/krea2_patch.py` — Krea 2 SingleStreamDiT 커널 융합

### 인터셉트 지점
- `comfy.ldm.krea2.model.{SingleStreamBlock.forward, Attention.forward, LastLayer.forward, SingleStreamDiT._forward}`

### 원인 & 이렇게 구현한 이유
1. **FP32 캐스트 제거 + Scale Folding `ck.rms_adaln`**:
   - **원인**: 원본 Krea2는 RMSNorm과 AdaLN을 위해 75 MB 활성 텐서를 FP32(150 MB)로 업캐스트한 뒤 `norm(x) * (1 + scale) + shift`를 여러 커널로 수행했습니다.
   - **구현 이유**: Krea2의 `RMSNorm` 가중치가 `(1 + ns)` 형태이므로 대수적으로 전개해:
     $$(1 + s)(1 + ns) = 1 + (s + ns + s \cdot ns)$$
     유효 스케일 `eff_scale = s + ns + s * ns`를 구해 **`ck.rms_adaln` 단일 커널**로 대체했습니다. (FP32 업캐스트 제거, 오차 1 ULP 이내)
2. **In-place `ck.rms_rope_`**:
   - **원인**: 원본 QKNorm + RoPE가 FP32 업캐스트 및 새 텐서 할당을 수행했습니다.
   - **구현 이유**: `(B, L, H, D)` 레이아웃에서 `ck.rms_rope_`를 in-place 실행해 메모리 트래픽과 피크 VRAM을 크게 줄였습니다.
3. **네이티브 GQA (`enable_gqa=True`, `RTX3050_OPT_KREA2_GQA=1`)**:
   - **원인**: Krea2는 48 Q-head / 12 KV-head (4:1 GQA) 구조인데, 원본은 매 블록 `k.repeat_interleave(4)`와 `v.repeat_interleave(4)`로 KV 텐서를 4배 복제(블록당 수십 MB 복사)했습니다.
   - **구현 이유**: `optimized_attention_masked(..., enable_gqa=True)`를 활성화해 KV 복제를 완전히 제거했습니다(`max_abs_diff = 0.0` 완전 일치).
4. **Triton `fused_silu_mul_inplace` & `fused_sigmoid_mul_inplace`**:
   - `mlp.gate`/`mlp.up` SwiGLU와 어텐션 게이트 `out * sigmoid(gate)`를 단일 패스 in-place로 융합했습니다.
5. **선택적 GEMM 에필로그 잔차 융합 (`attn.wo`만 적용, `mlp.down`은 `addcmul_`)**:
   - `attn.wo` (`K=4096`)는 `uniform_t` (CFG `B=2` 포함) 조건에서 `linear_input_act(..., residual=x, residual_scale=pregate)`로 융합해 `+0.38 ms/블록` 가속합니다.
   - 반면 `mlp.down` (`K=14336`)은 INT8 ConvRot epilogue residual 적용 시 split-K GEMM 이탈로 **`-7.05 ms/블록` (`19.61 → 26.66 ms`) 역행**하므로, in-place `x.addcmul_()`를 유지합니다.
6. **`txtfusion + txtmlp` (`793.9 MB`) + `pe_embedder` 비트 일치 LRU 캐시 (`RTX3050_OPT_KREA2_CACHE_TEXT=1`, `RTX3050_OPT_KREA2_CACHE_PE=1`)**:
   - **원인**: `model_base.Krea2`는 `extra_conds`에서 텍스트 어댑터를 사전 계산하지 않아, `timestep`과 무관한 `txtfusion` (`686.9 MB`) + `txtmlp` (`107.0 MB`) = **`793.9 MB`**가 매 패스마다 PCIe로 스트리밍되며 4블록 트랜스포머를 재계산하고 있었습니다.
   - **구현 이유**: `_krea2_txt_weight_signature()` + `torch.equal` 기반 2-entry LRU(48 MiB 예산)로 `txtfusion+txtmlp` 출력을 정확 캐싱하고, `pe_embedder(pos)`도 `(bs, txtlen, h, w, ref_shapes)` 키로 캐싱했습니다(`Krea2 Raw` `11.890 → 10.436 s/it`, `1.139×`).
7. **기각된 실험 — `CombinedLinear` + 블록 프리페치 (`RTX3050_OPT_COMBINED_LINEAR`, 기본값 `0`)**:
   - **원인**: 이론상 `wq+wk+wv+gate` 통합과 `mlp.gate+up` 통합은 ConvRot 양자화 횟수를 4회→1회, 2회→1회로 줄여주지만, **4 GB VRAM에서는 블록 2개(각 460 MB)를 동시에 핀 고정 + 406 MB 통합 SwiGLU 출력을 한 번에 점유하면서 VBAR 축출·재폴트 스톨**이 발생했습니다(GPU 점유율 `96.8% → 80.5%`, 전력 `44.6W → 36.1W`, Warm **`76.45s → 102.85s` 역행**).
   - **구현 이유**: 8 GB 이상 VRAM GPU를 위한 실험 토글로만 코드를 보존하고 **기본값을 `False`**로 잠갔습니다.

---

## 6. `rtx3050_opt/moss_patch.py` — MOSS-Image 정확 캐싱 및 Triton `situ` 융합

### 인터셉트 지점
- `comfy.ldm.moss_image.model.{TextEmbedder.forward, MOSSImage.rope, situ}`
- `comfy.ops.INPUT_ACT_EAGER["situ"]`

### 원인 & 이렇게 구현한 이유
1. **기본 ComfyUI 코드의 특성**:
   - `ComfyUI 0.44.0`의 `moss_image/model.py`는 이미 `ck.rms_adaln`, `ck.rms_rope_split_half`, `fused_qkv`, `ffn_up_gate`, `linear_input_act(..., "situ")`, 블록 프리페치 + `malloc_graph`를 내장해 Baseline부터 45W 커널 하한(`1.75 s/pass`)의 **88.4%**를 쓰고 있었습니다.
2. **`TextEmbedder` 비트 일치 정확 LRU 캐시 (`RTX3050_OPT_MOSS_CACHE_TE=1`)**:
   - **원인**: 실제 포워드 프로파일링 결과, `timestep` 및 노이즈 잠재변수 `x`와 완전히 무관한 **475 MB BF16 `TextEmbedder`**(`proj` + 2 `TextBlock`)가 매 패스마다 PCIe로 스트리밍되며 **패스당 ~90 ms**를 쓰고 VRAM에서 DiT 블록 4개를 밀어내고 있었습니다.
   - **구현 이유**:
     - 최대 4개 엔트리(CFG의 `pos`/`neg` 교차 호출 커버), 최대 16 MiB VRAM 예산의 LRU 캐시를 구현했습니다.
     - 해시 충돌 가능성을 없애기 위해 입력 텐서(`x`, `pe`, `mask`)에 대해 GPU **`torch.equal` 완전 일치 검사**를 수행합니다(512 KB 기준 0.015 ms, 오차 `0.0`).
     - LoRA 적용/해제나 가중치 변경을 놓치지 않도록 `_te_weight_signature()`로 파라미터 ID, `weight_function`/`bias_function`을 검증하며, `torch.inference_mode()`에서 `p._version` 접근 시 발생하는 `RuntimeError`를 피하기 위해 `0 if p.is_inference() else p._version` 가드를 적용했습니다.
     - `in_training`, 커스텀 `patches`, 초대형 입력(`> 4 MiB`) 시 자동으로 캐시를 우회합니다.
3. **`MOSSImage.rope` 주파수 테이블 캐시 (`RTX3050_OPT_MOSS_CACHE_ROPE=1`)**:
   - `(h, w, text_len, device, ref_shapes, f_offset, rope_options)` 튜플을 키로 LRU(4개) 캐싱해 매 패스 `3.2 ms`의 삼각함수 계산을 제거했습니다(`max_diff = 0.0`).
4. **Triton `fused_situ` 패치 (`RTX3050_OPT_TRITON=1`)**:
   - `TextBlock`과 비양자화 BF16/FP16 MOSS 체크포인트의 `situ`를 `fused_situ` / `fused_situ_packed`로 교체해 `6.71×` 가속(BF16 모델 기준 패스당 `-467 ms`).
5. **선택적 `proj["o"]` 잔차 에필로그 융합 (`RTX3050_OPT_MOSS_FUSE_RESIDUAL=1`)**:
   - `proj["o"]` (`K=3072`)는 조건 충족 시 `linear_input_act(..., residual=x, residual_scale=mod[2])`로 잔차를 융합합니다.
   - **`malloc_graph` 기록 가드** — `comfy.model_prefetch.MALLOC_GRAPHS`에서 현재 스레드의 그래프가 `_comfy_active`이면 원본 블록 경로로 폴백해 `MOSSImage._forward`가 요구하는 `x`의 in-place 갱신과 스토리지를 보존합니다. SnapRef Moss / SLG 혼용 시 out-of-place 융합으로 발생하던 `Comfy model compiler graph breaks: 1, rogues: 2` 및 `RuntimeError: aimdo memory compile error`를 방지합니다.
   - 반면 `ffn_down` (`K=8192`)에 잔차 에필로그를 얹으면 split-K GEMM 이탈(`-0.98 ms/블록`)이 발생하므로 `ffn_down`은 ComfyUI의 in-place `addcmul_`를 유지합니다.
6. **기각된 실험 — 기타 MOSS `Block` 내부 커널 변경**:
   - `ck.int8_linear_rms_modulated` + `shift @ W^T`: `convrot=True` 경로에서 `7.8 ms → 50.0 ms`로 급락해 기각.
   - `ck.rms_rope_split_half1_` (in-place): strided `qkv.chunk(3)` 뷰에 대한 2회 비연속 커널 실행으로 42블록 기준 `43.8 ms → 50.8 ms` (`-7.0 ms`) 느려져 기각.

---

## 7. `rtx3050_opt/nodes.py` 및 `config.py`, `__init__.py`

- **`__init__.py`**: 각 패치(`storage_patch`, `anima_patch`, `krea2_patch`, `moss_patch`, `snapref_moss_patch`, `snapref_anima_patch` 등)를 개별 `try/except`로 격리 로드해, 향후 ComfyUI 업데이트로 특정 모델 모듈 구조가 바뀌더라도 나머지 패치와 ComfyUI 부팅에 영향이 없도록 했습니다.
- **`config.py`**: 모든 패치와 세부 커널을 `RTX3050_OPT_*` 환경 변수로 즉시 켜고 끌 수 있도록 중앙 관리합니다.
- **`nodes.py` (`RTX3050RegionalCompile`)**: ComfyUI 기본 `TorchCompileModel`은 `disable_dynamic=True`를 강제해 4 GB VRAM에서 OOM/5× 속도 저하(`208.6s`)를 일으키고 `--use-ck-attention`과 충돌합니다. 따라서 기본 자동 컴파일은 채택하지 않고, 필요 시 블록 단위로만 컴파일할 수 있는 선택형 노드로만 제공합니다.

---

## 8. `rtx3050_opt/sdxl_patch.py` — SDXL U-Net ($\epsilon$-pred / v-pred / Flow Matching 공용)

### 인터셉트 지점
- `comfy.ldm.modules.diffusionmodules.openaimodel.UNetModel.forward`
- `comfy.ldm.modules.attention.{GEGLU.forward, CrossAttention.forward}`

### 원인 & 이렇게 구현한 이유
1. **스코프 한정 `allow_fp16_accumulation = True` (`UNetModel.forward`)**:
   - **원인**: `prestartup_script.py`가 Anima(BF16)를 위해 `--fast fp16_accumulation`을 전역 해제하면, FP16으로 실행되는 SDXL은 `gpu-unlock`의 2× FP16 누적 경로를 타지 못해 **`38.50s → 50.49s` (+31% 역행)**이 발생했습니다.
   - **구현 이유**: `UNetModel.forward` 진입 시 `x.dtype == torch.float16`이면 `torch.backends.cuda.matmul.allow_fp16_accumulation = True`를 켜고 `finally:`에서 즉시 복원해, **Anima BF16에는 전혀 영향을 주지 않으면서 SDXL의 2× FP16 Tensor Core 속도를 복원**합니다.
2. **Triton `fused_geglu_packed` (`GEGLU.forward`, `triton_kernels.py`)**:
   - **원인**: SDXL의 70개 `BasicTransformerBlock`이 매 패스 `x * F.gelu(gate)`로 40.2 ms의 메모리 대역폭을 소비했습니다.
   - **구현 이유**: `tl.extra.cuda.libdevice.erf` 기반 정확 GELU를 단일 패스 Triton 커널로 융합해 VRAM 트래픽을 3× 줄이고 중간 텐서 할당을 제거했습니다(오차 1 FP16 ULP `0.0078`).
3. **하이브리드 어텐션 분기 (`CrossAttention.forward`)**:
   - **원인**: 마이크로벤치마크 결과 SDXL의 Cross-Attention(`Lk=77`)에서는 PyTorch SDPA가 `ck_int8`보다 **`1.89×` 빠르고(`0.091 vs 0.172ms`)**, `32×32` Self-Attention(`L=1024`, 60블록)에서도 SDPA가 **`1.12×` 빠르지만(`0.280 vs 0.313ms`)**, `64×64` Self-Attention(`L=4096`, 10블록)에서는 반대로 `ck_int8`가 **`1.20×` 빠릅니다(`1.752 vs 2.108ms`)**.
   - **구현 이유**: `k.shape[1] <= 256 or q.shape[1] <= 1024`면 PyTorch FlashAttention-2 SDPA로, 그 초과(`64×64+` Self-Attn)는 `ck_int8`로 자동 라우팅해 양쪽의 장점만 취했습니다.
4. **동기화 없는 Cross-Attention (`attn2`) KV LRU 캐시 (`UNetModel.forward` + `CrossAttention.forward`)**:
   - `UNetModel.forward` 최상단에서 역순 LRU로 `context`를 조회(빈 캐시 0회, 최근 항목 적중 1회, 두 번째 후보까지 비교 시 최대 2회)해 `_rtx3050_ctx_id`를 부여하고, 70개 블록에서는 `context is ctx_ref` 확인 후 O(1) 딕셔너리 조회로 140개 `to_k`/`to_v` GEMM을 생략합니다(CUDA 동기화 스톨 70→0~2회, `B=1`/`B=2` CFG 모두 지원, LoRA/가중치 훅 무효화 유지).
5. **`cudnn.benchmark = True` (`RTX3050_OPT_SDXL_CUDNN_BENCH=1`)**:
   - **원인**: PyTorch 기본 cuDNN 휴리스틱(`False`)은 RTX 3050 `sm_86`에서 차선 Conv2d 커널을 선택해 Warm `1.361 s/it`에 머무릅니다.
   - **구현 이유**: `cudnn.benchmark = True`는 해상도당 첫 실행 시 ~25초 탐색 비용이 있지만, 이후 모든 Warm 이미지에서 **`1.361 → 1.247 s/it` (`-4.4~4.9초/장`, `1.14×`)**를 지속적으로 절감합니다. (단발성 해상도 변경 테스트 시 `RTX3050_OPT_SDXL_CUDNN_BENCH=0`으로 끌 수 있음)
6. **예측 방식 무관 범용성**: $\epsilon$-pred (`Animagine XL 4.0`), v-pred (`NoobAI-XL-Vpred-v1.0`), Flow Matching (`nyaflow-xl-alpha`) 모두 동일한 `UNetModel`·`BasicTransformerBlock`을 쓰므로 **3종 모두 동일하게 `1.13~1.14×` 가속 (`SSIM 0.976~0.9985`)**이 적용됩니다.

---

## 9. `rtx3050_opt/cache_utils.py` 및 제3자 코드 리뷰 반영 안전성 보강

`scripts/test_regressions.py`의 17종 GPU 회귀 테스트(독립 서브프로세스 미적용 vs 적용 전체 텐서 패리티 + `TorchFunctionMode` 실제 GEMM 감소 검증 포함)로 검증된 안정성·호환성 및 추가 최적화 사항입니다.

1. **캐시 수명주기 & LoRA/훅 무효화 (`cache_utils.py`)**:
   - `ModelPatcher` / `ModelPatcherDynamic`의 `patch_model`, `partially_load`, `unpatch_model`, `partially_unload`, `patch_hooks`, `unpatch_hooks`, `restore_hook_patches`에 훅을 걸어 `patches_uuid` 변경(`LoRA A → B → A`) 및 동일 UUID 내 가중치 훅 전환(`.data.copy_`) 시 단조 증가하는 `_rtx3050_hook_gen` 갱신과 함께 캐시를 즉시 무효화하고, 전체·부분 오프로딩 시 모든 `_rtx3050_*` GPU 텐서를 해제합니다. 패처 훅 설치 실패 시에는 `build_weight_signature()`·`resolve_pass_ctx_id()`·PE/RoPE 캐시가 모두 비활성화되어 GPU 캐시 속성이 전혀 생성되지 않습니다.
   - `weight_function` / `bias_function`에 불투명한 제3자 동적 callable이 있거나, `torch.is_grad_enabled()`가 켜져 있거나, 캐시 대상 서브트리 내 어느 모듈에든 `_forward_hooks`/`_forward_pre_hooks`, 인스턴스 `.forward` 패치, 또는 사용자 지정 `ComfyAttention.function`이 존재하면 캐시를 자동 우회합니다. 또한 서명 키에 `(id(mod), type(mod))`와 CUDA autocast 활성 여부·dtype을 포함해 파라미터 없는 자식 모듈 교체(`nn.GELU` → `nn.SiLU`) 및 autocast 전환 시에도 stale 캐시를 원천 차단합니다.
   - 2-entry LRU를 **역순(`reversed`)**으로 탐색해 최근 사용 항목은 1회(2번째 항목은 최대 2회) `torch.equal`로 적중시키며, 모델별 VRAM 바이트 예산(Anima KV 384 MiB, SDXL KV 128 MiB [`BasicTransformerBlock.attn2` 및 `disable_self_attn=True`의 `attn1`만 집계], Krea2 Text GPU 48 MiB, MOSS TE 16 MiB, PE/RoPE 16 MiB, Anima RoPE 8 MiB)을 적용합니다.
2. **모델별 엣지 케이스 가드**:
   - **Anima**: `output_dropout`이 `nn.Identity`가 아닌 경우(`dropout > 1e-4`)에도 out-of-place `torch.addcmul()`로 호출자 입력을 변조하지 않고 잔차를 보존하며, `emb_B_T_D.shape[1] != T`인 다중 프레임 비디오(`T > 1`)·`torch.is_grad_enabled()`·`LayerNorm`/`adaln_modulation_*`/`t_embedder` 훅/패치·`mlp.activation` 교체·`Attention` 서브클래스/duck-type 교체·`compute_attention` 오버라이드 시 원본 경로로 안전하게 위임하고, 체크포인트 지정 `preferred_attention.function`을 존중합니다.
   - **Krea 2 / MOSS**: `optimized_attention_override` 및 커스텀 `preferred_attention.function` 존재 시 텍스트 캐시를 우회하고(Krea 2는 네이티브 GQA를 끄고 `enable_gqa` 키워드 자체를 생략해 원본 시그니처와 일치), 반환 텐서와 첫 번째 블록 잔차는 out-of-place로 처리합니다. 또한 Krea 2 `self.process_img()` 오버라이드, `Attention`/`SwiGLU`/`RMSNorm`/`QKNorm`/`DoubleSharedModulation` 서브클래스·인스턴스 패치, PE/RoPE embedder 설정(`theta`, `axes_dim`, `rope_axes_dim`) 캐시 키 포함, MOSS 위치 인수 `_forward` 시그니처 및 `torch.is_grad_enabled()` autograd를 모두 보존합니다.
   - **SDXL**: `UNetModel.forward` / `CrossAttention.forward`에서 `list[Tensor]` per-depth `context`와 `torch.is_grad_enabled()`(GEGLU·CrossAttention autograd)를 안전하게 처리하고, 체크포인트 지정 `preferred_attention.function`을 존중하며, `cudnn.benchmark`와 `allow_fp16_accumulation`은 스레드 안전 참조 카운트(`_FLAG_LOCK`) + 중첩 `try/finally`로 동시 forward 및 예외 상황에서도 누수 없이 복원합니다.
   - **`storage_patch` / `nodes` / `triton_kernels`**: 마운트 최장 prefix 매칭을 `/dev/` 필터링보다 먼저 수행해 NVMe 하위 NFS/FUSE 오판을 차단했고, `RTX3050RegionalCompile`은 `m.get_model_object()`로 분기별 기존 `object_patch`를 보존해 `(target_identity, mode, dynamic)` 단위로 캐시·적용하며, Triton 커널은 ROCm 비활성 및 런타임 JIT 실패 시 PyTorch 폴백을 제공합니다.

---

## 10. v3 추가 최적화 및 실기 검증 결과 (`RTX 3050 4GB`)

1. **Krea 2 512토큰 CFG 하이브리드 CPU-키 텍스트 캐시 (`krea2_patch.py`)**:
   - Krea 2의 12레이어 텍스트 입력(`12 × 2560 × 512 × 2B = 30 MiB/prompt`)을 GPU에 통째로 저장하면 CFG(`cond`+`uncond`) 2개 항목이 `68 MiB > 48 MiB`로 매 스텝 서로를 밀어내는 스래싱(적중률 0%)이 발생했습니다.
   - `> 8 MiB` 대형 입력(최대 `128 MiB`)은 정확 비교 키를 호스트 RAM(CPU)에 미러링하고 GPU에는 `txtmlp` 출력(`~4 MiB` × 2 = `8 MiB`)만 보관하도록 변경한 결과, **Krea 2 Raw INT8 512토큰 CFG 실측**에서 `txtfusion` 호출 `8/8 → 2/8`(100% 적중), **`10.951 → 10.405 s/it` (`-0.546 s/it`, Baseline `12.101 s/it` 대비 `1.163×`, 28스텝 `-47.5초`)** 및 Peak VRAM **`-23 MiB`** 절감(`2589 → 2566 MiB`)을 달성했습니다.
2. **2D VAE OOM 이력 기반 Tiled Decode 직행 (`vae_patch.py`, `RTX3050_OPT_VAE=1`)**:
   - `comfy_decode_estimate_is_reliable`가 없는 2D VAE가 고해상도에서 full decode 중 CUDA OOM으로 tiled fallback을 탔을 때 `(model, shape, dtype, device)`별 가용 VRAM 워터마크를 기록해, 이후 동일 조건에서는 실패할 full decode + OOM 정리 비용을 생략하고 ComfyUI 기본 tiled decode로 직행합니다. 가용 VRAM이 `+64 MiB` 이상 회복되면 full decode를 자동 재시도합니다.
3. **MOSS-Image CFG `B=2` `proj["o"]` 잔차 융합 (`moss_patch.py`)**:
   - `timestep`이 배치 공통이고 `time_embedding`/`shared_block_modulation`이 미변조이고 `malloc_graph` 기록 중이 아닐 때 `B=2` CFG에서도 `proj["o"]` epilogue 잔차 융합을 적용합니다.
4. **Anima 정지 이미지(`T=1`) `VideoRopePosition3DEmb` RoPE 표 캐시 (`anima_patch.py`, `RTX3050_OPT_ANIMA_CACHE_ROPE=1`)**:
   - `T=1`, 기본 `VideoRopePosition3DEmb` 조건에서 `(H, W, device, ntk_factors, dims)` 키로 RoPE 표를 캐싱(최대 4개 / 8 MiB, 오프로드 시 자동 해제)해 매 스텝 `arange`/`outer`/`sin`/`cos` 재계산을 제거합니다.
5. **서브블록 비동기 Prefetch 실기 검증 및 미채택 근거**:
   - `CombinedLinear` 없이 Krea 2(`block`/`2stage`/`3stage`) 및 Anima 2.9B(`block`/`skip_kv`)에 서브블록 `model_prefetch`를 실측한 결과, Krea 2 Raw INT8은 `none 10.040 s/it` 대비 `10.068~10.096 s/it`(`+28~56 ms` 미세 역행), Anima 2.9B INT8은 `none 2.313 s/it` 대비 `2.305~2.307 s/it`(오차 범위 `~0.2%`)로 실익이 없음을 확인해 복잡도·회귀 방지를 위해 미채택(기존 기본 경로 유지)으로 확정했습니다.

---

## 11. `rtx3050_opt/snapref_moss_patch.py` — 레이어별 CPU K/V 오프로드

### 인터셉트 지점

- `sys.modules`에서 로드된 SnapRef Moss 런타임을 탐색합니다. 나중에 로드되면 `ModelPatcher.add_wrapper_with_key`의 `key="snapref_moss"` 등록 시 패치를 설치해 바인딩된 `Reader.wrapper`를 교체합니다.
- `patch_guard.py`는 설치 전에 SnapRef-Moss-PRE1 런타임과 어댑터, ComfyUI의 `MOSSImage.preprocess_refs`, snapref-v2s PRE1+Mix의 Anima 코어와 Mix 대상 소스를 SHA-256으로 검증합니다. 해시가 달라지면 경고를 남기고 해당 패치를 건너뜁니다. `RTX3050_OPT_ALLOW_UNVERIFIED=1` 또는 `--feature-flag rtx3050_allow_unverified`로 재정의할 수 있습니다.

### 원인 & 이렇게 구현한 이유

1. **인코딩 K/V 스트리밍** — 단일 레이어 GPU scratch(약 `24 MiB`)를 참조별로 재사용하고, 미리 할당한 CPU K/V의 최종 슬라이스에 레이어별로 기록합니다. 토큰 선택은 CPU에서 수행합니다. 약 `997 MiB`의 GPU K/V 할당과 CPU `torch.cat`의 2배 RAM 피크를 제거합니다.
2. **LoRA 수명 분리** — 인코딩 직후 read LoRA bank(약 `283.5 MiB`)를 해제하고 샘플링 중에는 draw LoRA bank(약 `63 MiB`)만 GPU에 유지합니다.
3. **호출별 RoPE·bias** — 호출 전용 `CallCache`에 연산 장치의 RoPE `(cos, sin)`을 보관하고 bias도 호출당 한 번 연산 장치로 옮깁니다. 공유 `f_shift` 갱신에 따른 경쟁과 42개 레이어의 반복 계산·전송을 피합니다. 샘플링에서는 해당 레이어의 K/V만 GPU로 가져옵니다.
4. **적용 조건** — `RTX3050_OPT_SNAPREF_MOSS`는 기본 활성입니다. `RTX3050_OPT_SNAPREF_MOSS_OFFLOAD_KV`는 VRAM `< 8 GiB`, `--lowvram`, `rtx3050_opt` 프로파일 중 하나라도 해당하면 기본 활성입니다. 인코딩은 지원되는 MOSS CUDA 추론 경로에 적용하며 조건 불충족 시 원본 인코더를 호출합니다.

---

## 12. `rtx3050_opt/snapref_anima_patch.py` — CFG 배치 및 참조 K/V 최적화

### 인터셉트 지점

- `sys.modules` 탐색과 `ModelPatcher.add_wrapper_with_key`의 `key="snapref"` 등록 훅을 통해 `SnapRef`, `SnapRefSimple`, `SnapRefMixSockets`의 로드 순서와 무관하게 적용합니다.

### 원인 & 이렇게 구현한 이유

1. **단일 패스 CFG (`B=2`)** — 지원되는 cond/uncond 배치는 한 번의 모델 호출로 처리합니다. bias가 0인 경우 참조 사용 여부에 따라 어텐션을 분리해 `attn_op`를 호출하므로 `--use-ck-attention` 설정이 유지됩니다. uncond 참조 적용이나 별도 uncond bias 등은 기존 CFG 경로를 사용합니다.
2. **참조 전용 LoRA 및 훅 수명** — `cross_attn`·`mlp`의 참조 전용 훅은 `_reference_context` 안에서만 등록하고, 컨텍스트 종료 시 훅 제거와 참조 전용 LoRA cast 해제를 수행합니다. v2a/CS에서 `308 MiB`, v2s Style/Mix에서 `462 MiB`의 cast를 해제하고, 스텝당 미사용 훅 `112~224`개를 제거해 `anima_patch`의 Cross-Attn/MLP 빠른 경로를 복원합니다.
3. **Mix K/V 절감** — 사용하지 않는 초기 Style 블록(`0..9`) K/V를 제거해 이미지당 `308.75 MiB`를 줄입니다. `_weighted_attention`·`_rows_attention`의 빠른 경로는 참조 구간에 텐서 뷰를 사용해 복사를 피합니다.
4. **예산 기반 오프로드** — 양수로 설정된 `RTX3050_OPT_SNAPREF_ANIMA_KV_OFFLOAD_MIB`를 초과하면 참조 K/V를 CPU에 두고 샘플링에서 필요한 블록만 GPU로 가져옵니다. 기본값은 저VRAM 조건에서 `1100.0`, 그 외에는 `0.0`(비활성)입니다. `RTX3050_OPT_SNAPREF_ANIMA`는 기본 활성이고, `RTX3050_OPT_SNAPREF_ANIMA_BATCH_CFG`는 저VRAM 조건에서 `--deterministic`을 지정하지 않았을 때 기본 활성입니다. 저VRAM 조건은 SnapRef Moss와 동일합니다.

### 회귀 테스트 (`scripts/test_regressions.py`, 21종 → 24종)

| 테스트 | 검증 항목 |
|---|---|
| `test_22` | 실제 MOSS 블록의 SnapRef K/V·출력 패리티, scratch 재사용, read/draw LoRA 수명, 호출별 상태 및 지연 설치 |
| `test_23` | 활성 `malloc_graph` 내 in-place 갱신 및 실제 `comfy_aimdo` 블록에서 `rogues=0` |
| `test_24` | SnapRef Anima 8개 시나리오의 CFG 패리티, 참조 전용 훅·cast 수명, Mix K/V 트리밍 및 CPU 오프로드 |
