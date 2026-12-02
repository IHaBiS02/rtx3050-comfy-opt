# rtx3050-comfy-opt

RTX 3050 4GB Laptop (`10DE:25AB`, 20 SMs, 64-bit GDDR6, PCIe Gen4 x4, 45W Dynamic Boost, `Zagitta/gpu-unlock` 2×) 환경에서 ComfyUI (`Anima` / `Anima-2.9B` / `Krea2` / `MOSS-Image` / `SDXL`)를 **ComfyUI 원본 파일이나 워크플로우를 수정하지 않고** 런타임에 최적화하는 **ComfyUI-Manager 호환 확장**입니다.

## 설치 방법 (ComfyUI-Manager / 커스텀 노드)

### 방법 1: ComfyUI-Manager로 설치 (권장)
1. 이 저장소를 Git 원격(GitHub 등)에 올린 뒤 ComfyUI-Manager → **Install via Git URL**로 설치하면 `ComfyUI/custom_nodes/rtx3050-comfy-opt/`에 자동 설치됩니다.
2. ComfyUI를 재시작하면 **실행 스크립트(`comfyui-launch`)나 워크플로우를 수정하지 않아도** 자동으로 다음이 모두 적용됩니다:
   - `prestartup_script.py` (torch 로드 전): `--fast fp16_accumulation` 자동 해제(BF16 네이티브 복원), `--use-ck-attention` 자동 활성
   - `__init__.py` (노드 로드 시): `MAX_PINNED_MEMORY` 5.2 GiB 상한 + 대형 파일(`>= 7.2 GB`) btrfs NVMe `fast_disk` 자동 인식 + Anima/Anima-2.9B/Krea2/MOSS-Image/SDXL 커널 융합 및 캐싱 자동 적용

### 방법 2: 로컬 심볼릭 링크로 바로 연결
```bash
ln -s /run/host/home/justpain02/distrobox/comfyui-home/rtx3050-comfy-opt \
      /run/host/home/justpain02/distrobox/comfyui-home/ComfyUI/custom_nodes/rtx3050-comfy-opt
```

## 환경 변수 토글 (`RTX3050_OPT_*`)

| 환경 변수 | 기본값 | 단계 | 설명 |
|---|---:|---|---|
| `RTX3050_OPT_ENABLE` | `1` | 전체 | 확장 전체 활성/비활성 |
| `RTX3050_OPT_PRESTARTUP` | `1` | Prestartup | CLI 인자 자동 튜닝 전체 활성/비활성 |
| `RTX3050_OPT_DISABLE_FP16_ACC` | `1` | Prestartup | `--fast fp16_accumulation` 자동 제거 (Anima +36~48% 가속; SDXL은 `sdxl_patch`가 스코프 한정 복원) |
| `RTX3050_OPT_DISABLE_PINNED` | `0` | Prestartup | `1` 설정 시 `--disable-pinned-memory` 전면 강제 (기본은 `MAX_PINNED_GB=5.2` 상한으로 SDXL/Krea2 공존) |
| `RTX3050_OPT_MAX_PINNED_GB` | `5.2` | Runtime | Pinned RAM 상한(GiB). SDXL(4.9GB) 고속 DMA 유지 + Krea2/MOSS 대형 모델 스왑 폭주 방지 |
| `RTX3050_OPT_FAST_DISK_MIN_GB` | `7.2` | Runtime | btrfs/컨테이너 NVMe에서 자동 `fast_disk=True`로 스트리밍할 최소 파일 크기(GB) |
| `RTX3050_OPT_AUTO_CK_ATTN` | `1` | Prestartup | 다른 어텐션 옵션 미지정 시 `--use-ck-attention` 자동 활성 |
| `RTX3050_OPT_STORAGE` | `1` | Runtime | Pinned RAM 상한 + btrfs/컨테이너 NVMe `fast_disk` 자동 인식 |
| `RTX3050_OPT_FORCE_FAST_DISK` | `0` | Runtime | ComfyUI 원본 `fast_storage()`가 `None`을 반환할 때 파일 크기 제한(`FAST_DISK_MIN_GB`) 없이 btrfs NVMe 판별 허용 |
| `RTX3050_OPT_ANIMA` | `1` | Runtime | Anima / Anima-2.9B `ck.adaln` + in-place `rms_rope_split_half_` + CFG(`B=2`) Attention residual 퓨전 + 동기화 없는 Cross-Attn KV 캐시 + 하이브리드 어텐션 |
| `RTX3050_OPT_ANIMA_CACHE_KV` | `1` | Runtime | Anima / Anima-2.9B Cross-Attention `(k, v)` 역순 LRU 캐시 (진입 시 최대 1~2회 검증, 40블록 O(1) 조회) |
| `RTX3050_OPT_ANIMA_HYBRID_ATTN` | `1` | Runtime | Anima / Anima-2.9B Cross-Attention(`Lk <= 512`)을 FlashAttention-2 SDPA로 분기 (`1.08~1.33×` 가속 + 정밀도 상승) |
| `RTX3050_OPT_ANIMA_GELU_TANH` | `1` | Runtime | Anima MLP `layer2` (`K=8192`)에 `gelu_tanh`를 INT8 ConvRot 양자화기에 융합 + `addcmul_` (`0` 설정 시 exact `erf` GELU) |
| `RTX3050_OPT_KREA2` | `1` | Runtime | Krea2 `txtfusion+txtmlp`(`794 MB`)/`pe_embedder` 캐시 + `ck.rms_adaln` + `ck.rms_rope_` + 네이티브 GQA + Triton SwiGLU/Gate + `attn.wo` CFG(`B=2`) residual 퓨전 |
| `RTX3050_OPT_KREA2_CACHE_TEXT` | `1` | Runtime | Krea2 `txtfusion + txtmlp` (`793.9 MB`) 비트 일치 LRU 캐시 (`Krea2 Raw` 1.14× 가속의 핵심) |
| `RTX3050_OPT_KREA2_CACHE_PE` | `1` | Runtime | Krea2 `pe_embedder` RoPE 주파수 테이블 캐시 |
| `RTX3050_OPT_MOSS` | `1` | Runtime | MOSS-Image `TextEmbedder` 정확 LRU 캐시(`475 MB`) + `rope` 캐시 + Triton `fused_situ` (`6.7×`) + `proj["o"]` residual 퓨전 |
| `RTX3050_OPT_MOSS_CACHE_TE` | `1` | Runtime | MOSS-Image `TextEmbedder` 비트 일치 정확 캐싱 토글 |
| `RTX3050_OPT_MOSS_CACHE_ROPE` | `1` | Runtime | MOSS-Image RoPE 주파수 테이블 캐싱 토글 |
| `RTX3050_OPT_MOSS_FUSE_RESIDUAL` | `1` | Runtime | MOSS-Image 42블록 `proj["o"]` (`K=3072`) GEMM residual 퓨전 (`ffn_down` `K=8192`는 `addcmul_` 유지) |
| `RTX3050_OPT_SDXL` | `1` | Runtime | SDXL (eps/v-pred/Flow Matching) 스코프 `fp16_acc` + Triton `GEGLU` + 하이브리드 어텐션 + 역순 LRU(70→0~2회) Cross-Attn KV 캐시 |
| `RTX3050_OPT_SDXL_CUDNN_BENCH` | `1` | Runtime | SDXL `UNetModel.forward` 스코프 한정 `cudnn.benchmark=True` (해상도당 첫 1회 ~25초 탐색, 동일 해상도 Warm 6장째부터 손익분기) |
| `RTX3050_OPT_TRITON` | `1` | Runtime | 커스텀 Triton 커널 (`silu_mul_inplace` / `sigmoid_mul_inplace` / `fused_situ` / `fused_geglu_packed`) 사용 |
| `RTX3050_OPT_KREA2_GQA` | `1` | Runtime | `repeat_interleave(4)` 제거 및 네이티브 GQA (`enable_gqa=True`) 사용 |
| `RTX3050_OPT_COMBINED_LINEAR` | `0` | Runtime | `CombinedLinear` + 블록 프리페치 (4GB VRAM에서는 VBAR 축출 스톨로 역효과, 8GB+ GPU용 실험 옵션) |

## 디렉터리 구조

```text
rtx3050-comfy-opt/
├── __init__.py                 # ComfyUI 커스텀 노드 진입점 (런타임 패치 자동 설치)
├── prestartup_script.py        # torch 로드 전 CLI 옵션 자동 보정
├── pyproject.toml              # ComfyUI-Manager / Comfy Registry 메타데이터
├── requirements.txt            # 의존성 (기본 ComfyUI venv 패키지 사용)
├── LICENSE                     # MIT 라이선스
├── rtx3050_opt/                # 내부 최적화 패치 패키지
│   ├── config.py
│   ├── cache_utils.py          # ModelPatcher LoRA UUID 연동, 언로드 시 캐시 해제, 역순 LRU
│   ├── storage_patch.py
│   ├── triton_kernels.py
│   ├── anima_patch.py
│   ├── krea2_patch.py
│   ├── moss_patch.py
│   ├── sdxl_patch.py
│   ├── vae_patch.py            # 2D VAE OOM 이력 기억 → 반복 고해상도 시 Tiled Decode 직행
│   └── nodes.py
├── scripts/                    # 벤치마크(bench_3way_e2e.py), 품질 비교, 17종 회귀 테스트(test_regressions.py)
├── benchmarks/                 # Baseline, A/B 및 최종 3-way E2E 실측 JSON (final_3way_e2e.json)
└── docs/
    ├── BENCHMARK_AND_OPTIMIZATION_REPORT.md
    └── IMPLEMENTATION_DETAILS.md
```

## 벤치마크 및 회귀 테스트 실행

```bash
# 3-way 풀 E2E 벤치마크 (vanilla_sdpa vs ck_only vs full_opt: 생성시간/RAM/VRAM/이미지 PSNR·SSIM)
../ComfyUI/.venv/bin/python scripts/bench_3way_e2e.py --out-dir /tmp/bench_3way
# 특정 모델만 선택 실행 예시
../ComfyUI/.venv/bin/python scripts/bench_3way_e2e.py --models sdxl_animagine4,anima_29b_int8 --out-dir /tmp/bench_3way

# 17종 회귀 테스트
../ComfyUI/.venv/bin/python scripts/test_regressions.py
```
