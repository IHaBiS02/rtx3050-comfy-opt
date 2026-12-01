# rtx3050-comfy-opt

RTX 3050 4GB Laptop (`10DE:25AB`, 20 SMs, 64-bit GDDR6, PCIe Gen4 x4, 45W Dynamic Boost, `Zagitta/gpu-unlock` 2×) 환경에서 ComfyUI (`Anima` / `Krea2` / `MOSS-Image`)를 **ComfyUI 원본 파일이나 워크플로우를 수정하지 않고** 런타임에 최적화하는 **ComfyUI-Manager 호환 확장**입니다.

## 설치 방법 (ComfyUI-Manager / 커스텀 노드)

### 방법 1: ComfyUI-Manager로 설치 (권장)
1. 이 저장소를 Git 원격(GitHub 등)에 올린 뒤 ComfyUI-Manager → **Install via Git URL**로 설치하면 `ComfyUI/custom_nodes/rtx3050-comfy-opt/`에 자동 설치됩니다.
2. ComfyUI를 재시작하면 **실행 스크립트(`comfyui-launch`)나 워크플로우를 수정하지 않아도** 자동으로 다음이 모두 적용됩니다:
   - `prestartup_script.py` (torch 로드 전): `--fast fp16_accumulation` 자동 해제(BF16 네이티브 복원), `--disable-pinned-memory` 자동 활성, `--use-ck-attention` 자동 활성
   - `__init__.py` (노드 로드 시): btrfs/컨테이너 NVMe `fast_disk` 자동 인식 + Anima/Krea2/MOSS-Image 커널 융합 및 캐싱(`comfy_kitchen` + 커스텀 Triton + 네이티브 GQA) 자동 적용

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
| `RTX3050_OPT_DISABLE_FP16_ACC` | `1` | Prestartup | `--fast fp16_accumulation` 자동 제거 (Anima +36~48% 가속) |
| `RTX3050_OPT_DISABLE_PINNED` | `1` | Prestartup | `--disable-pinned-memory` 자동 활성 (Krea2 스왑/페이지 폴트 -96~99%) |
| `RTX3050_OPT_AUTO_CK_ATTN` | `1` | Prestartup | 다른 어텐션 옵션 미지정 시 `--use-ck-attention` 자동 활성 |
| `RTX3050_OPT_STORAGE` | `1` | Runtime | btrfs/컨테이너 NVMe `fast_disk` 자동 인식 (`--disable-pinned-memory` 시 자동 활성) |
| `RTX3050_OPT_FORCE_FAST_DISK` | `0` | Runtime | pinned memory가 켜져 있어도 `fast_disk=True` 강제 (30GB RAM에서는 비권장) |
| `RTX3050_OPT_ANIMA` | `1` | Runtime | Anima `ck.adaln` + in-place `rms_rope_split_half_` + GEMM epilogue residual 융합 |
| `RTX3050_OPT_ANIMA_GELU_TANH` | `0` | Runtime | `1` 설정 시 Anima MLP `gelu_tanh`를 INT8 ConvRot 양자화기에 융합 (추가 +3%, PSNR 33.6 dB) |
| `RTX3050_OPT_KREA2` | `1` | Runtime | Krea2 `ck.rms_adaln` + contiguous in-place `ck.rms_rope_` + 네이티브 GQA + Triton SwiGLU/Gate + GEMM epilogue residual |
| `RTX3050_OPT_MOSS` | `1` | Runtime | MOSS-Image `TextEmbedder` 정확 LRU 캐시(475 MB BF16 스트리밍 제거) + `rope` 캐시 + Triton `fused_situ` (`6.7×`) |
| `RTX3050_OPT_MOSS_CACHE_TE` | `1` | Runtime | MOSS-Image `TextEmbedder` 비트 일치 정확 캐싱 토글 |
| `RTX3050_OPT_MOSS_CACHE_ROPE` | `1` | Runtime | MOSS-Image RoPE 주파수 테이블 캐싱 토글 |
| `RTX3050_OPT_TRITON` | `1` | Runtime | 커스텀 Triton 커널 (`silu_mul_inplace` / `sigmoid_mul_inplace` / `fused_situ`) 사용 |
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
│   ├── storage_patch.py
│   ├── triton_kernels.py
│   ├── anima_patch.py
│   ├── krea2_patch.py
│   ├── moss_patch.py
│   └── nodes.py
├── scripts/                    # 벤치마크 및 품질 비교 스크립트
├── benchmarks/                 # Baseline 및 전체 A/B 실측 JSON
└── docs/BENCHMARK_AND_OPTIMIZATION_REPORT.md
```
