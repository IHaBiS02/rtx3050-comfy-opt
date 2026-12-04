# rtx3050-comfy-opt

ComfyUI(`Anima` / `Anima-2.9B` / `Krea2` / `MOSS-Image` / `SDXL` / `2D VAE`)의 **원본 파일이나 워크플로우를 수정하지 않고** 런타임 커널 융합·정확 캐싱·메모리 최적화를 적용하는 **ComfyUI-Manager 호환 확장**입니다.

RTX 3050 4GB Laptop(`10DE:25AB`, 64-bit GDDR6, PCIe Gen4 x4, `Zagitta/gpu-unlock`)에서 실측 개발되었으며, **공개 배포용 안전 기본값(하드웨어 자동 적응 + 무손실 기본 + 원본 함수 소스 해시 검증)**을 갖추어 다른 NVIDIA GPU에서도 안전하게 사용할 수 있습니다.

## 동작 모드 (공개 안전 기본값 vs RTX 3050 노트북 프리셋)

### 1. 기본 모드 (모든 NVIDIA GPU 안전 기본값)
별도 옵션 없이 ComfyUI를 실행하면 **사용자 CLI 인자를 건드리지 않고, 무손실·저위험 최적화만 적용**합니다.
- `prestartup_script.py`: `--fast`나 어텐션 백엔드 등 사용자 실행 옵션을 변경하지 않음.
- `storage_patch.py`: 시스템 RAM과 GPU VRAM 크기를 자동 감지하여 8GB+ VRAM 또는 48GB+ RAM 환경에서는 `MAX_PINNED_MEMORY`를 건드리지 않으며, 저VRAM(≤6GB) 또는 `--lowvram` 환경에서만 RAM 비례 상한을 적용. Linux btrfs/컨테이너 NVMe `fast_storage()` 인식은 자동 수정(`--disable-fast-disk` 존중).
- 무손실 기본값: `ANIMA_GELU_TANH=0`(exact `erf`), `SDXL_CUDNN_BENCH=0`, `SDXL_FP16_ACC=0`.
- 표준 ComfyUI CLI 옵션에 자동 반응:
  - `--fast` / `--fast autotune` → `SDXL_CUDNN_BENCH=1`, `ANIMA_GELU_TANH=1` 활성화
  - `--deterministic` → 근사/비결정적 옵션(`ANIMA_GELU_TANH`, `SDXL_CUDNN_BENCH`, `SDXL_FP16_ACC`) 강제 비활성화
  - `--use-ck-attention` / `--use-sage-attention` → Cross-Attn / 단시퀀스 하이브리드 SDPA 라우팅 자동 활성
  - `--fast-disk` / `--disable-fast-disk` / `--lowvram` / `--cpu` 자동 반영
- **원본 함수 소스 해시 검증(`patch_guard.py`)**: ComfyUI 업데이트로 패치 대상 함수 본문이 바뀌면 조용히 덮어쓰지 않고 경고 로그 후 해당 패치만 안전하게 건너뜁니다.

### 2. RTX 3050 4GB Laptop (`gpu-unlock`) 전용 풀스피드 프리셋
ComfyUI 실행 명령에 ComfyUI 기본 지원 옵션인 **`--feature-flag rtx3050_opt`** 를 추가하면(또는 `RTX3050_OPT_PROFILE=rtx3050`), 벤치마크로 검증된 노트북 전용 최적화가 전부 자동 활성화됩니다:

```bash
python main.py --feature-flag rtx3050_opt
```

- `prestartup_script.py`: `--fast fp16_accumulation` 자동 해제(Anima 네이티브 BF16 경로 복원, SDXL은 `sdxl_patch`가 스코프 한정 복원) + 다른 어텐션 옵션 미지정 시 `--use-ck-attention` 자동 활성.
- `storage_patch.py`: `MAX_PINNED_GB=5.2`, `FAST_DISK_MIN_GB=7.2` 적용.
- `anima_patch.py` / `sdxl_patch.py`: `ANIMA_GELU_TANH=1`, `SDXL_CUDNN_BENCH=1`, `SDXL_FP16_ACC=1` 활성화 (`--deterministic` 동시 지정 시 비활성).

## SnapRef 런타임 최적화

- **SnapRef Moss**: 레이어별 K/V를 CPU로 오프로드하고 인코딩 직후 read LoRA를 해제합니다. RTX 3050 4GB에서 참조 2장(`720×720`) 인코딩 VRAM 피크가 **약 4.27 GiB (OOM) → 330.2 MiB**로 줄었습니다.
- **MOSS-Image**: `comfy_aimdo`의 `malloc_graph` 기록 중 `proj["o"]` 잔차 융합을 우회해 in-place 갱신을 유지합니다.
- **SnapRef Anima (v2a / v2s Style / Mix)**: 지원되는 CFG 배치를 단일 패스로 처리하고, 참조 전용 LoRA cast와 훅을 인코딩에 한정합니다. Mix의 미사용 Style K/V를 제거하고 예산 초과 시 블록별 CPU 오프로드를 적용합니다.
- 두 SnapRef 패치는 커스텀 노드 로드 순서와 무관하게 설치됩니다. 워크플로우별 실측은 [벤치마크 리포트](docs/BENCHMARK_AND_OPTIMIZATION_REPORT.md#9-snapref-저vram-실측-rtx-3050-4gb)를 참고하세요.

## 설치 방법

### 방법 1: ComfyUI-Manager로 설치 (권장)
ComfyUI-Manager → **Install via Git URL**에서 이 저장소 URL을 입력해 설치한 뒤 ComfyUI를 재시작합니다.

### 방법 2: 로컬 심볼릭 링크로 연결
```bash
ln -s /path/to/rtx3050-comfy-opt /path/to/ComfyUI/custom_nodes/rtx3050-comfy-opt
```

## 환경 변수 토글 (`RTX3050_OPT_*`)

환경 변수는 프로파일/CLI 기본값보다 우선합니다.

| 환경 변수 | 기본값 (일반 / `rtx3050_opt`) | 단계 | 설명 |
|---|---|---|---|
| `RTX3050_OPT_ENABLE` | `1` / `1` | 전체 | 확장 전체 활성/비활성 |
| `RTX3050_OPT_PROFILE` | `generic` / `rtx3050` | 전체 | `--feature-flag rtx3050_opt`와 동일한 프리셋 지정 (`rtx3050` 또는 `generic`) |
| `RTX3050_OPT_PRESTARTUP` | `1` / `1` | Prestartup | Prestartup CLI 훅 전체 활성/비활성 |
| `RTX3050_OPT_DISABLE_FP16_ACC` | `0` / `1` | Prestartup | `--fast fp16_accumulation` 자동 제거 (`gpu-unlock` Anima BF16 가속용) |
| `RTX3050_OPT_AUTO_CK_ATTN` | `0` / `1` | Prestartup | 다른 어텐션 옵션 미지정 시 `--use-ck-attention` 자동 활성 |
| `RTX3050_OPT_DISABLE_PINNED` | `0` / `0` | Prestartup | `1` 설정 시 `--disable-pinned-memory` 강제 |
| `RTX3050_OPT_ALLOW_UNVERIFIED` | `0` / `0` | Runtime | `1` 또는 `--feature-flag rtx3050_allow_unverified` 설정 시 ComfyUI 소스 해시 불일치에도 패치 강제 적용 |
| `RTX3050_OPT_STORAGE` | `1` / `1` | Runtime | 동적 Pinned RAM 상한 + Linux btrfs/컨테이너 NVMe `fast_disk` 자동 인식 |
| `RTX3050_OPT_MAX_PINNED_GB` | 동적 / `5.2` | Runtime | Pinned RAM 상한(GiB). 음수(`-1`)면 ComfyUI 기본값 유지 |
| `RTX3050_OPT_FAST_DISK_MIN_GB` | 동적 / `7.2` | Runtime | btrfs/컨테이너 NVMe `fast_disk=True` 자동 전환 최소 파일 크기(GB) |
| `RTX3050_OPT_FORCE_FAST_DISK` | `0` (`--fast-disk` 시 `1`) | Runtime | 파일 크기 제한 없이 btrfs NVMe 판별 허용 |
| `RTX3050_OPT_ANIMA` | `1` / `1` | Runtime | Anima / Anima-2.9B `ck.adaln` + `rms_rope_split_half_` + CFG(`B=2`) Attn residual 퓨전 + Cross-Attn KV/RoPE 캐시 + 하이브리드 어텐션 |
| `RTX3050_OPT_ANIMA_CACHE_KV` | `1` / `1` | Runtime | Anima / Anima-2.9B Cross-Attention `(k, v)` 역순 LRU 캐시 |
| `RTX3050_OPT_ANIMA_CACHE_ROPE` | `1` / `1` | Runtime | Anima `T=1` `VideoRopePosition3DEmb` RoPE 캐시 |
| `RTX3050_OPT_ANIMA_HYBRID_ATTN` | `1` / `1` | Runtime | Anima Cross-Attention(`Lk <= 512`) FlashAttention-2 SDPA 하이브리드 분기 |
| `RTX3050_OPT_ANIMA_GELU_TANH` | `0` (`--fast` 시 `1`) / `1` | Runtime | Anima MLP `layer2` (`K=8192`) `gelu_tanh` INT8 융합 (`0` = exact `erf` GELU) |
| `RTX3050_OPT_KREA2` | `1` / `1` | Runtime | Krea2 `txtfusion+txtmlp`/`pe_embedder` 캐시 + `ck.rms_adaln` + `ck.rms_rope_` + 네이티브 GQA + Triton SwiGLU/Gate + `attn.wo` residual 퓨전 |
| `RTX3050_OPT_KREA2_CACHE_TEXT` | `1` / `1` | Runtime | Krea2 `txtfusion + txtmlp` (`793.9 MB`) 비트 일치 LRU 캐시 (대형 CFG 입력 시 CPU 키 미러링) |
| `RTX3050_OPT_KREA2_CACHE_PE` | `1` / `1` | Runtime | Krea2 `pe_embedder` RoPE 주파수 테이블 캐시 |
| `RTX3050_OPT_KREA2_GQA` | `1` / `1` | Runtime | `repeat_interleave(4)` 제거 및 네이티브 GQA (`enable_gqa=True`) |
| `RTX3050_OPT_MOSS` | `1` / `1` | Runtime | MOSS-Image `TextEmbedder`/`rope` 캐시 + Triton `fused_situ` + `proj["o"]` residual 퓨전 |
| `RTX3050_OPT_MOSS_CACHE_TE` | `1` / `1` | Runtime | MOSS-Image `TextEmbedder` 비트 일치 정확 캐시 |
| `RTX3050_OPT_MOSS_CACHE_ROPE` | `1` / `1` | Runtime | MOSS-Image RoPE 주파수 테이블 캐시 |
| `RTX3050_OPT_MOSS_FUSE_RESIDUAL` | `1` / `1` | Runtime | MOSS-Image 42블록 `proj["o"]` (`K=3072`) GEMM residual 퓨전 (`malloc_graph` 기록 중 우회) |
| `RTX3050_OPT_SNAPREF_MOSS` | `1` / `1` | Runtime | SnapRef Moss 저VRAM 패치 |
| `RTX3050_OPT_SNAPREF_MOSS_OFFLOAD_KV` | 저VRAM 시 `1` / `1` | Runtime | CPU K/V 오프로드 + read/draw LoRA 분리 + 호출별 RoPE·bias 캐시 |
| `RTX3050_OPT_SNAPREF_ANIMA` | `1` / `1` | Runtime | SnapRef Anima v2a / v2s Style / Mix 최적화 |
| `RTX3050_OPT_SNAPREF_ANIMA_BATCH_CFG` | 저VRAM 시 `1` / `1` | Runtime | 지원되는 CFG 단일 패스 처리 (기본값은 `--deterministic` 시 `0`) |
| `RTX3050_OPT_SNAPREF_ANIMA_KV_OFFLOAD_MIB` | 저VRAM `1100.0`, 그 외 `0.0` / `1100.0` | Runtime | 참조 K/V CPU 오프로드 임계값(MiB), `0.0`이면 비활성 |
| `RTX3050_OPT_SDXL` | `1` / `1` | Runtime | SDXL Triton `GEGLU` + 하이브리드 어텐션 + 역순 LRU Cross-Attn KV 캐시 |
| `RTX3050_OPT_SDXL_FP16_ACC` | `0` (`--fast` 시 `1`) / `1` | Runtime | SDXL `UNetModel.forward` 스코프 한정 `fp16_accumulation` 복원 |
| `RTX3050_OPT_SDXL_CUDNN_BENCH` | `0` (`--fast` 시 `1`) / `1` | Runtime | SDXL `UNetModel.forward` 스코프 한정 `cudnn.benchmark=True` (동일 해상도 대량 생성 시 유리) |
| `RTX3050_OPT_VAE` | `1` / `1` | Runtime | 2D VAE OOM 이력 기억 → 반복 고해상도 시 Tiled Decode 직행 |
| `RTX3050_OPT_TRITON` | `1` / `1` | Runtime | 커스텀 Triton 커널 사용 (커널별 독립 JIT 실패 폴백) |
| `RTX3050_OPT_COMBINED_LINEAR` | `0` / `0` | Runtime | `CombinedLinear` + 블록 프리페치 (8GB+ VRAM GPU용 실험 옵션) |

SnapRef의 저VRAM 기본값은 VRAM `< 8 GiB`, `--lowvram`, `rtx3050_opt` 프로파일 중 하나라도 해당하면 적용됩니다.

## 디렉터리 구조

```text
rtx3050-comfy-opt/
├── __init__.py                 # ComfyUI 커스텀 노드 진입점 (하드웨어/CLI 프로파일 기반 패치 설치)
├── prestartup_script.py        # torch 로드 전 CLI 옵션 훅 (--feature-flag rtx3050_opt 반응)
├── pyproject.toml              # ComfyUI-Manager / Comfy Registry 메타데이터
├── requirements.txt            # 의존성 (기본 ComfyUI venv 패키지 사용)
├── LICENSE                     # MIT 라이선스
├── rtx3050_opt/                # 내부 최적화 패치 패키지
│   ├── hw_detect.py            # Zero-torch PCI/RAM/CLI 감지 + 런타임 CUDA 감지
│   ├── patch_guard.py          # ComfyUI 원본 함수 SHA-256 소스 해시 검증 가드
│   ├── config.py               # 하드웨어·CLI 반응형 설정 및 프리셋 계산
│   ├── cache_utils.py          # ModelPatcher LoRA UUID 연동, 언로드 시 캐시 해제, 역순 LRU
│   ├── storage_patch.py        # 동적 Pinned RAM 상한 + btrfs/컨테이너 NVMe fast_disk
│   ├── triton_kernels.py       # 커널별 독립 폴백을 지원하는 Triton 융합 커널
│   ├── anima_patch.py
│   ├── krea2_patch.py
│   ├── moss_patch.py
│   ├── snapref_moss_patch.py
│   ├── snapref_anima_patch.py
│   ├── sdxl_patch.py
│   ├── vae_patch.py
│   └── nodes.py
├── scripts/                    # 벤치마크(bench_3way_e2e.py), 품질 비교, 24종 회귀 테스트(test_regressions.py)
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

# 24종 회귀 테스트 (GPU 패치 + 공개 안전 기본값 + CLI 반응 + 소스 해시 가드 + 커널별 Triton 폴백 + SnapRef Moss/Anima + MOSS malloc_graph)
../ComfyUI/.venv/bin/python scripts/test_regressions.py
```
