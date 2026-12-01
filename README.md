# rtx3050-comfy-opt

RTX 3050 4GB Laptop (`10DE:25AB`, 20 SMs, 64-bit GDDR6, PCIe Gen4 x4, 45W Dynamic Boost, `Zagitta/gpu-unlock` 2×) 환경에서 ComfyUI (`Anima` / `Krea2`)를 **ComfyUI 원본 파일을 전혀 수정하지 않고** 런타임에 최적화하는 벤치마크·분석·확장 프로젝트입니다.

## 빠른 적용 방법 (`ComfyUI/` 무수정)

`/home/justpain02/.local/bin/comfyui-launch`의 `COMFY_ARGS`를 아래와 같이 변경하면 `Anima`와 `Krea2` 양쪽 모두에서 최적 성능을 얻습니다.

```bash
# 통합 권장 옵션 (Anima + Krea2 공용, --fast fp16_accumulation 제거!)
COMFY_ARGS="--enable-manager --preview-method auto --use-ck-attention --disable-pinned-memory --extra-model-paths-config /home/justpain02/distrobox/comfyui-home/rtx3050-comfy-opt/extra_model_paths.yaml"
```

> **참고**: 컨테이너(`distrobox`) 안에서는 `~/rtx3050-comfy-opt/extra_model_paths.yaml`로도 접근 가능합니다.
> Krea2만 극한으로 1.8초 더 당기고 싶다면 `--fast fp16_accumulation`을 추가할 수 있으나, Anima가 35~48% 느려지므로 공용 환경에서는 **제거**를 권장합니다.

## 환경 변수 토글 (`rtx3050_comfy_opt`)

| 환경 변수 | 기본값 | 설명 |
|---|---:|---|
| `RTX3050_OPT_ENABLE` | `1` | 확장 전체 활성/비활성 |
| `RTX3050_OPT_STORAGE` | `1` | btrfs/컨테이너 NVMe `fast_disk` 자동 인식 (`--disable-pinned-memory` 시 자동 활성) |
| `RTX3050_OPT_FORCE_FAST_DISK` | `0` | pinned memory가 켜져 있어도 `fast_disk=True` 강제 (30GB RAM에서는 비권장) |
| `RTX3050_OPT_ANIMA` | `1` | Anima `ck.adaln` + in-place `rms_rope_split_half_` + GEMM epilogue residual 융합 |
| `RTX3050_OPT_ANIMA_GELU_TANH` | `0` | `1` 설정 시 Anima MLP `gelu_tanh`를 INT8 ConvRot 양자화기에 융합 (추가 +3%, PSNR 33.6 dB) |
| `RTX3050_OPT_KREA2` | `1` | Krea2 `ck.rms_adaln` + contiguous in-place `ck.rms_rope_` + 네이티브 GQA + Triton SwiGLU/Gate + GEMM epilogue residual |
| `RTX3050_OPT_TRITON` | `1` | Krea2용 커스텀 Triton `silu_mul_inplace` / `sigmoid_mul_inplace` 사용 |
| `RTX3050_OPT_KREA2_GQA` | `1` | `repeat_interleave(4)` 제거 및 네이티브 GQA (`enable_gqa=True`) 사용 |

## 디렉터리 구조

- `extra_model_paths.yaml`: `ComfyUI/` 파일 수정 없이 확장을 로드하기 위한 경로 설정
- `custom_nodes/rtx3050_comfy_opt/`: ComfyUI 런타임 인터셉트 확장 본체
  - `storage_patch.py`: btrfs/distrobox NVMe `fast_disk` 감지 보정
  - `triton_kernels.py`: 64-bit GDDR6 대역폭 절감용 융합 Triton 커널 (`silu_mul_inplace`, `sigmoid_mul_inplace`)
  - `anima_patch.py`: `comfy.ldm.cosmos.predict2` 런타임 패치
  - `krea2_patch.py`: `comfy.ldm.krea2.model` 런타임 패치
  - `nodes.py`: 선택적 커스텀 노드 (`RTX3050RegionalCompile`)
- `scripts/`: 벤치마크 하네스(`bench_comfy.py`, `run_ab.py`) 및 이미지 품질 검증(`compare_images.py`)
- `benchmarks/`: Baseline 및 전체 A/B 측정 JSON 데이터
- `docs/BENCHMARK_AND_OPTIMIZATION_REPORT.md`: 전체 측정 결과, Roofline 분석, 구현 상세 리포트
