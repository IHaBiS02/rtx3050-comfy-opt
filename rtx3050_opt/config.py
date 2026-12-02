"""Runtime configuration flags for rtx3050_comfy_opt extension.

All optimizations are enabled by default when the extension is loaded and can
be individually toggled via environment variables without modifying ComfyUI.
"""

import os


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ("0", "false", "no", "off", "")


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    if val is None:
        return default
    try:
        return float(val.strip())
    except ValueError:
        return default


ENABLED = _env_bool("RTX3050_OPT_ENABLE", True)
PATCH_STORAGE = _env_bool("RTX3050_OPT_STORAGE", True)
FORCE_STORAGE_FAST_DISK = _env_bool("RTX3050_OPT_FORCE_FAST_DISK", False)
# Cap pinned RAM so medium models (SDXL 4.9GB, MOSS DiT 5.1GB) get full 6.28 GB/s PCIe DMA
# while preventing giant models (Krea2 14+14GB) from locking 20+ GiB RAM and starving OS cache.
MAX_PINNED_GB = _env_float("RTX3050_OPT_MAX_PINNED_GB", 5.2)
FAST_DISK_MIN_GB = _env_float("RTX3050_OPT_FAST_DISK_MIN_GB", 7.2)
PATCH_ANIMA = _env_bool("RTX3050_OPT_ANIMA", True)
ANIMA_CACHE_CROSS_KV = _env_bool("RTX3050_OPT_ANIMA_CACHE_KV", True)
ANIMA_CACHE_ROPE = _env_bool("RTX3050_OPT_ANIMA_CACHE_ROPE", True)
ANIMA_HYBRID_ATTN = _env_bool("RTX3050_OPT_ANIMA_HYBRID_ATTN", True)
ANIMA_GELU_TANH_FUSE = _env_bool("RTX3050_OPT_ANIMA_GELU_TANH", True)
PATCH_KREA2 = _env_bool("RTX3050_OPT_KREA2", True)
KREA2_CACHE_TEXT = _env_bool("RTX3050_OPT_KREA2_CACHE_TEXT", True)
KREA2_CACHE_PE = _env_bool("RTX3050_OPT_KREA2_CACHE_PE", True)
KREA2_USE_TRITON = _env_bool("RTX3050_OPT_TRITON", True)
KREA2_NATIVE_GQA = _env_bool("RTX3050_OPT_KREA2_GQA", True)
KREA2_FUSE_RESIDUAL = _env_bool("RTX3050_OPT_KREA2_RESIDUAL", True)
ANIMA_FUSE_RESIDUAL = _env_bool("RTX3050_OPT_ANIMA_RESIDUAL", True)
PATCH_MOSS = _env_bool("RTX3050_OPT_MOSS", True)
MOSS_CACHE_TEXT_EMBEDDER = _env_bool("RTX3050_OPT_MOSS_CACHE_TE", True)
MOSS_CACHE_ROPE = _env_bool("RTX3050_OPT_MOSS_CACHE_ROPE", True)
MOSS_FUSE_ATTN_RESIDUAL = _env_bool("RTX3050_OPT_MOSS_FUSE_RESIDUAL", True)
MOSS_USE_TRITON = _env_bool("RTX3050_OPT_TRITON", True)
PATCH_SDXL = _env_bool("RTX3050_OPT_SDXL", True)
SDXL_SCOPED_FP16_ACC = _env_bool("RTX3050_OPT_SDXL_FP16_ACC", True)
SDXL_HYBRID_ATTN = _env_bool("RTX3050_OPT_SDXL_HYBRID_ATTN", True)
SDXL_CACHE_CROSS_KV = _env_bool("RTX3050_OPT_SDXL_CACHE_KV", True)
SDXL_USE_TRITON = _env_bool("RTX3050_OPT_TRITON", True)
SDXL_CUDNN_BENCHMARK = _env_bool("RTX3050_OPT_SDXL_CUDNN_BENCH", True)
PATCH_VAE = _env_bool("RTX3050_OPT_VAE", True)
# CombinedLinear + block-level prefetch pins 2 full blocks + 406MB combined SwiGLU output,
# causing VBAR eviction stalls on 4GB VRAM (Krea2 76.5s -> 102.9s, GPU util 96.8% -> 80.5%).
# Kept opt-in (default False) for higher-VRAM GPUs (>= 8GB).
USE_COMBINED_LINEAR = _env_bool("RTX3050_OPT_COMBINED_LINEAR", False)
