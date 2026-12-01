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


ENABLED = _env_bool("RTX3050_OPT_ENABLE", True)
PATCH_STORAGE = _env_bool("RTX3050_OPT_STORAGE", True)
FORCE_STORAGE_FAST_DISK = _env_bool("RTX3050_OPT_FORCE_FAST_DISK", False)
PATCH_ANIMA = _env_bool("RTX3050_OPT_ANIMA", True)
ANIMA_GELU_TANH_FUSE = _env_bool("RTX3050_OPT_ANIMA_GELU_TANH", False)
PATCH_KREA2 = _env_bool("RTX3050_OPT_KREA2", True)
KREA2_USE_TRITON = _env_bool("RTX3050_OPT_TRITON", True)
KREA2_NATIVE_GQA = _env_bool("RTX3050_OPT_KREA2_GQA", True)
KREA2_FUSE_RESIDUAL = _env_bool("RTX3050_OPT_KREA2_RESIDUAL", True)
ANIMA_FUSE_RESIDUAL = _env_bool("RTX3050_OPT_ANIMA_RESIDUAL", True)
PATCH_MOSS = _env_bool("RTX3050_OPT_MOSS", True)
MOSS_CACHE_TEXT_EMBEDDER = _env_bool("RTX3050_OPT_MOSS_CACHE_TE", True)
MOSS_CACHE_ROPE = _env_bool("RTX3050_OPT_MOSS_CACHE_ROPE", True)
MOSS_USE_TRITON = _env_bool("RTX3050_OPT_TRITON", True)
# CombinedLinear + block-level prefetch pins 2 full blocks + 406MB combined SwiGLU output,
# causing VBAR eviction stalls on 4GB VRAM (Krea2 76.5s -> 102.9s, GPU util 96.8% -> 80.5%).
# Kept opt-in (default False) for higher-VRAM GPUs (>= 8GB).
USE_COMBINED_LINEAR = _env_bool("RTX3050_OPT_COMBINED_LINEAR", False)
