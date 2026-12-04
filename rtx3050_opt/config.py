"""Runtime configuration flags for rtx3050_comfy_opt extension.

Public-safe defaults:
  - Purely lossless kernel fusions, exact LRU caches, VAE OOM memory, and Linux
    btrfs/container NVMe fast_storage resolution are enabled on NVIDIA CUDA GPUs.
  - Output-altering or warmup-heavy knobs (`ANIMA_GELU_TANH_FUSE`,
    `SDXL_CUDNN_BENCHMARK`, `SDXL_SCOPED_FP16_ACC`) default to OFF unless the
    user opts in via ComfyUI CLI flags (`--fast`, `--feature-flag rtx3050_opt`)
    or explicit `RTX3050_OPT_*` environment variables.
  - `MAX_PINNED_GB` and `FAST_DISK_MIN_GB` scale dynamically with system RAM and
    GPU VRAM so high-VRAM / high-RAM systems are never artificially throttled.

RTX 3050 Laptop (`gpu-unlock`, 4GB VRAM / 30GB RAM) full-speed preset:
  Pass `--feature-flag rtx3050_opt` to ComfyUI (or set `RTX3050_OPT_PROFILE=rtx3050`)
  to activate all laptop-tuned settings identically to the benchmarked profile.
"""

import os

from . import hw_detect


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


def _compute_default_pinned_gb(
    rtx3050_profile: bool,
    ram_gib: float | None,
    vram_gib: float | None,
    lowvram: bool,
    disable_pinned: bool,
) -> float:
    if rtx3050_profile:
        # Empirically tuned for 4GB VRAM / 30GB RAM: keeps SDXL (4.9GB) & MOSS DiT (5.1GB)
        # on full PCIe Pinned DMA while preventing Krea2 (28GB) from starving OS page cache.
        if ram_gib is None or ram_gib < 48.0:
            return 5.2
        return round(min(12.0, ram_gib * 0.1733), 1)

    if disable_pinned:
        return -1.0
    if ram_gib is not None and ram_gib >= 48.0:
        return -1.0
    if vram_gib is not None and vram_gib >= 8.0 and not lowvram:
        return -1.0
    if vram_gib is None and not lowvram:
        return -1.0

    # Low-VRAM (<=6GB) or --lowvram with moderate RAM (<48 GiB): cap proportionally (~17.3% RAM).
    base_ram = ram_gib if ram_gib is not None else 30.0
    return round(max(2.0, min(8.0, base_ram * 0.1733)), 1)


def _compute_default_fast_disk_min_gb(rtx3050_profile: bool, ram_gib: float | None) -> float:
    if rtx3050_profile and (ram_gib is None or ram_gib < 48.0):
        return 7.2
    base_ram = ram_gib if ram_gib is not None else 30.0
    return round(max(4.0, base_ram * 0.24), 1)


def refresh(cli_args=None) -> None:
    """Re-evaluate runtime flags from current CLI args, hardware, and environment variables."""
    global CLI_SIGNALS, CUDA_INFO, SYSTEM_RAM_GIB, RTX3050_PROFILE, PROFILE_NAME
    global ALLOW_UNVERIFIED_PATCHES, CPU_ONLY_MODE, DISABLE_STORAGE_FAST_DISK
    global ENABLED, PATCH_STORAGE, FORCE_STORAGE_FAST_DISK, MAX_PINNED_GB, FAST_DISK_MIN_GB
    global PATCH_ANIMA, ANIMA_CACHE_CROSS_KV, ANIMA_CACHE_ROPE, ANIMA_HYBRID_ATTN
    global ANIMA_GELU_TANH_FUSE, ANIMA_FUSE_RESIDUAL
    global PATCH_KREA2, KREA2_CACHE_TEXT, KREA2_CACHE_PE, KREA2_USE_TRITON
    global KREA2_NATIVE_GQA, KREA2_FUSE_RESIDUAL
    global PATCH_MOSS, MOSS_CACHE_TEXT_EMBEDDER, MOSS_CACHE_ROPE
    global MOSS_FUSE_ATTN_RESIDUAL, MOSS_USE_TRITON
    global PATCH_SNAPREF_MOSS, SNAPREF_MOSS_OFFLOAD_KV
    global PATCH_SNAPREF_ANIMA, SNAPREF_ANIMA_BATCH_CFG, SNAPREF_ANIMA_KV_OFFLOAD_MIB
    global PATCH_SDXL, SDXL_SCOPED_FP16_ACC, SDXL_HYBRID_ATTN, SDXL_CACHE_CROSS_KV
    global SDXL_USE_TRITON, SDXL_CUDNN_BENCHMARK, PATCH_VAE, USE_COMBINED_LINEAR

    CLI_SIGNALS = hw_detect.get_cli_opt_signals(cli_args)
    CUDA_INFO = hw_detect.get_cuda_info()
    SYSTEM_RAM_GIB = hw_detect.get_system_ram_gib()

    env_profile = os.environ.get("RTX3050_OPT_PROFILE", "").strip().lower()
    if CLI_SIGNALS["rtx3050_profile"] is not None:
        RTX3050_PROFILE = bool(CLI_SIGNALS["rtx3050_profile"])
    else:
        RTX3050_PROFILE = env_profile in ("rtx3050", "rtx3050_opt", "laptop")

    PROFILE_NAME = "rtx3050_opt" if RTX3050_PROFILE else "generic"
    deterministic = bool(CLI_SIGNALS["deterministic"])
    fast_any = bool(CLI_SIGNALS["has_fast_any"])
    fast_autotune = bool(CLI_SIGNALS["has_fast_autotune"])
    fast_fp16_acc = bool(CLI_SIGNALS["has_fast_fp16_acc"])

    ALLOW_UNVERIFIED_PATCHES = _env_bool(
        "RTX3050_OPT_ALLOW_UNVERIFIED",
        bool(CLI_SIGNALS["allow_unverified"]),
    )
    CPU_ONLY_MODE = bool(CLI_SIGNALS["cpu_mode"] or CUDA_INFO["is_rocm"])
    DISABLE_STORAGE_FAST_DISK = bool(CLI_SIGNALS["disable_fast_disk"])

    default_max_pinned = _compute_default_pinned_gb(
        rtx3050_profile=RTX3050_PROFILE,
        ram_gib=SYSTEM_RAM_GIB,
        vram_gib=CUDA_INFO["vram_gib"],
        lowvram=bool(CLI_SIGNALS["lowvram"]),
        disable_pinned=bool(CLI_SIGNALS["disable_pinned"]),
    )
    default_fast_disk_min = _compute_default_fast_disk_min_gb(RTX3050_PROFILE, SYSTEM_RAM_GIB)

    default_gelu_tanh = (RTX3050_PROFILE or fast_any) and not deterministic
    default_cudnn_bench = (RTX3050_PROFILE or fast_autotune) and not deterministic
    default_sdxl_fp16_acc = (RTX3050_PROFILE or fast_fp16_acc) and not deterministic

    ENABLED = _env_bool("RTX3050_OPT_ENABLE", True)
    PATCH_STORAGE = _env_bool("RTX3050_OPT_STORAGE", True)
    FORCE_STORAGE_FAST_DISK = _env_bool("RTX3050_OPT_FORCE_FAST_DISK", bool(CLI_SIGNALS["fast_disk"]))
    MAX_PINNED_GB = _env_float("RTX3050_OPT_MAX_PINNED_GB", default_max_pinned)
    FAST_DISK_MIN_GB = _env_float("RTX3050_OPT_FAST_DISK_MIN_GB", default_fast_disk_min)

    PATCH_ANIMA = _env_bool("RTX3050_OPT_ANIMA", True)
    ANIMA_CACHE_CROSS_KV = _env_bool("RTX3050_OPT_ANIMA_CACHE_KV", True)
    ANIMA_CACHE_ROPE = _env_bool("RTX3050_OPT_ANIMA_CACHE_ROPE", True)
    ANIMA_HYBRID_ATTN = _env_bool("RTX3050_OPT_ANIMA_HYBRID_ATTN", True)
    ANIMA_GELU_TANH_FUSE = _env_bool("RTX3050_OPT_ANIMA_GELU_TANH", default_gelu_tanh)
    ANIMA_FUSE_RESIDUAL = _env_bool("RTX3050_OPT_ANIMA_RESIDUAL", True)

    PATCH_KREA2 = _env_bool("RTX3050_OPT_KREA2", True)
    KREA2_CACHE_TEXT = _env_bool("RTX3050_OPT_KREA2_CACHE_TEXT", True)
    KREA2_CACHE_PE = _env_bool("RTX3050_OPT_KREA2_CACHE_PE", True)
    KREA2_USE_TRITON = _env_bool("RTX3050_OPT_TRITON", True)
    KREA2_NATIVE_GQA = _env_bool("RTX3050_OPT_KREA2_GQA", True)
    KREA2_FUSE_RESIDUAL = _env_bool("RTX3050_OPT_KREA2_RESIDUAL", True)

    PATCH_MOSS = _env_bool("RTX3050_OPT_MOSS", True)
    MOSS_CACHE_TEXT_EMBEDDER = _env_bool("RTX3050_OPT_MOSS_CACHE_TE", True)
    MOSS_CACHE_ROPE = _env_bool("RTX3050_OPT_MOSS_CACHE_ROPE", True)
    MOSS_FUSE_ATTN_RESIDUAL = _env_bool("RTX3050_OPT_MOSS_FUSE_RESIDUAL", True)
    MOSS_USE_TRITON = _env_bool("RTX3050_OPT_TRITON", True)

    vram_gib = CUDA_INFO["vram_gib"]
    snapref_low_vram = bool(
        RTX3050_PROFILE
        or CLI_SIGNALS["lowvram"]
        or (vram_gib is not None and vram_gib < 8.0)
    )
    PATCH_SNAPREF_MOSS = _env_bool("RTX3050_OPT_SNAPREF_MOSS", True)
    SNAPREF_MOSS_OFFLOAD_KV = _env_bool(
        "RTX3050_OPT_SNAPREF_MOSS_OFFLOAD_KV",
        snapref_low_vram,
    )

    PATCH_SNAPREF_ANIMA = _env_bool("RTX3050_OPT_SNAPREF_ANIMA", True)
    SNAPREF_ANIMA_BATCH_CFG = _env_bool("RTX3050_OPT_SNAPREF_ANIMA_BATCH_CFG", snapref_low_vram and not deterministic)
    SNAPREF_ANIMA_KV_OFFLOAD_MIB = _env_float(
        "RTX3050_OPT_SNAPREF_ANIMA_KV_OFFLOAD_MIB", 1100.0 if snapref_low_vram else 0.0,
    )

    PATCH_SDXL = _env_bool("RTX3050_OPT_SDXL", True)
    SDXL_SCOPED_FP16_ACC = _env_bool("RTX3050_OPT_SDXL_FP16_ACC", default_sdxl_fp16_acc)
    SDXL_HYBRID_ATTN = _env_bool("RTX3050_OPT_SDXL_HYBRID_ATTN", True)
    SDXL_CACHE_CROSS_KV = _env_bool("RTX3050_OPT_SDXL_CACHE_KV", True)
    SDXL_USE_TRITON = _env_bool("RTX3050_OPT_TRITON", True)
    SDXL_CUDNN_BENCHMARK = _env_bool("RTX3050_OPT_SDXL_CUDNN_BENCH", default_cudnn_bench)

    PATCH_VAE = _env_bool("RTX3050_OPT_VAE", True)
    # CombinedLinear + block-level prefetch pins 2 full blocks + 406MB combined SwiGLU output,
    # causing VBAR eviction stalls on 4GB VRAM (Krea2 76.5s -> 102.9s, GPU util 96.8% -> 80.5%).
    # Kept opt-in (default False) for higher-VRAM GPUs (>= 8GB).
    USE_COMBINED_LINEAR = _env_bool("RTX3050_OPT_COMBINED_LINEAR", False)


refresh()
