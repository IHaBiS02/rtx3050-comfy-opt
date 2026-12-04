"""rtx3050-comfy-opt — ComfyUI-Manager compatible runtime optimization extension.

Applies transparent runtime kernel fusions, bit-exact caches, 2D VAE OOM
memory, and Linux btrfs/container NVMe fast_disk resolution without modifying
any files inside ComfyUI/.

By default, uses hardware-adaptive, lossless settings safe for any NVIDIA CUDA
GPU. Pass `--feature-flag rtx3050_opt` (or `RTX3050_OPT_PROFILE=rtx3050`) to
activate the full RTX 3050 4GB Laptop (`gpu-unlock`) speed preset.
"""

import logging

from .rtx3050_opt import config
from .rtx3050_opt.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

logger = logging.getLogger("rtx3050_comfy_opt")


def _install_all():
    if not config.ENABLED:
        logger.info("[rtx3050_comfy_opt] Disabled via RTX3050_OPT_ENABLE=0.")
        return

    gpu_name = config.CUDA_INFO.get("name") or "CPU/unknown"
    vram_gib = config.CUDA_INFO.get("vram_gib")
    vram_str = f"{vram_gib:.1f} GiB" if vram_gib is not None else "n/a"
    ram_str = f"{config.SYSTEM_RAM_GIB:.1f} GiB" if config.SYSTEM_RAM_GIB is not None else "n/a"
    logger.info(
        "[rtx3050_comfy_opt] Initializing (profile=%s, gpu=%s, vram=%s, ram=%s, "
        "gelu_tanh=%s, cudnn_bench=%s, sdxl_fp16_acc=%s, max_pinned_gb=%.1f).",
        config.PROFILE_NAME,
        gpu_name,
        vram_str,
        ram_str,
        config.ANIMA_GELU_TANH_FUSE,
        config.SDXL_CUDNN_BENCHMARK,
        config.SDXL_SCOPED_FP16_ACC,
        config.MAX_PINNED_GB,
    )

    if config.PATCH_STORAGE:
        try:
            from .rtx3050_opt import storage_patch
            storage_patch.install()
        except Exception as e:
            logger.warning("[rtx3050_comfy_opt] storage_patch failed: %s", e)

    if config.CPU_ONLY_MODE:
        logger.info("[rtx3050_comfy_opt] Skipping CUDA model patches (cpu_mode=%s, is_rocm=%s).",
                    config.CLI_SIGNALS.get("cpu_mode"), config.CUDA_INFO.get("is_rocm"))
        return

    try:
        from .rtx3050_opt import cache_utils
        cache_utils.install_patcher_hooks()
    except Exception as e:
        logger.warning(
            "[rtx3050_comfy_opt] cache_utils hooks failed (%s); KV/text caches will remain bypassed for safety.",
            e,
        )

    if config.PATCH_ANIMA:
        try:
            from .rtx3050_opt import anima_patch
            anima_patch.install()
        except Exception as e:
            logger.warning("[rtx3050_comfy_opt] anima_patch failed: %s", e)

    if config.PATCH_SNAPREF_ANIMA:
        try:
            from .rtx3050_opt import snapref_anima_patch
            snapref_anima_patch.install()
        except Exception as e:
            logger.warning("[rtx3050_comfy_opt] snapref_anima_patch failed: %s", e)

    if config.PATCH_KREA2:
        try:
            from .rtx3050_opt import krea2_patch
            krea2_patch.install()
        except Exception as e:
            logger.warning("[rtx3050_comfy_opt] krea2_patch failed: %s", e)

    if config.PATCH_MOSS:
        try:
            from .rtx3050_opt import moss_patch
            moss_patch.install()
        except Exception as e:
            logger.warning("[rtx3050_comfy_opt] moss_patch failed: %s", e)

    if config.PATCH_SNAPREF_MOSS:
        try:
            from .rtx3050_opt import snapref_moss_patch
            snapref_moss_patch.install()
        except Exception as e:
            logger.warning("[rtx3050_comfy_opt] snapref_moss_patch failed: %s", e)

    if config.PATCH_SDXL:
        try:
            from .rtx3050_opt import sdxl_patch
            sdxl_patch.install()
        except Exception as e:
            logger.warning("[rtx3050_comfy_opt] sdxl_patch failed: %s", e)

    if config.PATCH_VAE:
        try:
            from .rtx3050_opt import vae_patch
            vae_patch.install()
        except Exception as e:
            logger.warning("[rtx3050_comfy_opt] vae_patch failed: %s", e)


_install_all()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
