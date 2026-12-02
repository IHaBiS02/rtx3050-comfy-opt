"""rtx3050-comfy-opt — ComfyUI-Manager compatible runtime optimization extension.

Automatically applies runtime kernel fusions and memory optimizations for
RTX 3050 4GB Laptop (10DE:25AB, 64-bit GDDR6, Zagitta/gpu-unlock) on startup
without modifying any files inside ComfyUI/.
"""

import logging

from .rtx3050_opt import config
from .rtx3050_opt.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

logger = logging.getLogger("rtx3050_comfy_opt")


def _install_all():
    if not config.ENABLED:
        logger.info("[rtx3050_comfy_opt] Disabled via RTX3050_OPT_ENABLE=0.")
        return

    try:
        from .rtx3050_opt import cache_utils
        cache_utils.install_patcher_hooks()
    except Exception as e:
        logger.warning(
            "[rtx3050_comfy_opt] cache_utils hooks failed (%s); KV/text caches will remain bypassed for safety.",
            e,
        )

    if config.PATCH_STORAGE:
        try:
            from .rtx3050_opt import storage_patch
            storage_patch.install()
        except Exception as e:
            logger.warning("[rtx3050_comfy_opt] storage_patch failed: %s", e)

    if config.PATCH_ANIMA:
        try:
            from .rtx3050_opt import anima_patch
            anima_patch.install()
        except Exception as e:
            logger.warning("[rtx3050_comfy_opt] anima_patch failed: %s", e)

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
