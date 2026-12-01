"""rtx3050_comfy_opt — Transparent runtime optimization extension for ComfyUI on RTX 3050 Laptop.

Loaded without modifying any files inside ComfyUI/ via:
    --extra-model-paths-config /path/to/rtx3050-comfy-opt/extra_model_paths.yaml
"""

import logging

from . import config
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

logger = logging.getLogger("rtx3050_comfy_opt")


def _install_all():
    if not config.ENABLED:
        logger.info("[rtx3050_comfy_opt] Disabled via RTX3050_OPT_ENABLE=0.")
        return

    if config.PATCH_STORAGE:
        try:
            from . import storage_patch
            storage_patch.install()
        except Exception as e:
            logger.warning("[rtx3050_comfy_opt] storage_patch failed: %s", e)

    if config.PATCH_ANIMA:
        try:
            from . import anima_patch
            anima_patch.install()
        except Exception as e:
            logger.warning("[rtx3050_comfy_opt] anima_patch failed: %s", e)

    if config.PATCH_KREA2:
        try:
            from . import krea2_patch
            krea2_patch.install()
        except Exception as e:
            logger.warning("[rtx3050_comfy_opt] krea2_patch failed: %s", e)


_install_all()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
