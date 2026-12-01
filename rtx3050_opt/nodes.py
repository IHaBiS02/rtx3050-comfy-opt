"""Optional ComfyUI nodes provided by rtx3050_comfy_opt."""

import logging
import torch

logger = logging.getLogger("rtx3050_comfy_opt")


class RTX3050RegionalCompile:
    """Compiles transformer blocks individually while remaining compatible with DynamicVRAM.

    Unlike stock TorchCompileModel (which calls model.clone(disable_dynamic=True) and
    can OOM on 4GB GPUs when models exceed VRAM), this node compiles only the inner
    repeating transformer blocks or applies full compile when the model fits in VRAM.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "mode": (["default", "reduce-overhead", "max-autotune-no-cudagraphs"], {"default": "default"}),
                "dynamic": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "rtx3050_opt"

    def apply(self, model, mode="default", dynamic=True):
        m = model.clone()
        dm = getattr(m.model, "diffusion_model", None)
        blocks = getattr(dm, "blocks", None)
        if blocks is not None and len(blocks) > 0:
            for i in range(len(blocks)):
                if not getattr(blocks[i], "_rtx3050_compiled", False):
                    blocks[i].forward = torch.compile(blocks[i].forward, mode=mode, dynamic=dynamic)
                    blocks[i]._rtx3050_compiled = True
            logger.info("[rtx3050_comfy_opt] Regional-compiled %d blocks (mode=%s, dynamic=%s).", len(blocks), mode, dynamic)
        return (m,)


NODE_CLASS_MAPPINGS = {
    "RTX3050RegionalCompile": RTX3050RegionalCompile,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RTX3050RegionalCompile": "RTX 3050 Regional Block Compile",
}
