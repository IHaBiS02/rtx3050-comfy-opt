"""Optional ComfyUI nodes provided by rtx3050_comfy_opt."""

import logging
import torch

logger = logging.getLogger("rtx3050_comfy_opt")


class RTX3050RegionalCompile:
    """Compiles transformer blocks individually via ModelPatcher object patches.

    Unlike stock TorchCompileModel (which disables DynamicVRAM and can OOM on 4GB GPUs),
    this node registers per-block compiled `forward` methods through `add_object_patch`
    so cloned workflow branches stay completely isolated and `(mode, dynamic)` changes
    take effect cleanly without mutating the shared model in place.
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
        attr_name = None
        blocks = None
        for cand in ("blocks", "layers", "transformer_blocks"):
            seq = getattr(dm, cand, None)
            if seq is not None and len(seq) > 0:
                attr_name = cand
                blocks = seq
                break

        if blocks is None:
            logger.warning("[rtx3050_comfy_opt] RTX3050RegionalCompile: no repeating block list found; returning model unchanged.")
            return (m,)

        key = (mode, bool(dynamic))
        for i, block in enumerate(blocks):
            compiled_map = getattr(block, "_rtx3050_compiled_map", None)
            if compiled_map is None:
                compiled_map = {}
                block._rtx3050_compiled_map = compiled_map
            compiled_fn = compiled_map.get(key)
            if compiled_fn is None:
                compiled_fn = torch.compile(block.forward, mode=mode, dynamic=bool(dynamic))
                compiled_map[key] = compiled_fn
            m.add_object_patch(f"diffusion_model.{attr_name}.{i}.forward", compiled_fn)

        logger.info(
            "[rtx3050_comfy_opt] Registered regional compile on %d %s (mode=%s, dynamic=%s).",
            len(blocks), attr_name, mode, dynamic,
        )
        return (m,)


NODE_CLASS_MAPPINGS = {
    "RTX3050RegionalCompile": RTX3050RegionalCompile,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RTX3050RegionalCompile": "RTX 3050 Regional Block Compile",
}
