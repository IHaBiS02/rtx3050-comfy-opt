"""Optional ComfyUI nodes provided by rtx3050_comfy_opt."""

import logging
import torch

logger = logging.getLogger("rtx3050_comfy_opt")


class RTX3050RegionalCompile:
    """Compiles transformer blocks individually via ModelPatcher object patches.

    Unlike stock TorchCompileModel (which disables DynamicVRAM and can OOM on 4GB GPUs),
    this node retrieves each branch's effective `forward` via `m.get_model_object(...)`
    (preserving any prior `object_patches` on that branch), caches compiled wrappers
    keyed by `(target_identity, mode, dynamic)`, and installs them via `add_object_patch`
    so cloned workflow branches remain completely isolated.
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

        dyn_flag = bool(dynamic)
        for i, block in enumerate(blocks):
            patch_path = f"diffusion_model.{attr_name}.{i}.forward"
            # Resolve the branch's effective forward (including any pre-existing object_patch)
            if patch_path in m.object_patches:
                target_fwd = m.object_patches[patch_path]
                target_identity = target_fwd
            else:
                target_fwd = m.get_model_object(patch_path)
                target_identity = getattr(target_fwd, "__func__", target_fwd)

            compiled_list = getattr(block, "_rtx3050_compiled_entries", None)
            if compiled_list is None:
                compiled_list = []
                block._rtx3050_compiled_entries = compiled_list

            compiled_fn = None
            for saved_id, saved_mode, saved_dyn, saved_fn in compiled_list:
                if saved_id is target_identity and saved_mode == mode and saved_dyn == dyn_flag:
                    compiled_fn = saved_fn
                    break
            if compiled_fn is None:
                compiled_fn = torch.compile(target_fwd, mode=mode, dynamic=dyn_flag)
                compiled_list.append((target_identity, mode, dyn_flag, compiled_fn))
                if len(compiled_list) > 8:
                    compiled_list.pop(0)
            m.add_object_patch(patch_path, compiled_fn)

        logger.info(
            "[rtx3050_comfy_opt] Registered regional compile on %d %s (mode=%s, dynamic=%s).",
            len(blocks), attr_name, mode, dyn_flag,
        )
        return (m,)


NODE_CLASS_MAPPINGS = {
    "RTX3050RegionalCompile": RTX3050RegionalCompile,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RTX3050RegionalCompile": "RTX 3050 Regional Block Compile",
}
