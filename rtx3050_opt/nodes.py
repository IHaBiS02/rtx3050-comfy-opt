"""Optional ComfyUI nodes provided by rtx3050_comfy_opt."""

import logging
import torch

logger = logging.getLogger("rtx3050_comfy_opt")


class RTX3050RegionalCompile:
    """Compiles transformer blocks individually via ModelPatcher object patches.

    Unlike stock TorchCompileModel (which disables DynamicVRAM and can OOM on 4GB GPUs),
    this node resolves parent and leaf `object_patches` (`diffusion_model`,
    `diffusion_model.<attr>`, `diffusion_model.<attr>.<i>`, and `.forward`), caches
    compiled wrappers keyed by `(target_identity, mode, dynamic)`, and installs them via
    `add_object_patch` so cloned workflow branches remain completely isolated.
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
        dm_base = getattr(m.model, "diffusion_model", None)
        dm = m.object_patches.get("diffusion_model", dm_base)

        attr_name = None
        blocks = None
        for cand in ("blocks", "layers", "transformer_blocks"):
            seq_path = f"diffusion_model.{cand}"
            seq = m.object_patches.get(seq_path, getattr(dm, cand, None))
            if seq is not None and len(seq) > 0:
                attr_name = cand
                blocks = seq
                break

        if blocks is None:
            logger.warning("[rtx3050_comfy_opt] RTX3050RegionalCompile: no repeating block list found; returning model unchanged.")
            return (m,)

        dm_patched = "diffusion_model" in m.object_patches
        seq_path = f"diffusion_model.{attr_name}"
        seq_patched = seq_path in m.object_patches

        dyn_flag = bool(dynamic)
        compiled_count = 0
        for i in range(len(blocks)):
            block_path = f"diffusion_model.{attr_name}.{i}"
            # ComfyUI's unpatch_model restores object_patches_backup in insertion order;
            # adding a child `.forward` patch when a parent path is already patched would
            # restore the child backup onto the unpatched parent block. Skip parent-patched blocks.
            if dm_patched or seq_patched or (block_path in m.object_patches):
                continue

            block = blocks[i]
            patch_path = f"{block_path}.forward"

            if patch_path in m.object_patches:
                target_fwd = m.object_patches[patch_path]
                target_identity = target_fwd
            else:
                # Use get_model_object() so if another cloned branch currently has an active
                # `.forward` patch on the shared model, we resolve the original from shared
                # `object_patches_backup` instead of capturing the other branch's patched fn.
                target_fwd = m.get_model_object(patch_path)
                raw_fn = getattr(target_fwd, "__func__", target_fwd)
                target_identity = (block, raw_fn)

            compiled_list = getattr(block, "_rtx3050_compiled_entries", None)
            if compiled_list is None:
                compiled_list = []
                block._rtx3050_compiled_entries = compiled_list

            compiled_fn = None
            for saved_id, saved_mode, saved_dyn, saved_fn in compiled_list:
                same_target = (
                    (isinstance(saved_id, tuple) and isinstance(target_identity, tuple)
                     and saved_id[0] is target_identity[0] and saved_id[1] is target_identity[1])
                    or (saved_id is target_identity)
                )
                if same_target and saved_mode == mode and saved_dyn == dyn_flag:
                    compiled_fn = saved_fn
                    break
            if compiled_fn is None:
                compiled_fn = torch.compile(target_fwd, mode=mode, dynamic=dyn_flag)
                compiled_list.append((target_identity, mode, dyn_flag, compiled_fn))
                if len(compiled_list) > 8:
                    compiled_list.pop(0)
            m.add_object_patch(patch_path, compiled_fn)
            compiled_count += 1

        logger.info(
            "[rtx3050_comfy_opt] Registered regional compile on %d/%d %s (mode=%s, dynamic=%s).",
            compiled_count, len(blocks), attr_name, mode, dyn_flag,
        )
        return (m,)


NODE_CLASS_MAPPINGS = {
    "RTX3050RegionalCompile": RTX3050RegionalCompile,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RTX3050RegionalCompile": "RTX 3050 Regional Block Compile",
}
