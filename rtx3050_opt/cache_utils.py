"""Shared cache lifecycle, VRAM budget, and LoRA/ModelPatcher invalidation helpers.

Ensures that all GPU tensor caches created by `rtx3050_comfy_opt` (KV caches,
TextEmbedder/txtfusion caches, RoPE/PE caches):
  1. Track ComfyUI's `ModelPatcher.patches_uuid` (catching `LoRA A -> B -> A`,
     in-place weight updates, and strength changes even under `torch.inference_mode()`).
  2. Automatically bypass caching whenever an opaque non-LowVramPatch dynamic hook
     is attached to `weight_function` / `bias_function`.
  3. Clear all GPU cache tensors whenever a model is unloaded (`unpatch_model(...,
     unpatch_weights=True)`) so offloaded models never leak VRAM on 4GB GPUs.
  4. Provide reverse-LRU lookup (checking the most-recently-used entry first).
"""

from collections import OrderedDict
import logging
import torch

logger = logging.getLogger("rtx3050_comfy_opt")
_HOOKS_INSTALLED = False

_CACHE_ATTRS = (
    "_rtx3050_pass_ctx_cache",
    "_rtx3050_unet_ctx_cache",
    "_rtx3050_kv_cache",
    "_rtx3050_kv_wsig",
    "_rtx3050_kv_budget_bytes",
    "_rtx3050_kv_ctx_bytes",
    "_rtx3050_txt_cache",
    "_rtx3050_txt_wsig",
    "_rtx3050_pe_cache",
    "_rtx3050_pe_bytes",
    "_rtx3050_te_cache",
    "_rtx3050_te_wsig",
    "_rtx3050_rope_cache",
    "_rtx3050_rope_bytes",
)


def clear_model_caches(root_module) -> int:
    """Drop all `_rtx3050_*` cache attributes across `root_module` and its children."""
    if root_module is None:
        return 0
    cleared = 0
    for m in root_module.modules():
        for attr in _CACHE_ATTRS:
            if hasattr(m, attr):
                val = getattr(m, attr)
                if isinstance(val, dict):
                    val.clear()
                delattr(m, attr)
                cleared += 1
    return cleared


def _is_known_lowvram_patch(fn) -> bool:
    try:
        from comfy.model_patcher import LowVramPatch
        return isinstance(fn, LowVramPatch)
    except Exception:
        return False


def build_weight_signature(modules, patch_uuid=None) -> tuple | None:
    """Return a hashable signature for `modules`, or `None` if caching must be bypassed.

    Returns `None` when an opaque third-party callable (not ComfyUI's `LowVramPatch`)
    is present in `weight_function` / `bias_function`, since its internal mutable state
    cannot be safely tracked by object identity alone.
    """
    sig = [patch_uuid]
    for mod in modules:
        for p in mod.parameters(recurse=False):
            ver = 0 if p.is_inference() else p._version
            sig.append((id(p), p.data_ptr(), ver))
        wf = getattr(mod, "weight_function", None)
        if wf:
            wf_sig = []
            for f in wf:
                if not _is_known_lowvram_patch(f):
                    return None
                patches_for_key = f.patches.get(f.key, ())
                wf_sig.append((id(f), len(patches_for_key)))
            sig.append(("wf", id(mod), tuple(wf_sig)))
        bf = getattr(mod, "bias_function", None)
        if bf:
            bf_sig = []
            for f in bf:
                if not _is_known_lowvram_patch(f):
                    return None
                patches_for_key = f.patches.get(f.key, ())
                bf_sig.append((id(f), len(patches_for_key)))
            sig.append(("bf", id(mod), tuple(bf_sig)))
    return tuple(sig)


def resolve_pass_ctx_id(owner, ctx: torch.Tensor, max_entries: int = 2) -> int:
    """Identify `ctx` with reverse-LRU lookup (most-recent entry checked first)."""
    cache = getattr(owner, "_rtx3050_pass_ctx_cache", None)
    if cache is None:
        cache = OrderedDict()
        owner._rtx3050_pass_ctx_cache = cache

    for cid, c_tensor in reversed(list(cache.items())):
        if (
            c_tensor.shape == ctx.shape
            and c_tensor.dtype == ctx.dtype
            and c_tensor.device == ctx.device
            and torch.equal(c_tensor, ctx)
        ):
            cache.move_to_end(cid)
            return cid

    cid = getattr(owner, "_rtx3050_pass_ctx_seq", 0) + 1
    owner._rtx3050_pass_ctx_seq = cid
    cache[cid] = ctx.detach().clone()
    while len(cache) > max_entries:
        cache.popitem(last=False)
    return cid


def install_patcher_hooks() -> bool:
    """Hook ModelPatcher load/unload so LoRA UUIDs stay fresh and unload frees caches."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return True

    import comfy.model_patcher as mp

    def _stamp_patch_uuid(patcher):
        model = getattr(patcher, "model", None)
        dm = getattr(model, "diffusion_model", None) if model is not None else None
        if dm is None:
            return
        new_uuid = (id(patcher), getattr(patcher, "patches_uuid", None))
        prev_uuid = getattr(dm, "_rtx3050_patch_uuid", None)
        if prev_uuid is not None and prev_uuid != new_uuid:
            clear_model_caches(dm)
        dm._rtx3050_patch_uuid = new_uuid

    orig_patch_model = mp.ModelPatcher.patch_model
    orig_unpatch_model = mp.ModelPatcher.unpatch_model

    def wrapped_patch_model(self, *args, **kwargs):
        res = orig_patch_model(self, *args, **kwargs)
        _stamp_patch_uuid(self)
        return res

    def wrapped_unpatch_model(self, device_to=None, unpatch_weights=True):
        if unpatch_weights:
            model = getattr(self, "model", None)
            dm = getattr(model, "diffusion_model", None) if model is not None else None
            if dm is not None:
                clear_model_caches(dm)
                dm._rtx3050_patch_uuid = None
        return orig_unpatch_model(self, device_to=device_to, unpatch_weights=unpatch_weights)

    mp.ModelPatcher.patch_model = wrapped_patch_model
    mp.ModelPatcher.unpatch_model = wrapped_unpatch_model

    # DynamicVRAM subclass (ModelPatcherDynamic in ComfyUI 0.44+)
    dyn_cls = getattr(mp, "ModelPatcherDynamic", None)
    if dyn_cls is not None:
        orig_dyn_load = dyn_cls.partially_load
        orig_dyn_unpatch = dyn_cls.unpatch_model

        def wrapped_dyn_load(self, *args, **kwargs):
            res = orig_dyn_load(self, *args, **kwargs)
            _stamp_patch_uuid(self)
            return res

        def wrapped_dyn_unpatch(self, device_to=None, unpatch_weights=True):
            if unpatch_weights:
                model = getattr(self, "model", None)
                dm = getattr(model, "diffusion_model", None) if model is not None else None
                if dm is not None:
                    clear_model_caches(dm)
                    dm._rtx3050_patch_uuid = None
            return orig_dyn_unpatch(self, device_to=device_to, unpatch_weights=unpatch_weights)

        dyn_cls.partially_load = wrapped_dyn_load
        dyn_cls.unpatch_model = wrapped_dyn_unpatch

    _HOOKS_INSTALLED = True
    return True
