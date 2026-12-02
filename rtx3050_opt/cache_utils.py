"""Shared cache lifecycle, VRAM budget, and LoRA/ModelPatcher invalidation helpers.

Ensures that all GPU tensor caches created by `rtx3050_comfy_opt` (KV caches,
TextEmbedder/txtfusion caches, RoPE/PE caches):
  1. Track ComfyUI's `ModelPatcher.patches_uuid` AND a monotonic hook generation
     counter bumped on `patch_hooks` / `unpatch_hooks` / `restore_hook_patches`
     (catching in-place `prev.data.copy_(value)` weight hook swaps under the same UUID!).
  2. Automatically bypass caching whenever:
     - patcher lifecycle hooks failed to install (`not is_patcher_hooks_installed()`),
     - autograd is enabled (`torch.is_grad_enabled()`),
     - any target or child module has PyTorch forward/pre-forward hooks, or
     - an opaque non-LowVramPatch dynamic hook is attached to `weight_function` / `bias_function`.
  3. Clear all GPU cache tensors on BOTH full unload (`unpatch_model(..., unpatch_weights=True)`)
     AND partial VRAM offload (`partially_unload(...)`) so 4GB GPUs never leak cached VRAM.
  4. Provide reverse-LRU lookup (checking the most-recently-used entry first).
"""

from collections import OrderedDict
import logging
import threading
import torch
import torch.nn as nn

logger = logging.getLogger("rtx3050_comfy_opt")
_HOOKS_INSTALLED = False
CACHE_LOCK = threading.RLock()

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
    "_rtx3050_rope_emb_cache",
)


def is_patcher_hooks_installed() -> bool:
    return _HOOKS_INSTALLED


def has_forward_hooks(mod: nn.Module) -> bool:
    """Return True if `mod` or any child submodule has forward or pre-forward hooks."""
    for sub in mod.modules():
        if getattr(sub, "_forward_hooks", None) or getattr(sub, "_forward_pre_hooks", None):
            return True
    return False


def has_custom_forward(mod: nn.Module) -> bool:
    """Return True if `mod` or any child has forward/pre-forward hooks OR an instance `.forward` patch."""
    for sub in mod.modules():
        if (
            getattr(sub, "_forward_hooks", None)
            or getattr(sub, "_forward_pre_hooks", None)
            or ("forward" in sub.__dict__)
        ):
            return True
    return False


def clear_model_caches(root_module) -> int:
    """Drop all `_rtx3050_*` cache attributes across `root_module` and its children."""
    if root_module is None:
        return 0
    cleared = 0
    with CACHE_LOCK:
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

    Bypasses caching when:
      - ModelPatcher lifecycle hooks are not installed (would lack unload/LoRA invalidation),
      - autograd is enabled (`torch.is_grad_enabled()`),
      - any module has PyTorch forward / pre-forward hooks OR an instance `.forward` patch, or
      - an opaque third-party callable (not `LowVramPatch`) is in `weight_function`/`bias_function`.

    Includes active CUDA autocast state/dtype so cached outputs never mix across autocast regimes.
    """
    if not _HOOKS_INSTALLED or torch.is_grad_enabled():
        return None
    autocast_on = torch.is_autocast_enabled("cuda")
    autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_on else None
    sig = [patch_uuid, autocast_on, autocast_dtype]
    for mod in modules:
        if (
            getattr(mod, "_forward_hooks", None)
            or getattr(mod, "_forward_pre_hooks", None)
            or ("forward" in mod.__dict__)
            or (getattr(mod, "function", None) is not None)
        ):
            return None
        sig.append((id(mod), type(mod)))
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


def resolve_pass_ctx_id(owner, ctx: torch.Tensor, max_entries: int = 2) -> int | None:
    """Identify `ctx` with reverse-LRU lookup (most-recent entry checked first).

    Returns `None` without allocating any GPU tensors if ModelPatcher lifecycle hooks
    are not installed.
    """
    if not _HOOKS_INSTALLED:
        return None
    with CACHE_LOCK:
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
                if cid in cache:
                    cache.move_to_end(cid)
                return cid

        cid = getattr(owner, "_rtx3050_pass_ctx_seq", 0) + 1
        owner._rtx3050_pass_ctx_seq = cid
        cache[cid] = ctx.detach().clone()
        while len(cache) > max_entries:
            cache.popitem(last=False)
        return cid


def _get_dm(patcher):
    model = getattr(patcher, "model", None)
    return getattr(model, "diffusion_model", None) if model is not None else None


def _invalidate_for_hook_change(patcher):
    """Bump monotonic hook generation and wipe caches (catches `.data.copy_` hook swaps)."""
    dm = _get_dm(patcher)
    if dm is None:
        return
    gen = getattr(dm, "_rtx3050_hook_gen", 0) + 1
    dm._rtx3050_hook_gen = gen
    clear_model_caches(dm)
    dm._rtx3050_patch_uuid = (id(patcher), getattr(patcher, "patches_uuid", None), gen)


def _stamp_patch_uuid(patcher):
    dm = _get_dm(patcher)
    if dm is None:
        return
    gen = getattr(dm, "_rtx3050_hook_gen", 0)
    new_uuid = (id(patcher), getattr(patcher, "patches_uuid", None), gen)
    prev_uuid = getattr(dm, "_rtx3050_patch_uuid", None)
    if prev_uuid is not None and prev_uuid != new_uuid:
        clear_model_caches(dm)
    dm._rtx3050_patch_uuid = new_uuid


def install_patcher_hooks() -> bool:
    """Hook ModelPatcher load/unload/partial-unload/hook-swap lifecycle methods."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return True

    import comfy.model_patcher as mp

    orig_patch_model = mp.ModelPatcher.patch_model
    orig_unpatch_model = mp.ModelPatcher.unpatch_model
    orig_partially_unload = mp.ModelPatcher.partially_unload
    orig_patch_hooks = mp.ModelPatcher.patch_hooks
    orig_unpatch_hooks = mp.ModelPatcher.unpatch_hooks
    orig_restore_hook_patches = mp.ModelPatcher.restore_hook_patches

    def wrapped_patch_model(self, *args, **kwargs):
        res = orig_patch_model(self, *args, **kwargs)
        _stamp_patch_uuid(self)
        return res

    def wrapped_unpatch_model(self, device_to=None, unpatch_weights=True):
        if unpatch_weights:
            dm = _get_dm(self)
            if dm is not None:
                clear_model_caches(dm)
                dm._rtx3050_patch_uuid = None
        return orig_unpatch_model(self, device_to=device_to, unpatch_weights=unpatch_weights)

    def wrapped_partially_unload(self, *args, **kwargs):
        dm = _get_dm(self)
        if dm is not None:
            clear_model_caches(dm)
        return orig_partially_unload(self, *args, **kwargs)

    def wrapped_patch_hooks(self, *args, **kwargs):
        res = orig_patch_hooks(self, *args, **kwargs)
        _invalidate_for_hook_change(self)
        return res

    def wrapped_unpatch_hooks(self, *args, **kwargs):
        res = orig_unpatch_hooks(self, *args, **kwargs)
        _invalidate_for_hook_change(self)
        return res

    def wrapped_restore_hook_patches(self, *args, **kwargs):
        res = orig_restore_hook_patches(self, *args, **kwargs)
        _invalidate_for_hook_change(self)
        return res

    mp.ModelPatcher.patch_model = wrapped_patch_model
    mp.ModelPatcher.unpatch_model = wrapped_unpatch_model
    mp.ModelPatcher.partially_unload = wrapped_partially_unload
    mp.ModelPatcher.patch_hooks = wrapped_patch_hooks
    mp.ModelPatcher.unpatch_hooks = wrapped_unpatch_hooks
    mp.ModelPatcher.restore_hook_patches = wrapped_restore_hook_patches

    # DynamicVRAM subclass (ModelPatcherDynamic in ComfyUI 0.44+)
    dyn_cls = getattr(mp, "ModelPatcherDynamic", None)
    if dyn_cls is not None:
        orig_dyn_load = dyn_cls.partially_load
        orig_dyn_unpatch = dyn_cls.unpatch_model
        orig_dyn_partial_unload = dyn_cls.partially_unload
        orig_dyn_unpatch_hooks = dyn_cls.unpatch_hooks

        def wrapped_dyn_load(self, *args, **kwargs):
            res = orig_dyn_load(self, *args, **kwargs)
            _stamp_patch_uuid(self)
            return res

        def wrapped_dyn_unpatch(self, device_to=None, unpatch_weights=True):
            if unpatch_weights:
                dm = _get_dm(self)
                if dm is not None:
                    clear_model_caches(dm)
                    dm._rtx3050_patch_uuid = None
            return orig_dyn_unpatch(self, device_to=device_to, unpatch_weights=unpatch_weights)

        def wrapped_dyn_partial_unload(self, *args, **kwargs):
            dm = _get_dm(self)
            if dm is not None:
                clear_model_caches(dm)
            return orig_dyn_partial_unload(self, *args, **kwargs)

        def wrapped_dyn_unpatch_hooks(self, *args, **kwargs):
            res = orig_dyn_unpatch_hooks(self, *args, **kwargs)
            _invalidate_for_hook_change(self)
            return res

        dyn_cls.partially_load = wrapped_dyn_load
        dyn_cls.unpatch_model = wrapped_dyn_unpatch
        dyn_cls.partially_unload = wrapped_dyn_partial_unload
        dyn_cls.unpatch_hooks = wrapped_dyn_unpatch_hooks

    _HOOKS_INSTALLED = True
    return True
