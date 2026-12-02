"""Runtime optimization patch for 2D VAE decoding on 4GB VRAM GPUs.

Remembers `(vae_model, shape, dtype, device)` combinations where top-level `VAE.decode()`
actually fell back to ComfyUI's tiled 2D decode path (`decode_tiled_` / `_decode_tiled_owned`)
along with the exact post-load `free_memory` watermark observed inside `VAE.decode()`.
On subsequent identical decodes when post-load free VRAM is still at or below that watermark
(+64 MiB hysteresis), skips the doomed untiled decode attempt + OOM allocator cleanup and
routes directly to ComfyUI's tiled 2D decode path.

Design guarantees:
  - Zero duplicate `load_models_gpu()` calls on normal decodes (no pre-load when no OOM
    history exists; observes `ModelPatcher.get_free_memory()` inside upstream `VAE.decode`).
  - Calls `throw_exception_if_invalid()` BEFORE accessing `self.device`.
  - Detects top-level tiled fallback via `decode_tiled_` / `_decode_tiled_owned`, so internal
    VAE attention OOM self-recovery that completes untiled decode is NEVER falsely recorded.
  - Wraps direct-tiled path `load_models_gpu()` in the same OOM fallback guard as upstream.
"""

from collections import OrderedDict
import logging
import threading

from . import config

logger = logging.getLogger("rtx3050_comfy_opt")
_INSTALLED = False

_MAX_OOM_HISTORY = 64
_VRAM_HYSTERESIS_BYTES = 64 * 1024 * 1024  # 64 MiB recovery margin
_OOM_LOCK = threading.Lock()
_OOM_HISTORY: OrderedDict[tuple, int] = OrderedDict()
_TLS = threading.local()


def clear_oom_history() -> None:
    with _OOM_LOCK:
        _OOM_HISTORY.clear()


def install() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True

    import comfy.model_management as mm
    import comfy.model_patcher as mp
    import comfy.model_prefetch
    import comfy.sd

    orig_decode = comfy.sd.VAE.decode
    orig_decode_tiled_ = comfy.sd.VAE.decode_tiled_
    orig_decode_tiled_owned = comfy.sd.VAE._decode_tiled_owned
    orig_get_free_memory = mp.ModelPatcher.get_free_memory

    from .patch_guard import verify_targets

    if not verify_targets(
        "vae_patch",
        {
            "vae.VAE.decode": orig_decode,
        },
        allow_unverified=config.ALLOW_UNVERIFIED_PATCHES,
    ):
        return False

    def tracked_get_free_memory(self, device):
        val = orig_get_free_memory(self, device)
        if getattr(_TLS, "in_vae_decode", False) and self is getattr(_TLS, "active_patcher", None):
            # Capture the exact post-load free_memory measured by upstream VAE.decode (before tiled fallback)
            if not getattr(_TLS, "tiled_fallback_used", False):
                _TLS.last_free_mem = val
        return val

    def tracked_decode_tiled_(self, *args, **kwargs):
        if getattr(_TLS, "in_vae_decode", False):
            _TLS.tiled_fallback_used = True
        return orig_decode_tiled_(self, *args, **kwargs)

    def tracked_decode_tiled_owned(self, *args, **kwargs):
        if getattr(_TLS, "in_vae_decode", False):
            _TLS.tiled_fallback_used = True
        return orig_decode_tiled_owned(self, *args, **kwargs)

    def _run_tiled_2d(self, samples_eff):
        mm.soft_empty_cache()
        if self.handles_tiling:
            tile = 256 // self.spacial_compression_decode()
            overlap = tile // 4
            pixel_samples = self._decode_tiled_owned(samples_eff, tile_x=tile, tile_y=tile, overlap=overlap)
        else:
            pixel_samples = self.decode_tiled_(samples_eff)
        return pixel_samples.to(self.output_device).movedim(1, -1)

    def fast_vae_decode(self, samples_in, vae_options={}):
        # Preserve upstream invalid-VAE error before accessing `self.device`
        self.throw_exception_if_invalid()

        if (
            not config.PATCH_VAE
            or vae_options
            or self.extra_1d_channel is not None
            or getattr(self.first_stage_model, "comfy_decode_estimate_is_reliable", False)
            or not mm.is_device_cuda(self.device)
        ):
            return orig_decode(self, samples_in, vae_options=vae_options)

        samples_eff = samples_in[:, :, 0] if (self.latent_dim == 2 and samples_in.ndim == 5) else samples_in
        if samples_eff.ndim != 4:
            return orig_decode(self, samples_in, vae_options=vae_options)

        key = (
            id(self.first_stage_model),
            type(self.first_stage_model),
            tuple(samples_eff.shape),
            self.vae_dtype,
            str(self.device),
        )
        with _OOM_LOCK:
            recorded_free = _OOM_HISTORY.get(key)
            if recorded_free is not None:
                _OOM_HISTORY.move_to_end(key)

        # Only pre-load when an OOM watermark exists; normal first-time decodes go straight to
        # `orig_decode` with ZERO duplicate `load_models_gpu()` calls.
        if recorded_free is not None:
            load_oom = False
            free_after_load = None
            with mm.cuda_device_context(self.device):
                try:
                    memory_used = self.memory_used_decode(samples_eff.shape, self.vae_dtype)
                    with comfy.model_prefetch.pause_malloc_graph():
                        mm.load_models_gpu([self.patcher], memory_required=memory_used, force_full_load=self.disable_offload)
                    free_after_load = self.patcher.get_free_memory(self.device)
                except Exception as e:
                    mm.raise_non_oom(e)
                    logging.warning("Warning: Ran out of memory loading VAE for regular decoding, retrying with tiled VAE decoding.")
                    load_oom = True

                if load_oom:
                    # Keep existing post-load watermark intact (do not overwrite with post-failure free mem)
                    return _run_tiled_2d(self, samples_eff)

                if free_after_load <= recorded_free + _VRAM_HYSTERESIS_BYTES:
                    logger.info(
                        "[rtx3050_comfy_opt] Skipping doomed untiled 2D VAE decode (shape=%s, post-load free=%d MiB <= OOM watermark %d MiB); tiling directly.",
                        tuple(samples_eff.shape),
                        free_after_load // (1024 * 1024),
                        recorded_free // (1024 * 1024),
                    )
                    return _run_tiled_2d(self, samples_eff)

        # Normal path (or VRAM recovered above watermark): run upstream VAE.decode once and observe
        # BOTH its exact post-load `free_memory` and whether top-level tiled fallback was entered.
        prev_in = getattr(_TLS, "in_vae_decode", False)
        prev_tiled = getattr(_TLS, "tiled_fallback_used", False)
        prev_patcher = getattr(_TLS, "active_patcher", None)
        prev_free = getattr(_TLS, "last_free_mem", None)
        _TLS.in_vae_decode = True
        _TLS.tiled_fallback_used = False
        _TLS.active_patcher = self.patcher
        _TLS.last_free_mem = None
        try:
            out = orig_decode(self, samples_in, vae_options=vae_options)
            tiled_fallback = bool(_TLS.tiled_fallback_used)
            observed_free = _TLS.last_free_mem
        finally:
            _TLS.in_vae_decode = prev_in
            _TLS.tiled_fallback_used = prev_tiled
            _TLS.active_patcher = prev_patcher
            _TLS.last_free_mem = prev_free

        with _OOM_LOCK:
            if tiled_fallback and observed_free is not None:
                prev_val = _OOM_HISTORY.get(key, 0)
                _OOM_HISTORY[key] = max(prev_val, int(observed_free))
                _OOM_HISTORY.move_to_end(key)
                while len(_OOM_HISTORY) > _MAX_OOM_HISTORY:
                    _OOM_HISTORY.popitem(last=False)
            elif not tiled_fallback and key in _OOM_HISTORY:
                # Untiled decode succeeded at higher free VRAM -> drop stale OOM record
                del _OOM_HISTORY[key]

        return out

    mp.ModelPatcher.get_free_memory = tracked_get_free_memory
    comfy.sd.VAE.decode_tiled_ = tracked_decode_tiled_
    comfy.sd.VAE._decode_tiled_owned = tracked_decode_tiled_owned
    comfy.sd.VAE.decode = fast_vae_decode

    _INSTALLED = True
    logger.info("[rtx3050_comfy_opt] Installed 2D VAE OOM-memory direct-tiling patch.")
    return True
