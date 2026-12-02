"""Runtime optimization patch for 2D VAE decoding on 4GB VRAM GPUs.

Remembers `(vae_model, shape, dtype, device)` combinations that previously hit CUDA OOM
during untiled 2D `VAE.decode()` (for VAEs without `comfy_decode_estimate_is_reliable`)
along with the free-VRAM watermark at which OOM occurred. On subsequent identical decodes
when free VRAM is still at or below that watermark (+64 MiB hysteresis), skips the doomed
untiled decode attempt + OOM allocator cleanup and routes directly to ComfyUI's own
tiled 2D decode path (`_decode_tiled_owned` / `decode_tiled_`). If free VRAM recovers
above the watermark, normal untiled decoding is attempted again automatically.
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
    import comfy.model_prefetch
    import comfy.sd

    orig_decode = comfy.sd.VAE.decode
    orig_raise_non_oom = mm.raise_non_oom

    def tracked_raise_non_oom(e):
        # Returns normally ONLY when `e` is an OOM exception; re-raises everything else.
        orig_raise_non_oom(e)
        if getattr(_TLS, "in_vae_decode", False):
            _TLS.oom_seen = True

    def fast_vae_decode(self, samples_in, vae_options={}):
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

        if recorded_free is not None:
            self.throw_exception_if_invalid()
            with mm.cuda_device_context(self.device):
                memory_used = self.memory_used_decode(samples_eff.shape, self.vae_dtype)
                with comfy.model_prefetch.pause_malloc_graph():
                    mm.load_models_gpu([self.patcher], memory_required=memory_used, force_full_load=self.disable_offload)
                free_memory = self.patcher.get_free_memory(self.device)
                if free_memory <= recorded_free + _VRAM_HYSTERESIS_BYTES:
                    logger.info(
                        "[rtx3050_comfy_opt] Skipping doomed untiled 2D VAE decode (shape=%s, free=%d MiB <= OOM watermark %d MiB); tiling directly.",
                        tuple(samples_eff.shape),
                        free_memory // (1024 * 1024),
                        recorded_free // (1024 * 1024),
                    )
                    mm.soft_empty_cache()
                    if self.handles_tiling:
                        tile = 256 // self.spacial_compression_decode()
                        overlap = tile // 4
                        pixel_samples = self._decode_tiled_owned(samples_eff, tile_x=tile, tile_y=tile, overlap=overlap)
                    else:
                        pixel_samples = self.decode_tiled_(samples_eff)
                    return pixel_samples.to(self.output_device).movedim(1, -1)

        # Normal path: run upstream VAE.decode and observe whether an OOM triggered tiled fallback
        free_before = self.patcher.get_free_memory(self.device)
        prev_in = getattr(_TLS, "in_vae_decode", False)
        prev_oom = getattr(_TLS, "oom_seen", False)
        _TLS.in_vae_decode = True
        _TLS.oom_seen = False
        try:
            out = orig_decode(self, samples_in, vae_options=vae_options)
            oom_triggered = bool(_TLS.oom_seen)
        finally:
            _TLS.in_vae_decode = prev_in
            _TLS.oom_seen = prev_oom

        with _OOM_LOCK:
            if oom_triggered:
                # Store the highest free_memory at which untiled decode OOM'd
                prev_val = _OOM_HISTORY.get(key, 0)
                _OOM_HISTORY[key] = max(prev_val, int(free_before))
                _OOM_HISTORY.move_to_end(key)
                while len(_OOM_HISTORY) > _MAX_OOM_HISTORY:
                    _OOM_HISTORY.popitem(last=False)
            elif key in _OOM_HISTORY:
                # Untiled decode succeeded at higher free VRAM -> drop stale OOM record
                del _OOM_HISTORY[key]

        return out

    mm.raise_non_oom = tracked_raise_non_oom
    comfy.sd.VAE.decode = fast_vae_decode

    _INSTALLED = True
    logger.info("[rtx3050_comfy_opt] Installed 2D VAE OOM-memory direct-tiling patch.")
    return True
