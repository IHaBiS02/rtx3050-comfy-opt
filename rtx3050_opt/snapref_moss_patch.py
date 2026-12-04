"""Stream SnapRef Moss reference K/V through one GPU layer at a time.

Encoding writes directly into the final CPU cache. Sampling keeps the cache at
f=0 and gives each call its own rotation coefficients and draw LoRA bank reference.
The ModelPatcher hook supports SnapRef Moss loading after this extension.
"""

import importlib
import logging
import sys
from types import ModuleType

import torch

from . import config, patch_guard

logger = logging.getLogger("rtx3050_comfy_opt")
_INSTALLED = False


def _is_snapref_moss_runtime(mod) -> bool:
    if not isinstance(mod, ModuleType):
        return False
    ns = vars(mod)
    return ns.get("ENC_KEY") == "snapref_moss_encode" and ns.get("WRAPPER_KEY") == "snapref_moss"


def _patch_runtime_module(rt_mod) -> bool:
    try:
        if not _is_snapref_moss_runtime(rt_mod):
            return False
        if vars(rt_mod).get("_rtx3050_offload_patched", False):
            return True
        return _install_runtime_patch(rt_mod)
    except Exception:
        logger.warning("Could not install SnapRef Moss offload patch", exc_info=True)
        return False


def _install_runtime_patch(rt_mod) -> bool:
    ns = vars(rt_mod)
    pkg = ns["__package__"]
    ad_mod = importlib.import_module(f"{pkg}.adapter")
    L = importlib.import_module(f"{pkg}.lora")
    Adapter = ad_mod.Adapter
    RefCache = ns["RefCache"]
    Reader = ns["Reader"]
    _Encode = ns["_Encode"]
    _Run = ns["_Run"]
    _DROP_FOR_ENCODE = ns["_DROP_FOR_ENCODE"]
    ENC_KEY = ns["ENC_KEY"]
    RUN_KEY = ns["RUN_KEY"]
    rt_install = ns["install"]

    orig_rotate_to = RefCache.rotate_to
    orig_keys_values = RefCache.keys_values
    orig_encode = Reader.encode
    orig_wrapper = Reader.wrapper
    orig_ad_release = Adapter.release
    orig_ad_device_bytes = Adapter.device_bytes

    if (
        not all(isinstance(cls, type) for cls in (Adapter, RefCache, Reader, _Encode, _Run))
        or not all(callable(fn) for fn in (
            orig_rotate_to, orig_keys_values, orig_encode, orig_wrapper, orig_ad_release,
            Reader.cache_for, Reader._get_ops, Reader._bias, Reader._lam_on, Adapter.on,
            _Run.rows, rt_install, ns["A"].rotate_pairs, L.Bank,
        ))
        or not all(isinstance(prop, property) and callable(prop.fget)
                   for prop in (orig_ad_device_bytes, Reader.active, Reader.adapter))
        or not isinstance(_DROP_FOR_ENCODE, (tuple, list, set, frozenset))
        or not isinstance(RUN_KEY, str)
        or not L.READ_TARGETS or not L.DRAW_TARGETS
    ):
        logger.warning("Unexpected SnapRef Moss API. Offload patch skipped.")
        return False

    from comfy.ldm.moss_image.model import MOSSImage

    stock_preprocess = getattr(MOSSImage, "preprocess_refs", None)
    if not patch_guard.verify_targets(
        "SnapRef Moss",
        {
            "snapref_moss.RefCache.rotate_to": orig_rotate_to,
            "snapref_moss.RefCache.keys_values": orig_keys_values,
            "snapref_moss.RefCache._halves": getattr(RefCache, "_halves", None),
            "snapref_moss.Reader.encode": orig_encode,
            "snapref_moss.Reader.wrapper": orig_wrapper,
            "snapref_moss.Adapter.on": Adapter.on,
            "snapref_moss.Adapter.release": orig_ad_release,
            "snapref_moss.Adapter.device_bytes.fget": orig_ad_device_bytes.fget,
            "snapref_moss.attn.rotate_pairs": ns["A"].rotate_pairs,
            "moss.MOSSImage.preprocess_refs": stock_preprocess,
        },
        allow_unverified=config.ALLOW_UNVERIFIED_PATCHES,
    ):
        return False

    def _get_draw_bank(ad, device, dtype):
        key = (str(device), dtype)
        cached = getattr(ad, "_rtx3050_draw", None)
        if cached is None or cached[0] != key:
            ad._rtx3050_draw = None
            del cached
            draw = L.Bank(ad.draw, ad.layers, L.DRAW_TARGETS, ad.scale, device, dtype)
            cached = (key, draw)
            ad._rtx3050_draw = cached
        return cached[1]

    def patched_ad_release(self):
        self._rtx3050_draw = None
        return orig_ad_release(self)

    @property
    def patched_ad_device_bytes(self) -> int:
        base = orig_ad_device_bytes.fget(self)
        cached = getattr(self, "_rtx3050_draw", None)
        return base + (0 if cached is None else cached[1].nbytes)

    def patched_rotate_to(self, f_shift: float) -> None:
        if getattr(self, "_rtx3050_compute_device", None) is not None and self.kv.device.type == "cpu":
            self.f_shift = float(f_shift)
            return
        return orig_rotate_to(self, f_shift)

    def rotation(cache, shift):
        if shift == 0.0 or cache.total == 0:
            return None
        # Match attn.rotate_pairs: CPU float64 trig, then compute-device arithmetic.
        angle = float(shift) * cache.omega_f
        work = torch.float64 if cache.kv.dtype == torch.float64 else torch.float32
        dev = cache._rtx3050_compute_device
        return angle.cos().to(device=dev, dtype=work), angle.sin().to(device=dev, dtype=work)

    def stream_layer(cache, i, coefficients):
        kv = cache.kv[:, i].to(cache._rtx3050_compute_device)
        k, v = kv[:, 0], kv[:, 1]
        if coefficients is not None:
            c, s = coefficients
            kh = k.unflatten(-1, (cache.heads, 2 * cache.P))
            fp = cache.f_pairs
            a = kh[..., fp]
            b = kh[..., cache.P + fp.start : cache.P + fp.stop]
            aw, bw = a.to(c.dtype), b.to(c.dtype)
            ra, rb = aw * c - bw * s, aw * s + bw * c
            a.copy_(ra)
            b.copy_(rb)
        return k, v

    def patched_keys_values(self, i: int):
        if getattr(self, "_rtx3050_compute_device", None) is None or self.kv.device.type != "cpu":
            return orig_keys_values(self, i)
        return stream_layer(self, i, rotation(self, self.f_shift))

    class CallCache:
        """The cache interface consumed by _Run, with rotation private to this call."""

        def __init__(self, cache, shift):
            self.cache = cache
            self.coefficients = rotation(cache, shift)

        def keys_values(self, i):
            return stream_layer(self.cache, i, self.coefficients)

    def patched_encode(self, dm, device, dtype, transformer_options=None):
        dev = torch.device(device)
        if not config.SNAPREF_MOSS_OFFLOAD_KV or dev.type != "cuda" or torch.is_grad_enabled():
            return orig_encode(self, dm, device, dtype, transformer_options)

        try:
            import comfy.model_prefetch as prefetch
            from comfy.ldm.moss_image.model import timestep_embedding
        except ImportError:
            return orig_encode(self, dm, device, dtype, transformer_options)

        # Mirror the stock single-reference preprocess loop only for the known MOSS pipeline.
        preprocess = getattr(dm, "preprocess_refs", None)
        blocks = getattr(dm, "layers", None)
        if (
            not callable(preprocess)
            or getattr(preprocess, "__func__", None) is not stock_preprocess
            or not isinstance(blocks, (torch.nn.ModuleList, list, tuple))
            or not blocks or not self.refs
            or not all(callable(fn) for fn in (
                getattr(dm, "video_embedder", None), getattr(dm, "rope", None),
                getattr(dm, "time_embedding", None), getattr(dm, "shared_block_modulation", None),
                getattr(getattr(dm, "time_embedding", None), "register_forward_hook", None),
                getattr(prefetch, "make_prefetch_queue", None),
                getattr(prefetch, "prefetch_queue_pop", None),
            ))
            or not all(callable(block) for block in blocks)
            or not getattr(blocks[0], "num_heads", None)
            or any(r.latent.ndim != 4 or r.latent.shape[0] != self.refs[0].latent.shape[0] for r in self.refs)
        ):
            return orig_encode(self, dm, device, dtype, transformer_options)

        sizes = [r.latent.shape[-2] * r.latent.shape[-1] if r.keep is None else r.keep.numel() for r in self.refs]
        ad = self.adapter
        ad.release()
        role = None if ad.role is None else ad.role.to(dev)
        to = {k: v for k, v in (transformer_options or {}).items() if k not in _DROP_FOR_ENCODE}
        hook = None
        try:
            to[ENC_KEY] = _Encode(L.Bank(ad.read, ad.layers, L.READ_TARGETS, ad.scale, dev, dtype), self._get_ops())
            if role is not None:
                def add_role(module, args, out):
                    return out + role.to(device=out.device, dtype=out.dtype)
                hook = dm.time_embedding.register_forward_hook(add_role)

            kv = None
            offset = 0
            for r, size in zip(self.refs, sizes):
                latent = r.latent.to(device=dev, dtype=dtype)
                x = dm.video_embedder(latent.flatten(2).transpose(1, 2))
                pe = dm.rope(0, 0, 0, x.device, to, [latent.shape[-2:]])
                del latent
                vec = dm.time_embedding(timestep_embedding(torch.zeros(1, device=x.device), 256).to(x.dtype))
                mod = dm.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
                batch, tokens, dim = x.shape
                if kv is None:
                    kv = torch.empty((batch, len(blocks), 2, sum(sizes), dim), device="cpu", dtype=x.dtype)
                scratch = x.new_empty((batch, 2, tokens, dim))
                queue = prefetch.make_prefetch_queue(list(blocks), x.device, to)
                for i, block in enumerate(blocks):
                    prefetch.prefetch_queue_pop(queue, x.device, block, x.dtype)
                    x = block(x, mod, pe, to, kv_out=scratch)
                    dest = kv[:, i, :, offset : offset + size]
                    if r.keep is None:
                        dest.copy_(scratch)  # Blocking D2H before the next block reuses scratch.
                    elif size:
                        # Gather on the host into the final slice without a second GPU buffer.
                        torch.index_select(scratch.to("cpu"), 2, r.keep, out=dest)
                prefetch.prefetch_queue_pop(queue, x.device, None)
                del scratch, x, pe, vec, mod
                offset += size
        finally:
            to.pop(ENC_KEY, None)
            if hook is not None:
                hook.remove()

        heads = blocks[0].num_heads
        axes = tuple(getattr(dm, "rope_axes_dim", None) or [kv.shape[-1] // heads // 4] * 4)
        cache = RefCache(kv, sizes, heads, axes)
        cache._rtx3050_compute_device = dev
        return cache

    def patched_wrapper(self, executor, x, timestep, context, transformer_options={}, **kwargs):
        if not config.SNAPREF_MOSS_OFFLOAD_KV or x.device.type != "cuda":
            return orig_wrapper(self, executor, x, timestep, context, transformer_options, **kwargs)

        st = self.stats
        st["calls"] += 1
        cu = list(transformer_options.get("cond_or_uncond") or [0])
        if not self.active or (0 not in cu and self.uncond_scale <= 0.0):
            st["stock"] += 1
            return executor(x, timestep, context, transformer_options, **kwargs)
        if kwargs.get("ref_kv") is not None or len(kwargs.get("ref_latents") or ()) > 0:
            raise RuntimeError(
                "SnapRef Moss cannot read in a call that also carries ComfyUI's own reference latents "
                "(an edit / reference conditioning). Use one or the other."
            )
        dm = executor.class_obj
        rt_install(dm)
        cache = self.cache_for(dm, x, transformer_options)
        if cache.total == 0:
            st["stock"] += 1
            return executor(x, timestep, context, transformer_options, **kwargs)
        shift = float(context.shape[1])
        bias = self._bias(cache)
        if getattr(cache, "_rtx3050_compute_device", None) is not None:
            call_cache = CallCache(cache, shift)
            draw = _get_draw_bank(self.adapter, x.device, x.dtype)
            if bias is not None:
                # Autocast can make the attention query's dtype differ from x.dtype.
                bias_dtype = bias.dtype if torch.is_autocast_enabled(x.device.type) else x.dtype
                bias = bias.to(device=x.device, dtype=bias_dtype)
        else:
            # Keep stock behavior when the model needs the original encoder.
            cache.rotate_to(shift)
            call_cache = cache
            _, draw, _ = self.adapter.on(x.device, x.dtype)
        run = _Run(
            self._get_ops(),
            call_cache,
            draw,
            self._lam_on(x.device),
            bias,
            x.shape[-2] * x.shape[-1],
            self.uncond_scale,
        )
        st["read"] += 1
        to = dict(transformer_options)
        to[RUN_KEY] = run
        return executor(x, timestep, context, to, **kwargs)

    replacements = (
        (Adapter, "release", orig_ad_release, patched_ad_release),
        (Adapter, "device_bytes", orig_ad_device_bytes, patched_ad_device_bytes),
        (RefCache, "rotate_to", orig_rotate_to, patched_rotate_to),
        (RefCache, "keys_values", orig_keys_values, patched_keys_values),
        (Reader, "encode", orig_encode, patched_encode),
        (Reader, "wrapper", orig_wrapper, patched_wrapper),
    )
    applied = []
    try:
        for cls, name, original, replacement in replacements:
            setattr(cls, name, replacement)
            applied.append((cls, name, original))
        ns["_rtx3050_offload_patched"] = True
    except Exception:
        for cls, name, original in reversed(applied):
            setattr(cls, name, original)
        raise

    logger.info(
        "[rtx3050_comfy_opt] Installed SnapRef Moss low-VRAM patch (kv_offload=%s, split_read_draw=True).",
        config.SNAPREF_MOSS_OFFLOAD_KV,
    )
    return True


def _try_patch_loaded_modules() -> bool:
    patched_any = False
    for mod in list(sys.modules.values()):
        if _patch_runtime_module(mod):
            patched_any = True
    return patched_any


def install() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True

    _try_patch_loaded_modules()

    try:
        import comfy.model_patcher as mp
    except ImportError:
        _INSTALLED = True
        return True

    orig_add_wrapper = mp.ModelPatcher.add_wrapper_with_key

    def wrapped_add_wrapper_with_key(self, wrapper_type, key, wrapper):
        if key == "snapref_moss" and config.PATCH_SNAPREF_MOSS:
            try:
                rt_mod = sys.modules.get(getattr(wrapper, "__module__", ""))
                if _is_snapref_moss_runtime(rt_mod):
                    reader = getattr(wrapper, "__self__", None)
                    reader_cls = vars(rt_mod).get("Reader")
                    if isinstance(reader_cls, type) and isinstance(reader, reader_cls) and _patch_runtime_module(rt_mod):
                        rebound = reader.wrapper
                        if callable(rebound):
                            wrapper = rebound
            except Exception:
                logger.warning("Could not rebind SnapRef Moss wrapper", exc_info=True)
        return orig_add_wrapper(self, wrapper_type, key, wrapper)

    mp.ModelPatcher.add_wrapper_with_key = wrapped_add_wrapper_with_key
    _INSTALLED = True
    return True
