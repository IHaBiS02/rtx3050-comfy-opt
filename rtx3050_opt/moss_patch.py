"""Runtime optimization patch for MOSS-Image DiT (comfy.ldm.moss_image.model).

Optimizations applied transparently without modifying ComfyUI source files:
  1. Bit-exact reverse-LRU cache for `TextEmbedder.forward`:
     - `TextEmbedder` holds ~475 MB of BF16 weights (`proj` + 2 `TextBlock`s) and depends
       only on `(context, pe_txt, text_mask)`, never on `x` or `timestep`.
     - Exact GPU tensor equality (`torch.equal`) + `ModelPatcher.patches_uuid` + opaque-hook
       bypass + `optimized_attention_override` bypass + offload cleanup.
  2. Bit-exact LRU cache for `MOSSImage.rope` frequency tables (16 MiB budget, cleared on offload).
  3. Single-pass Triton fused `situ` kernel for `TextBlock` and non-quantized BF16/FP16
     MOSS-Image checkpoints (replaces 9 PyTorch elementwise kernels with 1 pass).
  4. Selective GEMM epilogue residual fusion on `Block.proj["o"]` (`K=3072`). `proj["ffn_down"]`
     (`K=8192`) intentionally keeps ComfyUI's fast in-place `addcmul_` to avoid INT8 ConvRot
     split-K epilogue regression, and `rms_rope_split_half` intentionally stays out-of-place.
"""

from collections import OrderedDict
import logging
import threading
import torch

from . import config
from .cache_utils import CACHE_LOCK, build_weight_signature, has_custom_forward, is_patcher_hooks_installed
from .triton_kernels import fused_situ, fused_situ_packed

logger = logging.getLogger("rtx3050_comfy_opt")
_INSTALLED = False

_MAX_TE_ENTRIES = 4
_MAX_TE_INPUT_BYTES = 4 * 1024 * 1024   # 4 MiB input guard (~512 tokens)
_MAX_TE_CACHE_BYTES = 16 * 1024 * 1024  # 16 MiB total VRAM budget for TE cache
_MAX_ROPE_ENTRIES = 4
_MAX_ROPE_CACHE_BYTES = 16 * 1024 * 1024


def _is_malloc_graph_active() -> bool:
    try:
        from comfy import model_prefetch
    except ImportError:
        return False

    graphs = getattr(model_prefetch, "MALLOC_GRAPHS", None)
    get_graph = getattr(graphs, "get", None)
    graph = get_graph(threading.get_ident()) if callable(get_graph) else None
    return bool(getattr(graph, "_comfy_active", False))


def install() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True

    import comfy.model_management
    import comfy.ops
    try:
        import comfy.ldm.moss_image.model as mm_moss
    except ImportError:
        logger.info("[rtx3050_comfy_opt] comfy.ldm.moss_image.model not present; skipping moss_patch.")
        return False

    orig_situ = mm_moss.situ
    orig_situ_eager = comfy.ops.INPUT_ACT_EAGER.get("situ")
    orig_rope = mm_moss.MOSSImage.rope
    orig_te_forward = mm_moss.TextEmbedder.forward
    orig_block_forward = mm_moss.Block.forward
    orig_moss_forward = mm_moss.MOSSImage._forward

    from .patch_guard import verify_targets

    if not verify_targets(
        "moss_patch",
        {
            "moss.Block.forward": orig_block_forward,
            "moss.TextEmbedder.forward": orig_te_forward,
            "moss.MOSSImage.rope": orig_rope,
            "moss.MOSSImage._forward": orig_moss_forward,
        },
        allow_unverified=config.ALLOW_UNVERIFIED_PATCHES,
    ):
        return False

    def fast_situ(hidden, gate):
        if comfy.model_management.in_training or torch.is_grad_enabled() or not config.MOSS_USE_TRITON:
            return orig_situ(hidden, gate)
        return fused_situ(hidden, gate, use_triton=True)

    def fast_situ_eager(x):
        if comfy.model_management.in_training or torch.is_grad_enabled() or not config.MOSS_USE_TRITON:
            return orig_situ_eager(x) if orig_situ_eager is not None else orig_situ(*x.chunk(2, dim=-1))
        return fused_situ_packed(x, use_triton=True)

    def fast_block_forward(self, x, mod, pe, transformer_options={}, ref=None, ref_kv=None, kv_out=None, mask=None):
        uniform_mod = (x.shape[0] == 1) or (
            bool(transformer_options.get("_rtx3050_uniform_t", False))
            and not transformer_options.get("patches_replace")
            and not getattr(self, "_forward_pre_hooks", None)
        )
        if (
            not config.MOSS_FUSE_ATTN_RESIDUAL
            or ref is not None
            or not uniform_mod
            or comfy.model_management.in_training
            or torch.is_grad_enabled()
            or not x.is_cuda
            or x.dtype not in (torch.float16, torch.bfloat16)
            # The compiler requires x to retain its storage across block scopes.
            or _is_malloc_graph_active()
            or has_custom_forward(self.proj["o"])
            or has_custom_forward(self.norm1)
            or has_custom_forward(self.norm2)
        ):
            return orig_block_forward(self, x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask)

        y = mm_moss.modulate(x, self.norm1, mod, 0, None)
        if self.fused_qkv:
            q, k, v = self.proj["qkv"](y).chunk(3, dim=-1)
        else:
            q, k, v = self.proj["q"](y), self.proj["k"](y), self.proj["v"](y)
        del y
        out = mm_moss.attention(q, k, v, self.q_norm, self.k_norm, pe, self.num_heads, self.comfy_attention, transformer_options, ref_kv, kv_out, mask)
        del q, k, v
        # Fuse attention output projection + gated residual (K=3072 benefits +0.50ms/blk on RTX 3050)
        x = comfy.ops.linear_input_act(
            self.proj["o"], out, None,
            residual=x,
            residual_scale=mod[2][0].reshape(-1),
        )
        del out
        y = mm_moss.modulate(x, self.norm2, mod, 3, None)
        y = self.proj["ffn_up_gate"](y)
        # Keep ffn_down (K=8192) on in-place addcmul_ (faster than epilogue residual at K=8192)
        return mm_moss.residual(x, comfy.ops.linear_input_act(self.proj["ffn_down"], y, "situ"), mod, 5, None)

    def fast_rope(self, h, w, text_len, device, transformer_options={}, ref_shapes=(), f_offset=0):
        if (
            not config.MOSS_CACHE_ROPE
            or not is_patcher_hooks_installed()
            or comfy.model_management.in_training
            or torch.is_grad_enabled()
        ):
            return orig_rope(self, h, w, text_len, device, transformer_options, ref_shapes, f_offset)

        ro = transformer_options.get("rope_options", {})
        axes_dim = getattr(self, "rope_axes_dim", None)
        key = (
            tuple(axes_dim) if axes_dim is not None else None,
            int(h), int(w), int(text_len), str(device),
            tuple((int(rh), int(rw)) for rh, rw in ref_shapes),
            int(f_offset),
            float(ro.get("scale_y", 1.0)),
            float(ro.get("scale_x", 1.0)),
            float(ro.get("shift_t", 0.0)),
            float(ro.get("shift_y", 0.0)),
            float(ro.get("shift_x", 0.0)),
        )
        with CACHE_LOCK:
            cache = getattr(self, "_rtx3050_rope_cache", None)
            if cache is None:
                cache = OrderedDict()
                self._rtx3050_rope_cache = cache
            hit = cache.get(key)
            if hit is not None:
                cache.move_to_end(key)
        if hit is not None:
            return hit[0]

        res = orig_rope(self, h, w, text_len, device, transformer_options, ref_shapes, f_offset)
        r_bytes = res.numel() * res.element_size()
        if r_bytes <= _MAX_ROPE_CACHE_BYTES:
            with CACHE_LOCK:
                # Never resurrect a cache dict cleared by offload mid-computation
                if getattr(self, "_rtx3050_rope_cache", None) is cache:
                    cache[key] = (res, r_bytes)
                    total_bytes = sum(v[1] for v in cache.values())
                    while len(cache) > _MAX_ROPE_ENTRIES or total_bytes > _MAX_ROPE_CACHE_BYTES:
                        _, evicted = cache.popitem(last=False)
                        total_bytes -= evicted[1]
        return res

    def fast_te_forward(self, x, pe, transformer_options={}, mask=None):
        if (
            not config.MOSS_CACHE_TEXT_EMBEDDER
            or comfy.model_management.in_training
            or torch.is_grad_enabled()
            or not x.is_cuda
            or transformer_options.get("patches")
            or transformer_options.get("patches_replace")
            or "optimized_attention_override" in transformer_options
        ):
            return orig_te_forward(self, x, pe, transformer_options, mask)

        x_bytes = x.numel() * x.element_size()
        if x_bytes > _MAX_TE_INPUT_BYTES:
            return orig_te_forward(self, x, pe, transformer_options, mask)

        patch_uuid = transformer_options.get("_rtx3050_patch_uuid")
        wsig = build_weight_signature(list(self.modules()), patch_uuid)
        if wsig is None:
            return orig_te_forward(self, x, pe, transformer_options, mask)

        with CACHE_LOCK:
            cache = getattr(self, "_rtx3050_te_cache", None)
            cached_wsig = getattr(self, "_rtx3050_te_wsig", None)
            if cache is None or cached_wsig != wsig:
                cache = OrderedDict()
                self._rtx3050_te_cache = cache
                self._rtx3050_te_wsig = wsig
            snapshot = list(reversed(list(cache.items())))

        # Reverse-LRU exact match lookup (most-recent entry checked first)
        for idx, (c_x, c_pe, c_mask, c_out, c_bytes) in snapshot:
            if (
                c_x.shape == x.shape
                and c_x.dtype == x.dtype
                and c_x.device == x.device
                and c_pe.shape == pe.shape
                and c_pe.dtype == pe.dtype
                and ((c_mask is None and mask is None) or (
                    c_mask is not None and mask is not None
                    and c_mask.shape == mask.shape
                    and c_mask.dtype == mask.dtype
                    and torch.equal(c_mask, mask)
                ))
                and torch.equal(c_x, x)
                and torch.equal(c_pe, pe)
            ):
                with CACHE_LOCK:
                    if idx in cache:
                        cache.move_to_end(idx)
                return c_out

        out = orig_te_forward(self, x, pe, transformer_options, mask)

        entry_bytes = (
            x_bytes
            + pe.numel() * pe.element_size()
            + out.numel() * out.element_size()
            + (0 if mask is None else mask.numel() * mask.element_size())
        )
        if entry_bytes <= _MAX_TE_CACHE_BYTES:
            entry = (
                x.detach().clone(),
                pe.detach().clone(),
                None if mask is None else mask.detach().clone(),
                out.detach(),
                entry_bytes,
            )
            with CACHE_LOCK:
                if getattr(self, "_rtx3050_te_wsig", None) == wsig and getattr(self, "_rtx3050_te_cache", None) is cache:
                    next_id = getattr(self, "_rtx3050_te_seq", 0) + 1
                    self._rtx3050_te_seq = next_id
                    cache[next_id] = entry
                    total_bytes = sum(v[4] for v in cache.values())
                    while len(cache) > _MAX_TE_ENTRIES or total_bytes > _MAX_TE_CACHE_BYTES:
                        _, evicted = cache.popitem(last=False)
                        total_bytes -= evicted[4]

        return out

    def fast_moss_forward(
        self, x, timestep, context, transformer_options={},
        ref_latents=[], ref_latents_method=None, ref_kv=None, context_attention_bias=None, **kwargs,
    ):
        to = transformer_options.copy()
        to["_rtx3050_patch_uuid"] = getattr(self, "_rtx3050_patch_uuid", None)
        if not config.MOSS_FUSE_ATTN_RESIDUAL:
            uniform_t = False
        elif x.shape[0] == 1:
            uniform_t = True
        elif has_custom_forward(self.time_embedding) or has_custom_forward(self.shared_block_modulation):
            uniform_t = False
        else:
            t_flat = timestep.reshape(-1)
            uniform_t = bool((t_flat == t_flat[0]).all().item())
        to["_rtx3050_uniform_t"] = uniform_t
        return orig_moss_forward(
            self, x, timestep, context,
            transformer_options=to,
            ref_latents=ref_latents,
            ref_latents_method=ref_latents_method,
            ref_kv=ref_kv,
            context_attention_bias=context_attention_bias,
            **kwargs,
        )

    if config.MOSS_USE_TRITON:
        mm_moss.situ = fast_situ
        if "situ" in comfy.ops.INPUT_ACT_EAGER:
            comfy.ops.INPUT_ACT_EAGER["situ"] = fast_situ_eager

    mm_moss.Block.forward = fast_block_forward
    mm_moss.MOSSImage.rope = fast_rope
    mm_moss.MOSSImage._forward = fast_moss_forward
    mm_moss.TextEmbedder.forward = fast_te_forward

    _INSTALLED = True
    logger.info(
        "[rtx3050_comfy_opt] Installed MOSS-Image patch (te_cache=%s, rope_cache=%s, triton_situ=%s, fuse_attn_res=%s).",
        config.MOSS_CACHE_TEXT_EMBEDDER, config.MOSS_CACHE_ROPE,
        config.MOSS_USE_TRITON, config.MOSS_FUSE_ATTN_RESIDUAL,
    )
    return True
