"""Runtime optimization patch for Krea 2 SingleStreamDiT (comfy.ldm.krea2.model).

Optimizations applied transparently without modifying ComfyUI source files:
  1. Bit-exact reverse-LRU cache for `txtfusion + txtmlp` (~794 MB of weights) and `pe_embedder`:
     - Tracks `ModelPatcher.patches_uuid`, bypasses on opaque hooks / `optimized_attention_override`,
       enforces byte budgets (48 MiB text, 16 MiB PE), and clears on model offload.
     - Skips `img_ids` / `txtpos` tensor creation completely on PE cache hits.
  2. Fused CUDA `comfy_kitchen.rms_adaln` replacing FP32-cast RMSNorm + `(1+scale)*norm + shift`.
  3. Fused CUDA in-place `comfy_kitchen.rms_rope_` / `rms_rope1_` replacing FP32-cast QKNorm + RoPE.
  4. Native GQA (`enable_gqa=True`) removing `k.repeat_interleave(4)` & `v.repeat_interleave(4)`
     (automatically falls back to `repeat_interleave` when `optimized_attention_override` is active).
  5. Custom Triton fused in-place `silu_mul_inplace` and strided `sigmoid_mul_inplace`
     (uses out-of-place `out * torch.sigmoid(gate)` when `attn1_output_patch` is active).
  6. Selective GEMM epilogue residual fusion:
     - Enabled on `attn.wo` (`K=4096`) for both `B=1` and CFG-batched `B>=2` (`uniform_t=True`).
     - Disabled on `mlp.down` (`K=14336`) to avoid split-K regression (-7.05 ms/block).
  7. Optional `comfy.ops.CombinedLinear` + block-level `comfy.model_prefetch` (opt-in for >=8GB VRAM).
"""

from collections import OrderedDict
import logging
import torch
from einops import rearrange

from . import config
from .cache_utils import CACHE_LOCK, build_weight_signature, has_custom_forward, is_patcher_hooks_installed
from .triton_kernels import fused_sigmoid_mul_inplace, fused_silu_mul_inplace

logger = logging.getLogger("rtx3050_comfy_opt")
_INSTALLED = False

_MAX_TXT_ENTRIES = 2
_MAX_TXT_INPUT_BYTES = 128 * 1024 * 1024     # Covers L=512 B=2 (60 MiB) & L=1024 B=1 (60 MiB)
_TXT_GPU_KEY_LIMIT_BYTES = 8 * 1024 * 1024   # Inputs >8 MiB mirror key to CPU RAM (0 GPU key VRAM!)
_MAX_TXT_CACHE_BYTES = 48 * 1024 * 1024      # GPU VRAM budget for text cache tensors
_MAX_PE_ENTRIES = 4
_MAX_PE_CACHE_BYTES = 16 * 1024 * 1024


def _patchify_img_only(patch: int, x: torch.Tensor):
    """Patchify `x` without allocating `img_ids` (used when PE cache hits)."""
    import comfy.ldm.common_dit
    x = comfy.ldm.common_dit.pad_to_patch_size(x, (patch, patch))
    h, w = x.shape[-2] // patch, x.shape[-1] // patch
    img = rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)
    return img, h, w


def _build_img_ids(h: int, w: int, bs: int, device, index: int = 0) -> torch.Tensor:
    img_ids = torch.zeros(h, w, 3, device=device, dtype=torch.float32)
    img_ids[..., 0] = index
    img_ids[..., 1] = torch.arange(h, device=device, dtype=torch.float32)[:, None]
    img_ids[..., 2] = torch.arange(w, device=device, dtype=torch.float32)[None, :]
    return img_ids.reshape(1, h * w, 3).repeat(bs, 1, 1)


def install() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True

    import comfy.model_base
    import comfy.model_management
    import comfy.model_prefetch
    import comfy.ops
    import comfy.quant_ops
    import comfy.ldm.krea2.model as km
    from comfy.ldm.flux.layers import timestep_embedding
    from comfy.ldm.flux.math import apply_rope, _apply_rope1
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention_masked

    ck = comfy.quant_ops.ck
    orig_attn_init = km.Attention.__init__
    orig_swiglu_init = km.SwiGLU.__init__
    orig_attn_forward = km.Attention.forward
    orig_block_forward = km.SingleStreamBlock.forward
    orig_last_forward = km.LastLayer.forward
    orig_process_img = km.SingleStreamDiT.process_img
    orig_dit_forward = km.SingleStreamDiT._forward

    from .patch_guard import verify_targets

    if not verify_targets(
        "krea2_patch",
        {
            "krea2.Attention.forward": orig_attn_forward,
            "krea2.SingleStreamBlock.forward": orig_block_forward,
            "krea2.LastLayer.forward": orig_last_forward,
            "krea2.SingleStreamDiT._forward": orig_dit_forward,
        },
        allow_unverified=config.ALLOW_UNVERIFIED_PATCHES,
    ):
        return False

    def patched_attn_init(self, *args, **kwargs):
        orig_attn_init(self, *args, **kwargs)
        if config.USE_COMBINED_LINEAR:
            self.combined_qkvg = comfy.ops.CombinedLinear((self.wq, self.wk, self.wv, self.gate))

    def patched_swiglu_init(self, *args, **kwargs):
        orig_swiglu_init(self, *args, **kwargs)
        if config.USE_COMBINED_LINEAR:
            self.combined_gate_up = comfy.ops.CombinedLinear((self.gate, self.up))

    def krea2_get_dynamic_vram_units(self):
        return list(self.diffusion_model.blocks), []

    def _run_cached_text_encoder(self, context, transformer_options):
        if (
            not config.KREA2_CACHE_TEXT
            or comfy.model_management.in_training
            or torch.is_grad_enabled()
            or not context.is_cuda
            or transformer_options.get("patches")
            or transformer_options.get("patches_replace")
            or "optimized_attention_override" in transformer_options
        ):
            out = self.txtfusion(context, mask=None, transformer_options=transformer_options)
            return self.txtmlp(out)

        in_bytes = context.numel() * context.element_size()
        if in_bytes > _MAX_TXT_INPUT_BYTES:
            out = self.txtfusion(context, mask=None, transformer_options=transformer_options)
            return self.txtmlp(out)

        patch_uuid = getattr(self, "_rtx3050_patch_uuid", None)
        mods = list(self.txtfusion.modules()) + list(self.txtmlp.modules())
        wsig = build_weight_signature(mods, patch_uuid)
        if wsig is None:
            out = self.txtfusion(context, mask=None, transformer_options=transformer_options)
            return self.txtmlp(out)

        with CACHE_LOCK:
            cache = getattr(self, "_rtx3050_txt_cache", None)
            cached_wsig = getattr(self, "_rtx3050_txt_wsig", None)
            if cache is None or cached_wsig != wsig:
                cache = OrderedDict()
                self._rtx3050_txt_cache = cache
                self._rtx3050_txt_wsig = wsig
            snapshot = list(reversed(list(cache.items())))

        # Reverse-LRU: check most-recently-used entry first.
        # Large inputs (>8 MiB, e.g. L=512 CFG 30-60 MiB) mirror their exact comparison key in CPU RAM
        # so both cond+uncond outputs (~4 MiB each) fit in ~8 MiB GPU VRAM with zero cache thrashing!
        ctx_dev_str = str(context.device)
        ctx_cpu = None
        for idx, (c_in, c_out, c_gpu_bytes, c_dev_str) in snapshot:
            if c_in.shape == context.shape and c_in.dtype == context.dtype and c_dev_str == ctx_dev_str:
                if c_in.is_cuda:
                    matched = torch.equal(c_in, context)
                else:
                    if ctx_cpu is None:
                        ctx_cpu = context.detach().to("cpu")
                    matched = torch.equal(c_in, ctx_cpu)
                if matched:
                    with CACHE_LOCK:
                        if idx in cache:
                            cache.move_to_end(idx)
                    return c_out

        out = self.txtfusion(context, mask=None, transformer_options=transformer_options)
        out = self.txtmlp(out)

        out_bytes = out.numel() * out.element_size()
        use_cpu_key = in_bytes > _TXT_GPU_KEY_LIMIT_BYTES
        gpu_bytes = out_bytes if use_cpu_key else (in_bytes + out_bytes)
        if gpu_bytes <= _MAX_TXT_CACHE_BYTES:
            if use_cpu_key:
                key_tensor = ctx_cpu if ctx_cpu is not None else context.detach().to("cpu")
            else:
                key_tensor = context.detach().clone()
            with CACHE_LOCK:
                if getattr(self, "_rtx3050_txt_wsig", None) == wsig and getattr(self, "_rtx3050_txt_cache", None) is cache:
                    seq = getattr(self, "_rtx3050_txt_seq", 0) + 1
                    self._rtx3050_txt_seq = seq
                    cache[seq] = (key_tensor, out.detach(), gpu_bytes, ctx_dev_str)
                    total_bytes = sum(v[2] for v in cache.values())
                    while len(cache) > _MAX_TXT_ENTRIES or total_bytes > _MAX_TXT_CACHE_BYTES:
                        _, evicted = cache.popitem(last=False)
                        total_bytes -= evicted[2]
        return out

    def _fast_attn_core(
        self, x, freqs=None, mask=None, transformer_options={},
        residual=None, residual_scale=None, _attn_clean: bool = False,
    ):
        transformer_patches = transformer_options.get("patches", {})
        has_attn1_patch = "block_index" in transformer_options and "attn1_patch" in transformer_patches
        has_out_patch = "block_index" in transformer_options and "attn1_output_patch" in transformer_patches

        qkvg = None
        if config.USE_COMBINED_LINEAR and hasattr(self, "combined_qkvg") and (_attn_clean or not has_custom_forward(self)):
            qkvg = self.combined_qkvg.forward(x)

        if qkvg is not None and qkvg is not NotImplemented:
            q_dim = self.heads * self.headdim
            kv_dim = self.kvheads * self.headdim
            q, k, v, gate = qkvg.split((q_dim, kv_dim, kv_dim, q_dim), dim=-1)
            is_split = True
        else:
            q = self.wq(x)
            k = self.wk(x)
            v = self.wv(x)
            gate = self.gate(x)
            is_split = False

        B, L, _ = q.shape

        if (
            not has_attn1_patch
            and not torch.is_grad_enabled()
            and (
                _attn_clean
                or (
                    type(self.qknorm) is km.QKNorm
                    and type(self.qknorm.qnorm) is km.RMSNorm
                    and type(self.qknorm.knorm) is km.RMSNorm
                    and not has_custom_forward(self.qknorm)
                )
            )
            and freqs is not None
            and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16)
            and freqs.ndim == 6
            and freqs.shape[1] == 1
        ):
            q_blhd = q.view(B, L, self.heads, self.headdim)
            k_blhd = k.view(B, L, self.kvheads, self.headdim)
            freqs_bl1 = freqs.reshape(freqs.shape[0], freqs.shape[2], 1, freqs.shape[3], freqs.shape[4], freqs.shape[5])
            qs = comfy.model_management.cast_to(self.qknorm.qnorm.scale, dtype=q.dtype, device=q.device) + 1.0
            ks = comfy.model_management.cast_to(self.qknorm.knorm.scale, dtype=k.dtype, device=k.device) + 1.0
            can_inplace = not q_blhd.requires_grad and not k_blhd.requires_grad
            if can_inplace and is_split:
                q_blhd = ck.rms_rope1_(q_blhd, freqs_bl1.detach(), qs.detach(), epsilon=self.qknorm.qnorm.eps)
                k_blhd = ck.rms_rope1_(k_blhd, freqs_bl1.detach(), ks.detach(), epsilon=self.qknorm.knorm.eps)
            elif can_inplace:
                q_blhd, k_blhd = ck.rms_rope_(q_blhd, k_blhd, freqs_bl1.detach(), qs.detach(), ks.detach(), epsilon=self.qknorm.qnorm.eps)
            else:
                q_blhd, k_blhd = ck.rms_rope(q_blhd, k_blhd, freqs_bl1, qs, ks, epsilon=self.qknorm.qnorm.eps)
            q = q_blhd.transpose(1, 2)
            k = k_blhd.transpose(1, 2)
            v = v.view(B, L, self.kvheads, self.headdim).transpose(1, 2)
        else:
            q = q.view(B, L, self.heads, self.headdim).transpose(1, 2)
            k = k.view(B, L, self.kvheads, self.headdim).transpose(1, 2)
            v = v.view(B, L, self.kvheads, self.headdim).transpose(1, 2)
            q, k = self.qknorm(q, k)
            if has_attn1_patch:
                extra_options = transformer_options.copy()
                for p in transformer_patches["attn1_patch"]:
                    out_p = p(q, k, v, pe=freqs, attn_mask=mask, extra_options=extra_options)
                    q, k, v = out_p.get("q", q), out_p.get("k", k), out_p.get("v", v)
                    freqs, mask = out_p.get("pe", freqs), out_p.get("attn_mask", mask)
            if freqs is not None:
                if torch.is_grad_enabled():
                    q, k = _apply_rope1(q, freqs), _apply_rope1(k, freqs)
                else:
                    q, k = apply_rope(q, k, freqs)

        # Fall back to repeat_interleave if a custom attention override or preferred_attention.function is registered
        use_gqa = (
            config.KREA2_NATIVE_GQA
            and (self.kvheads != self.heads)
            and ("optimized_attention_override" not in transformer_options)
            and getattr(self.comfy_attention, "function", None) is None
        )
        if (self.kvheads != self.heads) and not use_gqa:
            rep = self.heads // self.kvheads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        q_c, k_c, v_c = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
        del q, k, v
        # Match upstream call signature when native GQA is not used (omit `enable_gqa` kwarg)
        attn_kwargs = {
            "mask": mask,
            "skip_reshape": True,
            "preferred_attention": self.comfy_attention,
            "transformer_options": transformer_options,
        }
        if use_gqa:
            attn_kwargs["enable_gqa"] = True
        out = optimized_attention_masked(q_c, k_c, v_c, self.heads, **attn_kwargs)
        del q_c, k_c, v_c

        has_custom_attn = (
            "optimized_attention_override" in transformer_options
            or getattr(self.comfy_attention, "function", None) is not None
        )
        if has_out_patch:
            extra_options = transformer_options.copy()
            for p in transformer_patches["attn1_output_patch"]:
                out = p(out, extra_options)
            # Never mutate tensors returned by external output patches in-place
            out = out * torch.sigmoid(gate)
        elif has_custom_attn or torch.is_grad_enabled():
            # Never mutate tensors returned by external attention overrides / preferred_attention in-place
            out = out * torch.sigmoid(gate)
        else:
            out = fused_sigmoid_mul_inplace(out, gate, use_triton=config.KREA2_USE_TRITON)
        del gate
        if qkvg is not None:
            del qkvg

        if residual is not None:
            return comfy.ops.linear_input_act(
                self.wo, out, None,
                residual=residual,
                residual_scale=residual_scale,
            )
        return self.wo(out)

    def fast_attn_forward(self, x, freqs=None, mask=None, transformer_options={}):
        if comfy.model_management.in_training or not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
            return orig_attn_forward(self, x, freqs=freqs, mask=mask, transformer_options=transformer_options)
        return _fast_attn_core(self, x, freqs=freqs, mask=mask, transformer_options=transformer_options)

    def fast_block_forward(self, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options={}):
        if (
            comfy.model_management.in_training
            or torch.is_grad_enabled()
            or timestep_zero_index is not None
            or not x.is_cuda
            or x.dtype not in (torch.float16, torch.bfloat16)
            or type(self.prenorm) is not km.RMSNorm
            or type(self.postnorm) is not km.RMSNorm
            or has_custom_forward(self.prenorm)
            or has_custom_forward(self.postnorm)
        ):
            return orig_block_forward(
                self, x, vec, freqs, mask=mask,
                timestep_zero_index=timestep_zero_index,
                transformer_options=transformer_options,
            )

        dtype = x.dtype
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        mod_clean = (
            type(self.mod) is km.DoubleSharedModulation
            and not has_custom_forward(self.mod)
            and not getattr(self, "_forward_pre_hooks", None)
        )
        uniform_t = (x.shape[0] == 1) or (mod_clean and bool(transformer_options.get("_rtx3050_uniform_t", False)))
        attn_unwrapped = (
            type(self.attn) is km.Attention
            and type(self.attn.qknorm) is km.QKNorm
            and type(self.attn.qknorm.qnorm) is km.RMSNorm
            and type(self.attn.qknorm.knorm) is km.RMSNorm
            and not has_custom_forward(self.attn)
        )
        fuse_attn_res = config.KREA2_FUSE_RESIDUAL and uniform_t and attn_unwrapped

        # 1. Fused Pre-RMSNorm + AdaLN + Attention (wo K=4096 benefits from fused residual)
        ps = prescale.to(dtype)
        pre_ns = comfy.model_management.cast_to(self.prenorm.scale, dtype=dtype, device=x.device)
        eff_prescale = ps + pre_ns + ps * pre_ns
        pre = ck.rms_adaln(x, eff_prescale, preshift.to(dtype), eps=self.prenorm.eps)

        if fuse_attn_res:
            x = _fast_attn_core(
                self.attn, pre, freqs=freqs, mask=mask,
                transformer_options=transformer_options,
                residual=x,
                residual_scale=pregate[0].reshape(-1).to(dtype),
                _attn_clean=True,
            )
            del pre
        else:
            attn_out = self.attn(
                pre, freqs=freqs, mask=mask,
                transformer_options=transformer_options,
            )
            del pre
            # Out-of-place on first residual so caller's input tensor is never mutated in-place
            x = torch.addcmul(x, pregate.to(dtype), attn_out)
            del attn_out

        # 2. Fused Post-RMSNorm + AdaLN + SwiGLU MLP
        # Note: mlp.down has K=14336 where INT8 ConvRot epilogue residual drops out of split-K GEMM
        # (~7 ms/block slower on RTX 3050). Keep fast in-place addcmul_ after mlp.down.
        pos_s = postscale.to(dtype)
        post_ns = comfy.model_management.cast_to(self.postnorm.scale, dtype=dtype, device=x.device)
        eff_postscale = pos_s + post_ns + pos_s * post_ns
        post = ck.rms_adaln(x, eff_postscale, postshift.to(dtype), eps=self.postnorm.eps)

        mlp_unwrapped = (type(self.mlp) is km.SwiGLU) and not has_custom_forward(self.mlp)
        if not mlp_unwrapped:
            mlp_out = self.mlp(post)
            del post
            x = x.addcmul_(mlp_out, postgate.to(dtype))
            del mlp_out
        else:
            gu = None
            if config.USE_COMBINED_LINEAR and hasattr(self.mlp, "combined_gate_up"):
                gu = self.mlp.combined_gate_up.forward(post)

            if gu is not None and gu is not NotImplemented:
                del post
                mlp_out = comfy.ops.linear_input_act(self.mlp.down, gu, "swiglu")
                del gu
                x = x.addcmul_(mlp_out, postgate.to(dtype))
                del mlp_out
            else:
                g = self.mlp.gate(post)
                u = self.mlp.up(post)
                del post
                g = fused_silu_mul_inplace(g, u, use_triton=config.KREA2_USE_TRITON)
                del u
                mlp_out = self.mlp.down(g)
                del g
                x = x.addcmul_(mlp_out, postgate.to(dtype))
                del mlp_out

        return x

    def fast_last_forward(self, x, tvec):
        if (
            comfy.model_management.in_training
            or torch.is_grad_enabled()
            or not x.is_cuda
            or x.dtype not in (torch.float16, torch.bfloat16)
            or type(self.norm) is not km.RMSNorm
            or has_custom_forward(self.norm)
        ):
            return orig_last_forward(self, x, tvec)
        dtype = x.dtype
        scale, shift = self.modulation(tvec)
        s = scale.to(dtype)
        ns = comfy.model_management.cast_to(self.norm.scale, dtype=dtype, device=x.device)
        eff_scale = s + ns + s * ns
        x_norm = ck.rms_adaln(x, eff_scale, shift.to(dtype), eps=self.norm.eps)
        return self.linear(x_norm)

    def fast_dit_forward(self, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
        if comfy.model_management.in_training or torch.is_grad_enabled() or not x.is_cuda:
            return orig_dit_forward(
                self, x, timesteps, context, attention_mask=attention_mask,
                ref_latents=ref_latents, transformer_options=transformer_options, **kwargs,
            )

        transformer_options = transformer_options.copy()
        temporal = x.ndim == 5
        if temporal:
            b5, c5, t5, h5, w5 = x.shape
            x = x.reshape(b5 * t5, c5, h5, w5)
        bs, _, h_orig, w_orig = x.shape
        patch = self.patch
        device = x.device

        # Skip timestep sync completely when residual fusion is disabled or bs == 1
        if not config.KREA2_FUSE_RESIDUAL:
            uniform_t = False
        elif bs == 1:
            uniform_t = True
        elif has_custom_forward(self.tmlp) or has_custom_forward(self.tproj):
            uniform_t = False
        else:
            t_flat = timesteps.reshape(-1)
            uniform_t = bool((t_flat == t_flat[0]).all().item())
        transformer_options["_rtx3050_uniform_t"] = uniform_t

        context = self._unpack_context(context)
        default_process_img = (type(self).process_img is orig_process_img) and ("process_img" not in self.__dict__)
        custom_imgpos = None
        if default_process_img:
            # Patchify without allocating img_ids yet so PE cache hits skip ID creation entirely
            img, h_, w_ = _patchify_img_only(patch, x)
        else:
            img, custom_imgpos, h_, w_ = self.process_img(x)
        img_tokens = img.shape[1]
        timestep_zero_index = None
        ref_shapes = []
        ref_method = kwargs.get("ref_latents_method", self.default_ref_method)
        if ref_method is not None and ref_latents is not None and len(ref_latents) > 0:
            ref_tokens, ref_num_tokens = [], []
            ref_pos = []
            for idx, ref in enumerate(ref_latents, 1):
                if ref.ndim == 5:
                    rb, rc, rt, rh5, rw5 = ref.shape
                    ref = ref.reshape(rb * rt, rc, rh5, rw5)
                ref = comfy.utils.repeat_to_batch_size(ref, bs)
                if default_process_img:
                    kontext, rh_, rw_ = _patchify_img_only(patch, ref)
                else:
                    kontext, kontext_ids, rh_, rw_ = self.process_img(ref, index=idx)
                    ref_pos.append(kontext_ids)
                ref_tokens.append(kontext)
                ref_num_tokens.append(kontext.shape[1])
                ref_shapes.append((int(rh_), int(rw_)))
            img = torch.cat([img] + ref_tokens, dim=1)
            del ref_tokens
            if custom_imgpos is not None:
                custom_imgpos = torch.cat([custom_imgpos] + ref_pos, dim=1)
            del ref_pos
            if ref_method == "index_timestep_zero":
                timestep_zero_index = img_tokens
            transformer_options["reference_image_num_tokens"] = ref_num_tokens

        img = self.first(img)
        t = self.tmlp(timestep_embedding(timesteps, self.tdim).unsqueeze(1).to(img.dtype))
        tvec = self.tproj(t)
        if timestep_zero_index is not None:
            t0 = self.tmlp(timestep_embedding(torch.zeros_like(timesteps), self.tdim).unsqueeze(1).to(img.dtype))
            tvec = torch.cat((tvec, self.tproj(t0)), dim=0)

        context = _run_cached_text_encoder(self, context, transformer_options)
        txtlen = context.shape[1]

        patches = transformer_options.get("patches", {})
        has_post_input = "post_input" in patches

        def _make_imgpos():
            if custom_imgpos is not None:
                return custom_imgpos
            pos_list = [_build_img_ids(h_, w_, bs, device, index=0)]
            for idx, (rh_, rw_) in enumerate(ref_shapes, 1):
                pos_list.append(_build_img_ids(rh_, rw_, bs, device, index=idx))
            return pos_list[0] if len(pos_list) == 1 else torch.cat(pos_list, dim=1)

        if has_post_input:
            imgpos = _make_imgpos()
            txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)
            for p in patches["post_input"]:
                out = p({"img": img, "txt": context, "img_ids": imgpos, "txt_ids": txtpos, "transformer_options": transformer_options})
                img, context = out["img"], out["txt"]
                imgpos, txtpos = out["img_ids"], out["txt_ids"]
            pos = torch.cat((txtpos, imgpos), dim=1)
            del txtpos, imgpos
            freqs = self.pe_embedder(pos)
            del pos
        elif (
            default_process_img
            and config.KREA2_CACHE_PE
            and is_patcher_hooks_installed()
            and not has_custom_forward(self.pe_embedder)
        ):
            pe_axes = getattr(self.pe_embedder, "axes_dim", None)
            pe_key = (
                id(self.pe_embedder),
                type(self.pe_embedder),
                getattr(self.pe_embedder, "theta", None),
                tuple(pe_axes) if pe_axes is not None else None,
                int(bs), int(txtlen), int(h_), int(w_), tuple(ref_shapes), str(device),
            )
            with CACHE_LOCK:
                pe_cache = getattr(self, "_rtx3050_pe_cache", None)
                if pe_cache is None:
                    pe_cache = OrderedDict()
                    self._rtx3050_pe_cache = pe_cache
                hit = pe_cache.get(pe_key)
                if hit is not None:
                    pe_cache.move_to_end(pe_key)
            if hit is not None:
                freqs = hit[0]
            else:
                imgpos = _make_imgpos()
                txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)
                pos = torch.cat((txtpos, imgpos), dim=1)
                del txtpos, imgpos
                freqs = self.pe_embedder(pos)
                del pos
                f_bytes = freqs.numel() * freqs.element_size()
                if f_bytes <= _MAX_PE_CACHE_BYTES:
                    with CACHE_LOCK:
                        # Never resurrect a cache dict cleared by offload mid-computation
                        if getattr(self, "_rtx3050_pe_cache", None) is pe_cache:
                            pe_cache[pe_key] = (freqs, f_bytes)
                            total_bytes = sum(v[1] for v in pe_cache.values())
                            while len(pe_cache) > _MAX_PE_ENTRIES or total_bytes > _MAX_PE_CACHE_BYTES:
                                _, evicted = pe_cache.popitem(last=False)
                                total_bytes -= evicted[1]
        else:
            imgpos = _make_imgpos()
            txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)
            pos = torch.cat((txtpos, imgpos), dim=1)
            del txtpos, imgpos
            freqs = self.pe_embedder(pos)
            del pos

        combined = torch.cat((context, img), dim=1)
        del context, img
        if timestep_zero_index is not None:
            timestep_zero_index += txtlen

        transformer_options["total_blocks"] = len(self.blocks)
        transformer_options["block_type"] = "single"
        transformer_options["img_slice"] = [txtlen, combined.shape[1]]

        if config.USE_COMBINED_LINEAR:
            prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), device, transformer_options)
            for i, block in enumerate(self.blocks):
                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, combined.dtype, malloc_scope="block")
                transformer_options["block_index"] = i
                combined = block(combined, tvec, freqs, None, timestep_zero_index=timestep_zero_index, transformer_options=transformer_options)
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
        else:
            for i, block in enumerate(self.blocks):
                transformer_options["block_index"] = i
                combined = block(combined, tvec, freqs, None, timestep_zero_index=timestep_zero_index, transformer_options=transformer_options)

        final = self.last(combined, t)
        del combined
        out = final[:, txtlen:txtlen + img_tokens, :]
        out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)",
                        h=h_, w=w_, ph=patch, pw=patch, c=self.channels)
        out = out[:, :, :h_orig, :w_orig]
        if temporal:
            out = out.reshape(b5, t5, self.channels, h_orig, w_orig).movedim(1, 2)
        return out

    km.Attention.__init__ = patched_attn_init
    km.SwiGLU.__init__ = patched_swiglu_init
    km.Attention.forward = fast_attn_forward
    km.SingleStreamBlock.forward = fast_block_forward
    km.LastLayer.forward = fast_last_forward
    km.SingleStreamDiT._forward = fast_dit_forward
    if config.USE_COMBINED_LINEAR:
        comfy.model_base.Krea2.get_dynamic_vram__units = krea2_get_dynamic_vram_units

    _INSTALLED = True
    logger.info(
        "[rtx3050_comfy_opt] Installed Krea2 patch (txt_cache=%s, pe_cache=%s, rms_adaln=True, rms_rope=True, native_gqa=%s, triton=%s, fuse_attn_res=%s, combined_linear=%s).",
        config.KREA2_CACHE_TEXT, config.KREA2_CACHE_PE, config.KREA2_NATIVE_GQA,
        config.KREA2_USE_TRITON, config.KREA2_FUSE_RESIDUAL, config.USE_COMBINED_LINEAR,
    )
    return True
