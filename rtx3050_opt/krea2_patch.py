"""Runtime optimization patch for Krea 2 SingleStreamDiT (comfy.ldm.krea2.model).

Optimizations applied transparently without modifying ComfyUI source files:
  1. Fused CUDA `comfy_kitchen.rms_adaln` replacing FP32-cast RMSNorm + `(1+scale)*norm + shift`.
  2. Fused CUDA in-place `comfy_kitchen.rms_rope_` / `rms_rope1_` replacing FP32-cast QKNorm + RoPE.
  3. Native GQA (`enable_gqa=True`) removing `k.repeat_interleave(4)` & `v.repeat_interleave(4)`.
  4. `comfy.ops.CombinedLinear` + block-level `comfy.model_prefetch`:
     - Merges `wq + wk + wv + gate` into one INT8 GEMM (1x ConvRot quantize instead of 4x).
     - Merges `mlp.gate + mlp.up` into one INT8 GEMM and feeds `mlp.down` via
       `linear_input_act(..., "swiglu", residual=x, residual_scale=postgate)` (fusing
       SwiGLU + ConvRot quantize + INT8 GEMM + gated residual!).
     - Overlaps block i+1 PCIe VBAR prefetch with block i compute.
  5. Custom Triton fused in-place `silu_mul_inplace` (fallback) and strided `sigmoid_mul_inplace`.
  6. Fused INT8 GEMM epilogue residual via `comfy.ops.linear_input_act(..., residual=x, residual_scale=gate)`.
"""

import logging
import torch
from einops import rearrange

from . import config
from .triton_kernels import fused_sigmoid_mul_inplace, fused_silu_mul_inplace

logger = logging.getLogger("rtx3050_comfy_opt")
_INSTALLED = False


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
    from comfy.ldm.flux.math import apply_rope
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention_masked

    ck = comfy.quant_ops.ck
    orig_attn_init = km.Attention.__init__
    orig_swiglu_init = km.SwiGLU.__init__
    orig_attn_forward = km.Attention.forward
    orig_block_forward = km.SingleStreamBlock.forward
    orig_last_forward = km.LastLayer.forward
    orig_dit_forward = km.SingleStreamDiT._forward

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

    def _fast_attn_core(self, x, freqs=None, mask=None, transformer_options={}, residual=None, residual_scale=None):
        transformer_patches = transformer_options.get("patches", {})
        has_attn1_patch = "block_index" in transformer_options and "attn1_patch" in transformer_patches
        has_out_patch = "block_index" in transformer_options and "attn1_output_patch" in transformer_patches

        qkvg = None
        if config.USE_COMBINED_LINEAR and hasattr(self, "combined_qkvg"):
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
            if is_split:
                # Split views share qkvg storage; single-tensor in-place rms_rope1_ avoids overlap check & 95MB copy
                q_blhd = ck.rms_rope1_(q_blhd, freqs_bl1, qs, epsilon=self.qknorm.qnorm.eps)
                k_blhd = ck.rms_rope1_(k_blhd, freqs_bl1, ks, epsilon=self.qknorm.knorm.eps)
            else:
                q_blhd, k_blhd = ck.rms_rope_(q_blhd, k_blhd, freqs_bl1, qs, ks, epsilon=self.qknorm.qnorm.eps)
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
                q, k = apply_rope(q, k, freqs)

        use_gqa = config.KREA2_NATIVE_GQA and (self.kvheads != self.heads)
        if (self.kvheads != self.heads) and not use_gqa:
            rep = self.heads // self.kvheads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        q_c, k_c, v_c = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
        del q, k, v
        out = optimized_attention_masked(
            q_c, k_c, v_c, self.heads,
            mask=mask,
            skip_reshape=True,
            enable_gqa=use_gqa,
            preferred_attention=self.comfy_attention,
            transformer_options=transformer_options,
        )
        del q_c, k_c, v_c

        if has_out_patch:
            extra_options = transformer_options.copy()
            for p in transformer_patches["attn1_output_patch"]:
                out = p(out, extra_options)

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
            or timestep_zero_index is not None
            or not x.is_cuda
            or x.dtype not in (torch.float16, torch.bfloat16)
        ):
            return orig_block_forward(
                self, x, vec, freqs, mask=mask,
                timestep_zero_index=timestep_zero_index,
                transformer_options=transformer_options,
            )

        dtype = x.dtype
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        fuse_res = config.KREA2_FUSE_RESIDUAL and (x.shape[0] == 1)

        # 1. Fused Pre-RMSNorm + AdaLN
        ps = prescale.to(dtype)
        pre_ns = comfy.model_management.cast_to(self.prenorm.scale, dtype=dtype, device=x.device)
        eff_prescale = ps + pre_ns + ps * pre_ns
        pre = ck.rms_adaln(x, eff_prescale, preshift.to(dtype), eps=self.prenorm.eps)

        if fuse_res:
            x = _fast_attn_core(
                self.attn, pre, freqs=freqs, mask=mask,
                transformer_options=transformer_options,
                residual=x,
                residual_scale=pregate.view(-1).to(dtype),
            )
            del pre
        else:
            attn_out = _fast_attn_core(
                self.attn, pre, freqs=freqs, mask=mask,
                transformer_options=transformer_options,
            )
            del pre
            x = torch.addcmul(x, pregate.to(dtype), attn_out)
            del attn_out

        # 2. Fused Post-RMSNorm + AdaLN + Combined SwiGLU (or Triton fallback) + fused residual
        pos_s = postscale.to(dtype)
        post_ns = comfy.model_management.cast_to(self.postnorm.scale, dtype=dtype, device=x.device)
        eff_postscale = pos_s + post_ns + pos_s * post_ns
        post = ck.rms_adaln(x, eff_postscale, postshift.to(dtype), eps=self.postnorm.eps)

        gu = None
        if config.USE_COMBINED_LINEAR and hasattr(self.mlp, "combined_gate_up"):
            gu = self.mlp.combined_gate_up.forward(post)

        if gu is not None and gu is not NotImplemented:
            del post
            if fuse_res:
                x = comfy.ops.linear_input_act(
                    self.mlp.down, gu, "swiglu",
                    residual=x,
                    residual_scale=postgate.view(-1).to(dtype),
                )
            else:
                mlp_out = comfy.ops.linear_input_act(self.mlp.down, gu, "swiglu")
                x = torch.addcmul(x, postgate.to(dtype), mlp_out)
                del mlp_out
            del gu
        else:
            g = self.mlp.gate(post)
            u = self.mlp.up(post)
            del post
            g = fused_silu_mul_inplace(g, u, use_triton=config.KREA2_USE_TRITON)
            del u
            if fuse_res:
                x = comfy.ops.linear_input_act(
                    self.mlp.down, g, None,
                    residual=x,
                    residual_scale=postgate.view(-1).to(dtype),
                )
                del g
            else:
                mlp_out = self.mlp.down(g)
                del g
                x = torch.addcmul(x, postgate.to(dtype), mlp_out)
                del mlp_out

        return x

    def fast_last_forward(self, x, tvec):
        if comfy.model_management.in_training or not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
            return orig_last_forward(self, x, tvec)
        dtype = x.dtype
        scale, shift = self.modulation(tvec)
        s = scale.to(dtype)
        ns = comfy.model_management.cast_to(self.norm.scale, dtype=dtype, device=x.device)
        eff_scale = s + ns + s * ns
        x_norm = ck.rms_adaln(x, eff_scale, shift.to(dtype), eps=self.norm.eps)
        return self.linear(x_norm)

    def fast_dit_forward(self, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
        if not config.USE_COMBINED_LINEAR or comfy.model_management.in_training:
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

        context = self._unpack_context(context)
        img, imgpos, h_, w_ = self.process_img(x)
        img_tokens = img.shape[1]
        timestep_zero_index = None
        ref_method = kwargs.get("ref_latents_method", self.default_ref_method)
        if ref_method is not None and ref_latents is not None and len(ref_latents) > 0:
            ref_tokens, ref_pos, ref_num_tokens = [], [], []
            for index, ref in enumerate(ref_latents, 1):
                if ref.ndim == 5:
                    rb, rc, rt, rh5, rw5 = ref.shape
                    ref = ref.reshape(rb * rt, rc, rh5, rw5)
                ref = comfy.utils.repeat_to_batch_size(ref, bs)
                kontext, kontext_ids, _, _ = self.process_img(ref, index=index)
                ref_tokens.append(kontext)
                ref_pos.append(kontext_ids)
                ref_num_tokens.append(kontext.shape[1])
            img = torch.cat([img] + ref_tokens, dim=1)
            imgpos = torch.cat([imgpos] + ref_pos, dim=1)
            del ref_tokens, ref_pos
            if ref_method == "index_timestep_zero":
                timestep_zero_index = img_tokens
            transformer_options["reference_image_num_tokens"] = ref_num_tokens

        img = self.first(img)
        t = self.tmlp(timestep_embedding(timesteps, self.tdim).unsqueeze(1).to(img.dtype))
        tvec = self.tproj(t)
        if timestep_zero_index is not None:
            t0 = self.tmlp(timestep_embedding(torch.zeros_like(timesteps), self.tdim).unsqueeze(1).to(img.dtype))
            tvec = torch.cat((tvec, self.tproj(t0)), dim=0)

        context = self.txtfusion(context, mask=None, transformer_options=transformer_options)
        context = self.txtmlp(context)

        txtlen = context.shape[1]
        device = context.device
        txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)

        patches = transformer_options.get("patches", {})
        if "post_input" in patches:
            for p in patches["post_input"]:
                out = p({"img": img, "txt": context, "img_ids": imgpos, "txt_ids": txtpos, "transformer_options": transformer_options})
                img, context = out["img"], out["txt"]
                imgpos, txtpos = out["img_ids"], out["txt_ids"]

        combined = torch.cat((context, img), dim=1)
        del context, img
        if timestep_zero_index is not None:
            timestep_zero_index += txtlen

        pos = torch.cat((txtpos, imgpos), dim=1)
        del txtpos, imgpos
        freqs = self.pe_embedder(pos)
        del pos

        transformer_options["total_blocks"] = len(self.blocks)
        transformer_options["block_type"] = "single"
        transformer_options["img_slice"] = [txtlen, combined.shape[1]]

        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), device, transformer_options)
        for i, block in enumerate(self.blocks):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, combined.dtype, malloc_scope="block")
            transformer_options["block_index"] = i
            combined = block(combined, tvec, freqs, None, timestep_zero_index=timestep_zero_index, transformer_options=transformer_options)
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")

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
        "[rtx3050_comfy_opt] Installed Krea2 patch (rms_adaln=True, rms_rope=True, native_gqa=%s, triton=%s, fuse_residual=%s, combined_linear=%s).",
        config.KREA2_NATIVE_GQA, config.KREA2_USE_TRITON, config.KREA2_FUSE_RESIDUAL, config.USE_COMBINED_LINEAR,
    )
    return True
