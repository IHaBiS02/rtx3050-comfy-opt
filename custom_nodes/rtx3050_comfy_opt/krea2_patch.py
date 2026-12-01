"""Runtime optimization patch for Krea 2 SingleStreamDiT (comfy.ldm.krea2.model).

Optimizations applied transparently without modifying ComfyUI source files:
  1. Fused CUDA `comfy_kitchen.rms_adaln` replacing FP32-cast RMSNorm + `(1+scale)*norm + shift`
     (eliminates 152 MB FP32 full-tensor copy & 4x GDDR6 passes per norm x 56/pass).
  2. Fused CUDA `comfy_kitchen.rms_rope` replacing FP32-cast QKNorm + separate apply_rope.
  3. Native GQA (`enable_gqa=True`) removing `k.repeat_interleave(4)` & `v.repeat_interleave(4)`
     (saves ~152 MB VRAM peak & ~4.25 GB/pass GDDR6 traffic on 48Q/12KV heads).
  4. Custom Triton fused in-place `silu_mul_inplace` (SwiGLU, saves 203 MB peak VRAM + 11.4 GB/pass)
     and `sigmoid_mul_inplace` (gated attention output, saves 76 MB peak VRAM + 4.3 GB/pass).
  5. Fused INT8 GEMM epilogue residual via `comfy.ops.linear_input_act(..., residual=x, residual_scale=gate)`
     for both Attention `wo` and SwiGLU `down`.
"""

import logging
import torch
import torch.nn.functional as F

from . import config
from .triton_kernels import fused_sigmoid_mul_inplace, fused_silu_mul_inplace

logger = logging.getLogger("rtx3050_comfy_opt")
_INSTALLED = False


def install() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True

    import comfy.model_management
    import comfy.ops
    import comfy.quant_ops
    import comfy.ldm.krea2.model as km
    from comfy.ldm.flux.math import apply_rope
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention_masked

    ck = comfy.quant_ops.ck
    orig_attn_forward = km.Attention.forward
    orig_block_forward = km.SingleStreamBlock.forward
    orig_last_forward = km.LastLayer.forward

    def _fast_attn_core(self, x, freqs=None, mask=None, transformer_options={}, residual=None, residual_scale=None):
        transformer_patches = transformer_options.get("patches", {})
        has_attn1_patch = "block_index" in transformer_options and "attn1_patch" in transformer_patches
        has_out_patch = "block_index" in transformer_options and "attn1_output_patch" in transformer_patches

        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)
        gate = self.gate(x)
        B, L, _ = q.shape

        if (
            not has_attn1_patch
            and freqs is not None
            and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16)
            and freqs.ndim == 6
            and freqs.shape[1] == 1
        ):
            # Keep q, k contiguous in [B, L, H, D] for coalesced in-place CUDA rms_rope_
            q_blhd = q.view(B, L, self.heads, self.headdim)
            k_blhd = k.view(B, L, self.kvheads, self.headdim)
            freqs_bl1 = freqs.reshape(freqs.shape[0], freqs.shape[2], 1, freqs.shape[3], freqs.shape[4], freqs.shape[5])
            qs = comfy.model_management.cast_to(self.qknorm.qnorm.scale, dtype=q.dtype, device=q.device) + 1.0
            ks = comfy.model_management.cast_to(self.qknorm.knorm.scale, dtype=k.dtype, device=k.device) + 1.0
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

        # 1. Fused Pre-RMSNorm + AdaLN: (1 + prescale) * RMSNorm(x) * (1 + scale) + preshift
        #    Algebra: (1 + prescale) * (1 + s) = 1 + (prescale + s + prescale * s)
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

        # 2. Fused Post-RMSNorm + AdaLN + Triton SwiGLU + optional fused residual epilogue
        pos_s = postscale.to(dtype)
        post_ns = comfy.model_management.cast_to(self.postnorm.scale, dtype=dtype, device=x.device)
        eff_postscale = pos_s + post_ns + pos_s * post_ns
        post = ck.rms_adaln(x, eff_postscale, postshift.to(dtype), eps=self.postnorm.eps)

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

    km.Attention.forward = fast_attn_forward
    km.SingleStreamBlock.forward = fast_block_forward
    km.LastLayer.forward = fast_last_forward

    _INSTALLED = True
    logger.info(
        "[rtx3050_comfy_opt] Installed Krea2 patch (rms_adaln=True, rms_rope=True, native_gqa=%s, triton=%s, fuse_residual=%s).",
        config.KREA2_NATIVE_GQA, config.KREA2_USE_TRITON, config.KREA2_FUSE_RESIDUAL,
    )
    return True
