"""Runtime optimization patch for Anima / Cosmos Predict2 DiT (comfy.ldm.cosmos.predict2).

Optimizations applied transparently without modifying ComfyUI source files:
  1. Fused CUDA `comfy_kitchen.adaln` replacing naive `LayerNorm(x) * (1 + scale) + shift`
     (84 invocations/step in 28 blocks + FinalLayer).
  2. Fused GEMM epilogue residual via `comfy.ops.linear_input_act(..., residual=x, residual_scale=gate)`
     for self-attn output_proj, cross-attn output_proj, and MLP layer2 (eliminates separate
     addcmul passes & temporary tensor allocations).
  3. Optional `gelu_tanh` input-activation fusion into INT8 ConvRot quantizer
     (disabled by default for bit-exact erf GELU; toggle via RTX3050_OPT_ANIMA_GELU_TANH=1).
  4. Zero-overhead `.view()`/`.transpose()` replacing `einops.rearrange` in hot loops.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config

logger = logging.getLogger("rtx3050_comfy_opt")
_INSTALLED = False


def install() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True

    import comfy.model_management
    import comfy.ops
    import comfy.quant_ops
    import comfy.ldm.cosmos.predict2 as p2
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

    ck = comfy.quant_ops.ck
    orig_block_forward = p2.Block.forward
    orig_final_forward = p2.FinalLayer.forward
    orig_torch_attn_op = p2.torch_attention_op
    orig_compute_qkv = p2.Attention.compute_qkv

    def fast_torch_attention_op(q_B_S_H_D, k_B_S_H_D, v_B_S_H_D, transformer_options={}, preferred_attention=None):
        if isinstance(q_B_S_H_D, AttentionTensorContainer):
            q_B_S_H_D, k_B_S_H_D, v_B_S_H_D = q_B_S_H_D.take(), k_B_S_H_D.take(), v_B_S_H_D.take()
        if q_B_S_H_D.ndim == 4 and k_B_S_H_D.ndim == 4 and v_B_S_H_D.ndim == 4:
            n_heads = q_B_S_H_D.shape[2]
            q_B_H_S_D = AttentionTensorContainer(q_B_S_H_D.transpose(1, 2))
            k_B_H_S_D = AttentionTensorContainer(k_B_S_H_D.transpose(1, 2))
            v_B_H_S_D = AttentionTensorContainer(v_B_S_H_D.transpose(1, 2))
            del q_B_S_H_D, k_B_S_H_D, v_B_S_H_D
            return optimized_attention(
                q_B_H_S_D, k_B_H_S_D, v_B_H_S_D, n_heads,
                skip_reshape=True, preferred_attention=preferred_attention,
                transformer_options=transformer_options,
            )
        return orig_torch_attn_op(q_B_S_H_D, k_B_S_H_D, v_B_S_H_D, transformer_options=transformer_options, preferred_attention=preferred_attention)

    def fast_compute_qkv(self, x, context=None, rope_emb=None, transformer_options={}):
        context = x if context is None else context
        q_input, k_input, v_input = x, context, context

        transformer_patches = transformer_options.get("patches", {})
        patch_name = "attn1_patch" if self.is_selfattn else "attn2_patch"
        if patch_name in transformer_patches:
            extra_options = transformer_options.copy()
            extra_options["n_heads"] = self.n_heads
            extra_options["dim_head"] = self.head_dim
            for patch in transformer_patches[patch_name]:
                out = patch(q_input, k_input, v_input, pe=rope_emb, attn_mask=None, extra_options=extra_options)
                q_input = out.get("q", q_input)
                k_input = out.get("k", k_input)
                v_input = out.get("v", v_input)
                rope_emb = out.get("pe", rope_emb)

        q = self.q_proj(q_input)
        k = self.k_proj(k_input)
        v = self.v_proj(v_input)
        q = q.view(*q.shape[:-1], self.n_heads, self.head_dim)
        k = k.view(*k.shape[:-1], self.n_heads, self.head_dim)
        v = v.view(*v.shape[:-1], self.n_heads, self.head_dim)

        v = self.v_norm(v)
        if self.is_selfattn and rope_emb is not None:
            q_scale, _, q_offload_stream = comfy.ops.cast_bias_weight(self.q_norm, q, offloadable=True)
            k_scale, _, k_offload_stream = comfy.ops.cast_bias_weight(self.k_norm, k, offloadable=True)
            if not comfy.model_management.in_training and q.is_contiguous() and k.is_contiguous():
                q, k = ck.rms_rope_split_half_(q, k, rope_emb, q_scale, k_scale, self.q_norm.eps)
            else:
                q, k = ck.rms_rope_split_half(q, k, rope_emb, q_scale, k_scale, self.q_norm.eps)
            comfy.ops.uncast_bias_weight(self.q_norm, q_scale, None, q_offload_stream)
            comfy.ops.uncast_bias_weight(self.k_norm, k_scale, None, k_offload_stream)
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)
        return q, k, v

    def _run_attn_with_residual(attn_mod, x_in, context, rope_emb, transformer_options, residual, gate_1d):
        q, k, v = attn_mod.compute_qkv(x_in, context, rope_emb=rope_emb, transformer_options=transformer_options)
        q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
        attn_out = attn_mod.attn_op(q, k, v, transformer_options=transformer_options, preferred_attention=attn_mod.comfy_attention)
        del q, k, v
        if (
            residual is not None
            and isinstance(attn_mod.output_dropout, nn.Identity)
        ):
            return comfy.ops.linear_input_act(
                attn_mod.output_proj,
                attn_out,
                None,
                residual=residual,
                residual_scale=gate_1d,
            )
        return attn_mod.output_dropout(attn_mod.output_proj(attn_out))

    def fast_block_forward(
        self,
        x_B_T_H_W_D,
        emb_B_T_D,
        crossattn_emb,
        rope_emb_L_1_1_D=None,
        adaln_lora_B_T_3D=None,
        extra_per_block_pos_emb=None,
        transformer_options={},
    ):
        if (
            comfy.model_management.in_training
            or not x_B_T_H_W_D.is_cuda
            or x_B_T_H_W_D.dtype not in (torch.float16, torch.bfloat16)
        ):
            return orig_block_forward(
                self, x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                rope_emb_L_1_1_D=rope_emb_L_1_1_D,
                adaln_lora_B_T_3D=adaln_lora_B_T_3D,
                extra_per_block_pos_emb=extra_per_block_pos_emb,
                transformer_options=transformer_options,
            )

        residual_dtype = x_B_T_H_W_D.dtype
        compute_dtype = emb_B_T_D.dtype
        if extra_per_block_pos_emb is not None:
            x_B_T_H_W_D = x_B_T_H_W_D + extra_per_block_pos_emb

        if self.use_adaln_lora:
            shift_sa, scale_sa, gate_sa = (self.adaln_modulation_self_attn(emb_B_T_D) + adaln_lora_B_T_3D).chunk(3, dim=-1)
            shift_ca, scale_ca, gate_ca = (self.adaln_modulation_cross_attn(emb_B_T_D) + adaln_lora_B_T_3D).chunk(3, dim=-1)
            shift_mlp, scale_mlp, gate_mlp = (self.adaln_modulation_mlp(emb_B_T_D) + adaln_lora_B_T_3D).chunk(3, dim=-1)
        else:
            shift_sa, scale_sa, gate_sa = self.adaln_modulation_self_attn(emb_B_T_D).chunk(3, dim=-1)
            shift_ca, scale_ca, gate_ca = self.adaln_modulation_cross_attn(emb_B_T_D).chunk(3, dim=-1)
            shift_mlp, scale_mlp, gate_mlp = self.adaln_modulation_mlp(emb_B_T_D).chunk(3, dim=-1)

        B, T, H, W, D = x_B_T_H_W_D.shape
        N = H * W
        can_fuse_res = (
            config.ANIMA_FUSE_RESIDUAL
            and B == 1
            and T == 1
            and residual_dtype == compute_dtype
        )

        # Work in [B*T, N, D] to eliminate all per-subblock 5D rearranges
        x_flat = x_B_T_H_W_D.reshape(B * T, N, D).contiguous()

        # 1. Self-Attention with fused AdaLN + optional fused residual epilogue
        norm_x = ck.adaln(
            x_flat,
            scale_sa.reshape(B * T, 1, D).to(residual_dtype),
            shift_sa.reshape(B * T, 1, D).to(residual_dtype),
            eps=self.layer_norm_self_attn.eps,
        )
        if residual_dtype != compute_dtype:
            norm_x = norm_x.to(compute_dtype)

        if can_fuse_res:
            x_flat = _run_attn_with_residual(
                self.self_attn, norm_x, None, rope_emb_L_1_1_D, transformer_options,
                x_flat, gate_sa.view(-1).to(residual_dtype),
            )
            del norm_x
        else:
            res_sa = self.self_attn(
                norm_x.reshape(B, T * N, D), None,
                rope_emb=rope_emb_L_1_1_D, transformer_options=transformer_options,
            ).reshape(B * T, N, D)
            del norm_x
            x_flat = torch.addcmul(x_flat, gate_sa.reshape(B * T, 1, D).to(residual_dtype), res_sa.to(residual_dtype))
            del res_sa

        # 2. Cross-Attention with fused AdaLN + optional fused residual epilogue
        norm_x = ck.adaln(
            x_flat,
            scale_ca.reshape(B * T, 1, D).to(residual_dtype),
            shift_ca.reshape(B * T, 1, D).to(residual_dtype),
            eps=self.layer_norm_cross_attn.eps,
        )
        if residual_dtype != compute_dtype:
            norm_x = norm_x.to(compute_dtype)

        if can_fuse_res:
            x_flat = _run_attn_with_residual(
                self.cross_attn, norm_x, crossattn_emb, rope_emb_L_1_1_D, transformer_options,
                x_flat, gate_ca.view(-1).to(residual_dtype),
            )
            del norm_x
        else:
            res_ca = self.cross_attn(
                norm_x.reshape(B, T * N, D), crossattn_emb,
                rope_emb=rope_emb_L_1_1_D, transformer_options=transformer_options,
            ).reshape(B * T, N, D)
            del norm_x
            x_flat = torch.addcmul(x_flat, gate_ca.reshape(B * T, 1, D).to(residual_dtype), res_ca.to(residual_dtype))
            del res_ca

        # 3. MLP with fused AdaLN + optional fused gelu_tanh / residual epilogue
        norm_x = ck.adaln(
            x_flat,
            scale_mlp.reshape(B * T, 1, D).to(residual_dtype),
            shift_mlp.reshape(B * T, 1, D).to(residual_dtype),
            eps=self.layer_norm_mlp.eps,
        )
        if residual_dtype != compute_dtype:
            norm_x = norm_x.to(compute_dtype)

        patches = transformer_options.get("patches", {})
        if "mlp_patch" in patches:
            args = {"x": norm_x.view(B, T, H, W, D), "transformer_options": transformer_options}
            for patch in patches["mlp_patch"]:
                args = patch(args)
            norm_x = args["x"].reshape(B * T, N, D)

        if can_fuse_res and isinstance(self.mlp, p2.GPT2FeedForward):
            h = self.mlp.layer1(norm_x)
            del norm_x
            gate_mlp_1d = gate_mlp.view(-1).to(residual_dtype)
            if config.ANIMA_GELU_TANH_FUSE:
                x_flat = comfy.ops.linear_input_act(
                    self.mlp.layer2, h, "gelu_tanh",
                    residual=x_flat, residual_scale=gate_mlp_1d,
                )
            else:
                h = F.gelu(h)
                x_flat = comfy.ops.linear_input_act(
                    self.mlp.layer2, h, None,
                    residual=x_flat, residual_scale=gate_mlp_1d,
                )
            del h
        else:
            res_mlp = self.mlp(norm_x)
            del norm_x
            x_flat = torch.addcmul(x_flat, gate_mlp.reshape(B * T, 1, D).to(residual_dtype), res_mlp.to(residual_dtype))
            del res_mlp

        return x_flat.view(B, T, H, W, D)

    def fast_final_forward(self, x_B_T_H_W_D, emb_B_T_D, adaln_lora_B_T_3D=None):
        if (
            comfy.model_management.in_training
            or not x_B_T_H_W_D.is_cuda
            or x_B_T_H_W_D.dtype not in (torch.float16, torch.bfloat16)
        ):
            return orig_final_forward(self, x_B_T_H_W_D, emb_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D)

        if self.use_adaln_lora:
            shift, scale = (self.adaln_modulation(emb_B_T_D) + adaln_lora_B_T_3D[:, :, : 2 * self.hidden_size]).chunk(2, dim=-1)
        else:
            shift, scale = self.adaln_modulation(emb_B_T_D).chunk(2, dim=-1)

        B, T, H, W, D = x_B_T_H_W_D.shape
        x_norm = ck.adaln(
            x_B_T_H_W_D.reshape(B * T, H * W, D).contiguous(),
            scale.reshape(B * T, 1, D).to(x_B_T_H_W_D.dtype),
            shift.reshape(B * T, 1, D).to(x_B_T_H_W_D.dtype),
            eps=self.layer_norm.eps,
        ).view(B, T, H, W, D)
        return self.linear(x_norm)

    p2.torch_attention_op = fast_torch_attention_op
    p2.Attention.compute_qkv = fast_compute_qkv
    p2.Block.forward = fast_block_forward
    p2.FinalLayer.forward = fast_final_forward
    # Keep existing Attention instances pointing at patched attn_op
    _orig_attn_init = p2.Attention.__init__

    def patched_attn_init(self, *args, **kwargs):
        _orig_attn_init(self, *args, **kwargs)
        self.attn_op = fast_torch_attention_op

    p2.Attention.__init__ = patched_attn_init

    _INSTALLED = True
    logger.info(
        "[rtx3050_comfy_opt] Installed Anima/Cosmos-Predict2 patch (adaln=%s, fuse_residual=%s, gelu_tanh=%s).",
        True, config.ANIMA_FUSE_RESIDUAL, config.ANIMA_GELU_TANH_FUSE,
    )
    return True
