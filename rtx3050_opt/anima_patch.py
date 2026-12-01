"""Runtime optimization patch for Anima / Cosmos Predict2 DiT (comfy.ldm.cosmos.predict2).

Optimizations applied transparently without modifying ComfyUI source files:
  1. Fused CUDA `comfy_kitchen.adaln` replacing naive `LayerNorm(x) * (1 + scale) + shift`.
  2. Fused CUDA in-place `rms_rope_split_half_` / `rms_rope_split_half1_`.
  3. `comfy.ops.CombinedLinear((q_proj, k_proj, v_proj))` + block-level `comfy.model_prefetch`
     for self-attention (1x ConvRot INT8 quantize instead of 3x).
  4. Fused GEMM epilogue residual via `comfy.ops.linear_input_act(..., residual=x, residual_scale=gate)`.
  5. Optional `gelu_tanh` input-activation fusion into INT8 ConvRot quantizer.
  6. Zero-overhead `.view()`/`.transpose()` replacing `einops.rearrange` in hot loops.
"""

from collections import OrderedDict
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config

logger = logging.getLogger("rtx3050_comfy_opt")
_INSTALLED = False

_MAX_CROSS_KV_ENTRIES = 2
_MAX_CROSS_CTX_BYTES = 4 * 1024 * 1024


def _cross_kv_weight_signature(attn_mod) -> tuple:
    sig = []
    for mod in (attn_mod.k_proj, attn_mod.v_proj, attn_mod.k_norm, attn_mod.v_norm):
        for p in mod.parameters(recurse=False):
            ver = 0 if p.is_inference() else p._version
            sig.append((id(p), ver))
        wf = getattr(mod, "weight_function", None)
        bf = getattr(mod, "bias_function", None)
        if wf:
            sig.append(("wf", id(mod), tuple(id(f) for f in wf)))
        if bf:
            sig.append(("bf", id(mod), tuple(id(f) for f in bf)))
    return tuple(sig)


def install() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True

    import comfy.model_base
    import comfy.model_management
    import comfy.model_prefetch
    import comfy.ops
    import comfy.quant_ops
    import comfy.ldm.common_dit
    import comfy.ldm.cosmos.predict2 as p2
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

    ck = comfy.quant_ops.ck
    orig_attn_init = p2.Attention.__init__
    orig_block_forward = p2.Block.forward
    orig_final_forward = p2.FinalLayer.forward
    orig_torch_attn_op = p2.torch_attention_op
    orig_dit_forward = p2.MiniTrainDIT._forward

    def anima_get_dynamic_vram_units(self):
        return list(self.diffusion_model.blocks), []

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
        has_patch = patch_name in transformer_patches
        if has_patch:
            extra_options = transformer_options.copy()
            extra_options["n_heads"] = self.n_heads
            extra_options["dim_head"] = self.head_dim
            for patch in transformer_patches[patch_name]:
                out = patch(q_input, k_input, v_input, pe=rope_emb, attn_mask=None, extra_options=extra_options)
                q_input = out.get("q", q_input)
                k_input = out.get("k", k_input)
                v_input = out.get("v", v_input)
                rope_emb = out.get("pe", rope_emb)

        if (
            not self.is_selfattn
            and not has_patch
            and config.ANIMA_CACHE_CROSS_KV
            and not comfy.model_management.in_training
            and k_input.is_cuda
            and (k_input.numel() * k_input.element_size() <= _MAX_CROSS_CTX_BYTES)
        ):
            q = self.q_proj(q_input)
            q = self.q_norm(q.view(*q.shape[:-1], self.n_heads, self.head_dim))

            wsig = _cross_kv_weight_signature(self)
            cache = getattr(self, "_rtx3050_kv_cache", None)
            cached_wsig = getattr(self, "_rtx3050_kv_wsig", None)
            if cache is None or cached_wsig != wsig:
                cache = OrderedDict()
                self._rtx3050_kv_cache = cache
                self._rtx3050_kv_wsig = wsig

            k = v = None
            for idx, (c_ctx, c_k, c_v) in list(cache.items()):
                if (
                    c_ctx.shape == k_input.shape
                    and c_ctx.dtype == k_input.dtype
                    and c_ctx.device == k_input.device
                    and torch.equal(c_ctx, k_input)
                ):
                    cache.move_to_end(idx)
                    k, v = c_k, c_v
                    break

            if k is None:
                k = self.k_proj(k_input)
                v = self.v_proj(v_input)
                k = self.k_norm(k.view(*k.shape[:-1], self.n_heads, self.head_dim))
                v = self.v_norm(v.view(*v.shape[:-1], self.n_heads, self.head_dim))
                seq = getattr(self, "_rtx3050_kv_seq", 0) + 1
                self._rtx3050_kv_seq = seq
                cache[seq] = (k_input.detach().clone(), k.detach(), v.detach())
                while len(cache) > _MAX_CROSS_KV_ENTRIES:
                    cache.popitem(last=False)
            return q, k, v

        qkv = None
        if self.is_selfattn and not has_patch and config.USE_COMBINED_LINEAR and hasattr(self, "combined_qkv"):
            qkv = self.combined_qkv.forward(q_input)

        if qkv is not None and qkv is not NotImplemented:
            q, k, v = qkv.chunk(3, dim=-1)
            is_split = True
        else:
            q = self.q_proj(q_input)
            k = self.k_proj(k_input)
            v = self.v_proj(v_input)
            is_split = False

        q = q.view(*q.shape[:-1], self.n_heads, self.head_dim)
        k = k.view(*k.shape[:-1], self.n_heads, self.head_dim)
        v = v.view(*v.shape[:-1], self.n_heads, self.head_dim)

        v = self.v_norm(v)
        if self.is_selfattn and rope_emb is not None:
            q_scale, _, q_offload_stream = comfy.ops.cast_bias_weight(self.q_norm, q, offloadable=True)
            k_scale, _, k_offload_stream = comfy.ops.cast_bias_weight(self.k_norm, k, offloadable=True)
            if not comfy.model_management.in_training:
                if is_split:
                    q = ck.rms_rope_split_half1_(q, rope_emb, q_scale, self.q_norm.eps)
                    k = ck.rms_rope_split_half1_(k, rope_emb, k_scale, self.k_norm.eps)
                elif q.is_contiguous() and k.is_contiguous():
                    q, k = ck.rms_rope_split_half_(q, k, rope_emb, q_scale, k_scale, self.q_norm.eps)
                else:
                    q, k = ck.rms_rope_split_half(q, k, rope_emb, q_scale, k_scale, self.q_norm.eps)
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
        if residual is not None and isinstance(attn_mod.output_dropout, nn.Identity):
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

        x_flat = x_B_T_H_W_D.reshape(B * T, N, D).contiguous()

        # 1. Self-Attention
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

        # 2. Cross-Attention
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

        # 3. MLP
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

    def fast_dit_forward(self, x, timesteps, context, fps=None, padding_mask=None, **kwargs):
        if not config.USE_COMBINED_LINEAR or comfy.model_management.in_training:
            return orig_dit_forward(self, x, timesteps, context, fps=fps, padding_mask=padding_mask, **kwargs)

        orig_shape = list(x.shape)
        x = comfy.ldm.common_dit.pad_to_patch_size(x, (self.patch_temporal, self.patch_spatial, self.patch_spatial))
        x_B_C_T_H_W = x
        timesteps_B_T = timesteps
        crossattn_emb = context

        x_B_T_H_W_D, rope_emb_L_1_1_D, extra_pos_emb = self.prepare_embedded_sequence(
            x_B_C_T_H_W, fps=fps, padding_mask=padding_mask,
        )

        if timesteps_B_T.ndim == 1:
            timesteps_B_T = timesteps_B_T.unsqueeze(1)
        t_embedding_B_T_D, adaln_lora_B_T_3D = self.t_embedder[1](self.t_embedder[0](timesteps_B_T).to(x_B_T_H_W_D.dtype))
        t_embedding_B_T_D = self.t_embedding_norm(t_embedding_B_T_D)

        transformer_options = kwargs.get("transformer_options", {})
        patches = transformer_options.get("patches", {})
        if "post_input" in patches:
            transformer_options = transformer_options.copy()
            transformer_options["model_patch_data"] = {}
            for patch in patches["post_input"]:
                out = patch({"img": x_B_T_H_W_D, "x": x_B_C_T_H_W, "transformer_options": transformer_options})
                x_B_T_H_W_D = out["img"]

        block_kwargs = {
            "rope_emb_L_1_1_D": rope_emb_L_1_1_D.unsqueeze(1).unsqueeze(0),
            "adaln_lora_B_T_3D": adaln_lora_B_T_3D,
            "extra_per_block_pos_emb": extra_pos_emb,
            "transformer_options": transformer_options,
        }

        compute_dtype = t_embedding_B_T_D.dtype
        if x_B_T_H_W_D.dtype == torch.float16:
            x_B_T_H_W_D = x_B_T_H_W_D.float()

        device = x_B_T_H_W_D.device
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), device, transformer_options)
        for block_index, block in enumerate(self.blocks):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, compute_dtype, malloc_scope="block")
            transformer_options["block_index"] = block_index
            x_B_T_H_W_D = block(
                x_B_T_H_W_D,
                t_embedding_B_T_D,
                crossattn_emb,
                **block_kwargs,
            )
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")

        x_B_T_H_W_O = self.final_layer(x_B_T_H_W_D.to(crossattn_emb.dtype), t_embedding_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D)
        return self.unpatchify(x_B_T_H_W_O)[:, :, :orig_shape[-3], :orig_shape[-2], :orig_shape[-1]]

    def patched_attn_init(self, *args, **kwargs):
        orig_attn_init(self, *args, **kwargs)
        self.attn_op = fast_torch_attention_op
        if config.USE_COMBINED_LINEAR and self.is_selfattn:
            self.combined_qkv = comfy.ops.CombinedLinear((self.q_proj, self.k_proj, self.v_proj))

    p2.torch_attention_op = fast_torch_attention_op
    p2.Attention.__init__ = patched_attn_init
    p2.Attention.compute_qkv = fast_compute_qkv
    p2.Block.forward = fast_block_forward
    p2.FinalLayer.forward = fast_final_forward
    p2.MiniTrainDIT._forward = fast_dit_forward
    if config.USE_COMBINED_LINEAR:
        comfy.model_base.Anima.get_dynamic_vram__units = anima_get_dynamic_vram_units
        comfy.model_base.CosmosPredict2.get_dynamic_vram__units = anima_get_dynamic_vram_units

    _INSTALLED = True
    logger.info(
        "[rtx3050_comfy_opt] Installed Anima/Cosmos-Predict2 patch (adaln=True, fuse_residual=%s, gelu_tanh=%s, combined_linear=%s).",
        config.ANIMA_FUSE_RESIDUAL, config.ANIMA_GELU_TANH_FUSE, config.USE_COMBINED_LINEAR,
    )
    return True
