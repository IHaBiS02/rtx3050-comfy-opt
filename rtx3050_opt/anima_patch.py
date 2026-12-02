"""Runtime optimization patch for Anima / Cosmos Predict2 DiT (comfy.ldm.cosmos.predict2).

Optimizations applied transparently without modifying ComfyUI source files:
  1. Fused CUDA `comfy_kitchen.adaln` replacing naive `LayerNorm(x) * (1 + scale) + shift`.
  2. Fused CUDA in-place `rms_rope_split_half_` / `rms_rope_split_half1_`.
  3. Sync-free bit-exact Cross-Attention KV LRU cache:
     - Verifies `context` at `MiniTrainDIT._forward` entry (reverse-LRU, most-recent checked
       first), then O(1) lookup across all blocks with `ModelPatcher.patches_uuid` + hook
       generation tracking, opaque-hook bypass, 384 MiB KV VRAM budget, and offload cleanup.
  4. Hybrid Attention dispatch:
     - Routes Cross-Attention (`Lk <= 512`) to PyTorch FlashAttention-2 SDPA (1.08x-1.33x
       faster than `ck_int8` and higher precision).
     - Keeps `--use-ck-attention` (`ck_int8`) for large Self-Attention (`Lq = 4096`).
  5. Selective GEMM epilogue residual fusion:
     - Fuses `self_attn.output_proj` & `cross_attn.output_proj` (`K=2048`) for BOTH `B=1`
       and CFG-batched `B>=2` whenever timesteps are uniform (`uniform_t=True`), while
       preserving residuals and forward hooks when `output_dropout` or hooks are active.
     - Keeps `mlp.layer2` (`K=8192`) out of epilogue residual fusion (avoids split-K
       regression on INT8 ConvRot), while fusing `gelu_tanh` directly into the ConvRot
       quantizer (`linear_input_act(..., "gelu_tanh")`) + in-place `addcmul_()`.
  6. Optional `comfy.ops.CombinedLinear` + block-level `comfy.model_prefetch` (opt-in for >=8GB VRAM).
"""

from collections import OrderedDict
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .cache_utils import (
    CACHE_LOCK,
    build_weight_signature,
    has_custom_forward as _has_custom_forward,
    is_patcher_hooks_installed,
    resolve_pass_ctx_id,
)

logger = logging.getLogger("rtx3050_comfy_opt")
_INSTALLED = False

_MAX_CROSS_KV_ENTRIES = 2
_MAX_CROSS_CTX_BYTES = 4 * 1024 * 1024
# 40 blocks x (B=2, Lk=512, D=2048, BF16) K+V = 320 MiB; cap at 384 MiB and clear on offload.
_MAX_KV_VRAM_BYTES = 384 * 1024 * 1024
_MAX_ROPE_EMB_ENTRIES = 4
_MAX_ROPE_EMB_BYTES = 8 * 1024 * 1024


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
    from comfy.ldm.modules.attention import (
        AttentionTensorContainer,
        attention_pytorch,
        optimized_attention,
    )

    ck = comfy.quant_ops.ck
    orig_attn_init = p2.Attention.__init__
    orig_compute_qkv = p2.Attention.compute_qkv
    orig_compute_attention = p2.Attention.compute_attention
    orig_block_forward = p2.Block.forward
    orig_final_forward = p2.FinalLayer.forward
    orig_torch_attn_op = p2.torch_attention_op
    orig_dit_forward = p2.MiniTrainDIT._forward
    orig_rope_forward = p2.VideoRopePosition3DEmb.forward

    from .patch_guard import verify_targets

    if not verify_targets(
        "anima_patch",
        {
            "anima.Attention.compute_qkv": orig_compute_qkv,
            "anima.Block.forward": orig_block_forward,
            "anima.FinalLayer.forward": orig_final_forward,
            "anima.MiniTrainDIT._forward": orig_dit_forward,
        },
        allow_unverified=config.ALLOW_UNVERIFIED_PATCHES,
    ):
        return False

    def anima_get_dynamic_vram_units(self):
        return list(self.diffusion_model.blocks), []

    def fast_torch_attention_op(q_B_S_H_D, k_B_S_H_D, v_B_S_H_D, transformer_options={}, preferred_attention=None):
        if isinstance(q_B_S_H_D, AttentionTensorContainer):
            q_B_S_H_D, k_B_S_H_D, v_B_S_H_D = q_B_S_H_D.take(), k_B_S_H_D.take(), v_B_S_H_D.take()
        if q_B_S_H_D.ndim == 4 and k_B_S_H_D.ndim == 4 and v_B_S_H_D.ndim == 4:
            n_heads = q_B_S_H_D.shape[2]
            lk = k_B_S_H_D.shape[1]
            use_sdpa = (
                config.ANIMA_HYBRID_ATTN
                and lk <= 512
                and lk != q_B_S_H_D.shape[1]
                and q_B_S_H_D.dtype in (torch.float16, torch.bfloat16)
                and "optimized_attention_override" not in transformer_options
                and getattr(preferred_attention, "function", None) is None
            )
            if use_sdpa:
                q_t = q_B_S_H_D.transpose(1, 2)
                k_t = k_B_S_H_D.transpose(1, 2)
                v_t = v_B_S_H_D.transpose(1, 2)
                del q_B_S_H_D, k_B_S_H_D, v_B_S_H_D
                return attention_pytorch(
                    q_t, k_t, v_t, n_heads,
                    skip_reshape=True,
                    transformer_options=transformer_options,
                )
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
        if comfy.model_management.in_training or torch.is_grad_enabled():
            return orig_compute_qkv(self, x, context=context, rope_emb=rope_emb, transformer_options=transformer_options)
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
            and not _has_custom_forward(self.k_proj)
            and not _has_custom_forward(self.v_proj)
            and not _has_custom_forward(self.k_norm)
            and not _has_custom_forward(self.v_norm)
        ):
            patch_uuid = transformer_options.get("_rtx3050_patch_uuid")
            wsig = build_weight_signature((self.k_proj, self.v_proj, self.k_norm, self.v_norm), patch_uuid)
            if wsig is not None:
                q = self.q_proj(q_input)
                q = self.q_norm(q.view(*q.shape[:-1], self.n_heads, self.head_dim))

                with CACHE_LOCK:
                    cache = getattr(self, "_rtx3050_kv_cache", None)
                    cached_wsig = getattr(self, "_rtx3050_kv_wsig", None)
                    if cache is None or cached_wsig != wsig:
                        cache = OrderedDict()
                        self._rtx3050_kv_cache = cache
                        self._rtx3050_kv_wsig = wsig

                # Enforce per-block share of model-level 384 MiB KV cache budget
                n_blocks = max(1, int(transformer_options.get("_rtx3050_num_blocks", 40)))
                per_block_budget = _MAX_KV_VRAM_BYTES // n_blocks

                # Fast sync-free lookup when context was verified at _forward entry
                ctx_id = transformer_options.get("_rtx3050_ctx_id")
                ctx_ref = transformer_options.get("_rtx3050_ctx_ref")
                if ctx_id is not None and k_input is ctx_ref:
                    with CACHE_LOCK:
                        hit = cache.get(ctx_id)
                        if hit is not None:
                            cache.move_to_end(ctx_id)
                    if hit is not None:
                        return q, hit[1], hit[2]
                    k = self.k_proj(k_input)
                    v = self.v_proj(v_input)
                    k = self.k_norm(k.view(*k.shape[:-1], self.n_heads, self.head_dim))
                    v = self.v_norm(v.view(*v.shape[:-1], self.n_heads, self.head_dim))
                    ebytes = k.numel() * k.element_size() + v.numel() * v.element_size()
                    if ebytes <= per_block_budget:
                        with CACHE_LOCK:
                            if getattr(self, "_rtx3050_kv_wsig", None) == wsig and getattr(self, "_rtx3050_kv_cache", None) is cache:
                                cache[ctx_id] = (None, k.detach(), v.detach(), ebytes)
                                total = sum(entry[3] for entry in cache.values())
                                while len(cache) > _MAX_CROSS_KV_ENTRIES or total > per_block_budget:
                                    _, evicted = cache.popitem(last=False)
                                    total -= evicted[3]
                    return q, k, v

                # Fallback exact match (reverse-LRU) when invoked outside fast_dit_forward
                k = v = None
                with CACHE_LOCK:
                    snapshot = list(reversed(list(cache.items())))
                for idx, entry in snapshot:
                    c_ctx = entry[0]
                    if (
                        c_ctx is not None
                        and c_ctx.shape == k_input.shape
                        and c_ctx.dtype == k_input.dtype
                        and c_ctx.device == k_input.device
                        and torch.equal(c_ctx, k_input)
                    ):
                        with CACHE_LOCK:
                            if idx in cache:
                                cache.move_to_end(idx)
                        k, v = entry[1], entry[2]
                        break

                if k is None:
                    k = self.k_proj(k_input)
                    v = self.v_proj(v_input)
                    k = self.k_norm(k.view(*k.shape[:-1], self.n_heads, self.head_dim))
                    v = self.v_norm(v.view(*v.shape[:-1], self.n_heads, self.head_dim))
                    ebytes = (
                        k_input.numel() * k_input.element_size()
                        + k.numel() * k.element_size()
                        + v.numel() * v.element_size()
                    )
                    if ebytes <= per_block_budget:
                        with CACHE_LOCK:
                            if getattr(self, "_rtx3050_kv_wsig", None) == wsig and getattr(self, "_rtx3050_kv_cache", None) is cache:
                                seq = ("fb", getattr(self, "_rtx3050_kv_seq", 0) + 1)
                                self._rtx3050_kv_seq = seq[1]
                                cache[seq] = (k_input.detach().clone(), k.detach(), v.detach(), ebytes)
                                total = sum(entry[3] for entry in cache.values())
                                while len(cache) > _MAX_CROSS_KV_ENTRIES or total > per_block_budget:
                                    _, evicted = cache.popitem(last=False)
                                    total -= evicted[3]
                return q, k, v

        qkv = None
        if self.is_selfattn and not has_patch and config.USE_COMBINED_LINEAR and hasattr(self, "combined_qkv") and not _has_custom_forward(self):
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
            if _has_custom_forward(self.q_norm) or _has_custom_forward(self.k_norm):
                # Preserve forward hooks and hook-modified outputs on q_norm / k_norm
                q = self.q_norm(q)
                k = self.k_norm(k)
                q, k = ck.apply_rope_split_half(q, k, rope_emb)
            else:
                q_scale, _, q_offload_stream = comfy.ops.cast_bias_weight(self.q_norm, q, offloadable=True)
                k_scale, _, k_offload_stream = comfy.ops.cast_bias_weight(self.k_norm, k, offloadable=True)
                can_inplace_rope = (
                    not comfy.model_management.in_training
                    and not torch.is_grad_enabled()
                    and not q.requires_grad
                    and not k.requires_grad
                )
                if can_inplace_rope:
                    qs_in = q_scale.detach()
                    ks_in = k_scale.detach()
                    if is_split:
                        q = ck.rms_rope_split_half1_(q, rope_emb.detach(), qs_in, self.q_norm.eps)
                        k = ck.rms_rope_split_half1_(k, rope_emb.detach(), ks_in, self.k_norm.eps)
                    elif q.is_contiguous() and k.is_contiguous():
                        q, k = ck.rms_rope_split_half_(q, k, rope_emb.detach(), qs_in, ks_in, self.q_norm.eps)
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
        if isinstance(attn_mod.output_dropout, nn.Identity):
            return comfy.ops.linear_input_act(
                attn_mod.output_proj,
                attn_out,
                None,
                residual=residual,
                residual_scale=gate_1d,
            )
        # Preserve exact residual addition when output_dropout is non-Identity (e.g., dropout > 1e-4)
        # Out-of-place so caller's input tensor is never mutated when called on the first residual
        out = attn_mod.output_dropout(attn_mod.output_proj(attn_out))
        return torch.addcmul(residual, gate_1d, out.to(residual.dtype))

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
        B, T, H, W, D = x_B_T_H_W_D.shape
        if (
            comfy.model_management.in_training
            or torch.is_grad_enabled()
            or not x_B_T_H_W_D.is_cuda
            or x_B_T_H_W_D.dtype not in (torch.float16, torch.bfloat16)
            # Delegate multi-frame video with single per-batch timestep to upstream broadcast path
            or (emb_B_T_D.shape[1] != T)
            # Preserve hooks or instance `.forward` patches attached to any of the block's LayerNorm modules
            or _has_custom_forward(self.layer_norm_self_attn)
            or _has_custom_forward(self.layer_norm_cross_attn)
            or _has_custom_forward(self.layer_norm_mlp)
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

        N = H * W
        uniform_t = (B == 1) or bool(transformer_options.get("_rtx3050_uniform_t", False))
        base_fuse_attn = (
            config.ANIMA_FUSE_RESIDUAL
            and uniform_t
            and T == 1
            and residual_dtype == compute_dtype
        )

        x_flat = x_B_T_H_W_D.reshape(B * T, N, D).contiguous()

        # 1. Self-Attention (output_proj K=2048 benefits from fused epilogue residual)
        norm_x = ck.adaln(
            x_flat,
            scale_sa.reshape(B * T, 1, D).to(residual_dtype),
            shift_sa.reshape(B * T, 1, D).to(residual_dtype),
            eps=self.layer_norm_self_attn.eps,
        )
        if residual_dtype != compute_dtype:
            norm_x = norm_x.to(compute_dtype)

        def _can_fuse_attn(attn_mod, mod_module) -> bool:
            return (
                (B == 1 or (not _has_custom_forward(mod_module) and not getattr(self, "_forward_pre_hooks", None)))
                and type(attn_mod) is p2.Attention
                and not _has_custom_forward(attn_mod)
                and type(attn_mod).compute_attention is orig_compute_attention
                and "compute_attention" not in attn_mod.__dict__
            )

        if base_fuse_attn and _can_fuse_attn(self.self_attn, self.adaln_modulation_self_attn):
            x_flat = _run_attn_with_residual(
                self.self_attn, norm_x, None, rope_emb_L_1_1_D, transformer_options,
                x_flat, gate_sa[0].reshape(-1).to(residual_dtype),
            )
            del norm_x
        else:
            res_sa = self.self_attn(
                norm_x.reshape(B, T * N, D), None,
                rope_emb=rope_emb_L_1_1_D, transformer_options=transformer_options,
            ).reshape(B * T, N, D)
            del norm_x
            # Use out-of-place addcmul on the first residual so caller's input tensor is never mutated
            x_flat = torch.addcmul(x_flat, gate_sa.reshape(B * T, 1, D).to(residual_dtype), res_sa.to(residual_dtype))
            del res_sa

        # 2. Cross-Attention (output_proj K=2048 benefits from fused epilogue residual)
        norm_x = ck.adaln(
            x_flat,
            scale_ca.reshape(B * T, 1, D).to(residual_dtype),
            shift_ca.reshape(B * T, 1, D).to(residual_dtype),
            eps=self.layer_norm_cross_attn.eps,
        )
        if residual_dtype != compute_dtype:
            norm_x = norm_x.to(compute_dtype)

        if base_fuse_attn and _can_fuse_attn(self.cross_attn, self.adaln_modulation_cross_attn):
            x_flat = _run_attn_with_residual(
                self.cross_attn, norm_x, crossattn_emb, rope_emb_L_1_1_D, transformer_options,
                x_flat, gate_ca[0].reshape(-1).to(residual_dtype),
            )
            del norm_x
        else:
            res_ca = self.cross_attn(
                norm_x.reshape(B, T * N, D), crossattn_emb,
                rope_emb=rope_emb_L_1_1_D, transformer_options=transformer_options,
            ).reshape(B * T, N, D)
            del norm_x
            x_flat = x_flat.addcmul_(res_ca.to(residual_dtype), gate_ca.reshape(B * T, 1, D).to(residual_dtype))
            del res_ca

        # 3. MLP (layer2 K=8192: avoid epilogue residual which drops out of split-K GEMM;
        # instead fuse gelu_tanh into ConvRot quantizer and apply in-place addcmul_)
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

        mlp_act = getattr(self.mlp, "activation", None)
        if (
            type(self.mlp) is p2.GPT2FeedForward
            and not _has_custom_forward(self.mlp)
            and type(mlp_act) is nn.GELU
            and getattr(mlp_act, "approximate", "none") in ("none", "tanh")
        ):
            h = self.mlp.layer1(norm_x)
            del norm_x
            if config.ANIMA_GELU_TANH_FUSE:
                res_mlp = comfy.ops.linear_input_act(self.mlp.layer2, h, "gelu_tanh")
            else:
                res_mlp = self.mlp.layer2(F.gelu(h))
            del h
            x_flat = x_flat.addcmul_(res_mlp.to(residual_dtype), gate_mlp.reshape(B * T, 1, D).to(residual_dtype))
            del res_mlp
        else:
            # Preserve exact upstream 5D [B, T, H, W, D] input shape when MLP or child hooks exist
            res_mlp = self.mlp(norm_x.view(B, T, H, W, D)).reshape(B * T, N, D)
            del norm_x
            x_flat = x_flat.addcmul_(res_mlp.to(residual_dtype), gate_mlp.reshape(B * T, 1, D).to(residual_dtype))
            del res_mlp

        return x_flat.view(B, T, H, W, D)

    def fast_final_forward(self, x_B_T_H_W_D, emb_B_T_D, adaln_lora_B_T_3D=None):
        B, T, H, W, D = x_B_T_H_W_D.shape
        if (
            comfy.model_management.in_training
            or torch.is_grad_enabled()
            or not x_B_T_H_W_D.is_cuda
            or x_B_T_H_W_D.dtype not in (torch.float16, torch.bfloat16)
            or (emb_B_T_D.shape[1] != T)
            or _has_custom_forward(self.layer_norm)
        ):
            return orig_final_forward(self, x_B_T_H_W_D, emb_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D)

        if self.use_adaln_lora:
            shift, scale = (self.adaln_modulation(emb_B_T_D) + adaln_lora_B_T_3D[:, :, : 2 * self.hidden_size]).chunk(2, dim=-1)
        else:
            shift, scale = self.adaln_modulation(emb_B_T_D).chunk(2, dim=-1)

        x_norm = ck.adaln(
            x_B_T_H_W_D.reshape(B * T, H * W, D).contiguous(),
            scale.reshape(B * T, 1, D).to(x_B_T_H_W_D.dtype),
            shift.reshape(B * T, 1, D).to(x_B_T_H_W_D.dtype),
            eps=self.layer_norm.eps,
        ).view(B, T, H, W, D)
        return self.linear(x_norm.to(emb_B_T_D.dtype))

    def fast_dit_forward(self, x, timesteps, context, fps=None, padding_mask=None, **kwargs):
        if comfy.model_management.in_training or torch.is_grad_enabled() or not x.is_cuda:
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

        transformer_options = kwargs.get("transformer_options", {}).copy()
        patches = transformer_options.get("patches", {})
        if "post_input" in patches:
            transformer_options["model_patch_data"] = {}
            for patch in patches["post_input"]:
                out = patch({"img": x_B_T_H_W_D, "x": x_B_C_T_H_W, "transformer_options": transformer_options})
                x_B_T_H_W_D = out["img"]

        # Skip timestep uniformity sync when residual fusion is disabled or B == 1
        if not config.ANIMA_FUSE_RESIDUAL:
            uniform_t = False
        elif x_B_T_H_W_D.shape[0] == 1:
            uniform_t = True
        elif _has_custom_forward(self.t_embedder) or _has_custom_forward(self.t_embedding_norm):
            uniform_t = False
        else:
            t_flat = timesteps_B_T.reshape(-1)
            uniform_t = bool((t_flat == t_flat[0]).all().item())
        transformer_options["_rtx3050_uniform_t"] = uniform_t
        transformer_options["_rtx3050_patch_uuid"] = getattr(self, "_rtx3050_patch_uuid", None)
        transformer_options["_rtx3050_num_blocks"] = len(self.blocks)

        # Once-per-pass context verification (reverse-LRU: checks most-recent first)
        if (
            config.ANIMA_CACHE_CROSS_KV
            and is_patcher_hooks_installed()
            and crossattn_emb is not None
            and crossattn_emb.is_cuda
            and (crossattn_emb.numel() * crossattn_emb.element_size() <= _MAX_CROSS_CTX_BYTES)
            and "attn2_patch" not in patches
        ):
            ctx_id = resolve_pass_ctx_id(self, crossattn_emb, _MAX_CROSS_KV_ENTRIES)
            if ctx_id is not None:
                transformer_options["_rtx3050_ctx_id"] = ctx_id
                transformer_options["_rtx3050_ctx_ref"] = crossattn_emb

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
        if config.USE_COMBINED_LINEAR:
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
        else:
            for block_index, block in enumerate(self.blocks):
                transformer_options["block_index"] = block_index
                x_B_T_H_W_D = block(
                    x_B_T_H_W_D,
                    t_embedding_B_T_D,
                    crossattn_emb,
                    **block_kwargs,
                )

        x_B_T_H_W_O = self.final_layer(x_B_T_H_W_D.to(crossattn_emb.dtype), t_embedding_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D)
        return self.unpatchify(x_B_T_H_W_O)[:, :, :orig_shape[-3], :orig_shape[-2], :orig_shape[-1]]

    def fast_rope_forward(self, x_B_T_H_W_C, fps=None, device=None, dtype=None):
        if (
            not config.ANIMA_CACHE_ROPE
            or not is_patcher_hooks_installed()
            or comfy.model_management.in_training
            or torch.is_grad_enabled()
            or type(self) is not p2.VideoRopePosition3DEmb
            or _has_custom_forward(self)
            or x_B_T_H_W_C.shape[1] != 1
            or (fps is not None and getattr(self, "enable_fps_modulation", False))
        ):
            return orig_rope_forward(self, x_B_T_H_W_C, fps=fps, device=device, dtype=dtype)

        _, T, H, W, _ = x_B_T_H_W_C.shape
        ds = self.dim_spatial_range
        dt = self.dim_temporal_range
        if device is None:
            dev_key = None
        else:
            d_obj = torch.device(device)
            if d_obj.type == "cuda" and d_obj.index is None:
                dev_key = ("cuda", torch.cuda.current_device())
            else:
                dev_key = (d_obj.type, d_obj.index)
        key = (
            int(H), int(W),
            dev_key,
            dtype,
            float(self.h_ntk_factor), float(self.w_ntk_factor), float(self.t_ntk_factor),
            int(ds.shape[0]), (ds.device.type, ds.device.index),
            int(dt.shape[0]), (dt.device.type, dt.device.index),
            bool(getattr(self, "enable_fps_modulation", False)),
        )
        with CACHE_LOCK:
            cache = getattr(self, "_rtx3050_rope_emb_cache", None)
            if cache is None:
                cache = OrderedDict()
                self._rtx3050_rope_emb_cache = cache
            hit = cache.get(key)
        if hit is not None:
            c_res, _, c_ds, c_dt = hit
            if (
                c_ds.shape == ds.shape and c_ds.dtype == ds.dtype and c_ds.device == ds.device
                and c_dt.shape == dt.shape and c_dt.dtype == dt.dtype and c_dt.device == dt.device
                and torch.equal(c_ds, ds) and torch.equal(c_dt, dt)
            ):
                with CACHE_LOCK:
                    if getattr(self, "_rtx3050_rope_emb_cache", None) is cache and key in cache:
                        cache.move_to_end(key)
                return c_res

        res = orig_rope_forward(self, x_B_T_H_W_C, fps=fps, device=device, dtype=dtype)
        r_bytes = res.numel() * res.element_size() + ds.numel() * ds.element_size() + dt.numel() * dt.element_size()
        if r_bytes <= _MAX_ROPE_EMB_BYTES:
            res_det = res.detach()
            ds_snap = ds.detach().clone()
            dt_snap = dt.detach().clone()
            with CACHE_LOCK:
                # Never resurrect a cache dict that clear_model_caches() deleted mid-computation
                if getattr(self, "_rtx3050_rope_emb_cache", None) is cache:
                    cache[key] = (res_det, r_bytes, ds_snap, dt_snap)
                    total_bytes = sum(v[1] for v in cache.values())
                    while len(cache) > _MAX_ROPE_EMB_ENTRIES or total_bytes > _MAX_ROPE_EMB_BYTES:
                        _, evicted = cache.popitem(last=False)
                        total_bytes -= evicted[1]
            return res_det
        return res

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
    p2.VideoRopePosition3DEmb.forward = fast_rope_forward
    if config.USE_COMBINED_LINEAR:
        comfy.model_base.Anima.get_dynamic_vram__units = anima_get_dynamic_vram_units
        comfy.model_base.CosmosPredict2.get_dynamic_vram__units = anima_get_dynamic_vram_units

    _INSTALLED = True
    logger.info(
        "[rtx3050_comfy_opt] Installed Anima/Cosmos-Predict2 patch (adaln=True, kv_cache=%s, rope_cache=%s, hybrid_attn=%s, fuse_attn_res=%s, gelu_tanh=%s, combined_linear=%s).",
        config.ANIMA_CACHE_CROSS_KV, config.ANIMA_CACHE_ROPE, config.ANIMA_HYBRID_ATTN, config.ANIMA_FUSE_RESIDUAL,
        config.ANIMA_GELU_TANH_FUSE, config.USE_COMBINED_LINEAR,
    )
    return True
