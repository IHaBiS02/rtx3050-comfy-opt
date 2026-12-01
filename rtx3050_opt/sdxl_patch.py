"""Runtime optimization patch for SDXL / SD U-Net models (eps-pred, v-pred, Flow Matching).

Applies transparently to `comfy.ldm.modules.diffusionmodules.openaimodel.UNetModel` and
`comfy.ldm.modules.attention.{GEGLU, CrossAttention}` without modifying ComfyUI source files:
  1. Scoped `torch.backends.cuda.matmul.allow_fp16_accumulation = True` inside FP16
     `UNetModel.forward` so SDXL retains full 2x FP16 Tensor Core throughput on gpu-unlock
     RTX 3050 even while `prestartup_script.py` keeps global `fp16_accumulation` off for BF16
     models (Anima).
  2. Single-pass Triton `fused_geglu_packed` replacing PyTorch eager `x * F.gelu(gate)` across
     all 70 SDXL transformer blocks (3x less VRAM traffic, exact `erf` GELU, 1 FP16 ULP).
  3. Hybrid Attention dispatch in `CrossAttention.forward`:
     - Routes Cross-Attention (`Lk <= 256`) and small Self-Attention (`Lq <= 1024`, all 60
       32x32 SDXL blocks) to PyTorch FlashAttention-2 SDPA (1.12x-1.89x faster than int8 attn).
     - Keeps `--use-ck-attention` (`ck_int8`) for large Self-Attention (`Lq > 1024`, 64x64+ blocks,
       1.20x faster than SDPA).
  4. Sync-free exact Cross-Attention (`attn2`) KV LRU cache across steps:
     - Verifies `context` ONCE at `UNetModel.forward` entry (1 GPU->CPU sync instead of 70
       CUDA pipeline stalls per pass), then O(1) lookup across all 70 blocks (eliminates 140
       `to_k`/`to_v` GEMMs per pass; exact `torch.equal` + LoRA/weight signature check).
  5. Optional `torch.backends.cudnn.benchmark = True` for SDXL's fixed-shape 3x3 convolutions.
"""

from collections import OrderedDict
import logging
import torch

from . import config
from .triton_kernels import fused_geglu_packed

logger = logging.getLogger("rtx3050_comfy_opt")
_INSTALLED = False

_MAX_KV_ENTRIES = 2
_MAX_CTX_BYTES = 4 * 1024 * 1024  # 4 MiB guard


def _ca_kv_weight_signature(ca_mod) -> tuple:
    """Detects any weight/LoRA change on to_k or to_v (inference_mode safe)."""
    sig = []
    for mod in (ca_mod.to_k, ca_mod.to_v):
        w = getattr(mod, "weight", None)
        if w is not None:
            ver = 0 if w.is_inference() else w._version
            sig.append((id(w), ver))
        wf = getattr(mod, "weight_function", None)
        bf = getattr(mod, "bias_function", None)
        if wf:
            sig.append(("wf", id(mod), tuple(id(f) for f in wf)))
        if bf:
            sig.append(("bf", id(mod), tuple(id(f) for f in bf)))
    return tuple(sig)


def _resolve_unet_ctx_id(unet_mod, ctx) -> int:
    """Identify `ctx` with a single GPU->CPU sync per UNet forward pass (2-entry LRU)."""
    cache = getattr(unet_mod, "_rtx3050_unet_ctx_cache", None)
    if cache is None:
        cache = OrderedDict()
        unet_mod._rtx3050_unet_ctx_cache = cache

    for cid, c_tensor in list(cache.items()):
        if (
            c_tensor.shape == ctx.shape
            and c_tensor.dtype == ctx.dtype
            and c_tensor.device == ctx.device
            and torch.equal(c_tensor, ctx)
        ):
            cache.move_to_end(cid)
            return cid

    cid = getattr(unet_mod, "_rtx3050_unet_ctx_seq", 0) + 1
    unet_mod._rtx3050_unet_ctx_seq = cid
    cache[cid] = ctx.detach().clone()
    while len(cache) > _MAX_KV_ENTRIES:
        cache.popitem(last=False)
    return cid


def install() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True

    import comfy.model_management
    import comfy.ldm.modules.attention as attn_mod
    import comfy.ldm.modules.diffusionmodules.openaimodel as oai_mod

    orig_unet_forward = oai_mod.UNetModel.forward
    orig_geglu_forward = attn_mod.GEGLU.forward
    orig_ca_forward = attn_mod.CrossAttention.forward

    def fast_unet_forward(self, x, timesteps=None, context=None, y=None, control=None, transformer_options={}, **kwargs):
        if comfy.model_management.in_training or not x.is_cuda:
            return orig_unet_forward(self, x, timesteps=timesteps, context=context, y=y, control=control, transformer_options=transformer_options, **kwargs)

        if config.SDXL_CUDNN_BENCHMARK and not torch.backends.cudnn.benchmark:
            torch.backends.cudnn.benchmark = True

        # Once-per-pass context verification (1 GPU->CPU sync instead of 70 across SDXL blocks)
        to = transformer_options
        if (
            config.SDXL_CACHE_CROSS_KV
            and context is not None
            and context.is_cuda
            and (context.numel() * context.element_size() <= _MAX_CTX_BYTES)
            and not to.get("patches")
        ):
            to = to.copy()
            to["_rtx3050_ctx_id"] = _resolve_unet_ctx_id(self, context)
            to["_rtx3050_ctx_ref"] = context

        if config.SDXL_SCOPED_FP16_ACC and x.dtype == torch.float16:
            prev_acc = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
            if not prev_acc:
                torch.backends.cuda.matmul.allow_fp16_accumulation = True
                try:
                    return orig_unet_forward(self, x, timesteps=timesteps, context=context, y=y, control=control, transformer_options=to, **kwargs)
                finally:
                    torch.backends.cuda.matmul.allow_fp16_accumulation = prev_acc

        return orig_unet_forward(self, x, timesteps=timesteps, context=context, y=y, control=control, transformer_options=to, **kwargs)

    def fast_geglu_forward(self, x):
        if comfy.model_management.in_training or not config.SDXL_USE_TRITON or not x.is_cuda:
            return orig_geglu_forward(self, x)
        p = self.proj(x)
        if p.is_cuda and p.is_contiguous():
            return fused_geglu_packed(p, use_triton=True)
        a, b = p.chunk(2, dim=-1)
        return a * torch.nn.functional.gelu(b)

    def fast_ca_forward(self, x, context=None, value=None, mask=None, transformer_options={}):
        if comfy.model_management.in_training or not x.is_cuda:
            return orig_ca_forward(self, x, context=context, value=value, mask=mask, transformer_options=transformer_options)

        is_cross = (context is not None) and (value is None)
        q = self.to_q(x)

        k = v = None
        if (
            config.SDXL_CACHE_CROSS_KV
            and is_cross
            and context.is_cuda
            and (context.numel() * context.element_size() <= _MAX_CTX_BYTES)
            and not transformer_options.get("patches")
        ):
            wsig = _ca_kv_weight_signature(self)
            cache = getattr(self, "_rtx3050_kv_cache", None)
            cached_wsig = getattr(self, "_rtx3050_kv_wsig", None)
            if cache is None or cached_wsig != wsig:
                cache = OrderedDict()
                self._rtx3050_kv_cache = cache
                self._rtx3050_kv_wsig = wsig

            # Fast sync-free lookup when context was already verified at UNetModel.forward
            ctx_id = transformer_options.get("_rtx3050_ctx_id")
            ctx_ref = transformer_options.get("_rtx3050_ctx_ref")
            if ctx_id is not None and context is ctx_ref:
                hit = cache.get(ctx_id)
                if hit is not None:
                    cache.move_to_end(ctx_id)
                    k, v = hit[1], hit[2]
                else:
                    k = self.to_k(context)
                    v = self.to_v(context)
                    cache[ctx_id] = (None, k.detach(), v.detach())
                    while len(cache) > _MAX_KV_ENTRIES:
                        cache.popitem(last=False)
            else:
                for idx, (c_ctx, c_k, c_v) in list(cache.items()):
                    if (
                        c_ctx is not None
                        and c_ctx.shape == context.shape
                        and c_ctx.dtype == context.dtype
                        and c_ctx.device == context.device
                        and torch.equal(c_ctx, context)
                    ):
                        cache.move_to_end(idx)
                        k, v = c_k, c_v
                        break

                if k is None:
                    k = self.to_k(context)
                    v = self.to_v(context)
                    seq = ("fb", getattr(self, "_rtx3050_kv_seq", 0) + 1)
                    self._rtx3050_kv_seq = seq[1]
                    cache[seq] = (context.detach().clone(), k.detach(), v.detach())
                    while len(cache) > _MAX_KV_ENTRIES:
                        cache.popitem(last=False)
        else:
            ctx_in = x if context is None else context
            k = self.to_k(ctx_in)
            if value is not None:
                v = self.to_v(value)
                del value
            else:
                v = self.to_v(ctx_in)

        # Hybrid attention dispatch: PyTorch FlashAttention-2 SDPA is 1.12x-1.89x faster
        # than int8 attention for Cross-Attention (Lk <= 256) and 32x32 Self-Attention (Lq <= 1024),
        # while ck_int8 attention wins by ~1.20x for 64x64+ Self-Attention (Lq > 1024).
        use_sdpa = (
            config.SDXL_HYBRID_ATTN
            and mask is None
            and q.dtype in (torch.float16, torch.bfloat16)
            and "optimized_attention_override" not in transformer_options
            and (k.shape[1] <= 256 or q.shape[1] <= 1024)
        )
        if use_sdpa:
            out = attn_mod.attention_pytorch(
                q, k, v, self.heads,
                attn_precision=self.attn_precision,
                transformer_options=transformer_options,
            )
        else:
            q_c, k_c, v_c = (
                attn_mod.AttentionTensorContainer(q),
                attn_mod.AttentionTensorContainer(k),
                attn_mod.AttentionTensorContainer(v),
            )
            if mask is None:
                out = attn_mod.optimized_attention(
                    q_c, k_c, v_c, self.heads,
                    attn_precision=self.attn_precision,
                    preferred_attention=self.comfy_attention,
                    transformer_options=transformer_options,
                )
            else:
                out = attn_mod.optimized_attention_masked(
                    q_c, k_c, v_c, self.heads, mask,
                    attn_precision=self.attn_precision,
                    preferred_attention=self.comfy_attention,
                    transformer_options=transformer_options,
                )
        return self.to_out(out)

    oai_mod.UNetModel.forward = fast_unet_forward
    attn_mod.GEGLU.forward = fast_geglu_forward
    attn_mod.CrossAttention.forward = fast_ca_forward

    _INSTALLED = True
    logger.info(
        "[rtx3050_comfy_opt] Installed SDXL/UNet patch (scoped_fp16_acc=%s, triton_geglu=%s, hybrid_attn=%s, kv_cache=%s, cudnn_bench=%s).",
        config.SDXL_SCOPED_FP16_ACC, config.SDXL_USE_TRITON, config.SDXL_HYBRID_ATTN,
        config.SDXL_CACHE_CROSS_KV, config.SDXL_CUDNN_BENCHMARK,
    )
    return True
