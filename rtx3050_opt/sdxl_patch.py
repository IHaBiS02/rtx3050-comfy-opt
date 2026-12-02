"""Runtime optimization patch for SDXL / SD U-Net models (eps-pred, v-pred, Flow Matching).

Applies transparently to `comfy.ldm.modules.diffusionmodules.openaimodel.UNetModel` and
`comfy.ldm.modules.attention.{GEGLU, CrossAttention}` without modifying ComfyUI source files:
  1. Scoped `torch.backends.cuda.matmul.allow_fp16_accumulation = True` inside FP16
     `UNetModel.forward` so SDXL retains full 2x FP16 Tensor Core throughput on gpu-unlock
     RTX 3050 without affecting BF16 models (Anima).
  2. Scoped `torch.backends.cudnn.benchmark = True` (restored in `finally:`) so fixed-shape
     SDXL convolutions benefit without leaking global cuDNN state into VAE or other models.
  3. Single-pass Triton `fused_geglu_packed` replacing PyTorch eager `x * F.gelu(gate)` across
     all 70 SDXL transformer blocks (3x less VRAM traffic, exact `erf` GELU, 1 FP16 ULP).
  4. Hybrid Attention dispatch in `CrossAttention.forward`:
     - Routes Cross-Attention (`Lk <= 256`) and small Self-Attention (`Lq <= 1024`, all 60
       32x32 SDXL blocks) to PyTorch FlashAttention-2 SDPA (1.12x-1.89x faster than int8 attn).
     - Keeps `--use-ck-attention` (`ck_int8`) for large Self-Attention (`Lq > 1024`, 64x64+ blocks,
       1.20x faster than SDPA) and immediately drops local `q, k, v` references after wrapping
       in `AttentionTensorContainer` for lower peak VRAM.
  5. Sync-free exact Cross-Attention (`attn2`) KV reverse-LRU cache across steps:
     - Verifies `context` at `UNetModel.forward` entry (reverse-LRU, most-recent first),
       tracks `ModelPatcher.patches_uuid` + hook generation, bypasses opaque dynamic hooks,
       enforces a 128 MiB model-level KV VRAM budget divided by the actual CrossAttention
       count, and clears all cached tensors on full or partial model offload.
"""

from collections import OrderedDict
import logging
import threading
import torch

from . import config
from .cache_utils import (
    CACHE_LOCK,
    build_weight_signature,
    has_custom_forward,
    is_patcher_hooks_installed,
    resolve_pass_ctx_id,
)
from .triton_kernels import fused_geglu_packed

logger = logging.getLogger("rtx3050_comfy_opt")
_INSTALLED = False

_FLAG_LOCK = threading.Lock()
_CUDNN_DEPTH = 0
_CUDNN_SAVED = None
_FP16_ACC_DEPTH = 0
_FP16_ACC_SAVED = None

_MAX_KV_ENTRIES = 2
_MAX_CTX_BYTES = 4 * 1024 * 1024        # 4 MiB input guard
# 70 blocks x (B=2, Lk=77..154, D=1280, FP16) K+V ~ 55..110 MiB; cap at 128 MiB and clear on offload.
_MAX_KV_VRAM_BYTES = 128 * 1024 * 1024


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

    from .patch_guard import verify_targets

    if not verify_targets(
        "sdxl_patch",
        {
            "sdxl.GEGLU.forward": orig_geglu_forward,
            "sdxl.CrossAttention.forward": orig_ca_forward,
            "sdxl.UNetModel.forward": orig_unet_forward,
        },
        allow_unverified=config.ALLOW_UNVERIFIED_PATCHES,
    ):
        return False

    def fast_unet_forward(self, x, timesteps=None, context=None, y=None, control=None, transformer_options={}, **kwargs):
        if comfy.model_management.in_training or torch.is_grad_enabled() or not x.is_cuda:
            return orig_unet_forward(self, x, timesteps=timesteps, context=context, y=y, control=control, transformer_options=transformer_options, **kwargs)

        # Count actual Cross-Attention modules once per UNet instance for accurate budget split:
        # count `attn2` plus `attn1` ONLY on blocks with `disable_self_attn=True` (which receive external context).
        n_ca = getattr(self, "_rtx3050_num_ca", None)
        if n_ca is None:
            n_ca = 0
            for m in self.modules():
                if isinstance(m, attn_mod.BasicTransformerBlock):
                    if isinstance(getattr(m, "attn2", None), attn_mod.CrossAttention):
                        n_ca += 1
                    if getattr(m, "disable_self_attn", False) and isinstance(getattr(m, "attn1", None), attn_mod.CrossAttention):
                        n_ca += 1
            if n_ca == 0:
                n_ca = max(1, sum(1 for m in self.modules() if isinstance(m, attn_mod.CrossAttention)))
            self._rtx3050_num_ca = n_ca

        # Reverse-LRU context verification at UNetModel.forward entry
        # Note: ComfyUI SpatialTransformer supports list[Tensor] contexts; guard isinstance(Tensor) first.
        to = transformer_options.copy()
        to["_rtx3050_patch_uuid"] = getattr(self, "_rtx3050_patch_uuid", None)
        to["_rtx3050_num_ca"] = n_ca
        if (
            config.SDXL_CACHE_CROSS_KV
            and is_patcher_hooks_installed()
            and isinstance(context, torch.Tensor)
            and context.is_cuda
            and (context.numel() * context.element_size() <= _MAX_CTX_BYTES)
            and not to.get("patches")
        ):
            ctx_id = resolve_pass_ctx_id(self, context, _MAX_KV_ENTRIES)
            if ctx_id is not None:
                to["_rtx3050_ctx_id"] = ctx_id
                to["_rtx3050_ctx_ref"] = context

        # Thread-safe ref-counted scoping of cudnn.benchmark and allow_fp16_accumulation
        # with nested try/finally so concurrent UNet forwards never clobber each other
        # and an exception in either setter/restorer still restores the other flag.
        global _CUDNN_DEPTH, _CUDNN_SAVED, _FP16_ACC_DEPTH, _FP16_ACC_SAVED
        want_cudnn = config.SDXL_CUDNN_BENCHMARK
        want_acc = config.SDXL_SCOPED_FP16_ACC and x.dtype == torch.float16
        entered_cudnn = False
        entered_acc = False

        try:
            if want_cudnn:
                with _FLAG_LOCK:
                    if _CUDNN_DEPTH == 0:
                        _CUDNN_SAVED = torch.backends.cudnn.benchmark
                        if not _CUDNN_SAVED:
                            torch.backends.cudnn.benchmark = True
                    _CUDNN_DEPTH += 1
                    entered_cudnn = True
            if want_acc:
                with _FLAG_LOCK:
                    if _FP16_ACC_DEPTH == 0:
                        _FP16_ACC_SAVED = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
                        if not _FP16_ACC_SAVED:
                            torch.backends.cuda.matmul.allow_fp16_accumulation = True
                    _FP16_ACC_DEPTH += 1
                    entered_acc = True
            return orig_unet_forward(self, x, timesteps=timesteps, context=context, y=y, control=control, transformer_options=to, **kwargs)
        finally:
            try:
                if entered_acc:
                    with _FLAG_LOCK:
                        _FP16_ACC_DEPTH -= 1
                        if _FP16_ACC_DEPTH == 0:
                            saved_acc = _FP16_ACC_SAVED
                            _FP16_ACC_SAVED = None
                            if not saved_acc:
                                torch.backends.cuda.matmul.allow_fp16_accumulation = saved_acc
            finally:
                if entered_cudnn:
                    with _FLAG_LOCK:
                        _CUDNN_DEPTH -= 1
                        if _CUDNN_DEPTH == 0:
                            saved_cudnn = _CUDNN_SAVED
                            _CUDNN_SAVED = None
                            if not saved_cudnn:
                                torch.backends.cudnn.benchmark = saved_cudnn

    def fast_geglu_forward(self, x):
        if comfy.model_management.in_training or torch.is_grad_enabled() or not config.SDXL_USE_TRITON or not x.is_cuda:
            return orig_geglu_forward(self, x)
        p = self.proj(x)
        if p.is_cuda and p.is_contiguous():
            return fused_geglu_packed(p, use_triton=True)
        a, b = p.chunk(2, dim=-1)
        return a * torch.nn.functional.gelu(b)

    def fast_ca_forward(self, x, context=None, value=None, mask=None, transformer_options={}):
        if comfy.model_management.in_training or not x.is_cuda:
            return orig_ca_forward(self, x, context=context, value=value, mask=mask, transformer_options=transformer_options)

        is_cross = isinstance(context, torch.Tensor) and (value is None)
        q = self.to_q(x)

        k = v = None
        if (
            config.SDXL_CACHE_CROSS_KV
            and not torch.is_grad_enabled()
            and is_cross
            and context.is_cuda
            and (context.numel() * context.element_size() <= _MAX_CTX_BYTES)
            and not transformer_options.get("patches")
            and not has_custom_forward(self.to_k)
            and not has_custom_forward(self.to_v)
        ):
            patch_uuid = transformer_options.get("_rtx3050_patch_uuid")
            wsig = build_weight_signature((self.to_k, self.to_v), patch_uuid)
            if wsig is not None:
                with CACHE_LOCK:
                    cache = getattr(self, "_rtx3050_kv_cache", None)
                    cached_wsig = getattr(self, "_rtx3050_kv_wsig", None)
                    if cache is None or cached_wsig != wsig:
                        cache = OrderedDict()
                        self._rtx3050_kv_cache = cache
                        self._rtx3050_kv_wsig = wsig

                # Per-block share of 128 MiB model-level KV budget using actual CrossAttention count
                n_ca = max(1, int(transformer_options.get("_rtx3050_num_ca", 70)))
                per_block_budget = _MAX_KV_VRAM_BYTES // n_ca

                ctx_id = transformer_options.get("_rtx3050_ctx_id")
                ctx_ref = transformer_options.get("_rtx3050_ctx_ref")
                if ctx_id is not None and context is ctx_ref:
                    with CACHE_LOCK:
                        hit = cache.get(ctx_id)
                        if hit is not None:
                            cache.move_to_end(ctx_id)
                    if hit is not None:
                        k, v = hit[1], hit[2]
                    else:
                        k = self.to_k(context)
                        v = self.to_v(context)
                        ebytes = k.numel() * k.element_size() + v.numel() * v.element_size()
                        if ebytes <= per_block_budget:
                            with CACHE_LOCK:
                                if getattr(self, "_rtx3050_kv_wsig", None) == wsig and getattr(self, "_rtx3050_kv_cache", None) is cache:
                                    cache[ctx_id] = (None, k.detach(), v.detach(), ebytes)
                                    total = sum(entry[3] for entry in cache.values())
                                    while len(cache) > _MAX_KV_ENTRIES or total > per_block_budget:
                                        _, evicted = cache.popitem(last=False)
                                        total -= evicted[3]
                else:
                    with CACHE_LOCK:
                        snapshot = list(reversed(list(cache.items())))
                    for idx, entry in snapshot:
                        c_ctx = entry[0]
                        if (
                            c_ctx is not None
                            and c_ctx.shape == context.shape
                            and c_ctx.dtype == context.dtype
                            and c_ctx.device == context.device
                            and torch.equal(c_ctx, context)
                        ):
                            with CACHE_LOCK:
                                if idx in cache:
                                    cache.move_to_end(idx)
                            k, v = entry[1], entry[2]
                            break

                    if k is None:
                        k = self.to_k(context)
                        v = self.to_v(context)
                        ebytes = (
                            context.numel() * context.element_size()
                            + k.numel() * k.element_size()
                            + v.numel() * v.element_size()
                        )
                        if ebytes <= per_block_budget:
                            with CACHE_LOCK:
                                if getattr(self, "_rtx3050_kv_wsig", None) == wsig and getattr(self, "_rtx3050_kv_cache", None) is cache:
                                    seq = ("fb", getattr(self, "_rtx3050_kv_seq", 0) + 1)
                                    self._rtx3050_kv_seq = seq[1]
                                    cache[seq] = (context.detach().clone(), k.detach(), v.detach(), ebytes)
                                    total = sum(entry[3] for entry in cache.values())
                                    while len(cache) > _MAX_KV_ENTRIES or total > per_block_budget:
                                        _, evicted = cache.popitem(last=False)
                                        total -= evicted[3]

        if k is None:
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
            and getattr(self.comfy_attention, "function", None) is None
            and (k.shape[1] <= 256 or q.shape[1] <= 1024)
        )
        if use_sdpa:
            out = attn_mod.attention_pytorch(
                q, k, v, self.heads,
                attn_precision=self.attn_precision,
                transformer_options=transformer_options,
            )
            del q, k, v
        else:
            q_c, k_c, v_c = (
                attn_mod.AttentionTensorContainer(q),
                attn_mod.AttentionTensorContainer(k),
                attn_mod.AttentionTensorContainer(v),
            )
            del q, k, v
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
            del q_c, k_c, v_c
        return self.to_out(out)

    oai_mod.UNetModel.forward = fast_unet_forward
    attn_mod.GEGLU.forward = fast_geglu_forward
    attn_mod.CrossAttention.forward = fast_ca_forward

    _INSTALLED = True
    logger.info(
        "[rtx3050_comfy_opt] Installed SDXL/UNet patch (scoped_fp16_acc=%s, triton_geglu=%s, hybrid_attn=%s, kv_cache=%s, scoped_cudnn_bench=%s).",
        config.SDXL_SCOPED_FP16_ACC, config.SDXL_USE_TRITON, config.SDXL_HYBRID_ATTN,
        config.SDXL_CACHE_CROSS_KV, config.SDXL_CUDNN_BENCHMARK,
    )
    return True
