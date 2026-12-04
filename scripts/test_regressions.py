"""Comprehensive regression test suite covering all edge cases identified in Codex audits.

Tests (on real CUDA GPU + real ComfyUI modules):
  1. Anima Block with non-Identity `output_dropout` (dropout=0.1, eval mode): residual preserved.
  2. Anima Block & FinalLayer with multi-frame video (`T=4, B=2`, single timestep per batch).
  3. Anima forward hooks on `self_attn`, child `output_proj`, `output_dropout`, `q/k_norm`, `k/v_proj`, and `mlp`.
  4. Anima `MiniTrainDIT._forward` entry auto-detecting `B=2` identical vs distinct timesteps.
  5. LoRA A -> B -> A round-trip, same-UUID `patch_hooks()` / `unpatch_hooks()` (`.data.copy_`),
     opaque `weight_function` bypass, `partially_unload` & `unpatch_model` cleanup, and byte-budget eviction.
  6. Krea2 `optimized_attention_override` (text cache bypass + GQA fallback), `attn1_output_patch`
     non-mutation, PE cache hit vs uncached baseline on odd sizes & multi/varying `ref_latents`, and qknorm autograd.
  7. MOSS-Image `optimized_attention_override` text cache bypass.
  8. SDXL scoped `cudnn.benchmark` & `allow_fp16_accumulation`: normal, already-True, and setter-exception recovery.
  9. `storage_patch._resolve_mount_source` nested NFS/FUSE under NVMe root.
 10. `RTX3050RegionalCompile` branch isolation + preserving distinct pre-existing `object_patches`.
 11. Triton JIT failure runtime fallback numerical parity with PyTorch.
 12. Krea2 block `attn.forward` instance patch, `attn`/`qknorm`/`mlp` hooks, `txtfusion` child hook cache bypass,
     input non-mutation, and full block `torch.enable_grad()` autograd.
 13. MOSS `TextEmbedder` child `proj` forward hook cache bypass, `Block.proj["o"]` hook/patch, and `situ` autograd.
 14. SDXL `list[Tensor]` per-depth `context`, `attn2`-only `n_ca` count (budget fix for long prompts), and `GEGLU`+`CA` autograd.
 15. Anima input non-mutation on all branches, LayerNorm hooks, and `preferred_attention.function` respected on Anima & SDXL.
 16. `cache_utils._HOOKS_INSTALLED=False` safe bypass + true subprocess clean (`RTX3050_OPT_ENABLE=0`) vs patched (`=1`) parity.
"""

import io
import json
import os
import sys
import threading
import uuid
import subprocess
import importlib.util
from types import SimpleNamespace
from unittest.mock import patch

sys.argv = ["main.py", "--use-ck-attention", "--feature-flag", "rtx3050_opt"]
OPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_comfy_dir() -> str:
    env_dir = os.environ.get("COMFY_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    for cand in (
        os.path.join(os.path.dirname(OPT_DIR), "ComfyUI"),
        os.path.dirname(os.path.dirname(OPT_DIR)),
    ):
        if os.path.isdir(os.path.join(cand, "comfy")):
            return cand
    raise RuntimeError("Could not locate ComfyUI directory; set COMFY_DIR environment variable.")


COMFY_DIR = _resolve_comfy_dir()
sys.path.insert(0, COMFY_DIR)

import comfy.options
comfy.options.enable_args_parsing()
import torch
import torch.nn as nn

import comfy.ops
import comfy.hooks
import comfy.ldm.cosmos.predict2 as p2
import comfy.ldm.krea2.model as km
import comfy.ldm.moss_image.model as mm_moss
import comfy.ldm.modules.attention as attn_mod
import comfy.ldm.modules.diffusionmodules.openaimodel as oai_mod
import comfy.model_patcher as mp

# Snapshot original upstream methods BEFORE installing extension
ORIG_P2_BLOCK = p2.Block.forward
ORIG_P2_FINAL = p2.FinalLayer.forward
ORIG_P2_DIT = p2.MiniTrainDIT._forward

# Install extension
spec = importlib.util.spec_from_file_location(
    "rtx3050_comfy_opt",
    os.path.join(OPT_DIR, "__init__.py"),
    submodule_search_locations=[OPT_DIR],
)
ext_mod = importlib.util.module_from_spec(spec)
sys.modules["rtx3050_comfy_opt"] = ext_mod
spec.loader.exec_module(ext_mod)

from rtx3050_comfy_opt.rtx3050_opt import cache_utils, config, nodes, storage_patch, triton_kernels, vae_patch

DEVICE = "cuda"
DTYPE = torch.bfloat16
torch.manual_seed(0)


def _init_finite(mod: nn.Module):
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "norm" in name or "scale" in name:
                p.fill_(1.0)
            elif "bias" in name:
                p.zero_()
            else:
                p.normal_(0.0, 0.02)
    return mod


def test_1_anima_nonzero_dropout():
    blk = _init_finite(p2.Block(
        x_dim=128, context_dim=128, num_heads=4, mlp_ratio=2.0,
        use_adaln_lora=True, adaln_lora_dim=32,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())
    blk.self_attn.output_dropout = nn.Dropout(0.1).eval()
    blk.cross_attn.output_dropout = nn.Dropout(0.1).eval()

    x = torch.randn(1, 1, 4, 4, 128, device=DEVICE, dtype=DTYPE)
    emb = torch.randn(1, 1, 128, device=DEVICE, dtype=DTYPE)
    ctx = torch.randn(1, 8, 128, device=DEVICE, dtype=DTYPE)
    adaln_lora = torch.randn(1, 1, 384, device=DEVICE, dtype=DTYPE)
    with torch.inference_mode():
        ref = ORIG_P2_BLOCK(blk, x.clone(), emb, ctx, adaln_lora_B_T_3D=adaln_lora)
        got = blk(x.clone(), emb, ctx, adaln_lora_B_T_3D=adaln_lora, transformer_options={"_rtx3050_uniform_t": True})
    diff = (ref - got).abs().max().item()
    assert diff < 0.05, f"Anima dropout residual mismatch: {diff}"
    print(f"[PASS] 1. Anima nonzero dropout residual preserved (max_diff={diff:.5f})")


def test_2_anima_multiframe_video():
    blk = _init_finite(p2.Block(
        x_dim=128, context_dim=128, num_heads=4, mlp_ratio=2.0,
        use_adaln_lora=True, adaln_lora_dim=32,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())
    fin = _init_finite(p2.FinalLayer(
        hidden_size=128, spatial_patch_size=1, temporal_patch_size=1, out_channels=16,
        use_adaln_lora=True, adaln_lora_dim=32,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())

    x = torch.randn(2, 4, 4, 4, 128, device=DEVICE, dtype=DTYPE)
    emb = torch.randn(2, 1, 128, device=DEVICE, dtype=DTYPE)
    ctx = torch.randn(2, 8, 128, device=DEVICE, dtype=DTYPE)
    adaln_lora = torch.randn(2, 1, 384, device=DEVICE, dtype=DTYPE)
    with torch.inference_mode():
        ref_b = ORIG_P2_BLOCK(blk, x.clone(), emb, ctx, adaln_lora_B_T_3D=adaln_lora)
        got_b = blk(x.clone(), emb, ctx, adaln_lora_B_T_3D=adaln_lora)
        ref_f = ORIG_P2_FINAL(fin, x.clone(), emb, adaln_lora_B_T_3D=adaln_lora)
        got_f = fin(x.clone(), emb, adaln_lora_B_T_3D=adaln_lora)
    assert torch.equal(ref_b, got_b) and torch.equal(ref_f, got_f)
    print("[PASS] 2. Anima multi-frame video (T=4, B=2, emb T=1) broadcast matches upstream exactly")


def test_3_anima_forward_hooks_full():
    blk = _init_finite(p2.Block(
        x_dim=128, context_dim=128, num_heads=4, mlp_ratio=2.0,
        use_adaln_lora=False, operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())

    seen = {"sa": 0, "proj": 0, "drop": 0, "act": 0, "mlp_ndim": None}
    h1 = blk.self_attn.register_forward_hook(lambda m, inp, out: seen.__setitem__("sa", seen["sa"] + 1))
    h2 = blk.cross_attn.output_proj.register_forward_hook(lambda m, inp, out: seen.__setitem__("proj", seen["proj"] + 1))
    # Also test hooks on Identity output_dropout and mlp.activation directly!
    h_drop = blk.self_attn.output_dropout.register_forward_hook(lambda m, inp, out: seen.__setitem__("drop", seen["drop"] + 1))
    h_act = blk.mlp.activation.register_forward_hook(lambda m, inp, out: (seen.__setitem__("act", seen["act"] + 1), out * 1.5)[1])

    def mlp_hook(m, inp, out):
        seen["mlp_ndim"] = inp[0].ndim
        return out * 2.0

    h3 = blk.mlp.register_forward_hook(mlp_hook)

    x = torch.randn(1, 1, 4, 4, 128, device=DEVICE, dtype=DTYPE)
    emb = torch.randn(1, 1, 128, device=DEVICE, dtype=DTYPE)
    ctx = torch.randn(1, 8, 128, device=DEVICE, dtype=DTYPE)
    with torch.inference_mode():
        out_hooked = blk(x.clone(), emb, ctx, transformer_options={"_rtx3050_uniform_t": True})
        h3.remove()
        h1.remove()
        h2.remove()
        # Only child Identity output_dropout & mlp.activation hooks remain active!
        out_child_only = blk(x.clone(), emb, ctx, transformer_options={"_rtx3050_uniform_t": True})
        h_drop.remove()
        h_act.remove()
        out_plain = blk(x.clone(), emb, ctx, transformer_options={"_rtx3050_uniform_t": True})

    assert seen["sa"] == 1 and seen["proj"] == 1, f"Parent/proj hooks missed: {seen}"
    assert seen["drop"] == 2 and seen["act"] == 2, f"Child Identity dropout / mlp.activation hooks missed: {seen}"
    assert seen["mlp_ndim"] == 5, f"MLP hook received {seen['mlp_ndim']}D instead of upstream 5D!"
    assert not torch.equal(out_hooked, out_child_only) and not torch.equal(out_child_only, out_plain)

    # Also verify q_norm/k_norm hooks with RoPE AND cross-attn k_proj/v_proj hooks even after KV cache warmup!
    rope_emb = torch.eye(2, device=DEVICE, dtype=torch.float32).view(1, 1, 1, 1, 2, 2).expand(1, 16, 1, 16, 2, 2).contiguous()
    norm_seen = {"qn": 0, "kn": 0, "kp": 0, "vp": 0}
    with torch.inference_mode():
        # Warm Cross-Attention KV cache first
        out_base_rope = blk(x.clone(), emb, ctx, rope_emb_L_1_1_D=rope_emb, transformer_options={"_rtx3050_uniform_t": True})
        hqn = blk.self_attn.q_norm.register_forward_hook(lambda m, i, o: (norm_seen.__setitem__("qn", norm_seen["qn"] + 1), o * 1.5)[1])
        hkn = blk.self_attn.k_norm.register_forward_hook(lambda m, i, o: (norm_seen.__setitem__("kn", norm_seen["kn"] + 1), o * 1.5)[1])
        hkp = blk.cross_attn.k_proj.register_forward_hook(lambda m, i, o: (norm_seen.__setitem__("kp", norm_seen["kp"] + 1), o * 2.0)[1])
        hvp = blk.cross_attn.v_proj.register_forward_hook(lambda m, i, o: (norm_seen.__setitem__("vp", norm_seen["vp"] + 1), o * 2.0)[1])
        out_norm_hooked = blk(x.clone(), emb, ctx, rope_emb_L_1_1_D=rope_emb, transformer_options={"_rtx3050_uniform_t": True})
        hqn.remove(); hkn.remove(); hkp.remove(); hvp.remove()
    assert all(v == 1 for v in norm_seen.values()), f"q_norm/k_norm/k_proj/v_proj hooks skipped: {norm_seen}"
    assert not torch.equal(out_base_rope, out_norm_hooked), "q_norm/k_proj hook output change ignored!"
    print("[PASS] 3. Anima self_attn, output_proj, Identity dropout, q/k_norm (RoPE), k/v_proj, mlp.activation & 5D MLP hooks verified")


def test_4_anima_dit_entry_b2_same_and_diff_timesteps():
    dit = _init_finite(p2.MiniTrainDIT(
        max_img_h=16, max_img_w=16, max_frames=4,
        in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1,
        concat_padding_mask=False, model_channels=128, num_blocks=2, num_heads=4,
        mlp_ratio=2.0, crossattn_emb_channels=128, pos_emb_cls="rope3d",
        use_adaln_lora=True, adaln_lora_dim=32,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())

    x = torch.randn(2, 16, 1, 8, 8, device=DEVICE, dtype=DTYPE)
    ctx = torch.randn(2, 8, 128, device=DEVICE, dtype=DTYPE)
    ts_same = torch.tensor([0.5, 0.5], device=DEVICE, dtype=torch.float32)
    ts_diff = torch.tensor([0.2, 0.8], device=DEVICE, dtype=torch.float32)

    with torch.inference_mode():
        ref_same = ORIG_P2_DIT(dit, x.clone(), ts_same, ctx)
        got_same = dit._forward(x.clone(), ts_same, ctx)
        ref_diff = ORIG_P2_DIT(dit, x.clone(), ts_diff, ctx)
        got_diff = dit._forward(x.clone(), ts_diff, ctx)
    d_same = (ref_same - got_same).abs().max().item()
    d_diff = (ref_diff - got_diff).abs().max().item()
    assert d_same < 0.05 and d_diff < 0.05, (d_same, d_diff)
    print(f"[PASS] 4. Anima MiniTrainDIT._forward B=2 auto same-t ({d_same:.5f}) & diff-t ({d_diff:.5f}) verified")


def test_5_lora_aba_hooks_partial_unload_and_budget():
    class DummyDM(nn.Module):
        def __init__(self):
            super().__init__()
            self.ca = attn_mod.CrossAttention(64, context_dim=64, heads=4, dim_head=16, operations=comfy.ops.disable_weight_init)

    class DummyBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = DummyDM()

    base = _init_finite(DummyBase().to(device=DEVICE, dtype=torch.float16).eval())
    patcher = mp.ModelPatcher(base, load_device=torch.device(DEVICE), offload_device=torch.device("cpu"))
    x = torch.randn(1, 16, 64, device=DEVICE, dtype=torch.float16)
    ctx = torch.randn(1, 8, 64, device=DEVICE, dtype=torch.float16)

    def run_uncached(to):
        prev = config.SDXL_CACHE_CROSS_KV
        config.SDXL_CACHE_CROSS_KV = False
        try:
            return base.diffusion_model.ca(x, ctx, transformer_options=to)
        finally:
            config.SDXL_CACHE_CROSS_KV = prev

    with torch.inference_mode():
        # --- Part A: LoRA A -> B -> A round-trip ---
        w_orig = base.diffusion_model.ca.to_k.weight.detach().clone()
        uuid_a = uuid.uuid4()
        uuid_b = uuid.uuid4()

        patcher.patches_uuid = uuid_a
        patcher.patch_model(device_to=torch.device(DEVICE))
        to = lambda: {"_rtx3050_patch_uuid": base.diffusion_model._rtx3050_patch_uuid, "_rtx3050_num_ca": 1}
        out_a1 = base.diffusion_model.ca(x, ctx, transformer_options=to())
        assert torch.equal(out_a1, run_uncached(to()))

        base.diffusion_model.ca.to_k.weight.data.copy_(w_orig * 2.0)
        patcher.patches_uuid = uuid_b
        patcher.patch_model(device_to=torch.device(DEVICE))
        out_b = base.diffusion_model.ca(x, ctx, transformer_options=to())
        assert torch.equal(out_b, run_uncached(to())) and not torch.equal(out_a1, out_b)

        # Return to LoRA A!
        base.diffusion_model.ca.to_k.weight.data.copy_(w_orig)
        patcher.patches_uuid = uuid_a
        patcher.patch_model(device_to=torch.device(DEVICE))
        out_a2 = base.diffusion_model.ca(x, ctx, transformer_options=to())
        assert torch.equal(out_a2, out_a1), "LoRA A -> B -> A round-trip failed!"

        # --- Part B: Same-UUID ComfyUI patch_hooks() / unpatch_hooks() with .data.copy_() ---
        # Warm cache with base weights
        _ = base.diffusion_model.ca(x, ctx, transformer_options=to())
        assert hasattr(base.diffusion_model.ca, "_rtx3050_kv_cache")

        # Register a real ComfyUI weight hook that modifies diffusion_model.ca.to_k.weight under SAME patches_uuid
        hook = comfy.hooks.WeightHook(strength_model=1.0, strength_clip=0.0)
        hg = comfy.hooks.HookGroup()
        hg.add(hook)
        delta = torch.ones_like(w_orig) * 0.5
        patcher.add_hook_patches(hook, {"diffusion_model.ca.to_k.weight": ("diff", (delta,))}, strength_patch=1.0)
        same_uuid_before = patcher.patches_uuid

        patcher.patch_hooks(hg)
        assert patcher.patches_uuid == same_uuid_before  # proves UUID did NOT change
        assert not hasattr(base.diffusion_model.ca, "_rtx3050_kv_cache"), "patch_hooks did not clear cache!"
        out_hooked = base.diffusion_model.ca(x, ctx, transformer_options=to())
        ref_hooked = run_uncached(to())
        assert torch.equal(out_hooked, ref_hooked), "Stale cache after same-UUID patch_hooks!"
        assert not torch.equal(out_hooked, out_a2), "Hook weight change had no effect!"

        # Restore via unpatch_hooks under SAME patches_uuid
        patcher.unpatch_hooks()
        assert not hasattr(base.diffusion_model.ca, "_rtx3050_kv_cache"), "unpatch_hooks did not clear cache!"
        out_restored = base.diffusion_model.ca(x, ctx, transformer_options=to())
        assert torch.equal(out_restored, out_a2), "Stale cache after same-UUID unpatch_hooks!"

        # --- Part C: Opaque dynamic weight_function bypass ---
        strength = [1.0]
        base.diffusion_model.ca.to_k.weight_function = [lambda w, *a, **kw: w * strength[0]]
        o1 = base.diffusion_model.ca(x, ctx, transformer_options=to())
        strength[0] = 3.0
        o2 = base.diffusion_model.ca(x, ctx, transformer_options=to())
        assert not torch.equal(o1, o2), "Opaque weight_function erroneously cached!"
        base.diffusion_model.ca.to_k.weight_function = []

        # --- Part D: partially_unload & unpatch_model cleanup ---
        _ = base.diffusion_model.ca(x, ctx, transformer_options=to())
        assert hasattr(base.diffusion_model.ca, "_rtx3050_kv_cache")
        patcher.partially_unload(torch.device("cpu"), memory_to_free=1024)
        assert not hasattr(base.diffusion_model.ca, "_rtx3050_kv_cache"), "partially_unload leaked cache!"

        _ = base.diffusion_model.ca(x, ctx, transformer_options=to())
        patcher.unpatch_model(device_to=torch.device("cpu"), unpatch_weights=True)
        assert not hasattr(base.diffusion_model.ca, "_rtx3050_kv_cache"), "unpatch_model leaked cache!"

        # --- Part E: Byte-budget eviction when n_ca makes budget tight ---
        # Each ctx + k + v ~ 3 * (1*8*64*2) = 3072 bytes; set _rtx3050_num_ca so budget fits 1 entry, not 2
        patcher.patch_model(device_to=torch.device(DEVICE))
        ctx2 = torch.randn(1, 8, 64, device=DEVICE, dtype=torch.float16)
        tight_to = {"_rtx3050_patch_uuid": base.diffusion_model._rtx3050_patch_uuid, "_rtx3050_num_ca": 40000}
        _ = base.diffusion_model.ca(x, ctx, transformer_options=tight_to)
        _ = base.diffusion_model.ca(x, ctx2, transformer_options=tight_to)
        assert len(base.diffusion_model.ca._rtx3050_kv_cache) == 1, "Byte budget failed to evict older entry!"
    print("[PASS] 5. LoRA A->B->A, same-UUID patch_hooks/unpatch_hooks, opaque hook, partial unload, and byte budget verified")


def test_6_krea2_override_outpatch_and_pe_hit():
    model = _init_finite(km.SingleStreamDiT(
        patch=2, channels=4, features=128, heads=4, kvheads=2, layers=1,
        multiplier=2, tdim=64, txtlayers=2, txtdim=64, txtheads=2, txtkvheads=2,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())

    # Odd spatial size (7x9) + multiple refs of DIFFERENT shapes to stress PE cache keys & padding
    x_odd = torch.randn(1, 4, 7, 9, device=DEVICE, dtype=DTYPE)
    ts = torch.tensor([0.5], device=DEVICE, dtype=torch.float32)
    ctx = torch.randn(1, 6, 2 * 64, device=DEVICE, dtype=DTYPE)
    ref_a = [torch.randn(1, 4, 6, 8, device=DEVICE, dtype=DTYPE), torch.randn(1, 4, 4, 4, device=DEVICE, dtype=DTYPE)]
    ref_b = [torch.randn(1, 4, 8, 6, device=DEVICE, dtype=DTYPE), torch.randn(1, 4, 4, 4, device=DEVICE, dtype=DTYPE)]

    with torch.inference_mode():
        # Compare PE-cache-ON (miss + hit) directly against PE-cache-OFF baseline!
        config.KREA2_CACHE_PE = False
        ref_out_a = model(x_odd, ts, ctx, ref_latents=ref_a, ref_latents_method="index")
        ref_out_b = model(x_odd, ts, ctx, ref_latents=ref_b, ref_latents_method="index")
        config.KREA2_CACHE_PE = True

        out_a1 = model(x_odd, ts, ctx, ref_latents=ref_a, ref_latents_method="index")  # PE miss
        out_a2 = model(x_odd, ts, ctx, ref_latents=ref_a, ref_latents_method="index")  # PE hit (skips img_ids)
        out_b1 = model(x_odd, ts, ctx, ref_latents=ref_b, ref_latents_method="index")  # different ref shape -> distinct key!
        assert torch.equal(out_a1, ref_out_a) and torch.equal(out_a2, ref_out_a), "Krea2 PE hit diverged from uncached!"
        assert torch.equal(out_b1, ref_out_b), "Krea2 PE key collision across ref shapes!"
        assert len(model._rtx3050_pe_cache) == 2

        # optimized_attention_override bypass + GQA repeat_interleave fallback
        override_calls = []
        def my_override(orig_fn, *args, **kwargs):
            override_calls.append(kwargs.get("enable_gqa", False))
            return orig_fn(*args, **kwargs)
        _ = model(x_odd, ts, ctx, transformer_options={"optimized_attention_override": my_override})
        assert len(override_calls) == 5, f"Text cache skipped attention override! calls={len(override_calls)}"
        assert override_calls[-1] is False, "enable_gqa was True under optimized_attention_override!"

        # attn1_output_patch non-mutation
        saved = []
        def my_out_patch(out, extra):
            t = out.clone()
            saved.append((t, t.clone()))
            return t
        _ = model(x_odd, ts, ctx, transformer_options={"patches": {"attn1_output_patch": [my_out_patch]}})
        assert torch.equal(saved[0][0], saved[0][1]), "attn1_output_patch tensor mutated in-place!"

    # Also verify autograd gradient reaches qnorm.scale and knorm.scale when torch.enable_grad() is active!
    # Use differentiable SDPA override here because upstream comfy_kitchen.int8_attention is inference-only.
    attn = model.blocks[0].attn
    attn.qknorm.qnorm.scale.requires_grad_(True)
    attn.qknorm.knorm.scale.requires_grad_(True)
    attn.zero_grad(set_to_none=True)
    x_g = torch.randn(1, 16, 128, device=DEVICE, dtype=DTYPE, requires_grad=True)
    pos_g = torch.zeros(1, 16, 3, device=DEVICE, dtype=torch.float32)
    freqs_g = model.pe_embedder(pos_g)
    sdpa_override = {"optimized_attention_override": lambda fn, *a, **kw: attn_mod.attention_pytorch(*a, **kw)}
    with torch.enable_grad():
        out_g = attn(x_g, freqs=freqs_g, transformer_options=sdpa_override)
        out_g.float().sum().backward()
    assert attn.qknorm.qnorm.scale.grad is not None and attn.qknorm.qnorm.scale.grad.abs().sum().item() > 0
    assert attn.qknorm.knorm.scale.grad is not None and attn.qknorm.knorm.scale.grad.abs().sum().item() > 0
    print("[PASS] 6. Krea2 override, GQA fallback, attn1_output_patch, PE cache, and qknorm scale autograd verified")


def test_7_moss_override_bypass():
    te = _init_finite(mm_moss.TextEmbedder(
        text_dim=64, dim=128, ffn_dim=128, num_heads=4,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())
    x = torch.randn(1, 6, 64, device=DEVICE, dtype=DTYPE)
    pe = torch.randn(1, 6, 1, 16, 2, 2, device=DEVICE, dtype=torch.float32)

    with torch.inference_mode():
        _ = te(x, pe, transformer_options={})
        assert len(te._rtx3050_te_cache) == 1
        calls = []
        _ = te(x, pe, transformer_options={"optimized_attention_override": lambda fn, *a, **kw: (calls.append(1), fn(*a, **kw))[1]})
        assert len(calls) == 2, f"MOSS TextEmbedder cache skipped override! calls={len(calls)}"
    print("[PASS] 7. MOSS-Image TextEmbedder bypasses cache under optimized_attention_override")


def test_8_sdxl_scoped_flags_and_exception_recovery():
    unet = _init_finite(oai_mod.UNetModel(
        image_size=16, in_channels=4, model_channels=32, out_channels=4,
        num_res_blocks=1, channel_mult=(1, 2),
        num_heads=2, use_spatial_transformer=True,
        transformer_depth=[0, 1], transformer_depth_output=[0, 0, 1, 1], transformer_depth_middle=1,
        context_dim=32, legacy=False, dtype=torch.float16,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=torch.float16).eval())

    x = torch.randn(1, 4, 16, 16, device=DEVICE, dtype=torch.float16)
    t = torch.tensor([10], device=DEVICE)
    ctx = torch.randn(1, 8, 32, device=DEVICE, dtype=torch.float16)

    # Case A: both initially False -> restored to False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    with torch.inference_mode():
        _ = unet(x, timesteps=t, context=ctx)
    assert torch.backends.cudnn.benchmark is False
    assert torch.backends.cuda.matmul.allow_fp16_accumulation is False

    # Case B: both initially True -> stay True
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    with torch.inference_mode():
        _ = unet(x, timesteps=t, context=ctx)
    assert torch.backends.cudnn.benchmark is True
    assert torch.backends.cuda.matmul.allow_fp16_accumulation is True

    # Case C: exception on BOTH setting AND restoring 2nd setter still restores 1st setter (cudnn.benchmark)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    orig_matmul_cls = type(torch.backends.cuda.matmul)
    orig_setattr = orig_matmul_cls.__setattr__

    def failing_setattr(self, name, val):
        if name == "allow_fp16_accumulation":
            raise RuntimeError("simulated setter failure on any write")
        return orig_setattr(self, name, val)

    try:
        orig_matmul_cls.__setattr__ = failing_setattr
        raised = False
        try:
            with torch.inference_mode():
                _ = unet(x, timesteps=t, context=ctx)
        except RuntimeError:
            raised = True
        assert raised, "Expected simulated setter failure"
        assert torch.backends.cudnn.benchmark is False, "cudnn.benchmark leaked on 2nd setter exception!"
    finally:
        orig_matmul_cls.__setattr__ = orig_setattr

    # Case D: 2nd setter succeeds on True, fails when restoring False -> cudnn.benchmark STILL restored!
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    def failing_restore(self, name, val):
        if name == "allow_fp16_accumulation" and not val:
            raise RuntimeError("simulated restore failure")
        return orig_setattr(self, name, val)

    try:
        orig_matmul_cls.__setattr__ = failing_restore
        raised = False
        try:
            with torch.inference_mode():
                _ = unet(x, timesteps=t, context=ctx)
        except RuntimeError:
            raised = True
        assert raised, "Expected simulated restore failure"
        assert torch.backends.cudnn.benchmark is False, "cudnn.benchmark leaked when restoring fp16_acc failed!"
    finally:
        orig_matmul_cls.__setattr__ = orig_setattr
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    print("[PASS] 8. SDXL scoped flags (False, already-True, setter & restore exception recovery) verified")


def test_9_storage_nested_nfs_mount():
    fake_mountinfo = (
        "26 1 0:25 /root / rw,relatime shared:1 - btrfs /dev/nvme1n1p2 rw,ssd\n"
        "52 26 0:42 / /mnt/nfs rw,relatime shared:2 - nfs4 192.168.1.10:/models rw\n"
        "53 26 0:43 / /home/user/fuse_models rw,relatime - fuse.sshfs remote:/m rw\n"
    )
    with patch("builtins.open", side_effect=lambda *a, **kw: io.StringIO(fake_mountinfo)):
        assert storage_patch._resolve_mount_source("/home/user/models/a.safetensors") == "/dev/nvme1n1p2"
        assert storage_patch._resolve_mount_source("/mnt/nfs/a.safetensors") is None
        assert storage_patch._resolve_mount_source("/home/user/fuse_models/a.safetensors") is None
    print("[PASS] 9. storage_patch longest-mount-first prevents nested NFS/FUSE false NVMe match")


def test_10_regional_compile_branch_isolation_and_prior_patch():
    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = 1.0
        def forward(self, x):
            return x * self.scale

    class TinyDM(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([TinyBlock()])

    class TinyBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = TinyDM()

    base = TinyBase()
    m_orig = mp.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

    # Branch A has a pre-existing `.forward` object_patch (adds +10.0)
    m_branch_a = m_orig.clone()
    orig_fwd = base.diffusion_model.blocks[0].forward
    m_branch_a.add_object_patch("diffusion_model.blocks.0.forward", lambda x: orig_fwd(x) + 10.0)

    # Branch C replaces the ENTIRE parent block object (`diffusion_model.blocks.0`) with scale=5.0!
    m_branch_c = m_orig.clone()
    replaced_block = TinyBlock()
    replaced_block.scale = 5.0
    m_branch_c.add_object_patch("diffusion_model.blocks.0", replaced_block)

    # Apply RegionalCompile (mocking torch.compile as an identity wrapper so we verify actual dispatch)
    node = nodes.RTX3050RegionalCompile()
    x = torch.ones(4)
    with patch("torch.compile", side_effect=lambda fn, **kw: (lambda x, _f=fn, _kw=kw: _f(x))):
        (m_comp_a,) = node.apply(m_branch_a, mode="default", dynamic=True)
        # Patch branch A ONTO the shared model FIRST, then compile branch B while A is active!
        m_comp_a.patch_model()
        out_a = base.diffusion_model.blocks[0].forward(x)
        (m_comp_b,) = node.apply(m_orig, mode="default", dynamic=True)
        (m_comp_c,) = node.apply(m_branch_c, mode="default", dynamic=True)
        m_comp_a.unpatch_model()

    m_comp_b.patch_model()
    out_b = base.diffusion_model.blocks[0].forward(x)
    m_comp_b.unpatch_model()

    m_comp_c.patch_model()
    out_c = base.diffusion_model.blocks[0].forward(x)
    m_comp_c.unpatch_model()

    out_orig = base.diffusion_model.blocks[0].forward(x)

    assert torch.allclose(out_a, torch.full((4,), 11.0)), f"Prior .forward patch lost in branch A: {out_a}"
    assert torch.allclose(out_b, torch.ones(4)), f"Branch B captured active Branch A patch!: {out_b}"
    assert torch.allclose(out_c, torch.full((4,), 5.0)), f"Replaced parent block weights lost in branch C: {out_c}"
    assert torch.allclose(out_orig, torch.ones(4))
    print("[PASS] 10. RTX3050RegionalCompile preserves .forward & parent block patches even when another branch is active")


def test_11_triton_jit_failure_fallback():
    x = torch.randn(4, 64, device=DEVICE, dtype=torch.float16)
    g = torch.randn(4, 64, device=DEVICE, dtype=torch.float16)
    ref_silu = torch.nn.functional.silu(x.clone()) * g
    ref_geglu = x[:, :32] * torch.nn.functional.gelu(x[:, 32:])

    class _FailingKernel:
        def __getitem__(self, grid):
            raise RuntimeError("simulated JIT error")

    orig_disabled = set(triton_kernels._DISABLED_KERNELS)
    try:
        with patch.object(triton_kernels, "_silu_mul_inplace_kernel", _FailingKernel()):
            out_silu = triton_kernels.fused_silu_mul_inplace(x.clone(), g, use_triton=True)
        assert "fused_silu_mul_inplace" in triton_kernels._DISABLED_KERNELS, "Failing Triton kernel should auto-disable"
        assert triton_kernels._is_kernel_enabled("fused_geglu_packed"), "Unrelated Triton kernels must remain enabled!"
        out_geglu = triton_kernels.fused_geglu_packed(x, use_triton=True)
        assert torch.allclose(out_silu, ref_silu, atol=1e-3)
        assert torch.allclose(out_geglu, ref_geglu, atol=1e-3)
    finally:
        triton_kernels._DISABLED_KERNELS.clear()
        triton_kernels._DISABLED_KERNELS.update(orig_disabled)
    print("[PASS] 11. Triton runtime JIT failure falls back per-kernel cleanly to PyTorch with numerical parity")


def test_12_krea2_hooks_instance_patch_nonmutation_and_grad():
    model = _init_finite(km.SingleStreamDiT(
        patch=2, channels=4, features=128, heads=4, kvheads=2, layers=1,
        multiplier=2, tdim=64, txtlayers=2, txtdim=64, txtheads=2, txtkvheads=2,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())
    blk = model.blocks[0]

    x = torch.randn(1, 22, 128, device=DEVICE, dtype=DTYPE)
    vec = torch.randn(1, 1, 6 * 128, device=DEVICE, dtype=DTYPE)
    pos = torch.zeros(1, 22, 3, device=DEVICE, dtype=torch.float32)
    freqs = model.pe_embedder(pos)

    with torch.inference_mode():
        # 1. Verify caller input tensor is NEVER mutated in-place (both fused and non-fused)
        for fuse_flag in (True, False):
            prev_fuse = config.KREA2_FUSE_RESIDUAL
            config.KREA2_FUSE_RESIDUAL = fuse_flag
            try:
                x_in = x.clone()
                x_orig = x_in.clone()
                _ = blk(x_in, vec, freqs, transformer_options={"_rtx3050_uniform_t": True})
                assert torch.equal(x_in, x_orig), f"Krea2 block mutated caller x (fuse={fuse_flag})!"
            finally:
                config.KREA2_FUSE_RESIDUAL = prev_fuse

        # 2. Verify optimized_attention_override returned buffer is NEVER mutated in-place
        kept_bufs = []
        def keeping_override(orig_fn, *a, **kw):
            buf = orig_fn(*a, **kw).clone()
            kept_bufs.append((buf, buf.clone()))
            return buf
        _ = blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True, "optimized_attention_override": keeping_override})
        assert len(kept_bufs) == 1 and torch.equal(kept_bufs[0][0], kept_bufs[0][1]), "optimized_attention_override return tensor mutated in-place!"

        base_out = blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True})

        # 3. Test EVERY instance `.forward` patch & hook INDIVIDUALLY (never masking each other!)
        for label, mod, call_fn in (
            ("attn.forward", blk.attn, lambda: blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True})),
            ("prenorm.forward", blk.prenorm, lambda: blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True})),
            ("postnorm.forward", blk.postnorm, lambda: blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True})),
            ("qknorm.forward", blk.attn.qknorm, lambda: blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True})),
        ):
            calls = []
            orig_bound = mod.forward
            if label == "qknorm.forward":
                mod.forward = lambda q, k, _ob=orig_bound, _c=calls: (_c.append(1), tuple(t * 1.5 for t in _ob(q, k)))[1]
            else:
                mod.forward = lambda *a, _ob=orig_bound, _c=calls, **kw: (_c.append(1), _ob(*a, **kw) * 1.5)[1]
            patched = call_fn()
            del mod.__dict__["forward"]
            assert len(calls) == 1 and not torch.equal(base_out, patched), f"Krea2 {label} instance patch skipped!"

        # Individual MLP hook ALONE (prenorm & attn untouched -> tests MLP branch independently!)
        mlp_seen = []
        h_m = blk.mlp.register_forward_hook(lambda m, i, o: (mlp_seen.append(1), o * 1.25)[1])
        mlp_hooked = blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True})
        h_m.remove()
        assert len(mlp_seen) == 1 and not torch.equal(base_out, mlp_hooked), "Krea2 standalone MLP hook skipped!"

        # LastLayer.norm.forward instance patch ALONE
        t_last = torch.randn(1, 1, 128, device=DEVICE, dtype=DTYPE)
        base_last = model.last(x.clone(), t_last)
        last_calls = []
        orig_last_norm = model.last.norm.forward
        model.last.norm.forward = lambda v: (last_calls.append(1), orig_last_norm(v) * 1.5)[1]
        patched_last = model.last(x.clone(), t_last)
        del model.last.norm.__dict__["forward"]
        assert len(last_calls) == 1 and not torch.equal(base_last, patched_last), "Krea2 LastLayer.norm.forward patch skipped!"

        # 4. Warm text cache FIRST, then test BOTH child hook AND post-warmup txtmlp.forward instance patch!
        x_img = torch.randn(1, 4, 8, 8, device=DEVICE, dtype=DTYPE)
        ts = torch.tensor([0.5], device=DEVICE, dtype=torch.float32)
        ctx = torch.randn(1, 6, 2 * 64, device=DEVICE, dtype=DTYPE)
        out_warm = model(x_img, ts, ctx)
        assert len(model._rtx3050_txt_cache) == 1

        txt_hook_calls = []
        h_txt = model.txtmlp.register_forward_hook(lambda m, i, o: (txt_hook_calls.append(1), o * 2.0)[1])
        out_txt_hooked = model(x_img, ts, ctx)
        h_txt.remove()
        assert len(txt_hook_calls) == 1 and not torch.equal(out_warm, out_txt_hooked), "Krea2 text cache skipped child hook!"

        # Post-warmup txtmlp.forward instance patch (cache is STILL warm!)
        txt_inst_calls = []
        orig_txtmlp_fwd = model.txtmlp.forward
        model.txtmlp.forward = lambda v: (txt_inst_calls.append(1), orig_txtmlp_fwd(v) * 2.5)[1]
        out_txt_inst = model(x_img, ts, ctx)
        del model.txtmlp.__dict__["forward"]
        assert len(txt_inst_calls) == 1 and not torch.equal(out_warm, out_txt_inst), "Krea2 text cache returned stale result after txtmlp.forward patch!"

        # Post-warmup parameterless child module swap (GELU -> SiLU on txtmlp[2]!)
        orig_act_mod = model.txtmlp[2]
        model.txtmlp[2] = nn.SiLU()
        out_txt_swap = model(x_img, ts, ctx)
        model.txtmlp[2] = orig_act_mod
        assert not torch.equal(out_warm, out_txt_swap), "Krea2 text cache returned stale result after parameterless child swap!"

        # Custom preferred_attention.function must receive expanded K/V heads (matching Q heads, NOT raw GQA kvheads!)
        # AND must NOT receive an unexpected `enable_gqa` keyword argument (strict upstream signature without **kw!)
        pref_shapes = []
        class _GqaCheckPref(nn.Module):
            def __init__(self):
                super().__init__()
                self.function = self._fn
            def _fn(self, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, transformer_options={}, _inside_attn_wrapper=False):
                qt = q.tensor if hasattr(q, "tensor") else q
                kt = k.tensor if hasattr(k, "tensor") else k
                vt = v.tensor if hasattr(v, "tensor") else v
                pref_shapes.append((qt.shape[1], kt.shape[1], vt.shape[1]))
                return attn_mod.attention_pytorch(q, k, v, heads, mask=mask, skip_reshape=skip_reshape, transformer_options=transformer_options)
        orig_ca = blk.attn.comfy_attention
        blk.attn.comfy_attention = _GqaCheckPref()
        _ = blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True})
        blk.attn.comfy_attention = orig_ca
        assert pref_shapes == [(4, 4, 4)], f"Krea2 preferred_attention.function got unexpanded GQA heads: {pref_shapes}"

        # Subclass overrides of km.Attention and km.SwiGLU must NOT be bypassed by block fusion!
        attn_sub_calls = []
        class _SubKreaAttn(km.Attention):
            def forward(self, *a, **kw):
                attn_sub_calls.append(1)
                return super().forward(*a, **kw) * 0.5
        orig_kattn = blk.attn
        sub_kattn = _SubKreaAttn(128, 4, kvheads=2, operations=comfy.ops.disable_weight_init).to(device=DEVICE, dtype=DTYPE).eval()
        sub_kattn.load_state_dict(orig_kattn.state_dict())
        blk.attn = sub_kattn
        out_sub_attn = blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True})
        blk.attn = orig_kattn
        assert len(attn_sub_calls) == 1 and not torch.equal(base_out, out_sub_attn), "Krea2 bypassed Attention subclass forward!"

        mlp_sub_calls = []
        class _SubKreaMLP(km.SwiGLU):
            def forward(self, xin):
                mlp_sub_calls.append(1)
                return super().forward(xin) * 0.5
        orig_kmlp = blk.mlp
        sub_kmlp = _SubKreaMLP(128, 2, operations=comfy.ops.disable_weight_init).to(device=DEVICE, dtype=DTYPE).eval()
        sub_kmlp.load_state_dict(orig_kmlp.state_dict())
        blk.mlp = sub_kmlp
        out_sub_mlp = blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True})
        blk.mlp = orig_kmlp
        assert len(mlp_sub_calls) == 1 and not torch.equal(base_out, out_sub_mlp), "Krea2 bypassed SwiGLU subclass forward!"

        # Subclass override of inner `qknorm.qnorm` (RMSNorm) must NOT be bypassed by fused ck.rms_rope_!
        qnorm_sub_calls = []
        class _SubKreaRMS(km.RMSNorm):
            def forward(self, xin):
                qnorm_sub_calls.append(1)
                return super().forward(xin) * 1.5
        orig_qn = blk.attn.qknorm.qnorm
        sub_qn = _SubKreaRMS(orig_qn.scale.shape[0], eps=orig_qn.eps).to(device=DEVICE, dtype=DTYPE).eval()
        sub_qn.load_state_dict(orig_qn.state_dict())
        blk.attn.qknorm.qnorm = sub_qn
        out_sub_qn = blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True})
        blk.attn.qknorm.qnorm = orig_qn
        assert len(qnorm_sub_calls) == 1 and not torch.equal(base_out, out_sub_qn), "Krea2 bypassed inner qknorm.qnorm subclass!"

        # Block forward_pre_hook modifying row-1 of `vec` on B=2 identical timesteps must NOT collapse row-1 gate!
        x_b2 = torch.randn(2, 22, 128, device=DEVICE, dtype=DTYPE)
        vec_b2 = torch.randn(1, 1, 6 * 128, device=DEVICE, dtype=DTYPE).expand(2, 1, 6 * 128).contiguous()
        freqs_b2 = model.pe_embedder(torch.zeros(2, 22, 3, device=DEVICE, dtype=torch.float32))
        def pre_hook_diff_vec(m, args):
            bx, bvec, bfreqs = args[0], args[1].clone(), args[2]
            bvec[1] = bvec[1] * 3.0 + 1.0
            return (bx, bvec, bfreqs) + args[3:]
        h_pre_blk = blk.register_forward_pre_hook(pre_hook_diff_vec)
        out_pre_got = blk(x_b2.clone(), vec_b2, freqs_b2, transformer_options={"_rtx3050_uniform_t": True})
        prev_fuse = config.KREA2_FUSE_RESIDUAL
        config.KREA2_FUSE_RESIDUAL = False
        out_pre_ref = blk(x_b2.clone(), vec_b2, freqs_b2, transformer_options={"_rtx3050_uniform_t": False})
        config.KREA2_FUSE_RESIDUAL = prev_fuse
        h_pre_blk.remove()
        assert (out_pre_got[1] - out_pre_ref[1]).abs().max().item() < 0.05, "Krea2 block pre-hook row-1 vec collapsed!"

        # Modulation hook returning distinct per-row gates for B=2 identical timesteps must NOT be collapsed to row 0!
        x_b2 = torch.randn(2, 22, 128, device=DEVICE, dtype=DTYPE)
        vec_b2 = torch.randn(1, 1, 6 * 128, device=DEVICE, dtype=DTYPE).expand(2, 1, 6 * 128).contiguous()
        freqs_b2 = model.pe_embedder(torch.zeros(2, 22, 3, device=DEVICE, dtype=torch.float32))
        def diff_gate_mod_hook(m, inp, out):
            out = list(out)
            g = out[2].clone()
            g[1] = g[1] * 3.0 + 1.0
            out[2] = g
            return tuple(out)
        h_mod = blk.mod.register_forward_hook(diff_gate_mod_hook)
        out_mod_got = blk(x_b2.clone(), vec_b2, freqs_b2, transformer_options={"_rtx3050_uniform_t": True})
        prev_fuse = config.KREA2_FUSE_RESIDUAL
        config.KREA2_FUSE_RESIDUAL = False
        out_mod_ref = blk(x_b2.clone(), vec_b2, freqs_b2, transformer_options={"_rtx3050_uniform_t": False})
        config.KREA2_FUSE_RESIDUAL = prev_fuse
        h_mod.remove()
        assert (out_mod_got[1] - out_mod_ref[1]).abs().max().item() < 0.05, "Krea2 mod hook row-1 gate was collapsed to row 0!"

        # Post-warmup ComfyAttention.function set inside txtfusion must bypass stale text cache!
        txt_ca_calls = []
        txt_ca = next(m for m in model.txtfusion.modules() if isinstance(m, attn_mod.ComfyAttention))
        orig_txt_fn = txt_ca.function
        txt_ca.function = lambda q, k, v, heads, *a, **kw: (txt_ca_calls.append(1), attn_mod.attention_pytorch(q, k, v, heads, *a, **kw) * 2.0)[1]
        out_txt_ca = model(x_img, ts, ctx)
        txt_ca.function = orig_txt_fn
        assert len(txt_ca_calls) == 1 and not torch.equal(out_warm, out_txt_ca), "Krea2 text cache skipped ComfyAttention.function!"

        # PE cache invalidates when pe_embedder theta changes!
        old_pe = model._rtx3050_pe_cache.copy()
        orig_theta = model.pe_embedder.theta
        model.pe_embedder.theta = orig_theta * 2
        out_pe_theta = model(x_img, ts, ctx)
        model.pe_embedder.theta = orig_theta
        assert len(model._rtx3050_pe_cache) > len(old_pe) and not torch.equal(out_warm, out_pe_theta), "Krea2 PE cache missed theta change!"

        # Opt #1: Large (>8 MiB) 2-entry CFG inputs mirror keys to CPU RAM so BOTH cond & uncond stay cached without thrashing!
        from rtx3050_comfy_opt.rtx3050_opt import krea2_patch as kp_mod
        prev_thresh = kp_mod._TXT_GPU_KEY_LIMIT_BYTES
        kp_mod._TXT_GPU_KEY_LIMIT_BYTES = 1024  # force CPU-mirrored key path on tiny test ctx (1536 bytes > 1024)
        try:
            cache_utils.clear_model_caches(model)
            ctx_cond = torch.randn(1, 6, 2 * 64, device=DEVICE, dtype=DTYPE)
            ctx_uncond = torch.randn(1, 6, 2 * 64, device=DEVICE, dtype=DTYPE)
            o_c1 = model(x_img, ts, ctx_cond)
            o_u1 = model(x_img, ts, ctx_uncond)
            assert len(model._rtx3050_txt_cache) == 2
            # Verify both keys live on CPU (0 GPU key VRAM!) while outputs stay on GPU
            for entry in model._rtx3050_txt_cache.values():
                assert not entry[0].is_cuda and entry[1].is_cuda
            c_ref, u_ref = [e[1] for e in model._rtx3050_txt_cache.values()]
            o_c2 = model(x_img, ts, ctx_cond)
            o_u2 = model(x_img, ts, ctx_uncond)
            assert torch.equal(o_c1, o_c2) and torch.equal(o_u1, o_u2)
            assert {id(e[1]) for e in model._rtx3050_txt_cache.values()} == {id(c_ref), id(u_ref)}
        finally:
            kp_mod._TXT_GPU_KEY_LIMIT_BYTES = prev_thresh

        # 5. Custom `self.process_img` instance patch honored (not bypassed by _patchify_img_only / PE cache)
        pi_calls = []
        orig_pi = model.process_img
        def custom_pi(xin, index=0):
            pi_calls.append(index)
            img_t, ids_t, h_t, w_t = orig_pi(xin, index=index)
            return img_t * 1.5, ids_t + 3.0, h_t, w_t
        model.process_img = custom_pi
        out_pi = model(x_img, ts, ctx)
        del model.__dict__["process_img"]
        assert len(pi_calls) == 1 and not torch.equal(out_warm, out_pi), "Krea2 skipped custom self.process_img()!"

    # 6. Verify full block autograd under torch.enable_grad() (in_training=False)
    for p in blk.parameters():
        p.requires_grad_(True)
    blk.zero_grad(set_to_none=True)
    x_g = torch.randn(1, 16, 128, device=DEVICE, dtype=DTYPE, requires_grad=True)
    pos_g = torch.zeros(1, 16, 3, device=DEVICE, dtype=torch.float32)
    freqs_g = model.pe_embedder(pos_g)
    with torch.enable_grad():
        out_g = blk(x_g, vec, freqs_g)
        out_g.float().sum().backward()
    assert blk.prenorm.scale.grad is not None and blk.prenorm.scale.grad.abs().sum().item() > 0
    assert blk.mlp.down.weight.grad is not None and blk.mlp.down.weight.grad.abs().sum().item() > 0
    print("[PASS] 12. Krea2 override non-mutation, isolated hooks/patches, post-warmup txtmlp patch, process_img & autograd verified")


def test_13_moss_child_hooks_block_patch_and_grad():
    te = _init_finite(mm_moss.TextEmbedder(
        text_dim=64, dim=128, ffn_dim=128, num_heads=4,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())
    x = torch.randn(1, 6, 64, device=DEVICE, dtype=DTYPE)
    pe = torch.randn(1, 6, 1, 16, 2, 2, device=DEVICE, dtype=torch.float32)

    with torch.inference_mode():
        # Warm cache first, then test BOTH child hook AND post-warmup te.proj.forward instance patch!
        out_warm = te(x, pe, transformer_options={})
        assert len(te._rtx3050_te_cache) == 1

        proj_calls = []
        h_proj = te.proj.register_forward_hook(lambda m, i, o: (proj_calls.append(1), o * 2.0)[1])
        out_hooked = te(x, pe, transformer_options={})
        h_proj.remove()
        assert len(proj_calls) == 1 and not torch.equal(out_warm, out_hooked), "MOSS TextEmbedder cache skipped child proj hook!"

        proj_inst_calls = []
        orig_proj_fwd = te.proj.forward
        te.proj.forward = lambda v: (proj_inst_calls.append(1), orig_proj_fwd(v) * 2.5)[1]
        out_inst = te(x, pe, transformer_options={})
        del te.proj.__dict__["forward"]
        assert len(proj_inst_calls) == 1 and not torch.equal(out_warm, out_inst), "MOSS TextEmbedder returned stale cache after proj.forward patch!"

        # Post-warmup ComfyAttention.function set inside TextEmbedder block must bypass stale cache!
        te_ca = next(m for m in te.modules() if isinstance(m, attn_mod.ComfyAttention))
        te_ca_calls = []
        orig_te_fn = te_ca.function
        te_ca.function = lambda q, k, v, heads, *a, **kw: (te_ca_calls.append(1), attn_mod.attention_pytorch(q, k, v, heads, *a, **kw) * 2.0)[1]
        out_te_ca = te(x, pe, transformer_options={})
        te_ca.function = orig_te_fn
        assert len(te_ca_calls) == 1 and not torch.equal(out_warm, out_te_ca), "MOSS TextEmbedder skipped ComfyAttention.function!"

    # Verify Block.proj["o"] forward hook AND instance `.forward` patch independently!
    blk = _init_finite(mm_moss.Block(
        dim=128, ffn_dim=128, num_heads=4, fused_qkv=True,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())
    xb = torch.randn(1, 16, 128, device=DEVICE, dtype=DTYPE)
    mod = [torch.randn(1, 1, 128, device=DEVICE, dtype=DTYPE) for _ in range(6)]
    pe_b = torch.randn(1, 16, 1, 16, 2, 2, device=DEVICE, dtype=torch.float32)
    with torch.inference_mode():
        base_b = blk(xb.clone(), mod, pe_b)
        o_calls = []
        h_o = blk.proj["o"].register_forward_hook(lambda m, i, o: (o_calls.append(1), o * 2.0)[1])
        hooked_b = blk(xb.clone(), mod, pe_b)
        h_o.remove()
        assert len(o_calls) == 1 and not torch.equal(base_b, hooked_b), "MOSS Block.proj['o'] hook skipped!"

        o_inst_calls = []
        orig_o_fwd = blk.proj["o"].forward
        blk.proj["o"].forward = lambda v: (o_inst_calls.append(1), orig_o_fwd(v) * 2.5)[1]
        inst_b = blk(xb.clone(), mod, pe_b)
        del blk.proj["o"].__dict__["forward"]
        assert len(o_inst_calls) == 1 and not torch.equal(base_b, inst_b), "MOSS Block.proj['o'].forward patch skipped!"

    # Verify MOSSImage._forward accepts full positional signature (ref_latents, ref_latents_method, ref_kv, context_attention_bias)
    moss = _init_finite(mm_moss.MOSSImage(
        dim=128, ffn_dim=128, num_heads=4, num_layers=1,
        text_dim=64, latent_channels=16, fused_qkv=True,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())
    with torch.inference_mode():
        xm = torch.randn(1, 16, 4, 4, device=DEVICE, dtype=DTYPE)
        tm = torch.tensor([0.5], device=DEVICE, dtype=torch.float32)
        cm = torch.randn(1, 6, 64, device=DEVICE, dtype=DTYPE)
        out_pos = moss._forward(xm, tm, cm, {}, [], None, None, None)
        assert out_pos.shape == xm.shape

        # Opt #4: MOSS B=2 CFG same-t vs diff-t residual fusion parity AND block forward_pre_hook row-1 preservation!
        xm2 = torch.randn(2, 16, 4, 4, device=DEVICE, dtype=DTYPE)
        cm2 = torch.randn(2, 6, 64, device=DEVICE, dtype=DTYPE)
        for ts_b2 in (torch.tensor([0.5, 0.5], device=DEVICE), torch.tensor([0.2, 0.8], device=DEVICE)):
            out_b2_fused = moss(xm2, ts_b2, cm2)
            prev_mf = config.MOSS_FUSE_ATTN_RESIDUAL
            config.MOSS_FUSE_ATTN_RESIDUAL = False
            out_b2_ref = moss(xm2, ts_b2, cm2)
            config.MOSS_FUSE_ATTN_RESIDUAL = prev_mf
            assert (out_b2_fused - out_b2_ref).abs().max().item() < 0.05, "MOSS B=2 residual fusion mismatch!"

        # Block forward_pre_hook modifying row-1 of mod[2] on B=2 identical timesteps must NOT be collapsed to row 0!
        def moss_pre_hook(m, args):
            bx, bmod = args[0], list(args[1])
            g2 = bmod[2].clone()
            g2[1] = g2[1] * 3.0 + 1.0
            bmod[2] = g2
            return (bx, bmod) + args[2:]
        h_mpre = moss.layers[0].register_forward_pre_hook(moss_pre_hook)
        ts_same = torch.tensor([0.5, 0.5], device=DEVICE)
        out_mpre_got = moss(xm2, ts_same, cm2)
        prev_mf = config.MOSS_FUSE_ATTN_RESIDUAL
        config.MOSS_FUSE_ATTN_RESIDUAL = False
        out_mpre_ref = moss(xm2, ts_same, cm2)
        config.MOSS_FUSE_ATTN_RESIDUAL = prev_mf
        h_mpre.remove()
        assert (out_mpre_got[1] - out_mpre_ref[1]).abs().max().item() < 0.05, "MOSS block pre-hook row-1 mod[2] collapsed!"

        # Review Medium #2: MOSS RoPE cache key reflects rope_axes_dim changes
        r1 = moss.rope(4, 4, 6, DEVICE)
        moss.rope_axes_dim = [4, 12, 8, 8]
        r2 = moss.rope(4, 4, 6, DEVICE)
        moss.rope_axes_dim = [8, 8, 8, 8]
        assert not torch.equal(r1, r2), "MOSS RoPE cache missed rope_axes_dim change!"

    # Verify situ & situ_eager autograd under torch.enable_grad() (in_training=False)
    h_g = torch.randn(2, 16, 64, device=DEVICE, dtype=DTYPE, requires_grad=True)
    g_g = torch.randn(2, 16, 64, device=DEVICE, dtype=DTYPE, requires_grad=True)
    p_g = torch.randn(2, 16, 128, device=DEVICE, dtype=DTYPE, requires_grad=True)
    with torch.enable_grad():
        mm_moss.situ(h_g, g_g).float().sum().backward()
        comfy.ops.INPUT_ACT_EAGER["situ"](p_g).float().sum().backward()
    assert h_g.grad is not None and g_g.grad is not None and p_g.grad is not None
    print("[PASS] 13. MOSS child hook & post-warmup proj.forward patch, Block.proj['o'] patch, positional _forward & situ autograd verified")


def test_14_sdxl_list_context_nca_count_and_grad():
    unet = _init_finite(oai_mod.UNetModel(
        image_size=16, in_channels=4, model_channels=32, out_channels=4,
        num_res_blocks=1, channel_mult=(1, 2),
        num_heads=2, use_spatial_transformer=True,
        transformer_depth=[0, 2], transformer_depth_output=[0, 0, 2, 2], transformer_depth_middle=2,
        context_dim=32, legacy=False, dtype=torch.float16,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=torch.float16).eval())

    x = torch.randn(1, 4, 16, 16, device=DEVICE, dtype=torch.float16)
    t = torch.tensor([10], device=DEVICE)
    ctx_tensor = torch.randn(1, 8, 32, device=DEVICE, dtype=torch.float16)
    ctx_list = [torch.randn(1, 8, 32, device=DEVICE, dtype=torch.float16), torch.randn(1, 8, 32, device=DEVICE, dtype=torch.float16)]

    # 1. Verify list[Tensor] per-depth context runs cleanly without AttributeError
    with torch.inference_mode():
        out_list = unet(x, timesteps=t, context=ctx_list)
        assert out_list.shape == x.shape
        _ = unet(x, timesteps=t, context=ctx_tensor)

    # 2. Verify n_ca counts ONLY attn2 on standard blocks, AND counts both attn1+attn2 when disable_self_attn=True
    expected_attn2 = sum(
        1 for m in unet.modules()
        if isinstance(m, attn_mod.BasicTransformerBlock) and isinstance(getattr(m, "attn2", None), attn_mod.CrossAttention)
    )
    total_ca = sum(1 for m in unet.modules() if isinstance(m, attn_mod.CrossAttention))
    assert total_ca == 2 * expected_attn2 and expected_attn2 > 0
    assert unet._rtx3050_num_ca == expected_attn2, f"n_ca double-counted attn1: got {unet._rtx3050_num_ca}, expected {expected_attn2}"

    unet_dsa = _init_finite(oai_mod.UNetModel(
        image_size=16, in_channels=4, model_channels=32, out_channels=4,
        num_res_blocks=1, channel_mult=(1, 2),
        num_heads=2, use_spatial_transformer=True,
        transformer_depth=[0, 1], transformer_depth_output=[0, 0, 1, 1], transformer_depth_middle=1,
        context_dim=32, legacy=False, dtype=torch.float16, disable_self_attentions=[False, True],
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=torch.float16).eval())
    with torch.inference_mode():
        _ = unet_dsa(x, timesteps=t, context=ctx_tensor)
    expected_dsa = sum(
        (1 if isinstance(getattr(m, "attn2", None), attn_mod.CrossAttention) else 0)
        + (1 if getattr(m, "disable_self_attn", False) and isinstance(getattr(m, "attn1", None), attn_mod.CrossAttention) else 0)
        for m in unet_dsa.modules() if isinstance(m, attn_mod.BasicTransformerBlock)
    )
    assert unet_dsa._rtx3050_num_ca == expected_dsa and expected_dsa > 0

    # 3. Verify CUDA autocast transition does NOT mix FP16 cached K/V with FP32 Q!
    ca_fp32 = _init_finite(attn_mod.CrossAttention(32, context_dim=32, heads=2, dim_head=16, operations=comfy.ops.disable_weight_init).to(device=DEVICE, dtype=torch.float32).eval())
    x_f32 = torch.randn(1, 16, 32, device=DEVICE, dtype=torch.float32)
    c_f32 = torch.randn(1, 8, 32, device=DEVICE, dtype=torch.float32)
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.float16):
            out_ac = ca_fp32(x_f32, context=c_f32)
            assert out_ac.dtype == torch.float16
        # Now call outside autocast with exact same FP32 context tensor: must NOT crash or return FP16!
        out_no_ac = ca_fp32(x_f32, context=c_f32)
        assert out_no_ac.dtype == torch.float32

    # 4. Verify GEGLU & CrossAttention autograd under torch.enable_grad() (in_training=False)
    geglu = _init_finite(attn_mod.GEGLU(32, 64, operations=comfy.ops.disable_weight_init).to(device=DEVICE, dtype=torch.float16).eval())
    ca = _init_finite(attn_mod.CrossAttention(32, context_dim=32, heads=2, dim_head=16, operations=comfy.ops.disable_weight_init).to(device=DEVICE, dtype=torch.float16).eval())
    for p in list(geglu.parameters()) + list(ca.parameters()):
        p.requires_grad_(True)
    xg = torch.randn(1, 16, 32, device=DEVICE, dtype=torch.float16, requires_grad=True)
    cg = torch.randn(1, 8, 32, device=DEVICE, dtype=torch.float16, requires_grad=True)
    with torch.enable_grad():
        geglu(xg).float().sum().backward()
        ca(xg, context=cg).float().sum().backward()
    assert geglu.proj.weight.grad is not None and geglu.proj.weight.grad.abs().sum().item() > 0
    assert ca.to_k.weight.grad is not None and ca.to_k.weight.grad.abs().sum().item() > 0

    # 5. Review Medium #4: Concurrent threads overlapping inside UNetModel.forward do NOT clobber global flags!
    import threading
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    b_enter = threading.Barrier(2)
    b_exit_a = threading.Event()
    observed = {}
    thread_errs = []

    def _run_thread(tid):
        try:
            with torch.inference_mode():
                _ = unet(x, timesteps=t, context=ctx_tensor)
        except Exception as exc:
            thread_errs.append((tid, exc))
        finally:
            if tid == "A":
                b_exit_a.set()

    def _mid_hook(m, inp, out):
        name = threading.current_thread().name
        b_enter.wait(timeout=5.0)
        if name == "T_B":
            b_exit_a.wait(timeout=5.0)
            # Thread A has ALREADY exited UNetModel.forward; flags must STILL be True for Thread B!
            observed["cudnn_while_B"] = torch.backends.cudnn.benchmark
            observed["fp16_while_B"] = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
        return out

    h_mid = unet.middle_block[0].register_forward_hook(_mid_hook)
    ta = threading.Thread(target=_run_thread, args=("A",), name="T_A")
    tb = threading.Thread(target=_run_thread, args=("B",), name="T_B")
    ta.start(); tb.start()
    ta.join(timeout=15.0); tb.join(timeout=15.0)
    h_mid.remove()
    assert not thread_errs, f"Concurrent SDXL threads errored: {thread_errs}"
    assert observed.get("cudnn_while_B") is True and observed.get("fp16_while_B") is True, f"Thread A clobbered flags for Thread B: {observed}"
    assert torch.backends.cudnn.benchmark is False and torch.backends.cuda.matmul.allow_fp16_accumulation is False
    print(f"[PASS] 14. SDXL list context, n_ca ({unet._rtx3050_num_ca} std / {unet_dsa._rtx3050_num_ca} dsa), autocast, concurrent flags & autograd verified")


def test_15_anima_nonmutation_layernorm_hooks_and_preferred_attn():
    blk = _init_finite(p2.Block(
        x_dim=128, context_dim=128, num_heads=4, mlp_ratio=2.0,
        use_adaln_lora=False, operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())
    fin = _init_finite(p2.FinalLayer(
        hidden_size=128, spatial_patch_size=1, temporal_patch_size=1, out_channels=16,
        use_adaln_lora=False, operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())

    x = torch.randn(1, 1, 4, 4, 128, device=DEVICE, dtype=DTYPE)
    emb = torch.randn(1, 1, 128, device=DEVICE, dtype=DTYPE)
    ctx = torch.randn(1, 8, 128, device=DEVICE, dtype=DTYPE)

    with torch.inference_mode():
        # 1. Verify caller input x is NEVER mutated on fused, non-fused, or non-Identity dropout branches
        for fuse_flag, drop_p in ((True, 0.0), (False, 0.0), (True, 0.1)):
            prev_fuse = config.ANIMA_FUSE_RESIDUAL
            config.ANIMA_FUSE_RESIDUAL = fuse_flag
            blk.self_attn.output_dropout = nn.Identity() if drop_p == 0.0 else nn.Dropout(drop_p).eval()
            try:
                x_in = x.clone()
                x_orig = x_in.clone()
                _ = blk(x_in, emb, ctx, transformer_options={"_rtx3050_uniform_t": True})
                assert torch.equal(x_in, x_orig), f"Anima block mutated caller x (fuse={fuse_flag}, drop={drop_p})!"
            finally:
                config.ANIMA_FUSE_RESIDUAL = prev_fuse
        blk.self_attn.output_dropout = nn.Identity()

        # 2. Verify LayerNorm hooks & instance patches, custom mlp.activation, and compute_attention patch INDIVIDUALLY
        base_out = blk(x.clone(), emb, ctx, transformer_options={"_rtx3050_uniform_t": True})

        # Custom mlp.activation replacement (SiLU instead of GELU) must NOT silently run fixed gelu_tanh!
        orig_act = blk.mlp.activation
        blk.mlp.activation = nn.SiLU()
        silu_out = blk(x.clone(), emb, ctx, transformer_options={"_rtx3050_uniform_t": True})
        ref_silu = ORIG_P2_BLOCK(blk, x.clone(), emb, ctx)
        blk.mlp.activation = orig_act
        assert (silu_out - ref_silu).abs().max().item() < 0.05 and not torch.equal(base_out, silu_out), "Anima ignored replaced mlp.activation!"

        # Custom Attention.compute_attention instance patch must NOT be bypassed by fused residual path!
        ca_calls = []
        orig_ca_fn = blk.self_attn.compute_attention
        blk.self_attn.compute_attention = lambda *a, **kw: (ca_calls.append(1), orig_ca_fn(*a, **kw) * 1.5)[1]
        ca_patched_out = blk(x.clone(), emb, ctx, transformer_options={"_rtx3050_uniform_t": True})
        del blk.self_attn.__dict__["compute_attention"]
        assert len(ca_calls) == 1 and not torch.equal(base_out, ca_patched_out), "Anima skipped custom compute_attention!"

        # p2.Attention subclass overriding ONLY forward (inherits compute_attention) + duck-typed module without compute_attention!
        sub_calls = []
        class _ScaledAttn(p2.Attention):
            def forward(self, *a, **kw):
                sub_calls.append(1)
                return super().forward(*a, **kw) * 0.5
        orig_sa = blk.self_attn
        scaled_sa = _ScaledAttn(128, None, 4, 32, operations=comfy.ops.disable_weight_init).to(device=DEVICE, dtype=DTYPE).eval()
        scaled_sa.load_state_dict(orig_sa.state_dict())
        blk.self_attn = scaled_sa
        sub_out = blk(x.clone(), emb, ctx, transformer_options={"_rtx3050_uniform_t": True})
        ref_sub = ORIG_P2_BLOCK(blk, x.clone(), emb, ctx)
        assert len(sub_calls) == 2 and (sub_out - ref_sub).abs().max().item() < 0.05 and not torch.equal(base_out, sub_out)

        duck_calls = []
        class _DuckAttn(nn.Module):
            def forward(self, xin, context=None, rope_emb=None, transformer_options={}):
                duck_calls.append(1)
                return xin * 0.25
        blk.self_attn = _DuckAttn()
        duck_out = blk(x.clone(), emb, ctx, transformer_options={"_rtx3050_uniform_t": True})
        assert len(duck_calls) == 1 and duck_out.shape == x.shape
        blk.self_attn = orig_sa

        # LayerNorm hooks & instance patch
        ln_seen = {"sa": 0, "ca": 0, "mlp": 0, "fin": 0}
        h1 = blk.layer_norm_self_attn.register_forward_hook(lambda m, i, o: ln_seen.__setitem__("sa", ln_seen["sa"] + 1))
        h2 = blk.layer_norm_cross_attn.register_forward_hook(lambda m, i, o: ln_seen.__setitem__("ca", ln_seen["ca"] + 1))
        h3 = blk.layer_norm_mlp.register_forward_hook(lambda m, i, o: ln_seen.__setitem__("mlp", ln_seen["mlp"] + 1))
        h4 = fin.layer_norm.register_forward_hook(lambda m, i, o: ln_seen.__setitem__("fin", ln_seen["fin"] + 1))
        _ = blk(x.clone(), emb, ctx, transformer_options={"_rtx3050_uniform_t": True})
        _ = fin(x.clone(), emb)
        h1.remove(); h2.remove(); h3.remove(); h4.remove()
        assert all(v == 1 for v in ln_seen.values()), f"Anima LayerNorm hooks skipped: {ln_seen}"

        # 3. Verify checkpoint-specified preferred_attention.function is HONORED (not bypassed to SDPA!) on Anima & SDXL
        pref_calls = []

        class _FakePreferredAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.function = self._fn

            def _fn(self, q, k, v, heads, *args, **kwargs):
                pref_calls.append("custom_preferred")
                return attn_mod.attention_pytorch(q, k, v, heads, *args, **kwargs)

        fake_pref = _FakePreferredAttn()
        q_a = torch.randn(1, 16, 4, 32, device=DEVICE, dtype=DTYPE)
        k_a = torch.randn(1, 8, 4, 32, device=DEVICE, dtype=DTYPE)
        v_a = torch.randn(1, 8, 4, 32, device=DEVICE, dtype=DTYPE)
        _ = p2.torch_attention_op(q_a, k_a, v_a, preferred_attention=fake_pref)
        assert len(pref_calls) == 1, "Anima hybrid attention bypassed preferred_attention.function!"

        ca = _init_finite(attn_mod.CrossAttention(64, context_dim=64, heads=4, dim_head=16, operations=comfy.ops.disable_weight_init).to(device=DEVICE, dtype=torch.float16).eval())
        ca.comfy_attention = fake_pref
        _ = ca(torch.randn(1, 16, 64, device=DEVICE, dtype=torch.float16), context=torch.randn(1, 8, 64, device=DEVICE, dtype=torch.float16))
        assert len(pref_calls) == 2, "SDXL hybrid attention bypassed preferred_attention.function!"

        # 4. Review Medium #3: Anima adaln_modulation_self_attn hook returning distinct per-row gates for B=2
        xb2 = torch.randn(2, 1, 4, 4, 128, device=DEVICE, dtype=DTYPE)
        emb2 = torch.randn(1, 1, 128, device=DEVICE, dtype=DTYPE).expand(2, 1, 128).contiguous()
        ctx2 = torch.randn(2, 8, 128, device=DEVICE, dtype=DTYPE)
        def diff_sa_mod_hook(m, inp, out):
            o = out.clone()
            o[1, :, 256:] = o[1, :, 256:] * 3.0 + 1.0  # modify row-1 gate only
            return o
        h_sam = blk.adaln_modulation_self_attn.register_forward_hook(diff_sa_mod_hook)
        out_sam_got = blk(xb2.clone(), emb2, ctx2, transformer_options={"_rtx3050_uniform_t": True})
        out_sam_ref = ORIG_P2_BLOCK(blk, xb2.clone(), emb2, ctx2)
        h_sam.remove()
        assert (out_sam_got[1] - out_sam_ref[1]).abs().max().item() < 0.05, "Anima mod hook row-1 gate collapsed!"

        # Block forward_pre_hook modifying row-1 of emb_B_T_D on B=2 identical timesteps
        def anima_pre_hook(m, args):
            bx, bemb = args[0], args[1].clone()
            bemb[1] = bemb[1] * 3.0 + 1.0
            return (bx, bemb) + args[2:]
        h_apre = blk.register_forward_pre_hook(anima_pre_hook)
        out_apre_got = blk(xb2.clone(), emb2, ctx2, transformer_options={"_rtx3050_uniform_t": True})
        prev_af = config.ANIMA_FUSE_RESIDUAL
        config.ANIMA_FUSE_RESIDUAL = False
        out_apre_ref = blk(xb2.clone(), emb2, ctx2, transformer_options={"_rtx3050_uniform_t": False})
        config.ANIMA_FUSE_RESIDUAL = prev_af
        h_apre.remove()
        assert (out_apre_got[1] - out_apre_ref[1]).abs().max().item() < 0.05, "Anima block pre-hook row-1 emb collapsed!"

        # 5. Opt #5: Anima VideoRopePosition3DEmb T=1 RoPE cache: explicit dtype kwarg, hit, NTK/buffer mutation, device=None separation, T>1 bypass, and offload clear
        rope_emb_mod = p2.VideoRopePosition3DEmb(head_dim=32, len_h=16, len_w=16, len_t=4).to(DEVICE)
        gen_calls = []
        orig_gen = rope_emb_mod.generate_embeddings
        with patch.object(p2.VideoRopePosition3DEmb, "generate_embeddings", side_effect=lambda *a, **kw: (gen_calls.append(1), orig_gen(*a, **kw))[1]):
            r1 = rope_emb_mod(xb2, device=DEVICE, dtype=torch.float32)
            r2 = rope_emb_mod(xb2, device=DEVICE, dtype=torch.float32)
            assert len(gen_calls) == 1 and r1 is r2, f"Anima RoPE T=1 cache missed! calls={len(gen_calls)}"
            # NTK change invalidates key
            rope_emb_mod.h_ntk_factor *= 2.0
            r3 = rope_emb_mod(xb2, device=DEVICE, dtype=torch.float32)
            assert len(gen_calls) == 2 and not torch.equal(r1, r3)
            # Same-length in-place dim_spatial_range mutation invalidates key!
            rope_emb_mod.dim_spatial_range.mul_(0.5)
            r4 = rope_emb_mod(xb2, device=DEVICE, dtype=torch.float32)
            assert len(gen_calls) == 3 and not torch.equal(r3, r4)
            # T > 1 bypasses cache
            xb2_vid = torch.randn(2, 3, 4, 4, 128, device=DEVICE, dtype=DTYPE)
            _ = rope_emb_mod(xb2_vid, device=DEVICE)
            _ = rope_emb_mod(xb2_vid, device=DEVICE)
            assert len(gen_calls) == 5
        # CPU buffers + CUDA input: device=None (returns CPU) must NOT collide with explicit device="cuda" (returns CUDA)
        rope_cpu = p2.VideoRopePosition3DEmb(head_dim=32, len_h=16, len_w=16, len_t=4).to("cpu")
        r_none = rope_cpu(xb2, device=None)
        r_cuda = rope_cpu(xb2, device=DEVICE)
        assert r_none.device.type == "cpu" and r_cuda.device.type == "cuda"
        # Concurrent clear_model_caches() mid-computation must NOT resurrect _rtx3050_rope_emb_cache!
        cache_utils.clear_model_caches(rope_emb_mod)
        def gen_and_clear(*a, **kw):
            out = orig_gen(*a, **kw)
            cache_utils.clear_model_caches(rope_emb_mod)
            return out
        with patch.object(p2.VideoRopePosition3DEmb, "generate_embeddings", side_effect=gen_and_clear):
            _ = rope_emb_mod(xb2, device=DEVICE, dtype=torch.float32)
        assert not hasattr(rope_emb_mod, "_rtx3050_rope_emb_cache"), "RoPE cache resurrected after mid-computation clear_model_caches()!"
    print("[PASS] 15. Anima non-mutation, subclass/duck Attn, mod hook B=2, RoPE cache, LayerNorm hooks & preferred_attention verified")


def test_16_hooks_unavailable_safety_and_subprocess_clean_parity():
    # Part A: When autograd is enabled OR ModelPatcher hooks are NOT installed, NO cache attributes may be allocated
    # on ANY model entry point (SDXL UNet, Anima DiT, Krea2 DiT, MOSS-Image)!
    lin = nn.Linear(16, 16).to(DEVICE)
    with torch.enable_grad():
        assert cache_utils.build_weight_signature((lin,), None) is None, "Cache signature allowed under enable_grad!"

    def _has_any_cache_attr(root):
        found = []
        for name, m in root.named_modules():
            for attr in cache_utils._CACHE_ATTRS:
                if hasattr(m, attr):
                    found.append((name, attr))
        return found

    with torch.inference_mode():
        prev_installed = cache_utils._HOOKS_INSTALLED
        try:
            cache_utils._HOOKS_INSTALLED = False
            assert cache_utils.build_weight_signature((lin,), None) is None

            unet_nh = _init_finite(oai_mod.UNetModel(
                image_size=16, in_channels=4, model_channels=32, out_channels=4,
                num_res_blocks=1, channel_mult=(1, 2), num_heads=2, use_spatial_transformer=True,
                transformer_depth=[0, 1], transformer_depth_output=[0, 0, 1, 1], transformer_depth_middle=1,
                context_dim=32, legacy=False, dtype=torch.float16, operations=comfy.ops.disable_weight_init,
            ).to(DEVICE, torch.float16).eval())
            _ = unet_nh(torch.randn(1, 4, 16, 16, device=DEVICE, dtype=torch.float16), timesteps=torch.tensor([10], device=DEVICE), context=torch.randn(1, 8, 32, device=DEVICE, dtype=torch.float16))
            assert not _has_any_cache_attr(unet_nh), f"SDXL allocated cache without patcher hooks: {_has_any_cache_attr(unet_nh)}"

            anima_nh = _init_finite(p2.MiniTrainDIT(
                max_img_h=16, max_img_w=16, max_frames=4, in_channels=16, out_channels=16,
                patch_spatial=2, patch_temporal=1, concat_padding_mask=False, model_channels=128,
                num_blocks=1, num_heads=4, mlp_ratio=2.0, crossattn_emb_channels=128, pos_emb_cls="rope3d",
                use_adaln_lora=True, adaln_lora_dim=32, operations=comfy.ops.disable_weight_init,
            ).to(DEVICE, DTYPE).eval())
            _ = anima_nh._forward(torch.randn(1, 16, 1, 8, 8, device=DEVICE, dtype=DTYPE), torch.tensor([0.5], device=DEVICE), torch.randn(1, 8, 128, device=DEVICE, dtype=DTYPE))
            assert not _has_any_cache_attr(anima_nh), f"Anima allocated cache without patcher hooks: {_has_any_cache_attr(anima_nh)}"

            krea_nh = _init_finite(km.SingleStreamDiT(
                patch=2, channels=4, features=128, heads=4, kvheads=2, layers=1,
                multiplier=2, tdim=64, txtlayers=2, txtdim=64, txtheads=2, txtkvheads=2,
                operations=comfy.ops.disable_weight_init,
            ).to(DEVICE, DTYPE).eval())
            _ = krea_nh(torch.randn(1, 4, 8, 8, device=DEVICE, dtype=DTYPE), torch.tensor([0.5], device=DEVICE), torch.randn(1, 6, 128, device=DEVICE, dtype=DTYPE))
            assert not _has_any_cache_attr(krea_nh), f"Krea2 allocated cache without patcher hooks: {_has_any_cache_attr(krea_nh)}"

            moss_nh = _init_finite(mm_moss.MOSSImage(
                dim=128, ffn_dim=128, num_heads=4, num_layers=1,
                text_dim=64, latent_channels=16, fused_qkv=True,
                operations=comfy.ops.disable_weight_init,
            ).to(DEVICE, DTYPE).eval())
            _ = moss_nh(torch.randn(1, 16, 4, 4, device=DEVICE, dtype=DTYPE), torch.tensor([0.5], device=DEVICE), torch.randn(1, 6, 64, device=DEVICE, dtype=DTYPE))
            assert not _has_any_cache_attr(moss_nh), f"MOSS allocated cache without patcher hooks: {_has_any_cache_attr(moss_nh)}"
        finally:
            cache_utils._HOOKS_INSTALLED = prev_installed
        assert cache_utils.build_weight_signature((lin,), None) is not None

    # Part B: True clean unpatched (RTX3050_OPT_ENABLE=0) vs patched (RTX3050_OPT_ENABLE=1) subprocess parity
    # across ALL 4 models (Anima, Krea2, SDXL, MOSS-Image), comparing FULL output tensors and asserting
    # that every patch module installed cleanly AND 2nd-pass caches actually hit!
    worker_code = r"""
import os, sys, importlib.util
sys.argv = ["main.py", "--use-ck-attention"]
sys.path.insert(0, os.environ["COMFY_DIR"])
import torch
from torch.overrides import TorchFunctionMode
import comfy.ops
import comfy.ldm.cosmos.predict2 as p2
import comfy.ldm.krea2.model as km
import comfy.ldm.moss_image.model as mm_moss
import comfy.ldm.modules.diffusionmodules.openaimodel as oai_mod

class _MmCounter(TorchFunctionMode):
    def __init__(self):
        self.count = 0
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in (torch.nn.functional.linear, torch.mm, torch.addmm, torch.matmul):
            self.count += 1
        return func(*args, **(kwargs or {}))

enabled = os.environ.get("RTX3050_OPT_ENABLE") == "1"
if enabled:
    opt_dir = os.environ["OPT_DIR"]
    spec = importlib.util.spec_from_file_location("rtx3050_comfy_opt", os.path.join(opt_dir, "__init__.py"), submodule_search_locations=[opt_dir])
    m = importlib.util.module_from_spec(spec)
    sys.modules["rtx3050_comfy_opt"] = m
    spec.loader.exec_module(m)
    from rtx3050_comfy_opt.rtx3050_opt import anima_patch, krea2_patch, moss_patch, sdxl_patch, cache_utils
    assert cache_utils.is_patcher_hooks_installed(), "cache_utils hooks not installed!"
    assert anima_patch._INSTALLED and krea2_patch._INSTALLED and moss_patch._INSTALLED and sdxl_patch._INSTALLED

def init_det(mod):
    torch.manual_seed(1234)
    with torch.no_grad():
        for name, param in mod.named_parameters():
            if "norm" in name or "scale" in name:
                param.fill_(1.0)
            elif "bias" in name:
                param.zero_()
            else:
                param.normal_(0.0, 0.02)
    return mod

out = {}
with torch.inference_mode():
    # 1. Anima MiniTrainDIT (B=2)
    anima = init_det(p2.MiniTrainDIT(
        max_img_h=16, max_img_w=16, max_frames=4,
        in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1,
        concat_padding_mask=False, model_channels=128, num_blocks=2, num_heads=4,
        mlp_ratio=2.0, crossattn_emb_channels=128, pos_emb_cls="rope3d",
        use_adaln_lora=True, adaln_lora_dim=32, operations=comfy.ops.disable_weight_init,
    ).to("cuda", torch.bfloat16).eval())
    torch.manual_seed(77)
    xa = torch.randn(2, 16, 1, 8, 8, device="cuda", dtype=torch.bfloat16)
    ca = torch.randn(2, 8, 128, device="cuda", dtype=torch.bfloat16)
    ta = torch.tensor([0.5, 0.5], device="cuda", dtype=torch.float32)
    with _MmCounter() as c1:
        _ = anima._forward(xa, ta, ca)
    if enabled:
        for bi, blk in enumerate(anima.blocks):
            assert len(blk.cross_attn._rtx3050_kv_cache) == 1, f"Anima block {bi} KV cache did not populate!"
        a_k_refs = [next(iter(b.cross_attn._rtx3050_kv_cache.values()))[1] for b in anima.blocks]
    with _MmCounter() as c2:
        ya = anima._forward(xa, ta, ca).float().cpu()
    if enabled:
        assert c2.count < c1.count, f"Anima pass 2 did not skip K/V GEMMs! pass1={c1.count}, pass2={c2.count}"
        for b, ref in zip(anima.blocks, a_k_refs):
            assert next(iter(b.cross_attn._rtx3050_kv_cache.values()))[1] is ref, "Anima 2nd pass recomputed KV!"
    out["anima"] = ya

    # 2. Krea2 SingleStreamDiT (B=2)
    krea = init_det(km.SingleStreamDiT(
        patch=2, channels=4, features=128, heads=4, kvheads=2, layers=2,
        multiplier=2, tdim=64, txtlayers=2, txtdim=64, txtheads=2, txtkvheads=2,
        operations=comfy.ops.disable_weight_init,
    ).to("cuda", torch.bfloat16).eval())
    torch.manual_seed(88)
    xk = torch.randn(2, 4, 8, 8, device="cuda", dtype=torch.bfloat16)
    ck = torch.randn(2, 6, 128, device="cuda", dtype=torch.bfloat16)
    tk = torch.tensor([0.5, 0.5], device="cuda", dtype=torch.float32)
    with _MmCounter() as c1:
        _ = krea(xk, tk, ck)
    if enabled:
        assert len(krea._rtx3050_txt_cache) == 1 and len(krea._rtx3050_pe_cache) == 1, "Krea2 caches did not populate!"
        k_txt_ref = next(iter(krea._rtx3050_txt_cache.values()))[1]
        k_pe_ref = next(iter(krea._rtx3050_pe_cache.values()))[0]
    with _MmCounter() as c2:
        yk = krea(xk, tk, ck).float().cpu()
    if enabled:
        assert c2.count < c1.count, f"Krea2 pass 2 did not skip txtfusion/txtmlp GEMMs! pass1={c1.count}, pass2={c2.count}"
        assert next(iter(krea._rtx3050_txt_cache.values()))[1] is k_txt_ref, "Krea2 2nd pass recomputed text cache!"
        assert next(iter(krea._rtx3050_pe_cache.values()))[0] is k_pe_ref, "Krea2 2nd pass recomputed PE cache!"
    out["krea2"] = yk

    # 3. SDXL UNetModel (B=2)
    sdxl = init_det(oai_mod.UNetModel(
        image_size=16, in_channels=4, model_channels=32, out_channels=4,
        num_res_blocks=1, channel_mult=(1, 2),
        num_heads=2, use_spatial_transformer=True,
        transformer_depth=[0, 1], transformer_depth_output=[0, 0, 1, 1], transformer_depth_middle=1,
        context_dim=32, legacy=False, dtype=torch.float16, operations=comfy.ops.disable_weight_init,
    ).to("cuda", torch.float16).eval())
    torch.manual_seed(99)
    xs = torch.randn(2, 4, 16, 16, device="cuda", dtype=torch.float16)
    cs = torch.randn(2, 8, 32, device="cuda", dtype=torch.float16)
    ts = torch.tensor([10, 10], device="cuda")
    with _MmCounter() as c1:
        _ = sdxl(xs, timesteps=ts, context=cs)
    if enabled:
        kv_mods = [m for m in sdxl.modules() if hasattr(m, "_rtx3050_kv_cache") and len(m._rtx3050_kv_cache) == 1]
        assert len(kv_mods) == sdxl._rtx3050_num_ca and len(kv_mods) > 0, "SDXL KV caches did not populate!"
        s_k_refs = [next(iter(m._rtx3050_kv_cache.values()))[1] for m in kv_mods]
    with _MmCounter() as c2:
        ys = sdxl(xs, timesteps=ts, context=cs).float().cpu()
    if enabled:
        assert c2.count < c1.count, f"SDXL pass 2 did not skip to_k/to_v GEMMs! pass1={c1.count}, pass2={c2.count}"
        for m, ref in zip(kv_mods, s_k_refs):
            assert next(iter(m._rtx3050_kv_cache.values()))[1] is ref, "SDXL 2nd pass recomputed KV!"
    out["sdxl"] = ys

    # 4. MOSS-Image (B=1 so Block.proj['o'] residual fusion + TextEmbedder cache + RoPE cache + Triton situ all engage!)
    moss = init_det(mm_moss.MOSSImage(
        dim=128, ffn_dim=128, num_heads=4, num_layers=2,
        text_dim=64, latent_channels=16, fused_qkv=True,
        operations=comfy.ops.disable_weight_init,
    ).to("cuda", torch.bfloat16).eval())
    torch.manual_seed(111)
    xm = torch.randn(1, 16, 4, 4, device="cuda", dtype=torch.bfloat16)
    cm = torch.randn(1, 6, 64, device="cuda", dtype=torch.bfloat16)
    tm = torch.tensor([0.5], device="cuda", dtype=torch.float32)
    with _MmCounter() as c1:
        _ = moss(xm, tm, cm)
    if enabled:
        assert len(moss.text_embedder._rtx3050_te_cache) == 1 and len(moss._rtx3050_rope_cache) == 1, "MOSS caches did not populate!"
        m_te_ref = next(iter(moss.text_embedder._rtx3050_te_cache.values()))[3]
        m_rope_ref = next(iter(moss._rtx3050_rope_cache.values()))[0]
    with _MmCounter() as c2:
        ym = moss(xm, tm, cm).float().cpu()
    if enabled:
        assert c2.count < c1.count, f"MOSS pass 2 did not skip TextEmbedder GEMMs! pass1={c1.count}, pass2={c2.count}"
        assert next(iter(moss.text_embedder._rtx3050_te_cache.values()))[3] is m_te_ref, "MOSS 2nd pass recomputed TE cache!"
        assert next(iter(moss._rtx3050_rope_cache.values()))[0] is m_rope_ref, "MOSS 2nd pass recomputed RoPE cache!"
    out["moss"] = ym

torch.save(out, os.environ["PARITY_OUT"])
"""
    import tempfile
    results = {}
    with tempfile.TemporaryDirectory() as tmpd:
        for flag in ("0", "1"):
            out_path = os.path.join(tmpd, f"parity_{flag}.pt")
            env = os.environ.copy()
            env["COMFY_DIR"] = COMFY_DIR
            env["OPT_DIR"] = OPT_DIR
            env["RTX3050_OPT_ENABLE"] = flag
            env["PARITY_OUT"] = out_path
            proc = subprocess.run([sys.executable, "-c", worker_code], env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"test_16 worker (OPT={flag}) failed:\n{proc.stderr}")
            results[flag] = torch.load(out_path, weights_only=True)

    diffs = {}
    for name, tol in (("anima", 0.05), ("krea2", 0.05), ("sdxl", 0.03), ("moss", 0.05)):
        a = results["0"][name]
        b = results["1"][name]
        assert a.shape == b.shape, f"{name} shape mismatch: {a.shape} vs {b.shape}"
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"{name} non-finite output!"
        diff = (a - b).abs().max().item()
        diffs[name] = diff
        assert diff < tol, f"Subprocess clean-vs-patched full-tensor parity failed for {name}: max_diff={diff}"
    print(f"[PASS] 16. Zero-leak hook-absent guard & full-tensor clean-vs-patched parity verified ({', '.join(f'{k}={v:.5f}' for k, v in diffs.items())})")


def test_17_vae_oom_memory_direct_tiling():
    import comfy.sd
    import comfy.utils
    import comfy.model_management as mm
    vae_patch.clear_oom_history()

    # Case 0: Invalid VAE (no `self.device` attribute) preserves upstream "VAE is invalid" error!
    bad_vae = object.__new__(comfy.sd.VAE)
    bad_vae.first_stage_model = None
    bad_vae.throw_exception_if_invalid = lambda: (_ for _ in ()).throw(RuntimeError("ERROR: VAE is invalid: None"))
    try:
        bad_vae.decode(torch.randn(1, 4, 8, 8))
        assert False, "Expected invalid VAE RuntimeError"
    except RuntimeError as exc:
        assert "VAE is invalid" in str(exc), f"Unexpected invalid VAE error: {exc}"

    counts = {"untiled": 0, "tiled": 0, "tiled_fn_calls": 0, "loads": 0}
    state = {
        "mode": "internal_recover",  # internal_recover | untiled_oom | load_oom | succeed
        "free_post_load": 600 * 1024 * 1024,
    }

    class _FakeFSM(nn.Module):
        def decode(self, x):
            # When called from tiled_scale on smaller tile or untiled full tensor
            if x.shape[-1] == 32 and state["mode"] == "untiled_oom":
                counts["untiled"] += 1
                raise torch.cuda.OutOfMemoryError("simulated VAE untiled OOM")
            if x.shape[-1] == 32:
                counts["untiled"] += 1
                if state["mode"] == "internal_recover":
                    try:
                        raise torch.cuda.OutOfMemoryError("internal attn chunk OOM")
                    except Exception as exc:
                        mm.raise_non_oom(exc)
            return torch.ones(x.shape[0], 3, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)

    # Real ModelPatcher subclass so vae_patch's tracked ModelPatcher.get_free_memory executes!
    class _FakePatcher(mp.ModelPatcher):
        def __init__(self):
            self.pinned = set()
        def __del__(self):
            pass

    def _fake_load_models_gpu(models, **kw):
        counts["loads"] += 1
        if state["mode"] == "load_oom":
            raise torch.cuda.OutOfMemoryError("simulated load_models_gpu OOM")

    vae = object.__new__(comfy.sd.VAE)
    vae.first_stage_model = _FakeFSM()
    vae.patcher = _FakePatcher()
    vae.device = torch.device("cuda")
    vae.output_device = torch.device("cpu")
    vae.vae_dtype = torch.float16
    vae.latent_dim = 2
    vae.extra_1d_channel = None
    vae.handles_tiling = False
    vae.disable_offload = False
    vae.upscale_ratio = 1
    vae.output_channels = 3
    vae.working_dtypes = [torch.float16]
    vae.throw_exception_if_invalid = lambda: None
    vae.memory_used_decode = lambda shape, dtype: 100 * 1024 * 1024
    vae.vae_output_dtype = lambda: torch.float32
    vae.process_output = lambda img: img

    def _fake_tiled_scale(samples, fn, *a, **kw):
        counts["tiled"] += 1
        # Actually invoke `fn` on a smaller tile slice so real tiled decode path is exercised!
        tile_out = fn(samples[:, :, :8, :8])
        assert tile_out.shape == (samples.shape[0], 3, 8, 8)
        counts["tiled_fn_calls"] += 1
        return torch.ones(samples.shape[0], 3, samples.shape[2], samples.shape[3])

    samples = torch.randn(1, 4, 32, 32)
    with patch.object(mm, "load_models_gpu", _fake_load_models_gpu), \
         patch.object(mm, "get_free_memory", lambda dev: state["free_post_load"]), \
         patch.object(comfy.utils, "tiled_scale", _fake_tiled_scale):
        # Case 1: Normal decode calls load_models_gpu EXACTLY ONCE (zero duplicate load!) and internal attn OOM is NOT recorded!
        out_rec = vae.decode(samples)
        assert out_rec.shape == (1, 32, 32, 3) and counts["loads"] == 1 and counts["untiled"] == 1 and counts["tiled"] == 0, counts
        assert len(vae_patch._OOM_HISTORY) == 0, "Internal attention OOM falsely recorded in VAE OOM history!"

        # Case 2: First-time untiled OOM -> load_models_gpu called ONCE -> falls back to tiled -> records exact orig_decode free (600 MiB)
        state["mode"] = "untiled_oom"
        out1 = vae.decode(samples)
        assert out1.shape == (1, 32, 32, 3) and counts["loads"] == 2 and counts["untiled"] == 2 and counts["tiled"] == 3 and counts["tiled_fn_calls"] == 3, counts
        assert next(iter(vae_patch._OOM_HISTORY.values())) == 600 * 1024 * 1024

        # Case 3: Next call at same post-load free (600 MiB) -> load_models_gpu called ONCE, skips untiled completely!
        out2 = vae.decode(samples)
        assert out2.shape == (1, 32, 32, 3) and counts["loads"] == 3 and counts["untiled"] == 2 and counts["tiled"] == 6, f"Unexpected counts: {counts}"

        # Case 4: OOM inside load_models_gpu itself STILL recovers via tiled decode AND preserves existing 600 MiB watermark!
        state["mode"] = "load_oom"
        out_loom = vae.decode(samples)
        assert out_loom.shape == (1, 32, 32, 3) and counts["loads"] == 4 and counts["untiled"] == 2 and counts["tiled"] == 9, counts
        assert next(iter(vae_patch._OOM_HISTORY.values())) == 600 * 1024 * 1024

        # Case 5: Post-load free VRAM recovers (+200 MiB > 600+64 MiB) -> retries untiled, succeeds & clears watermark!
        state["mode"] = "succeed"
        state["free_post_load"] = 800 * 1024 * 1024
        out3 = vae.decode(samples)
        assert out3.shape == (1, 32, 32, 3) and counts["untiled"] == 3 and counts["tiled"] == 9, f"Did not recover when VRAM freed: {counts}"
        assert len(vae_patch._OOM_HISTORY) == 0
    vae_patch.clear_oom_history()
    print("[PASS] 17. 2D VAE single-load, invalid VAE, attn self-recover, load OOM, exact watermark & recovery verified")


def test_18_public_safe_defaults_and_prestartup_cli_guard():
    # Subprocess verification: prestartup must NEVER silently alter CLI args in generic mode,
    # and MUST tune CLI args when `--feature-flag rtx3050_opt` is passed.
    worker = r"""
import importlib.util, json, os, sys
sys.path.insert(0, os.environ["COMFY_DIR"])
sys.argv = json.loads(os.environ["TEST_ARGV"])
import comfy.options
comfy.options.enable_args_parsing()
from comfy.cli_args import PerformanceFeature, args

sp = importlib.util.spec_from_file_location(
    "_test_prestartup", os.path.join(os.environ["OPT_DIR"], "prestartup_script.py")
)
mod = importlib.util.module_from_spec(sp)
sp.loader.exec_module(mod)

# Verify torch was NOT imported by prestartup!
assert "torch" not in sys.modules, "prestartup_script.py imported torch!"

sp2 = importlib.util.spec_from_file_location(
    "rtx3050_comfy_opt",
    os.path.join(os.environ["OPT_DIR"], "__init__.py"),
    submodule_search_locations=[os.environ["OPT_DIR"]],
)
ext = importlib.util.module_from_spec(sp2)
sys.modules["rtx3050_comfy_opt"] = ext
sp2.loader.exec_module(ext)
from rtx3050_comfy_opt.rtx3050_opt import config

print("RES:" + json.dumps({
    "has_fp16_acc": PerformanceFeature.Fp16Accumulation in args.fast,
    "use_ck": bool(args.use_ck_attention),
    "profile": config.PROFILE_NAME,
    "gelu_tanh": bool(config.ANIMA_GELU_TANH_FUSE),
    "cudnn_bench": bool(config.SDXL_CUDNN_BENCHMARK),
    "sdxl_fp16_acc": bool(config.SDXL_SCOPED_FP16_ACC),
    "max_pinned_gb": config.MAX_PINNED_GB,
}))
"""
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("RTX3050_OPT_")}
    base_env["COMFY_DIR"] = COMFY_DIR
    base_env["OPT_DIR"] = OPT_DIR

    def _run(argv):
        env = dict(base_env, TEST_ARGV=json.dumps(argv))
        p = subprocess.run([sys.executable, "-c", worker], env=env, capture_output=True, text=True)
        assert p.returncode == 0, f"Subprocess failed for {argv}:\n{p.stderr}"
        line = [l for l in p.stdout.splitlines() if l.startswith("RES:")][-1]
        return json.loads(line[4:])

    # 1) Plain generic launch: lossless defaults, no CLI mutation
    r_plain = _run(["main.py"])
    assert r_plain["profile"] == "generic"
    assert r_plain["use_ck"] is False
    assert r_plain["gelu_tanh"] is False
    assert r_plain["cudnn_bench"] is False
    assert r_plain["sdxl_fp16_acc"] is False

    # 2) Generic launch with explicit `--fast fp16_accumulation`: prestartup must NOT strip it!
    r_gen_fast = _run(["main.py", "--fast", "fp16_accumulation"])
    assert r_gen_fast["profile"] == "generic"
    assert r_gen_fast["has_fp16_acc"] is True, "Generic mode silently stripped --fast fp16_accumulation!"
    assert r_gen_fast["use_ck"] is False, "Generic mode silently forced --use-ck-attention!"
    assert r_gen_fast["gelu_tanh"] is True
    assert r_gen_fast["sdxl_fp16_acc"] is True

    # 3) RTX 3050 laptop preset via ComfyUI `--feature-flag rtx3050_opt`: strips fp16_acc, enables CK, full preset
    r_laptop = _run(["main.py", "--fast", "fp16_accumulation", "--feature-flag", "rtx3050_opt"])
    assert r_laptop["profile"] == "rtx3050_opt"
    assert r_laptop["has_fp16_acc"] is False, "rtx3050_opt preset did not strip --fast fp16_accumulation!"
    assert r_laptop["use_ck"] is True, "rtx3050_opt preset did not enable --use-ck-attention!"
    assert r_laptop["gelu_tanh"] is True
    assert r_laptop["cudnn_bench"] is True
    assert r_laptop["sdxl_fp16_acc"] is True
    assert r_laptop["max_pinned_gb"] == 5.2

    # 4) `--deterministic` overrides fast/preset approximate knobs
    r_det = _run(["main.py", "--feature-flag", "rtx3050_opt", "--deterministic"])
    assert r_det["gelu_tanh"] is False and r_det["cudnn_bench"] is False and r_det["sdxl_fp16_acc"] is False
    print("[PASS] 18. Public-safe defaults, zero-torch prestartup guard, and --feature-flag rtx3050_opt verified")


def test_19_dynamic_ram_vram_scaling():
    fn = config._compute_default_pinned_gb
    # High VRAM (24GB) or High RAM (64GB) in generic mode -> untouched (-1.0)
    assert fn(False, ram_gib=32.0, vram_gib=24.0, lowvram=False, disable_pinned=False) == -1.0
    assert fn(False, ram_gib=64.0, vram_gib=4.0, lowvram=False, disable_pinned=False) == -1.0
    assert fn(False, ram_gib=30.0, vram_gib=4.0, lowvram=False, disable_pinned=True) == -1.0
    # Low VRAM (4GB) + moderate RAM -> proportional cap (~17.3% RAM)
    assert fn(False, ram_gib=30.0, vram_gib=4.0, lowvram=False, disable_pinned=False) == 5.2
    assert fn(False, ram_gib=16.0, vram_gib=4.0, lowvram=False, disable_pinned=False) == 2.8
    # --lowvram even on 12GB VRAM with 30GB RAM -> proportional cap
    assert fn(False, ram_gib=30.0, vram_gib=12.0, lowvram=True, disable_pinned=False) == 5.2
    # rtx3050_opt preset on 30GB RAM -> exact 5.2 GiB
    assert fn(True, ram_gib=30.0, vram_gib=4.0, lowvram=False, disable_pinned=False) == 5.2
    print("[PASS] 19. Dynamic RAM/VRAM MAX_PINNED_GB scaling leaves high-end systems untouched & caps low-VRAM")


def test_20_source_hash_guard():
    from rtx3050_comfy_opt.rtx3050_opt import patch_guard, snapref_anima_patch, snapref_moss_patch

    # Original ComfyUI 0.47.0 functions captured before extension install must match verified hashes
    assert patch_guard.verify_targets(
        "test_orig",
        {
            "anima.Block.forward": ORIG_P2_BLOCK,
            "anima.FinalLayer.forward": ORIG_P2_FINAL,
            "anima.MiniTrainDIT._forward": ORIG_P2_DIT,
        },
        allow_unverified=False,
    ) is True

    # Simulated upstream drift (different function source) must be cleanly rejected
    def _mutated_block_forward(self, *a, **kw):
        return None

    assert patch_guard.verify_targets(
        "test_drift",
        {"anima.Block.forward": _mutated_block_forward},
        allow_unverified=False,
    ) is False

    # Explicit override (`allow_unverified=True`) permits proceeding after logging a warning
    assert patch_guard.verify_targets(
        "test_drift_override",
        {"anima.Block.forward": _mutated_block_forward},
        allow_unverified=True,
    ) is True
    def mutated_source(*args, **kwargs):
        return None

    cpu = torch.device("cpu")
    snapref_moss_patch.install()
    snapref_anima_patch.install()

    for node in ("ComfyUI-SnapRef-Moss", "snapref"):
        node_path = os.path.join(COMFY_DIR, "custom_nodes", node)
        if not os.path.isdir(node_path):
            print(f"[SKIP] 20. {node} is not installed")
            continue

        moss = node == "ComfyUI-SnapRef-Moss"
        drift_cases = (None, "encode", "preprocess_refs") if moss else (None, "read", "_move_kv")
        for drift in drift_cases:
            pkg_name = f"_test_snapref_hash_{uuid.uuid4().hex}"
            release_hooks = {
                name: getattr(comfy.model_management, name) for name in ("unload_all_models", "soft_empty_cache")
            }
            try:
                spec = importlib.util.spec_from_file_location(
                    pkg_name, os.path.join(node_path, "__init__.py"), submodule_search_locations=[node_path],
                )
                pkg = importlib.util.module_from_spec(spec)
                sys.modules[pkg_name] = pkg
                model = nn.Module()
                model.diffusion_model = SimpleNamespace(layers=[])
                patcher = mp.ModelPatcher(model, cpu, cpu)
                if moss:
                    runtime = importlib.import_module(f"{pkg_name}.core.runtime")
                    reader = runtime.Reader(SimpleNamespace(path="<unused>"), [])
                    original_wrapper = reader.wrapper
                    owner = mm_moss.MOSSImage if drift == "preprocess_refs" else runtime.Reader
                    name = drift or "encode"
                    marker = "_rtx3050_offload_patched"

                    def register():
                        registered = reader.patch(patcher)
                        return registered.get_wrappers(runtime.WRAPPER_TYPE, runtime.WRAPPER_KEY)[0]
                else:
                    spec.loader.exec_module(pkg)
                    runtime = pkg
                    factory = snapref_anima_patch._closure(pkg._mix_apply)["make_wrappers"]
                    original_wrapper, _ = factory(None, [], (torch.zeros(1, 1, 1), {}), [], [], 0.0)
                    owner = pkg if drift == "_move_kv" else pkg._mix_attention
                    name = drift or "read"
                    marker = snapref_anima_patch._MARKER

                    def register():
                        kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
                        patcher.remove_wrappers_with_key(kind, pkg.WRAPPER_KEY)
                        patcher.add_wrapper_with_key(kind, pkg.WRAPPER_KEY, original_wrapper)
                        return patcher.get_wrappers(kind, pkg.WRAPPER_KEY)[0]

                original_target = getattr(owner, name)
                # Restore the target on exit only for fixtures with injected drift.
                if drift:
                    with patch.object(owner, name, mutated_source):
                        with patch.object(config, "ALLOW_UNVERIFIED_PATCHES", False):
                            assert register() == original_wrapper
                            assert not hasattr(runtime, marker)
                        with patch.object(config, "ALLOW_UNVERIFIED_PATCHES", True):
                            assert register() != original_wrapper
                            assert hasattr(runtime, marker)
                else:
                    with patch.object(config, "ALLOW_UNVERIFIED_PATCHES", False):
                        assert register() != original_wrapper
                        assert hasattr(runtime, marker)
                        assert getattr(owner, name) is not original_target
            finally:
                for name, original in release_hooks.items():
                    setattr(comfy.model_management, name, original)
                for name in list(sys.modules):
                    if name == pkg_name or name.startswith(pkg_name + "."):
                        sys.modules.pop(name)

    print("[PASS] 20. Stock ComfyUI and SnapRef hashes, drift rejection and explicit override")


def test_21_cli_fast_disk_and_cpu_signals():
    from types import SimpleNamespace
    from rtx3050_comfy_opt.rtx3050_opt import hw_detect

    fake_args = SimpleNamespace(
        feature_flag=["rtx3050_opt=true", "rtx3050_allow_unverified"],
        fast=set(),
        deterministic=False,
        cpu=True,
        lowvram=True,
        novram=False,
        disable_pinned_memory=False,
        fast_disk=False,
        disable_fast_disk=True,
        use_ck_attention=False,
        use_sage_attention=False,
    )
    sig = hw_detect.get_cli_opt_signals(fake_args)
    assert sig["rtx3050_profile"] is True
    assert sig["allow_unverified"] is True
    assert sig["cpu_mode"] is True
    assert sig["lowvram"] is True
    assert sig["disable_fast_disk"] is True
    print("[PASS] 21. CLI option signal parser handles --feature-flag, --cpu, --lowvram, --disable-fast-disk")


def test_22_snapref_moss_kv_offload_parity_and_lazy_hook():
    import types
    import weakref

    from rtx3050_comfy_opt.rtx3050_opt import config, snapref_moss_patch

    srm_dir = os.path.join(COMFY_DIR, "custom_nodes", "ComfyUI-SnapRef-Moss")
    if not os.path.isdir(srm_dir):
        print("[SKIP] 22. ComfyUI-SnapRef-Moss not installed locally")
        return

    assert snapref_moss_patch.install() is True
    # Load ComfyUI-SnapRef-Moss under a fresh package name after install()
    # to test the lazy ModelPatcher.add_wrapper_with_key trigger & bound-method rebind.
    pkg_name = "_test_snapref_moss_lazy"
    for k in [k for k in list(sys.modules) if k == pkg_name or k.startswith(pkg_name + ".")]:
        sys.modules.pop(k, None)
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [srm_dir]
    sys.modules[pkg_name] = pkg
    core_pkg = types.ModuleType(f"{pkg_name}.core")
    core_pkg.__path__ = [os.path.join(srm_dir, "core")]
    sys.modules[f"{pkg_name}.core"] = core_pkg

    def _load_sub(subname):
        path = os.path.join(srm_dir, "core", f"{subname}.py")
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.core.{subname}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod

    _load_sub("lora")
    _load_sub("attn")
    ad_mod = _load_sub("adapter")
    rt_mod = _load_sub("runtime")

    assert not getattr(rt_mod, "_rtx3050_offload_patched", False)

    dev = torch.device("cuda:0")
    layers, heads, head_dim, rank = 4, 4, 64, 4
    dim = heads * head_dim

    # Use a real Adapter and LoRA banks backed by small in-memory weights.
    ad = object.__new__(ad_mod.Adapter)
    ad.path = "<fake>"
    ad.name = "fake_adapter"
    ad.token = "fake_tok_22"
    ad.layers, ad.heads, ad.dim, ad.scale = layers, heads, dim, 1.0
    ad._device = None
    ad.role = torch.randn(dim)
    ad.lam = torch.rand(layers, heads) + 0.25
    ad.read = {}
    ad.draw = {}
    L = sys.modules[f"{pkg_name}.core.lora"]
    for i in range(layers):
        for t in L.READ_TARGETS:
            in_d = dim * 2 if t == "ffn_down" else dim
            out_d = dim * 4 if t == "ffn_up_gate" else dim
            ad.read[f"layers.{i}.{t}.A"] = torch.randn(rank, in_d, dtype=torch.bfloat16) * 0.05
            ad.read[f"layers.{i}.{t}.B"] = torch.randn(out_d, rank, dtype=torch.bfloat16) * 0.05
        for t in L.DRAW_TARGETS:
            ad.draw[f"layers.{i}.{t}.A"] = torch.randn(rank, dim, dtype=torch.bfloat16) * 0.05
            ad.draw[f"layers.{i}.{t}.B"] = torch.randn(dim, rank, dtype=torch.bfloat16) * 0.05

    dm = _init_finite(mm_moss.MOSSImage(
        dim=dim, ffn_dim=dim * 2, num_heads=heads, num_layers=layers,
        text_dim=dim, latent_channels=4, fused_qkv=True, dtype=DTYPE, device=dev,
        operations=comfy.ops.disable_weight_init,
    ).eval())

    class TestReader(rt_mod.Reader):
        @property
        def adapter(self):
            return ad

    def make_reader(keep, weight):
        refs = [
            rt_mod.Reference(torch.ones(1, 4, 4, 4), keep=keep),
            rt_mod.Reference(torch.full((1, 4, 3, 5), 2.0), weight=weight),
        ]
        return TestReader(ad, refs, strength=0.8, uncond_scale=0.25)

    reader = make_reader(None, 1.0)

    class FakeModel(nn.Module):
        def __init__(self, diffusion_model):
            super().__init__()
            self.diffusion_model = diffusion_model
            self.current_weight_patches_uuid = None

    fake_model = FakeModel(dm)
    patcher = mp.ModelPatcher(fake_model, load_device=dev, offload_device=torch.device("cpu"))
    with patch.object(ad_mod.Adapter, "device_bytes", None):
        fallback = reader.patch(patcher)
        registered = fallback.wrappers[rt_mod.WRAPPER_TYPE][rt_mod.WRAPPER_KEY][0]
        assert registered.__func__ is rt_mod.Reader.wrapper
        assert not getattr(rt_mod, "_rtx3050_offload_patched", False)

    patched_mp = reader.patch(patcher)
    assert rt_mod._rtx3050_offload_patched
    registered = patched_mp.wrappers[rt_mod.WRAPPER_TYPE][rt_mod.WRAPPER_KEY][0]
    assert registered.__func__ is rt_mod.Reader.wrapper

    read_refs = []
    encode_options = []
    scratch = []

    def observe_encode(block, args, kwargs):
        to = args[3]
        enc = to.get(rt_mod.ENC_KEY)
        if enc is not None and config.SNAPREF_MOSS_OFFLOAD_KV:
            assert isinstance(enc.bank, L.Bank) and enc.bank.targets == L.READ_TARGETS
            read_refs.append(weakref.ref(enc.bank))
            encode_options.append(to)
            out = kwargs["kv_out"]
            scratch.append((out.shape, out.data_ptr()))

    seen_run = []

    def execute(x, timestep, context, to, **kwargs):
        seen_run.append(to[rt_mod.RUN_KEY])
        return dm._forward(x, timestep, context, to, **kwargs)

    execute.class_obj = dm
    prev_offload = config.SNAPREF_MOSS_OFFLOAD_KV
    hooks = [block.register_forward_pre_hook(observe_encode, with_kwargs=True) for block in dm.layers]
    try:
        with torch.inference_mode():
            x = torch.randn(2, 4, 4, 4, device=dev, dtype=DTYPE)
            ts = torch.full((2,), 0.5, device=dev)
            contexts = {n: torch.randn(2, n, dim, device=dev, dtype=DTYPE) for n in (8, 37, 12)}
            options = {"cond_or_uncond": [0, 1], "rope_options": {"scale_y": 1.25}}
            keep_mask = torch.tensor([0, 2, 5, 7, 11, 15])
            for keep, weight in ((None, 1.0), (None, 0.3), (keep_mask, 1.0), (keep_mask, 0.3)):
                reader = make_reader(keep, weight)
                config.SNAPREF_MOSS_OFFLOAD_KV = False
                rt_mod.STORE.clear()
                expected = {n: reader.wrapper(execute, x, ts, ctx, options) for n, ctx in contexts.items()}
                assert all(torch.isfinite(out).all() for out in expected.values())
                stock_cache = rt_mod.STORE.cache
                assert stock_cache.kv.device == dev
                stock_cache.rotate_to(0.0)
                seen_run.clear()

                config.SNAPREF_MOSS_OFFLOAD_KV = True
                rt_mod.STORE.clear()
                scratch.clear()
                read_refs.clear()
                encode_options.clear()
                off_cache = reader.cache_for(dm, x, options)
                assert off_cache.kv.device.type == "cpu"
                assert off_cache.sizes == stock_cache.sizes == [16 if keep is None else keep.numel(), 15]
                assert torch.equal(stock_cache.kv.cpu(), off_cache.kv)
                assert len(scratch) == 2 * layers
                for start, tokens in ((0, 16), (layers, 15)):
                    assert len(set(scratch[start : start + layers])) == 1
                    assert scratch[start][0] == (1, 2, tokens, dim)
                assert read_refs and all(ref() is None for ref in read_refs)
                assert all(rt_mod.ENC_KEY not in to for to in encode_options)
                assert ad._device is None and ad.device_bytes == 0

                for shift in (0.0, 37.0, 128.0, 0.0, 64.0):
                    stock_cache.rotate_to(shift)
                    off_cache.rotate_to(shift)
                    for i in range(layers):
                        for stock, offloaded in zip(stock_cache.keys_values(i), off_cache.keys_values(i)):
                            assert offloaded.device == dev
                            assert torch.equal(stock, offloaded), f"K/V mismatch at shift={shift}, layer={i}"
                assert off_cache._f0 is None

                def interleave(x, timestep, context, to, **kwargs):
                    nested = reader.wrapper(execute, x, timestep, contexts[37], options)
                    torch.testing.assert_close(nested, expected[37], rtol=0, atol=0)
                    return execute(x, timestep, context, to, **kwargs)

                interleave.class_obj = dm
                actual = reader.wrapper(interleave, x, ts, contexts[8], options)
                torch.testing.assert_close(actual, expected[8], rtol=0, atol=0)
                actual = reader.wrapper(execute, x, ts, contexts[12], options)
                torch.testing.assert_close(actual, expected[12], rtol=0, atol=0)
                assert off_cache.f_shift == 64.0  # Calls did not change the legacy rotation state.
                for run in seen_run:
                    assert isinstance(run, rt_mod._Run)
                    assert (run.bias is None) == (weight == 1.0)
                    if run.bias is not None:
                        assert run.bias.device == dev and run.bias.dtype == x.dtype
                del run
                assert ad._device is None
                draw_ref = weakref.ref(seen_run[-1].draw)
                draw_bytes = draw_ref().nbytes
                seen_run.clear()
                assert draw_bytes > 0 and ad.device_bytes == draw_bytes
                assert draw_ref() is not None
                ad.release()
                assert ad.device_bytes == 0 and draw_ref() is None

            with patch.object(dm, "preprocess_refs", wraps=dm.preprocess_refs) as preprocess:
                fallback_cache = reader.encode(dm, dev, DTYPE, options)
                assert preprocess.call_count == len(reader.refs)
                assert fallback_cache.kv.device == dev
                assert torch.equal(fallback_cache.kv.cpu(), off_cache.kv)
    finally:
        for hook in hooks:
            hook.remove()
        seen_run.clear()
        ad.release()
        rt_mod.STORE.clear()
        config.SNAPREF_MOSS_OFFLOAD_KV = prev_offload
        for k in [k for k in list(sys.modules) if k == pkg_name or k.startswith(pkg_name + ".")]:
            sys.modules.pop(k, None)

    print("[PASS] 22. SnapRef Moss real-model parity, independent call rotation, bank lifetimes and lazy hook")


def test_23_moss_malloc_graph_inplace_safety():
    import comfy.memory_management
    import comfy.model_prefetch as prefetch

    if not torch.cuda.is_available():
        print("[SKIP] 23. MOSS block malloc graph test requires CUDA")
        return

    device = torch.device("cuda", torch.cuda.current_device())
    blk = _init_finite(mm_moss.Block(
        dim=128, ffn_dim=128, num_heads=4, fused_qkv=True,
        operations=comfy.ops.disable_weight_init,
    ).to(device=device, dtype=DTYPE).eval())
    x = torch.randn(1, 16, 128, device=device, dtype=DTYPE)
    mod = [torch.randn(1, 1, 128, device=device, dtype=DTYPE) for _ in range(6)]
    pe = torch.randn(1, 16, 1, 16, 2, 2, device=device, dtype=torch.float32)
    thread_id = threading.get_ident()

    def assert_inplace(out, block_input, data_ptr, storage_ptr):
        assert out is block_input
        assert out.data_ptr() == data_ptr
        assert out.untyped_storage().data_ptr() == storage_ptr
        assert not torch.equal(out, x), "MOSS block did not update x"

    with torch.inference_mode(), patch.object(config, "MOSS_FUSE_ATTN_RESIDUAL", True):
        for active in (True, False):
            block_input = x.clone()
            data_ptr = block_input.data_ptr()
            storage_ptr = block_input.untyped_storage().data_ptr()
            graph = SimpleNamespace(_comfy_active=active)
            with patch.dict(prefetch.MALLOC_GRAPHS, {thread_id: graph}), patch.object(
                comfy.ops, "linear_input_act", wraps=comfy.ops.linear_input_act,
            ) as linear_input_act:
                out = blk(block_input, mod, pe)
            fused_calls = [
                call for call in linear_input_act.call_args_list
                if call.args[0] is blk.proj["o"]
            ]
            if active:
                assert not fused_calls
                assert_inplace(out, block_input, data_ptr, storage_ptr)
            else:
                assert len(fused_calls) == 1 and fused_calls[0].kwargs["residual"] is block_input
                assert out.data_ptr() != data_ptr
                assert out.untyped_storage().data_ptr() != storage_ptr
                assert torch.equal(block_input, x)

        print("[PASS] 23. MOSS active graph preserves x storage and inactive graph uses fusion")

        try:
            from comfy_aimdo import control
        except ImportError:
            print("[SKIP] 23. Real malloc graph requires comfy_aimdo")
            return
        if not (control.init() and (control.devctxs or control.init_devices([device.index]))):
            print("[SKIP] 23. comfy_aimdo could not initialize a CUDA device")
            return

        block_input = x.clone()
        data_ptr = block_input.data_ptr()
        storage_ptr = block_input.untyped_storage().data_ptr()
        breaks = prefetch.MALLOC_GRAPH_BREAKS
        with patch.object(comfy.memory_management, "aimdo_enabled", True):
            try:
                prefetch.malloc_graph_begin(device)
                graph = prefetch.MALLOC_GRAPHS[thread_id]
                assert graph._comfy_active
                assert not graph.iterate("block")
                out = blk(block_input, mod, pe)
                assert not graph.iterate()
                prefetch.malloc_graph_end()
                assert graph.rogue_count == 0
                assert prefetch.MALLOC_GRAPH_BREAKS == breaks
                assert_inplace(out, block_input, data_ptr, storage_ptr)
            finally:
                prefetch.cleanup_malloc_graph()
        print("[PASS] 23. MOSS real comfy_aimdo block scope completes without rogues")


def test_24_snapref_anima_opt_parity_and_vram():
    import math
    import weakref

    from comfy.ldm.anima.model import Anima
    from comfy.patcher_extension import WrappersMP
    from rtx3050_comfy_opt.rtx3050_opt import snapref_anima_patch

    if not torch.cuda.is_available():
        print("[SKIP] 24. SnapRef Anima parity and VRAM test requires CUDA")
        return

    snapref_dir = os.path.join(COMFY_DIR, "custom_nodes", "snapref")
    if not os.path.isfile(os.path.join(snapref_dir, "__init__.py")):
        print("[SKIP] 24. SnapRef Anima is not installed")
        return

    pkg_name = f"_test_snapref_anima_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(
        pkg_name, os.path.join(snapref_dir, "__init__.py"), submodule_search_locations=[snapref_dir],
    )
    sr = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = sr
    import comfy.model_management as mm
    release_hooks = {name: getattr(mm, name) for name in ("unload_all_models", "soft_empty_cache")}

    try:
        assert snapref_anima_patch.install()
        spec.loader.exec_module(sr)
        assert not hasattr(sr, "_rtx3050_snapref_anima_patched")
        original_factory = sr._make_wrapper
        simple_core = snapref_anima_patch._closure(sr.SnapRefSimple.apply)["core"]
        mix_factory = snapref_anima_patch._closure(sr._mix_apply)["make_wrappers"]

        device = torch.device("cuda", torch.cuda.current_device())
        dim, blocks = 256, 4

        class TestAnima(p2.MiniTrainDIT):
            preprocess_text_embeds = Anima.preprocess_text_embeds

        def make_model():
            return _init_finite(TestAnima(
                max_img_h=16, max_img_w=16, max_frames=12, in_channels=16, out_channels=16,
                patch_spatial=2, patch_temporal=1, concat_padding_mask=False, model_channels=dim,
                num_blocks=blocks, num_heads=4, mlp_ratio=2.0, crossattn_emb_channels=dim,
                pos_emb_cls="rope3d", use_adaln_lora=True, adaln_lora_dim=32,
                operations=comfy.ops.disable_weight_init, device=device, dtype=DTYPE,
            ).eval())

        def make_adapter(dm, style):
            def weights(module):
                return [torch.randn(4, module.in_features, dtype=DTYPE) * 0.03,
                        torch.randn(module.out_features, 4, dtype=DTYPE) * 0.03, 0.5]

            ad = object.__new__(sr._Adapter)
            ad.ref_t, ad.modes = 10, ["cs", "char", "style"]
            ad.mode_embed = torch.randn(3, dim, dtype=DTYPE) * 0.02
            ad.lora, ad.branches, ad.cache, ad._cast = {}, {}, {}, {}
            ad.hooked, ad.block_indices = weakref.WeakSet(), set(range(blocks))
            branch = {}
            for i in range(blocks):
                for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj",
                             "cross_attn.q_proj", "cross_attn.output_proj", "mlp.layer1", "mlp.layer2"):
                    key = f"blocks.{i}.{name}"
                    module = dm.get_submodule(key)
                    ad.lora[key] = {"ref": weights(module)}
                    if name.startswith("self_attn"):
                        ad.lora[key]["tgt"] = weights(module)
                    if style:
                        branch[key] = weights(module)
            if style:
                ad.branches["style"] = {"stream": "ref", "modes": ["style"], "modules": branch}
            return ad

        def clone_adapter(ad):
            copy = object.__new__(sr._Adapter)
            copy.__dict__.update(vars(ad), hooked=weakref.WeakSet(), cache={}, _cast={})
            return copy

        def run(wrapper, dm, opts, on_target=None):
            calls = []

            def execute(x, ts, ctx, fps, padding_mask, **kwargs):
                calls.append(x.shape[0])
                if on_target is not None:
                    on_target()
                return dm._forward(x, ts, ctx, fps, padding_mask, **kwargs)

            execute.class_obj = dm
            output = wrapper(execute, x, ts, ctx, transformer_options=opts.copy())
            return output, calls

        def register(wrapper):
            patcher = mp.ModelPatcher(nn.Module(), device, torch.device("cpu"))
            patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, sr.WRAPPER_KEY, wrapper)
            return patcher.get_wrappers(WrappersMP.DIFFUSION_MODEL, sr.WRAPPER_KEY)[0]

        x = torch.randn(2, 16, 1, 8, 8, device=device, dtype=DTYPE)
        ts = torch.full((2,), 0.5, device=device)
        ctx = torch.randn(2, 8, dim, device=device, dtype=DTYPE)
        refs = [torch.randn(1, 16, 1, 8, size, dtype=DTYPE) for size in (8, 12)]
        cond = (torch.randn(1, 8, dim, dtype=DTYPE), {})
        opts = {"cond_or_uncond": [0, 1]}
        scenarios = [
            ("Mix", None, True, [1.0, 0.65], None, False, opts, [2]),
            ("Mix Style only", None, True, [1.0], None, False, opts, [2]),
            ("v2a/CS", "cs", False, [1.0], None, False, opts, [1, 1]),
            ("v2s Style", "style", True, [1.0], None, False, opts, [1, 1]),
            ("Fidelity", "style", True, [1.0], math.log(0.4), False, opts, [2]),
            ("Weighted references", "cs", False, [1.0, 0.65], None, False, opts, [1, 1]),
            ("Reference in uncond", "style", True, [1.0], None, True, opts, [2]),
            ("Reference guidance extra call", "cs", False, [1.0], None, False,
             {**opts, sr.NO_REF_KEY: True}, [2]),
        ]

        with (torch.inference_mode(), patch.object(config, "PATCH_SNAPREF_ANIMA", True),
              patch.object(config, "SNAPREF_ANIMA_BATCH_CFG", True),
              patch.object(config, "SNAPREF_ANIMA_KV_OFFLOAD_MIB", 0.0),
              patch.object(config, "ANIMA_GELU_TANH_FUSE", False),
              patch.object(config, "ANIMA_FUSE_RESIDUAL", False)):
            cases = []
            for label, mode, style, strengths, fidelity, in_uncond, options, split_calls in scenarios:
                base, optimized = make_model(), make_model()
                optimized.load_state_dict(base.state_dict())
                stock_ad = make_adapter(base, style)
                ad = clone_adapter(stock_ad)

                def make(factory_ad):
                    if mode is None:
                        modes = ["char", "style"] if len(strengths) == 2 else ["style"]
                        return mix_factory(factory_ad, refs[:len(modes)], cond, modes, strengths, 0.0)[0]
                    return original_factory(factory_ad, refs[:len(strengths)], cond, mode, in_uncond,
                                            weights=strengths, uncond_bias=fidelity)

                reference, calls = run(make(stock_ad), base, options)
                assert calls == split_calls
                stock_ad.release()
                cases.append((label, optimized, ad, make(ad), options, reference, style, mode))
                del base, stock_ad

            for label, dm, ad, pending, options, expected, style, mode in cases:
                wrapper = register(pending)
                assert simple_core._make_wrapper is sr._make_wrapper and sr._make_wrapper is not original_factory
                assert wrapper is not pending  # The factory ran before the lazy installation.
                dm_block = dm.blocks[0]
                scoped = [part for block in dm.blocks for part in (block.cross_attn, block.mlp)]
                ad.install(dm)
                assert all(not cache_utils.has_custom_forward(part) for part in scoped)
                assert len(dm_block.self_attn.q_proj._forward_hooks) == 1
                with sr._reference_context(dm):
                    assert all(cache_utils.has_custom_forward(part) for part in scoped)
                assert all(not cache_utils.has_custom_forward(part) for part in scoped)

                # Seed a real target cast and verify its GPU storage survives reference encoding.
                target_weight = ad.lora["blocks.0.self_attn.q_proj"]["tgt"]
                target_cast = ad.cast((0, "tgt"), target_weight, x)
                encode_seen = []

                def during_ref(module, args):
                    if sr._STATE["stream"] == "ref":
                        assert all(cache_utils.has_custom_forward(part) for part in scoped)
                        encode_seen.extend(ad._cast)

                def after_encode():
                    assert all(not cache_utils.has_custom_forward(part) for part in scoped)
                    assert ad._cast[(0, "tgt", device, DTYPE)] is target_cast
                    assert all(key[1] == "tgt" for key in ad._cast)

                handle = dm.blocks[1].register_forward_pre_hook(during_ref)
                try:
                    concat_kv = sr._concat_kv

                    def observe_concat(records):
                        after_encode()
                        return concat_kv(records)

                    with patch.object(sr, "_concat_kv", side_effect=observe_concat) as concat:
                        actual, calls = run(wrapper, dm, options, after_encode)
                    assert concat.call_count == 1
                    assert any(key[1] == "ref" and key[-2] == device for key in encode_seen)
                    if style:
                        assert any(key[1:3] == ("branch", "style") for key in encode_seen)
                finally:
                    handle.remove()
                assert calls == [2], (label, calls)
                differences = (actual.float() - expected.float()).abs().flatten(1).amax(1).tolist()
                exact = [torch.equal(got, ref) for got, ref in zip(actual, expected)]
                print(f"  {label}: cond/uncond max_diff={differences}, bit_exact={exact}")
                torch.testing.assert_close(actual, expected, rtol=0.035, atol=0.005, msg=label)

                resident, spans = next(iter(ad.cache.values()))
                if mode is None:
                    first = sr._mix_rules.first_block("style", blocks)
                    totals = [pair[0].shape[1] for pair in resident]
                    prefix = spans[0][1] if len(spans) > 1 else 0
                    assert totals == [prefix] * first + [spans[-1][1]] * (blocks - first)
                payload_bytes = sum(t.numel() * t.element_size() for pair in resident for t in pair)
                assert all(t.device == device for pair in resident for t in pair)
                snapshot = [(k.cpu(), v.cpu()) for k, v in resident]
                del resident
                with patch.object(config, "SNAPREF_ANIMA_KV_OFFLOAD_MIB", payload_bytes / (2 * 1024**2)):
                    warm, _ = run(wrapper, dm, options)
                    torch.testing.assert_close(warm, actual, rtol=0, atol=0)
                    ad.cache.clear()
                    cold, _ = run(wrapper, dm, options, after_encode)
                    torch.testing.assert_close(cold, actual, rtol=0, atol=0)
                    parked, parked_spans = next(iter(ad.cache.values()))
                    assert parked_spans == spans
                    for pair, expected_pair in zip(parked, snapshot):
                        for tensor, expected_tensor in zip(pair, expected_pair):
                            assert tensor.device.type == "cpu" and torch.equal(tensor, expected_tensor)
                ad.release()

    finally:
        for name, original in release_hooks.items():
            setattr(mm, name, original)
        for name in list(sys.modules):
            if name == pkg_name or name.startswith(pkg_name + "."):
                sys.modules.pop(name)
    print("[PASS] 24. SnapRef Anima real-model CFG parity, scoped LoRA hooks, lazy registration and KV offload")


if __name__ == "__main__":
    test_1_anima_nonzero_dropout()
    test_2_anima_multiframe_video()
    test_3_anima_forward_hooks_full()
    test_4_anima_dit_entry_b2_same_and_diff_timesteps()
    test_5_lora_aba_hooks_partial_unload_and_budget()
    test_6_krea2_override_outpatch_and_pe_hit()
    test_7_moss_override_bypass()
    test_8_sdxl_scoped_flags_and_exception_recovery()
    test_9_storage_nested_nfs_mount()
    test_10_regional_compile_branch_isolation_and_prior_patch()
    test_11_triton_jit_failure_fallback()
    test_12_krea2_hooks_instance_patch_nonmutation_and_grad()
    test_13_moss_child_hooks_block_patch_and_grad()
    test_14_sdxl_list_context_nca_count_and_grad()
    test_15_anima_nonmutation_layernorm_hooks_and_preferred_attn()
    test_16_hooks_unavailable_safety_and_subprocess_clean_parity()
    test_17_vae_oom_memory_direct_tiling()
    test_18_public_safe_defaults_and_prestartup_cli_guard()
    test_19_dynamic_ram_vram_scaling()
    test_20_source_hash_guard()
    test_21_cli_fast_disk_and_cpu_signals()
    test_22_snapref_moss_kv_offload_parity_and_lazy_hook()
    test_23_moss_malloc_graph_inplace_safety()
    test_24_snapref_anima_opt_parity_and_vram()
    print("\nALL AVAILABLE REGRESSION TESTS PASSED!")
