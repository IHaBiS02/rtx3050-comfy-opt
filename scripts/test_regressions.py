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
import os
import sys
import uuid
import subprocess
import importlib.util
from unittest.mock import patch

sys.argv = ["main.py", "--use-ck-attention"]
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

from rtx3050_comfy_opt.rtx3050_opt import cache_utils, config, nodes, storage_patch, triton_kernels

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
    attn = model.blocks[0].attn
    attn.qknorm.qnorm.scale.requires_grad_(True)
    attn.qknorm.knorm.scale.requires_grad_(True)
    attn.zero_grad(set_to_none=True)
    x_g = torch.randn(1, 16, 128, device=DEVICE, dtype=DTYPE, requires_grad=True)
    pos_g = torch.zeros(1, 16, 3, device=DEVICE, dtype=torch.float32)
    freqs_g = model.pe_embedder(pos_g)
    with torch.enable_grad():
        out_g = attn(x_g, freqs=freqs_g)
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

    orig_avail = triton_kernels.TRITON_AVAILABLE
    try:
        with patch.object(triton_kernels, "_silu_mul_inplace_kernel", _FailingKernel()):
            out_silu = triton_kernels.fused_silu_mul_inplace(x.clone(), g, use_triton=True)
        assert triton_kernels.TRITON_AVAILABLE is False, "Triton should auto-disable after JIT failure"
        out_geglu = triton_kernels.fused_geglu_packed(x, use_triton=True)
        assert torch.allclose(out_silu, ref_silu, atol=1e-3)
        assert torch.allclose(out_geglu, ref_geglu, atol=1e-3)
    finally:
        triton_kernels.TRITON_AVAILABLE = orig_avail
    print("[PASS] 11. Triton runtime JIT failure falls back cleanly to PyTorch with numerical parity")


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
        # Verify caller input tensor is NEVER mutated in-place (both fused and non-fused)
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

        # Verify attn.forward instance patch & hooks run even when KREA2_FUSE_RESIDUAL=True
        base_out = blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True})
        inst_calls = []
        orig_bound = blk.attn.forward
        blk.attn.forward = lambda *a, **kw: (inst_calls.append(1), orig_bound(*a, **kw) * 1.5)[1]
        patched_out = blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True})
        del blk.attn.__dict__["forward"]
        assert len(inst_calls) == 1 and not torch.equal(base_out, patched_out), "Krea2 attn.forward instance patch skipped!"

        # Verify hooks on attn, qknorm.qnorm, prenorm, and mlp all execute and affect output
        seen = {"attn": 0, "qnorm": 0, "mlp": 0, "prenorm": 0}
        h_a = blk.attn.register_forward_hook(lambda m, i, o: (seen.__setitem__("attn", seen["attn"] + 1), o * 1.25)[1])
        h_q = blk.attn.qknorm.qnorm.register_forward_hook(lambda m, i, o: (seen.__setitem__("qnorm", seen["qnorm"] + 1), o * 1.25)[1])
        h_m = blk.mlp.register_forward_hook(lambda m, i, o: (seen.__setitem__("mlp", seen["mlp"] + 1), o * 1.25)[1])
        h_p = blk.prenorm.register_forward_hook(lambda m, i, o: (seen.__setitem__("prenorm", seen["prenorm"] + 1), o)[1])
        hooked_out = blk(x.clone(), vec, freqs, transformer_options={"_rtx3050_uniform_t": True})
        h_a.remove(); h_q.remove(); h_m.remove(); h_p.remove()
        assert all(v == 1 for v in seen.values()), f"Krea2 block hooks skipped: {seen}"
        assert not torch.equal(base_out, hooked_out)

        # Verify txtfusion child forward hook bypasses text cache even AFTER warmup!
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

    # Verify full block autograd under torch.enable_grad() (in_training=False)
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
    print("[PASS] 12. Krea2 hooks, attn.forward patch, text child hook bypass, non-mutation & block autograd verified")


def test_13_moss_child_hooks_block_patch_and_grad():
    te = _init_finite(mm_moss.TextEmbedder(
        text_dim=64, dim=128, ffn_dim=128, num_heads=4,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())
    x = torch.randn(1, 6, 64, device=DEVICE, dtype=DTYPE)
    pe = torch.randn(1, 6, 1, 16, 2, 2, device=DEVICE, dtype=torch.float32)

    with torch.inference_mode():
        # Warm cache first, then attach hook to child `te.proj`
        out_warm = te(x, pe, transformer_options={})
        assert len(te._rtx3050_te_cache) == 1
        proj_calls = []
        h_proj = te.proj.register_forward_hook(lambda m, i, o: (proj_calls.append(1), o * 2.0)[1])
        out_hooked = te(x, pe, transformer_options={})
        h_proj.remove()
        assert len(proj_calls) == 1 and not torch.equal(out_warm, out_hooked), "MOSS TextEmbedder cache skipped child proj hook!"

    # Verify Block.proj["o"] forward hook & instance patch run when MOSS_FUSE_ATTN_RESIDUAL=True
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

    # Verify situ & situ_eager autograd under torch.enable_grad() (in_training=False)
    h_g = torch.randn(2, 16, 64, device=DEVICE, dtype=DTYPE, requires_grad=True)
    g_g = torch.randn(2, 16, 64, device=DEVICE, dtype=DTYPE, requires_grad=True)
    p_g = torch.randn(2, 16, 128, device=DEVICE, dtype=DTYPE, requires_grad=True)
    with torch.enable_grad():
        mm_moss.situ(h_g, g_g).float().sum().backward()
        comfy.ops.INPUT_ACT_EAGER["situ"](p_g).float().sum().backward()
    assert h_g.grad is not None and g_g.grad is not None and p_g.grad is not None
    print("[PASS] 13. MOSS TextEmbedder child hook bypass, Block.proj['o'] hook, and situ autograd verified")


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

    # 2. Verify n_ca counts ONLY attn2 (equals BasicTransformerBlock count, HALF of total CrossAttention count!)
    expected_attn2 = sum(
        1 for m in unet.modules()
        if isinstance(m, attn_mod.BasicTransformerBlock) and isinstance(getattr(m, "attn2", None), attn_mod.CrossAttention)
    )
    total_ca = sum(1 for m in unet.modules() if isinstance(m, attn_mod.CrossAttention))
    assert total_ca == 2 * expected_attn2 and expected_attn2 > 0
    assert unet._rtx3050_num_ca == expected_attn2, f"n_ca double-counted attn1: got {unet._rtx3050_num_ca}, expected {expected_attn2}"

    # 3. Verify GEGLU & CrossAttention autograd under torch.enable_grad() (in_training=False)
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
    print(f"[PASS] 14. SDXL list context, attn2-only n_ca ({unet._rtx3050_num_ca} vs {total_ca} total), and GEGLU/CA autograd verified")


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
        # Verify caller input x is NEVER mutated on fused, non-fused, or non-Identity dropout branches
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

        # Verify LayerNorm hooks fire on Block & FinalLayer
        ln_seen = {"sa": 0, "ca": 0, "mlp": 0, "fin": 0}
        h1 = blk.layer_norm_self_attn.register_forward_hook(lambda m, i, o: ln_seen.__setitem__("sa", ln_seen["sa"] + 1))
        h2 = blk.layer_norm_cross_attn.register_forward_hook(lambda m, i, o: ln_seen.__setitem__("ca", ln_seen["ca"] + 1))
        h3 = blk.layer_norm_mlp.register_forward_hook(lambda m, i, o: ln_seen.__setitem__("mlp", ln_seen["mlp"] + 1))
        h4 = fin.layer_norm.register_forward_hook(lambda m, i, o: ln_seen.__setitem__("fin", ln_seen["fin"] + 1))
        _ = blk(x.clone(), emb, ctx, transformer_options={"_rtx3050_uniform_t": True})
        _ = fin(x.clone(), emb)
        h1.remove(); h2.remove(); h3.remove(); h4.remove()
        assert all(v == 1 for v in ln_seen.values()), f"Anima LayerNorm hooks skipped: {ln_seen}"

        # Verify checkpoint-specified preferred_attention.function is HONORED (not bypassed to SDPA!) on Anima & SDXL
        pref_calls = []

        class _FakePreferredAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.function = self._fn

            def _fn(self, q, k, v, heads, *args, **kwargs):
                pref_calls.append("custom_preferred")
                return attn_mod.attention_pytorch(q, k, v, heads, *args, **kwargs)

        fake_pref = _FakePreferredAttn()
        # Anima Cross-Attention (Lk=8 <= 512, Lq=16 != Lk -> normally triggers hybrid SDPA)
        q_a = torch.randn(1, 16, 4, 32, device=DEVICE, dtype=DTYPE)
        k_a = torch.randn(1, 8, 4, 32, device=DEVICE, dtype=DTYPE)
        v_a = torch.randn(1, 8, 4, 32, device=DEVICE, dtype=DTYPE)
        _ = p2.torch_attention_op(q_a, k_a, v_a, preferred_attention=fake_pref)
        assert len(pref_calls) == 1, "Anima hybrid attention bypassed preferred_attention.function!"

        # SDXL CrossAttention (Lk=8 <= 256 -> normally triggers hybrid SDPA)
        ca = _init_finite(attn_mod.CrossAttention(64, context_dim=64, heads=4, dim_head=16, operations=comfy.ops.disable_weight_init).to(device=DEVICE, dtype=torch.float16).eval())
        ca.comfy_attention = fake_pref
        _ = ca(torch.randn(1, 16, 64, device=DEVICE, dtype=torch.float16), context=torch.randn(1, 8, 64, device=DEVICE, dtype=torch.float16))
        assert len(pref_calls) == 2, "SDXL hybrid attention bypassed preferred_attention.function!"
    print("[PASS] 15. Anima non-mutation, LayerNorm hooks, and Anima/SDXL preferred_attention.function verified")


def test_16_hooks_unavailable_safety_and_subprocess_clean_parity():
    # Part A: build_weight_signature returns None when autograd is enabled OR ModelPatcher hooks are not installed
    lin = nn.Linear(16, 16).to(DEVICE)
    with torch.enable_grad():
        assert cache_utils.build_weight_signature((lin,), None) is None, "Cache signature allowed under enable_grad!"
    with torch.inference_mode():
        prev_installed = cache_utils._HOOKS_INSTALLED
        try:
            cache_utils._HOOKS_INSTALLED = False
            assert cache_utils.build_weight_signature((lin,), None) is None, "Cache signature allowed without patcher hooks!"
        finally:
            cache_utils._HOOKS_INSTALLED = prev_installed
        assert cache_utils.build_weight_signature((lin,), None) is not None

    # Part B: True clean unpatched (RTX3050_OPT_ENABLE=0) vs patched (RTX3050_OPT_ENABLE=1) subprocess parity
    # on Anima MiniTrainDIT, Krea2 SingleStreamDiT, and SDXL UNetModel (zero shared in-process state!)
    worker_code = r"""
import os, sys, json, importlib.util
sys.argv = ["main.py", "--use-ck-attention"]
sys.path.insert(0, os.environ["COMFY_DIR"])
import torch, torch.nn as nn
import comfy.ops
import comfy.ldm.cosmos.predict2 as p2
import comfy.ldm.krea2.model as km
import comfy.ldm.modules.diffusionmodules.openaimodel as oai_mod

if os.environ.get("RTX3050_OPT_ENABLE") == "1":
    opt_dir = os.environ["OPT_DIR"]
    spec = importlib.util.spec_from_file_location("rtx3050_comfy_opt", os.path.join(opt_dir, "__init__.py"), submodule_search_locations=[opt_dir])
    m = importlib.util.module_from_spec(spec)
    sys.modules["rtx3050_comfy_opt"] = m
    spec.loader.exec_module(m)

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
    # 1. Anima MiniTrainDIT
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
    # Run twice so 2nd pass exercises KV cache hit
    _ = anima._forward(xa, ta, ca)
    ya = anima._forward(xa, ta, ca).float().cpu()
    out["anima"] = ya.flatten()[:32].tolist()

    # 2. Krea2 SingleStreamDiT
    krea = init_det(km.SingleStreamDiT(
        patch=2, channels=4, features=128, heads=4, kvheads=2, layers=2,
        multiplier=2, tdim=64, txtlayers=2, txtdim=64, txtheads=2, txtkvheads=2,
        operations=comfy.ops.disable_weight_init,
    ).to("cuda", torch.bfloat16).eval())
    torch.manual_seed(88)
    xk = torch.randn(2, 4, 8, 8, device="cuda", dtype=torch.bfloat16)
    ck = torch.randn(2, 6, 128, device="cuda", dtype=torch.bfloat16)
    tk = torch.tensor([0.5, 0.5], device="cuda", dtype=torch.float32)
    _ = krea(xk, tk, ck)
    yk = krea(xk, tk, ck).float().cpu()
    out["krea2"] = yk.flatten()[:32].tolist()

    # 3. SDXL UNetModel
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
    _ = sdxl(xs, timesteps=ts, context=cs)
    ys = sdxl(xs, timesteps=ts, context=cs).float().cpu()
    out["sdxl"] = ys.flatten()[:32].tolist()

print("PARITY_JSON:" + json.dumps(out))
"""
    import json
    results = {}
    for flag in ("0", "1"):
        env = os.environ.copy()
        env["COMFY_DIR"] = COMFY_DIR
        env["OPT_DIR"] = OPT_DIR
        env["RTX3050_OPT_ENABLE"] = flag
        proc = subprocess.run([sys.executable, "-c", worker_code], env=env, capture_output=True, text=True, check=True)
        line = [l for l in proc.stdout.splitlines() if l.startswith("PARITY_JSON:")][-1]
        results[flag] = json.loads(line.split("PARITY_JSON:", 1)[1])

    for name, tol in (("anima", 0.05), ("krea2", 0.05), ("sdxl", 0.03)):
        a = torch.tensor(results["0"][name])
        b = torch.tensor(results["1"][name])
        diff = (a - b).abs().max().item()
        assert diff < tol, f"Subprocess clean-vs-patched parity failed for {name}: max_diff={diff}"
    print("[PASS] 16. Patcher-hook-absent safe bypass & subprocess clean-vs-patched parity (Anima, Krea2, SDXL) verified")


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
    print("\nALL 16 REGRESSION TESTS PASSED!")
