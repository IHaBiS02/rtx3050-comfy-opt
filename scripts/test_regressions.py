"""Comprehensive regression test suite covering all edge cases identified in Codex audits.

Tests (on real CUDA GPU + real ComfyUI modules):
  1. Anima Block with non-Identity `output_dropout` (dropout=0.1, eval mode): residual preserved.
  2. Anima Block & FinalLayer with multi-frame video (`T=4, B=2`, single timestep per batch).
  3. Anima forward hooks on `self_attn`, child `output_proj`, and `mlp` (5D `[B,T,H,W,D]` shape + return propagation).
  4. Anima `MiniTrainDIT._forward` entry auto-detecting `B=2` identical vs distinct timesteps.
  5. LoRA A -> B -> A round-trip, same-UUID `patch_hooks()` / `unpatch_hooks()` (`.data.copy_`),
     opaque `weight_function` bypass, `partially_unload` & `unpatch_model` cleanup, and byte-budget eviction.
  6. Krea2 `optimized_attention_override` (text cache bypass + GQA fallback), `attn1_output_patch`
     non-mutation, and PE cache hit vs uncached baseline on odd sizes & multi/varying `ref_latents`.
  7. MOSS-Image `optimized_attention_override` text cache bypass.
  8. SDXL scoped `cudnn.benchmark` & `allow_fp16_accumulation`: normal, already-True, and setter-exception recovery.
  9. `storage_patch._resolve_mount_source` nested NFS/FUSE under NVMe root.
 10. `RTX3050RegionalCompile` branch isolation + preserving distinct pre-existing `object_patches` (apply -> call -> unpatch).
 11. Triton JIT failure runtime fallback numerical parity with PyTorch.
"""

import io
import os
import sys
import uuid
import importlib.util
from unittest.mock import patch

sys.argv = ["main.py", "--use-ck-attention"]
COMFY_DIR = "/run/host/home/justpain02/distrobox/comfyui-home/ComfyUI"
OPT_DIR = "/run/host/home/justpain02/distrobox/comfyui-home/rtx3050-comfy-opt"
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

from rtx3050_comfy_opt.rtx3050_opt import config, nodes, storage_patch, triton_kernels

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
    print("\nALL 11 REGRESSION TESTS PASSED!")
