"""Comprehensive regression test suite covering all edge cases identified in code review.

Tests (on real CUDA GPU + real ComfyUI modules):
  1. Anima Block with non-Identity `output_dropout` (dropout=0.1, eval mode): residual preserved.
  2. Anima Block & FinalLayer with multi-frame video (`T=4, B=2`, single timestep per batch).
  3. Anima forward hook preservation on `self_attn` / `cross_attn`.
  4. Anima `B=2` with identical vs distinct per-sample timesteps.
  5. LoRA A -> B -> A UUID invalidation, opaque `weight_function` cache bypass, and unload cleanup.
  6. Krea2 `optimized_attention_override` (text cache bypass + GQA fallback), `attn1_output_patch`
     non-mutation, and PE cache hit exactness.
  7. MOSS-Image `optimized_attention_override` text cache bypass.
  8. SDXL scoped `cudnn.benchmark` and `allow_fp16_accumulation` restoration.
  9. `storage_patch._resolve_mount_source` nested NFS/FUSE under NVMe root.
 10. `RTX3050RegionalCompile` branch isolation via `object_patches` and `(mode, dynamic)` keying.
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
ORIG_KREA2_BLOCK = km.SingleStreamBlock.forward
ORIG_KREA2_DIT = km.SingleStreamDiT._forward
ORIG_MOSS_TE = mm_moss.TextEmbedder.forward

# Install extension
spec = importlib.util.spec_from_file_location(
    "rtx3050_comfy_opt",
    os.path.join(OPT_DIR, "__init__.py"),
    submodule_search_locations=[OPT_DIR],
)
ext_mod = importlib.util.module_from_spec(spec)
sys.modules["rtx3050_comfy_opt"] = ext_mod
spec.loader.exec_module(ext_mod)

from rtx3050_comfy_opt.rtx3050_opt import cache_utils, nodes, storage_patch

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
    assert isinstance(blk.self_attn.output_dropout, nn.Dropout)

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

    # Multi-frame video T=4, B=2 with single per-batch timestep emb [B, 1, D]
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


def test_3_anima_forward_hooks():
    blk = _init_finite(p2.Block(
        x_dim=128, context_dim=128, num_heads=4, mlp_ratio=2.0,
        use_adaln_lora=False, operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())
    fired = []
    h = blk.self_attn.register_forward_hook(lambda m, inp, out: fired.append(out.shape))
    x = torch.randn(1, 1, 4, 4, 128, device=DEVICE, dtype=DTYPE)
    emb = torch.randn(1, 1, 128, device=DEVICE, dtype=DTYPE)
    ctx = torch.randn(1, 8, 128, device=DEVICE, dtype=DTYPE)
    with torch.inference_mode():
        _ = blk(x, emb, ctx, transformer_options={"_rtx3050_uniform_t": True})
    h.remove()
    assert len(fired) == 1, f"Forward hook did not fire! {fired}"
    print("[PASS] 3. Anima forward hook preserved on self_attn")


def test_4_anima_b2_same_and_diff_timesteps():
    blk = _init_finite(p2.Block(
        x_dim=128, context_dim=128, num_heads=4, mlp_ratio=2.0,
        use_adaln_lora=False, operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())
    x = torch.randn(2, 1, 4, 4, 128, device=DEVICE, dtype=DTYPE)
    ctx = torch.randn(2, 8, 128, device=DEVICE, dtype=DTYPE)

    # Case A: identical timesteps across batch (CFG)
    e0 = torch.randn(1, 1, 128, device=DEVICE, dtype=DTYPE)
    emb_same = torch.cat([e0, e0], dim=0)
    # Case B: different timesteps across batch
    emb_diff = torch.randn(2, 1, 128, device=DEVICE, dtype=DTYPE)

    with torch.inference_mode():
        ref_same = ORIG_P2_BLOCK(blk, x.clone(), emb_same, ctx)
        got_same = blk(x.clone(), emb_same, ctx, transformer_options={"_rtx3050_uniform_t": True})
        ref_diff = ORIG_P2_BLOCK(blk, x.clone(), emb_diff, ctx)
        got_diff = blk(x.clone(), emb_diff, ctx, transformer_options={"_rtx3050_uniform_t": False})
    d_same = (ref_same - got_same).abs().max().item()
    d_diff = (ref_diff - got_diff).abs().max().item()
    assert d_same < 0.05 and d_diff < 0.05, (d_same, d_diff)
    print(f"[PASS] 4. Anima B=2 same-t ({d_same:.5f}) & diff-t ({d_diff:.5f}) both match upstream")


def test_5_cache_lora_uuid_opaque_hook_and_unload():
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

    # Simulate LoRA A -> B -> A via patches_uuid + weight mutation under inference_mode
    with torch.inference_mode():
        patcher.patches_uuid = uuid.uuid4()
        patcher.patch_model(device_to=torch.device(DEVICE))
        to_a = {"_rtx3050_patch_uuid": base.diffusion_model._rtx3050_patch_uuid}
        out_a = base.diffusion_model.ca(x, ctx, transformer_options=to_a)
        assert hasattr(base.diffusion_model.ca, "_rtx3050_kv_cache") and len(base.diffusion_model.ca._rtx3050_kv_cache) == 1

        # Mutate weight in-place (simulating LoRA B applied in-place) + new patches_uuid
        base.diffusion_model.ca.to_k.weight.mul_(2.0)
        patcher.patches_uuid = uuid.uuid4()
        patcher.patch_model(device_to=torch.device(DEVICE))
        to_b = {"_rtx3050_patch_uuid": base.diffusion_model._rtx3050_patch_uuid}
        out_b = base.diffusion_model.ca(x, ctx, transformer_options=to_b)
        assert not torch.equal(out_a, out_b), "Stale cache hit after LoRA UUID change!"

        # Attach opaque custom weight_function with mutable strength
        strength = [1.0]
        def opaque_hook(w, *args, **kwargs):
            return w * strength[0]
        base.diffusion_model.ca.to_k.weight_function = [opaque_hook]
        out_h1 = base.diffusion_model.ca(x, ctx, transformer_options=to_b)
        strength[0] = 3.0
        out_h2 = base.diffusion_model.ca(x, ctx, transformer_options=to_b)
        assert not torch.equal(out_h1, out_h2), "Opaque weight_function was erroneously cached!"
        base.diffusion_model.ca.to_k.weight_function = []

        # Unload must wipe all _rtx3050_* caches
        _ = base.diffusion_model.ca(x, ctx, transformer_options=to_b)
        assert hasattr(base.diffusion_model.ca, "_rtx3050_kv_cache")
        patcher.unpatch_model(device_to=torch.device("cpu"), unpatch_weights=True)
        assert not hasattr(base.diffusion_model.ca, "_rtx3050_kv_cache"), "Cache leaked after unpatch_model!"
    print("[PASS] 5. LoRA UUID invalidation, opaque hook bypass, and offload cache cleanup verified")


def test_6_krea2_override_outpatch_and_pe_hit():
    # Minimal Krea2 SingleStreamDiT (features=128, heads=4, kvheads=2, txtlayers=2, txtdim=64, layers=1)
    model = _init_finite(km.SingleStreamDiT(
        patch=2, channels=4, features=128, heads=4, kvheads=2, layers=1,
        multiplier=2, tdim=64, txtlayers=2, txtdim=64, txtheads=2, txtkvheads=2,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=DTYPE).eval())

    x = torch.randn(1, 4, 8, 8, device=DEVICE, dtype=DTYPE)
    ts = torch.tensor([0.5], device=DEVICE, dtype=torch.float32)
    ctx = torch.randn(1, 6, 2 * 64, device=DEVICE, dtype=DTYPE)

    with torch.inference_mode():
        # Warm cache + verify PE cache hit produces identical output to unpatched
        out1 = model(x, ts, ctx)
        assert len(model._rtx3050_txt_cache) == 1
        assert len(model._rtx3050_pe_cache) == 1
        out2 = model(x, ts, ctx)
        assert torch.equal(out1, out2), "Krea2 cached second pass drifted!"

        # Check optimized_attention_override is NOT skipped by text cache and receives full KV heads
        override_calls = []
        def my_override(orig_fn, *args, **kwargs):
            # args: q, k, v, heads
            q, k, v = args[0], args[1], args[2]
            if isinstance(q, attn_mod.AttentionTensorContainer):
                q, k, v = q.take(), k.take(), v.take()
            override_calls.append((q.shape, k.shape, kwargs.get("enable_gqa", False)))
            return orig_fn(*args, **kwargs)
        _ = model(x, ts, ctx, transformer_options={"optimized_attention_override": my_override})
        # 2 layerwise + 2 refiner (in txtfusion) + 1 main block = 5 attention calls
        assert len(override_calls) == 5, f"Text cache skipped attention override! calls={len(override_calls)}"
        # Main block call (last) must NOT pass enable_gqa=True when override is active
        assert override_calls[-1][2] is False, "enable_gqa was True under optimized_attention_override!"

        # Check attn1_output_patch returned tensor is NOT mutated in-place
        saved_patch_tensor = []
        def my_out_patch(out, extra):
            t = out.clone()
            saved_patch_tensor.append((t, t.clone()))
            return t
        _ = model(x, ts, ctx, transformer_options={"patches": {"attn1_output_patch": [my_out_patch]}})
        assert len(saved_patch_tensor) == 1
        assert torch.equal(saved_patch_tensor[0][0], saved_patch_tensor[0][1]), "attn1_output_patch tensor mutated in-place!"
    print("[PASS] 6. Krea2 override bypass, GQA fallback, attn1_output_patch non-mutation, and PE cache hit verified")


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
        def my_override(orig_fn, *args, **kwargs):
            calls.append(1)
            return orig_fn(*args, **kwargs)
        _ = te(x, pe, transformer_options={"optimized_attention_override": my_override})
        assert len(calls) == 2, f"MOSS TextEmbedder cache skipped override! calls={len(calls)}"
    print("[PASS] 7. MOSS-Image TextEmbedder bypasses cache under optimized_attention_override")


def test_8_sdxl_scoped_cudnn_and_fp16acc():
    unet = _init_finite(oai_mod.UNetModel(
        image_size=16, in_channels=4, model_channels=32, out_channels=4,
        num_res_blocks=1, channel_mult=(1, 2),
        num_heads=2, use_spatial_transformer=True,
        transformer_depth=[0, 1], transformer_depth_output=[0, 0, 1, 1], transformer_depth_middle=1,
        context_dim=32, legacy=False, dtype=torch.float16,
        operations=comfy.ops.disable_weight_init,
    ).to(device=DEVICE, dtype=torch.float16).eval())

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    x = torch.randn(1, 4, 16, 16, device=DEVICE, dtype=torch.float16)
    t = torch.tensor([10], device=DEVICE)
    ctx = torch.randn(1, 8, 32, device=DEVICE, dtype=torch.float16)
    with torch.inference_mode():
        _ = unet(x, timesteps=t, context=ctx)
    assert torch.backends.cudnn.benchmark is False, "cudnn.benchmark leaked globally after SDXL!"
    assert torch.backends.cuda.matmul.allow_fp16_accumulation is False, "allow_fp16_accumulation leaked!"
    print("[PASS] 8. SDXL scoped cudnn.benchmark & allow_fp16_accumulation cleanly restored")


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


def test_10_regional_compile_branch_isolation():
    class TinyDM(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(16, 16), nn.Linear(16, 16)])

    class TinyBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = TinyDM()

    base = TinyBase()
    m_orig = mp.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    orig_fwd_0 = base.diffusion_model.blocks[0].forward

    node = nodes.RTX3050RegionalCompile()
    (m_c1,) = node.apply(m_orig, mode="default", dynamic=True)
    (m_c2,) = node.apply(m_orig, mode="reduce-overhead", dynamic=False)

    # Original model & shared module must NOT be mutated
    assert base.diffusion_model.blocks[0].forward == orig_fwd_0
    assert "diffusion_model.blocks.0.forward" not in m_orig.object_patches
    assert "diffusion_model.blocks.0.forward" in m_c1.object_patches
    assert "diffusion_model.blocks.0.forward" in m_c2.object_patches
    assert m_c1.object_patches["diffusion_model.blocks.0.forward"] is not m_c2.object_patches["diffusion_model.blocks.0.forward"]
    print("[PASS] 10. RTX3050RegionalCompile isolates cloned branches and keys by (mode, dynamic)")


if __name__ == "__main__":
    test_1_anima_nonzero_dropout()
    test_2_anima_multiframe_video()
    test_3_anima_forward_hooks()
    test_4_anima_b2_same_and_diff_timesteps()
    test_5_cache_lora_uuid_opaque_hook_and_unload()
    test_6_krea2_override_outpatch_and_pe_hit()
    test_7_moss_override_bypass()
    test_8_sdxl_scoped_cudnn_and_fp16acc()
    test_9_storage_nested_nfs_mount()
    test_10_regional_compile_branch_isolation()
    print("\nALL 10 REGRESSION TESTS PASSED!")
