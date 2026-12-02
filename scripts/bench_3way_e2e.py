#!/usr/bin/env python3
"""3-way full end-to-end ComfyUI benchmark (CLIP + KSampler + VAE Decode + PNG Quality).

Compares three isolated subprocess modes per model:
  1. vanilla_sdpa : No optimization (RTX3050_OPT_ENABLE=0, default PyTorch SDPA)
  2. ck_only      : ComfyUI --use-ck-attention only (RTX3050_OPT_ENABLE=0)
  3. full_opt     : rtx3050-comfy-opt enabled (RTX3050_OPT_ENABLE=1 + --use-ck-attention)

For every run measures:
  - Total end-to-end wall time (CLIP encode + model load + full KSampler + VAE decode)
  - Pure KSampler time & steady-state median s/it (excluding step 0 warmup)
  - VAE decode time
  - Process Peak RAM (Linux /proc/self/status VmHWM in GiB)
  - CUDA Peak VRAM allocated & reserved (MiB)
  - Final PNG quality diff: PSNR (dB), local 11x11 Windowed SSIM, Global SSIM,
    MAE (/255), MaxDiff (/255), and % pixels differing by >8/255 for:
      * full_opt vs vanilla_sdpa
      * full_opt vs ck_only
      * ck_only  vs vanilla_sdpa

Usage:
  python scripts/bench_3way_e2e.py
  python scripts/bench_3way_e2e.py --models sdxl_animagine4,anima_29b_int8 --out-dir ./bench_out
"""

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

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
MODELS_DM = os.path.join(COMFY_DIR, "models/diffusion_models")
MODELS_CKPT = os.path.join(COMFY_DIR, "models/checkpoints")
MODELS_TE = os.path.join(COMFY_DIR, "models/text_encoders")
MODELS_VAE = os.path.join(COMFY_DIR, "models/vae")

POS_PROMPT = (
    "masterpiece, best quality, 1girl, silver hair, purple eyes, detailed anime illustration, "
    "wearing an elegant dark blue evening dress, standing in a moonlit cathedral hall with "
    "stained glass windows, soft cinematic rim lighting, volumetric dust motes, intricate details"
)
NEG_PROMPT = "worst quality, low quality, blurry, bad anatomy, watermark, text, signature"

SPECS = [
    {
        "id": "sdxl_animagine4",
        "label": "SDXL Animagine 4.0 FP16 (1024x1024, 28st, CFG 7.0, euler_a/normal)",
        "kind": "sdxl",
        "model_path": os.path.join(MODELS_CKPT, "animagine-xl-4.0-opt.safetensors"),
        "w": 1024, "h": 1024, "steps": 28, "cfg": 7.0,
        "sampler": "euler_ancestral", "scheduler": "normal",
        "warm_pre": True,
    },
    {
        "id": "anima_v11_int8",
        "label": "Anima v1.1 INT8 (896x1152, 24st, CFG 4.0, er_sde/simple)",
        "kind": "anima",
        "model_path": os.path.join(MODELS_DM, "anima-aesthetic-v1.1-int8convrot.safetensors"),
        "clip_path": os.path.join(MODELS_TE, "qwen_3_06b_base.safetensors"),
        "clip_type": "STABLE_DIFFUSION",
        "vae_path": os.path.join(MODELS_VAE, "qwen_image_vae.safetensors"),
        "w": 896, "h": 1152, "steps": 24, "cfg": 4.0,
        "sampler": "er_sde", "scheduler": "simple",
        "warm_pre": False,
    },
    {
        "id": "anima_29b_int8",
        "label": "Anima 2.9B INT8 (1024x1024, 20st, CFG 4.0, er_sde/sgm_uniform)",
        "kind": "anima",
        "model_path": os.path.join(MODELS_DM, "Anima-2.9B-preview-v1_int8_convrot.safetensors"),
        "clip_path": os.path.join(MODELS_TE, "qwen_3_06b_base.safetensors"),
        "clip_type": "STABLE_DIFFUSION",
        "vae_path": os.path.join(MODELS_VAE, "qwen_image_vae.safetensors"),
        "w": 1024, "h": 1024, "steps": 20, "cfg": 4.0,
        "sampler": "er_sde", "scheduler": "sgm_uniform",
        "warm_pre": False,
    },
    {
        "id": "moss_sft_int8",
        "label": "MOSS-Image SFT INT8 (1024x1024, 20st, CFG 2.5, er_sde/simple)",
        "kind": "moss",
        "model_path": os.path.join(MODELS_DM, "moss_image_sft_int8_convrot.safetensors"),
        "clip_path": os.path.join(MODELS_TE, "qwen3.5_9b_w4a8_gptq.safetensors"),
        "clip_type": "MOSS_IMAGE",
        "vae_path": os.path.join(MODELS_VAE, "flux2-vae.safetensors"),
        "w": 1024, "h": 1024, "steps": 20, "cfg": 2.5,
        "sampler": "er_sde", "scheduler": "simple",
        "warm_pre": False,
    },
    {
        "id": "krea2_raw_int8",
        "label": "Krea 2 Raw INT8 (1024x1024, 16st, CFG 5.5, euler/simple)",
        "kind": "krea2",
        "model_path": os.path.join(MODELS_DM, "tuned/krea2_anime_tuned_raw_int8_convrot.safetensors"),
        "clip_path": os.path.join(MODELS_TE, "qwen3vl_4b_int8_convrot.safetensors"),
        "clip_type": "KREA2",
        "vae_path": os.path.join(MODELS_VAE, "qwen_image_vae.safetensors"),
        "w": 1024, "h": 1024, "steps": 16, "cfg": 5.5,
        "sampler": "euler", "scheduler": "simple",
        "warm_pre": False,
    },
]

MODES = [
    ("vanilla_sdpa", False, False),
    ("ck_only",      True,  False),
    ("full_opt",     True,  True),
]

WORKER_CODE = r"""
import importlib.util, json, os, statistics, sys, time

use_ck = os.environ["USE_CK"] == "1"
enable_opt = os.environ["RTX3050_OPT_ENABLE"] == "1"
argv = ["main.py"]
if use_ck:
    argv.append("--use-ck-attention")
if enable_opt:
    argv.extend(["--feature-flag", "rtx3050_opt"])
sys.argv = argv
sys.path.insert(0, os.environ["COMFY_DIR"])

import numpy as np
from PIL import Image
import torch
import comfy.options
comfy.options.enable_args_parsing()
import comfy.model_management as mm
import comfy.ldm.modules.attention as attn_mod
import comfy.sample
import comfy.sd
import comfy.utils

if mm.comfy_kitchen_attention_enabled() != use_ck:
    raise RuntimeError(
        f"Expected comfy_kitchen_attention_enabled()=={use_ck}, "
        f"got {mm.comfy_kitchen_attention_enabled()} (backend={attn_mod.optimized_attention.__name__})"
    )

def read_vm_hwm_gib():
    hwm_kb = 0
    rss_kb = 0
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    hwm_kb = int(line.split()[1])
                elif line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
    except OSError:
        pass
    return hwm_kb / (1024.0 * 1024.0), rss_kb / (1024.0 * 1024.0)

cfg = json.loads(os.environ["BENCH_SPEC"])

if enable_opt:
    opt_dir = os.environ["OPT_DIR"]
    sp = importlib.util.spec_from_file_location(
        "rtx3050_comfy_opt",
        os.path.join(opt_dir, "__init__.py"),
        submodule_search_locations=[opt_dir],
    )
    mod = importlib.util.module_from_spec(sp)
    sys.modules["rtx3050_comfy_opt"] = mod
    sp.loader.exec_module(mod)

kind = cfg["kind"]
pos_txt = os.environ["POS_PROMPT"]
neg_txt = os.environ["NEG_PROMPT"]

t_all0 = time.perf_counter()

t_clip0 = time.perf_counter()
if kind == "sdxl":
    model, clip, vae, _ = comfy.sd.load_checkpoint_guess_config(
        cfg["model_path"], output_vae=True, output_clip=True
    )
else:
    clip_type = getattr(comfy.sd.CLIPType, cfg["clip_type"])
    clip = comfy.sd.load_clip(ckpt_paths=[cfg["clip_path"]], clip_type=clip_type)
    model = None
    vae = None

def encode_cond(clip_obj, text):
    with torch.inference_mode():
        tokens = clip_obj.tokenize(text)
        return clip_obj.encode_from_tokens_scheduled(tokens)

positive = encode_cond(clip, pos_txt)
negative = encode_cond(clip, neg_txt)
torch.cuda.synchronize()
clip_s = time.perf_counter() - t_clip0

if kind != "sdxl":
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    t_ml0 = time.perf_counter()
    model = comfy.sd.load_diffusion_model(cfg["model_path"])
    model_load_s = time.perf_counter() - t_ml0
else:
    del clip
    mm.soft_empty_cache()
    model_load_s = 0.0

w, h = cfg["w"], cfg["h"]
if kind == "moss":
    latent_img = torch.zeros([1, 128, h // 16, w // 16], device=mm.intermediate_device())
else:
    latent_img = torch.zeros([1, 4, h // 8, w // 8], device=mm.intermediate_device())
latent_img = comfy.sample.fix_empty_latent_channels(model, latent_img)

def run_sample(steps, seed):
    noise = comfy.sample.prepare_noise(latent_img, seed, None)
    marks = []
    def cb(step, x0, x, total_steps):
        torch.cuda.synchronize()
        marks.append(time.perf_counter())
    torch.cuda.synchronize()
    ts0 = time.perf_counter()
    out = comfy.sample.sample(
        model, noise, steps, cfg["cfg"],
        cfg["sampler"], cfg["scheduler"],
        positive, negative, latent_img,
        denoise=1.0, disable_noise=False, start_step=None, last_step=None,
        force_full_denoise=False, noise_mask=None, callback=cb,
        disable_pbar=True, seed=seed,
    )
    torch.cuda.synchronize()
    tot = time.perf_counter() - ts0
    per_step = []
    prev = ts0
    for m in marks:
        per_step.append(m - prev)
        prev = m
    return tot, per_step, out

warm_pre_s = 0.0
if cfg.get("warm_pre", False):
    t_wp0 = time.perf_counter()
    run_sample(2, cfg["seed"] + 999)
    warm_pre_s = time.perf_counter() - t_wp0

torch.cuda.reset_peak_memory_stats()
ksampler_s, per_step, samples = run_sample(cfg["steps"], cfg["seed"])
peak_vram_alloc_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
peak_vram_resv_mib = torch.cuda.max_memory_reserved() / (1024 * 1024)

del model
mm.unload_all_models()
mm.soft_empty_cache()

t_vae0 = time.perf_counter()
if vae is None:
    sd_vae = comfy.utils.load_torch_file(cfg["vae_path"])
    vae = comfy.sd.VAE(sd=sd_vae)
with torch.inference_mode():
    decoded = vae.decode(samples)
torch.cuda.synchronize()
vae_s = time.perf_counter() - t_vae0

peak_vram_with_vae_mib = max(peak_vram_alloc_mib, torch.cuda.max_memory_allocated() / (1024 * 1024))

img_t = decoded[0]
if img_t.ndim == 4:
    img_t = img_t[0]
arr = (img_t.clamp(0.0, 1.0).float().cpu().numpy() * 255.0).round().astype(np.uint8)
Image.fromarray(arr).save(os.environ["OUT_PNG"])

total_e2e_s = (time.perf_counter() - t_all0) - warm_pre_s
vm_hwm_gib, _ = read_vm_hwm_gib()
steady_steps = per_step[1:] if len(per_step) > 2 else per_step

res = {
    "attn_backend": attn_mod.optimized_attention.__name__,
    "total_e2e_s": round(total_e2e_s, 2),
    "clip_s": round(clip_s, 2),
    "model_load_s": round(model_load_s, 2),
    "warm_pre_s": round(warm_pre_s, 2),
    "ksampler_s": round(ksampler_s, 2),
    "step0_s": round(per_step[0], 3) if per_step else 0.0,
    "steady_s_it": round(statistics.median(steady_steps), 3),
    "vae_s": round(vae_s, 2),
    "peak_ram_gib": round(vm_hwm_gib, 2),
    "peak_vram_alloc_mib": round(peak_vram_alloc_mib, 0),
    "peak_vram_resv_mib": round(peak_vram_resv_mib, 0),
    "peak_vram_with_vae_mib": round(peak_vram_with_vae_mib, 0),
    "png": os.environ["OUT_PNG"],
}
print("FINAL3WAY_JSON:" + json.dumps(res), flush=True)
"""


def compare_imgs(path_a: str, path_b: str) -> dict:
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float64)
    diff = np.abs(a - b)
    mse = float(np.mean((a - b) ** 2))
    mae = float(np.mean(diff))
    max_diff = float(np.max(diff))
    pct_gt8 = float(np.mean(diff > 8.0) * 100.0)
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)

    mu_a, mu_b = a.mean(), b.mean()
    var_a, var_b = a.var(), b.var()
    cov = float(np.mean((a - mu_a) * (b - mu_b)))
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g_ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))

    ta = torch.from_numpy(a.transpose(2, 0, 1)).unsqueeze(0).float()
    tb = torch.from_numpy(b.transpose(2, 0, 1)).unsqueeze(0).float()
    mu1 = F.avg_pool2d(ta, 11, stride=1, padding=5)
    mu2 = F.avg_pool2d(tb, 11, stride=1, padding=5)
    s1_sq = F.avg_pool2d(ta * ta, 11, stride=1, padding=5) - mu1 * mu1
    s2_sq = F.avg_pool2d(tb * tb, 11, stride=1, padding=5) - mu2 * mu2
    s12 = F.avg_pool2d(ta * tb, 11, stride=1, padding=5) - mu1 * mu2
    ssim_map = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1**2 + mu2**2 + c1) * (s1_sq + s2_sq + c2))
    w_ssim = float(ssim_map.mean().item())

    return {
        "psnr_db": round(psnr, 2) if math.isfinite(psnr) else 999.0,
        "win_ssim": round(w_ssim, 4),
        "global_ssim": round(g_ssim, 4),
        "mae_255": round(mae, 2),
        "max_diff_255": round(max_diff, 1),
        "pct_gt8": round(pct_gt8, 2),
    }


def main():
    ap = argparse.ArgumentParser(description="3-way end-to-end ComfyUI benchmark (vanilla_sdpa vs ck_only vs full_opt)")
    ap.add_argument("--models", type=str, default="", help="Comma-separated model IDs to run (default: all installed)")
    ap.add_argument("--out-dir", type=str, default=os.path.join(OPT_DIR, "benchmarks/final_3way"), help="Output directory for PNGs & JSON")
    ap.add_argument("--seed", type=int, default=20261202, help="Sampling seed")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "final_3way_results.json")
    only = {m.strip() for m in args.models.split(",") if m.strip()} if args.models else None
    all_out = []

    for base_spec in SPECS:
        spec = dict(base_spec, seed=args.seed)
        if only and spec["id"] not in only:
            continue
        missing = [
            p for k in ("model_path", "clip_path", "vae_path")
            if (p := spec.get(k)) and not os.path.exists(p)
        ]
        if missing:
            print(f"[SKIP] Missing required file(s): {', '.join(missing)}", flush=True)
            continue

        print(f"\n==================== {spec['label']} ====================", flush=True)
        entry = {"id": spec["id"], "label": spec["label"], "modes": {}, "image_diff": {}}
        for mname, use_ck, en_opt in MODES:
            png_path = os.path.join(args.out_dir, f"{spec['id']}_{mname}.png")
            env = os.environ.copy()
            env["COMFY_DIR"] = COMFY_DIR
            env["OPT_DIR"] = OPT_DIR
            env["USE_CK"] = "1" if use_ck else "0"
            env["RTX3050_OPT_ENABLE"] = "1" if en_opt else "0"
            env["BENCH_SPEC"] = json.dumps(spec)
            env["POS_PROMPT"] = POS_PROMPT
            env["NEG_PROMPT"] = NEG_PROMPT
            env["OUT_PNG"] = png_path

            proc = subprocess.run([sys.executable, "-c", WORKER_CODE], env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"[FAIL] {spec['id']} ({mname}):\n{proc.stderr[-1800:]}", flush=True)
                sys.exit(1)
            lines = [l for l in proc.stdout.splitlines() if l.startswith("FINAL3WAY_JSON:")]
            data = json.loads(lines[-1].split("FINAL3WAY_JSON:", 1)[1])
            entry["modes"][mname] = data
            print(
                f"  [{mname:12s}] ({data['attn_backend']}) E2E={data['total_e2e_s']:6.2f}s | "
                f"KSampler={data['ksampler_s']:6.2f}s (steady={data['steady_s_it']:.3f} s/it) | "
                f"VAE={data['vae_s']:.2f}s | PeakRAM={data['peak_ram_gib']:.2f} GiB | "
                f"PeakVRAM={data['peak_vram_alloc_mib']:.0f} MiB",
                flush=True,
            )

        p_van = entry["modes"]["vanilla_sdpa"]["png"]
        p_ck = entry["modes"]["ck_only"]["png"]
        p_opt = entry["modes"]["full_opt"]["png"]
        entry["image_diff"]["opt_vs_vanilla"] = compare_imgs(p_opt, p_van)
        entry["image_diff"]["opt_vs_ck"] = compare_imgs(p_opt, p_ck)
        entry["image_diff"]["ck_vs_vanilla"] = compare_imgs(p_ck, p_van)
        for k, d in entry["image_diff"].items():
            print(
                f"  [IMG {k:14s}] PSNR={d['psnr_db']:5.2f} dB | WinSSIM={d['win_ssim']:.4f} | "
                f"MAE={d['mae_255']:.2f}/255 | MaxDiff={d['max_diff_255']:.0f} | >8px={d['pct_gt8']:.2f}%",
                flush=True,
            )
        all_out.append(entry)
        with open(out_json, "w") as f:
            json.dump(all_out, f, indent=2)

    print(f"\nSaved complete 3-way benchmark results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
