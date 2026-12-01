"""Prestartup CLI tuning hook for rtx3050-comfy-opt.

Executed by ComfyUI/main.py BEFORE `torch` and `comfy.model_management` are
imported. Must NOT import torch.

Automatically applies empirically verified RTX 3050 Laptop (gpu-unlock, 30GB RAM)
runtime flags when installed via ComfyUI-Manager so users don't have to edit
their launch scripts:
  - Strips `fp16_accumulation` from `--fast` (unlocks native BF16 path, +36~48% on Anima).
  - Enables `--disable-pinned-memory` (frees 15.2GB RAM for Linux page cache + NVMe fast_disk,
    eliminating 96~99% of Krea2 swap page faults).
  - Enables `--use-ck-attention` if no other attention backend flag was specified.

Each behavior can be toggled off via RTX3050_OPT_* environment variables.
"""

import logging
import os


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ("0", "false", "no", "off", "")


def _apply_prestartup_args():
    if not _env_bool("RTX3050_OPT_ENABLE", True):
        return
    if not _env_bool("RTX3050_OPT_PRESTARTUP", True):
        return

    try:
        from comfy.cli_args import PerformanceFeature, args
    except Exception as e:
        logging.warning("[rtx3050_comfy_opt] Prestartup could not access comfy.cli_args: %s", e)
        return

    changes = []

    if _env_bool("RTX3050_OPT_DISABLE_FP16_ACC", True):
        if isinstance(args.fast, set) and PerformanceFeature.Fp16Accumulation in args.fast:
            args.fast.discard(PerformanceFeature.Fp16Accumulation)
            changes.append("removed --fast fp16_accumulation (BF16 native path)")

    if _env_bool("RTX3050_OPT_DISABLE_PINNED", True):
        if not args.disable_pinned_memory:
            args.disable_pinned_memory = True
            changes.append("enabled --disable-pinned-memory (OS page cache + fast_disk)")

    if _env_bool("RTX3050_OPT_AUTO_CK_ATTN", True):
        explicit_attn = any(
            (
                getattr(args, "use_split_cross_attention", False),
                getattr(args, "use_quad_cross_attention", False),
                getattr(args, "use_pytorch_cross_attention", False),
                getattr(args, "use_sage_attention", False),
                getattr(args, "use_flash_attention", False),
                getattr(args, "use_ck_attention", False),
            )
        )
        if not explicit_attn:
            args.use_ck_attention = True
            changes.append("enabled --use-ck-attention")

    if changes:
        logging.info("[rtx3050_comfy_opt] Prestartup auto-tuned CLI args: %s", "; ".join(changes))
    else:
        logging.info("[rtx3050_comfy_opt] Prestartup active (CLI args already optimal).")


_apply_prestartup_args()
