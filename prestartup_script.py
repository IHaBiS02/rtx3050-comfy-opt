"""Prestartup CLI tuning hook for rtx3050-comfy-opt.

Executed by ComfyUI/main.py BEFORE `torch` and `comfy.model_management` are
imported. Must NOT import torch.

Public-safe default:
  When installed on an arbitrary GPU/system without explicit opt-in, this hook
  leaves all user-supplied ComfyUI CLI flags untouched so it never silently
  alters `--fast` or attention backend choices on other GPUs.

RTX 3050 Laptop (`gpu-unlock`) CLI preset:
  Pass `--feature-flag rtx3050_opt` on the ComfyUI launch command line
  (or set `RTX3050_OPT_PROFILE=rtx3050`) to enable the verified laptop preset:
    - Strips `fp16_accumulation` from `--fast` (unlocks native BF16 path for Anima;
      `sdxl_patch` restores fp16_accumulation scoped strictly to SDXL UNet).
    - Enables `--use-ck-attention` if no other attention backend flag was specified.

Pinned RAM capping (`MAX_PINNED_MEMORY`) is handled dynamically at runtime in
`storage_patch.py` based on GPU VRAM and system RAM (`--disable-pinned-memory`
is NOT forced by default unless `RTX3050_OPT_DISABLE_PINNED=1` is set).

Every individual behavior can also be toggled via `RTX3050_OPT_*` env vars.
"""

import importlib.util
import logging
import os


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ("0", "false", "no", "off", "")


def _load_hw_detect():
    hw_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rtx3050_opt", "hw_detect.py")
    spec = importlib.util.spec_from_file_location("_rtx3050_prestartup_hw_detect", hw_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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

    hw_detect = None
    try:
        hw_detect = _load_hw_detect()
    except Exception as e:
        logging.debug("[rtx3050_comfy_opt] Prestartup hw_detect load failed: %s", e)

    signals = hw_detect.get_cli_opt_signals(args) if hw_detect is not None else {}
    env_profile = os.environ.get("RTX3050_OPT_PROFILE", "").strip().lower()
    if signals.get("rtx3050_profile") is not None:
        rtx3050_profile = bool(signals["rtx3050_profile"])
    else:
        rtx3050_profile = env_profile in ("rtx3050", "rtx3050_opt", "laptop")

    changes = []

    if _env_bool("RTX3050_OPT_DISABLE_FP16_ACC", rtx3050_profile):
        if isinstance(args.fast, set) and PerformanceFeature.Fp16Accumulation in args.fast:
            args.fast.discard(PerformanceFeature.Fp16Accumulation)
            changes.append("removed --fast fp16_accumulation (BF16 native path)")

    if _env_bool("RTX3050_OPT_DISABLE_PINNED", False):
        if not args.disable_pinned_memory:
            args.disable_pinned_memory = True
            changes.append("enabled --disable-pinned-memory (explicit override)")

    if _env_bool("RTX3050_OPT_AUTO_CK_ATTN", rtx3050_profile):
        explicit_attn = bool(signals.get("explicit_attn", False)) or any(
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
        logging.info(
            "[rtx3050_comfy_opt] Prestartup (%s profile) tuned CLI args: %s",
            "rtx3050_opt" if rtx3050_profile else "custom",
            "; ".join(changes),
        )
    elif rtx3050_profile:
        logging.info("[rtx3050_comfy_opt] Prestartup active (rtx3050_opt profile; CLI args already optimal).")
    else:
        logging.info(
            "[rtx3050_comfy_opt] Prestartup active (generic profile; CLI args left untouched. "
            "Pass --feature-flag rtx3050_opt to enable the RTX 3050 Laptop CLI preset)."
        )


_apply_prestartup_args()
