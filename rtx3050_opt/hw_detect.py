"""Hardware and ComfyUI CLI option detection for rtx3050-comfy-opt.

IMPORTANT: This module MUST NOT import `torch` at module import time because
`prestartup_script.py` imports it BEFORE ComfyUI loads PyTorch and CUDA.
"""

import glob
import os
import platform


_RTX3050_LAPTOP_PCI = ("0x10de", "0x25ab")
_PROFILE_FLAG_KEYS = ("rtx3050_opt", "rtx3050_laptop", "rtx3050_profile")
_ALLOW_UNVERIFIED_FLAG_KEYS = ("rtx3050_allow_unverified",)


def _parse_bool_token(raw: str) -> bool | None:
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return None


def detect_pci_gpus() -> list[tuple[str, str]]:
    """Return `(vendor_hex, device_hex)` pairs from Linux sysfs without importing torch."""
    if platform.system() != "Linux":
        return []
    found: list[tuple[str, str]] = []
    for vendor_path in sorted(glob.glob("/sys/bus/pci/devices/*/vendor")):
        dev_dir = os.path.dirname(vendor_path)
        device_path = os.path.join(dev_dir, "device")
        try:
            with open(vendor_path, "r", encoding="utf-8") as fv:
                vendor = fv.read().strip().lower()
            with open(device_path, "r", encoding="utf-8") as fd:
                device = fd.read().strip().lower()
            found.append((vendor, device))
        except OSError:
            continue
    return found


def is_rtx3050_laptop_pci() -> bool:
    """True if Linux sysfs exposes the RTX 3050 4GB Laptop PCI ID (10DE:25AB)."""
    return _RTX3050_LAPTOP_PCI in detect_pci_gpus()


def get_system_ram_gib() -> float | None:
    """Return total system RAM in GiB using psutil or /proc/meminfo."""
    try:
        import psutil  # type: ignore

        return float(psutil.virtual_memory().total) / (1024.0 ** 3)
    except Exception:
        pass

    if platform.system() == "Linux":
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return kb / (1024.0 * 1024.0)
        except (OSError, ValueError, IndexError):
            pass
    return None


def parse_cli_feature_flags(cli_args=None) -> dict[str, str]:
    """Parse ComfyUI `--feature-flag KEY[=VALUE]` entries into a lowercase-key dict."""
    if cli_args is None:
        try:
            from comfy.cli_args import args as cli_args
        except Exception:
            return {}
    raw_flags = getattr(cli_args, "feature_flag", None) or []
    parsed: dict[str, str] = {}
    for item in raw_flags:
        if not isinstance(item, str):
            continue
        key, sep, value = item.partition("=")
        key = key.strip().lower()
        if not key:
            continue
        parsed[key] = value.strip() if sep else "true"
    return parsed


def get_cli_opt_signals(cli_args=None) -> dict:
    """Inspect ComfyUI CLI flags cleanly (safe both pre-torch and at runtime)."""
    perf_enum = None
    if cli_args is None:
        try:
            from comfy.cli_args import PerformanceFeature as perf_enum, args as cli_args
        except Exception:
            cli_args = None
    else:
        try:
            from comfy.cli_args import PerformanceFeature as perf_enum
        except Exception:
            perf_enum = None

    ff = parse_cli_feature_flags(cli_args)

    rtx3050_profile = None
    for k in _PROFILE_FLAG_KEYS:
        if k in ff:
            val = _parse_bool_token(ff[k])
            if val is not None:
                rtx3050_profile = val
                break

    allow_unverified = None
    for k in _ALLOW_UNVERIFIED_FLAG_KEYS:
        if k in ff:
            val = _parse_bool_token(ff[k])
            if val is not None:
                allow_unverified = val
                break

    fast_set = getattr(cli_args, "fast", None)
    if not isinstance(fast_set, set):
        fast_set = set()

    has_fast_any = len(fast_set) > 0
    has_fast_fp16_acc = False
    has_fast_autotune = False
    if perf_enum is not None:
        has_fast_fp16_acc = perf_enum.Fp16Accumulation in fast_set
        has_fast_autotune = perf_enum.AutoTune in fast_set

    explicit_attn = any(
        (
            getattr(cli_args, "use_split_cross_attention", False),
            getattr(cli_args, "use_quad_cross_attention", False),
            getattr(cli_args, "use_pytorch_cross_attention", False),
            getattr(cli_args, "use_sage_attention", False),
            getattr(cli_args, "use_flash_attention", False),
            getattr(cli_args, "use_ck_attention", False),
        )
    )

    return {
        "rtx3050_profile": rtx3050_profile,
        "allow_unverified": allow_unverified,
        "has_fast_any": has_fast_any,
        "has_fast_fp16_acc": has_fast_fp16_acc,
        "has_fast_autotune": has_fast_autotune,
        "deterministic": bool(getattr(cli_args, "deterministic", False)),
        "cpu_mode": bool(getattr(cli_args, "cpu", False)),
        "lowvram": bool(getattr(cli_args, "lowvram", False) or getattr(cli_args, "novram", False)),
        "disable_pinned": bool(getattr(cli_args, "disable_pinned_memory", False)),
        "fast_disk": bool(getattr(cli_args, "fast_disk", False)),
        "disable_fast_disk": bool(getattr(cli_args, "disable_fast_disk", False)),
        "use_ck_or_sage": bool(
            getattr(cli_args, "use_ck_attention", False) or getattr(cli_args, "use_sage_attention", False)
        ),
        "explicit_attn": explicit_attn,
    }


def get_cuda_info() -> dict:
    """Query CUDA device info at runtime (only call after torch is already imported)."""
    info = {
        "available": False,
        "is_rocm": False,
        "name": "",
        "vram_gib": None,
        "cc": None,
        "is_rtx3050_laptop": is_rtx3050_laptop_pci(),
    }
    try:
        import torch

        if getattr(torch.version, "hip", None) is not None:
            info["is_rocm"] = True
            return info
        if not torch.cuda.is_available():
            return info
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        vram_gib = float(props.total_memory) / (1024.0 ** 3)
        name = str(getattr(props, "name", ""))
        info["available"] = True
        info["name"] = name
        info["vram_gib"] = vram_gib
        info["cc"] = (int(props.major), int(props.minor))
        if not info["is_rtx3050_laptop"]:
            low_name = name.lower()
            if "rtx 3050" in low_name and "laptop" in low_name and vram_gib <= 4.5:
                info["is_rtx3050_laptop"] = True
    except Exception:
        pass
    return info
