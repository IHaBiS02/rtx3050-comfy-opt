"""Upstream ComfyUI source-hash verification guard for monkey-patches.

Before replacing a ComfyUI method body (`Block.forward`, `CrossAttention.forward`,
etc.), compares the SHA-256 prefix of `inspect.getsource(fn)` against verified
ComfyUI versions. If upstream changes the method (e.g., new bugfix or feature),
the patch is safely skipped with a clear warning instead of silently clobbering
upstream logic.

Set `RTX3050_OPT_ALLOW_UNVERIFIED=1` or pass
`--feature-flag rtx3050_allow_unverified` to bypass hash verification.
"""

import hashlib
import inspect
import logging

logger = logging.getLogger("rtx3050_comfy_opt")

# Verified upstream source hashes (SHA-256[:16] of inspect.getsource(fn)).
# Multiple hashes per target may be listed across supported ComfyUI releases.
VERIFIED_SOURCE_HASHES: dict[str, tuple[str, ...]] = {
    # ComfyUI 0.47.0
    "anima.Attention.compute_qkv": ("00fe5c7fb5c73619",),
    "anima.Block.forward": ("a65b1110445ffed6",),
    "anima.FinalLayer.forward": ("4fb416570db9a875",),
    "anima.MiniTrainDIT._forward": ("1b72eeeb68a39731",),
    "krea2.Attention.forward": ("3fc579500a4cb2ef",),
    "krea2.SingleStreamBlock.forward": ("4e1eed5f4a240948",),
    "krea2.LastLayer.forward": ("2826cf1568f7c573",),
    "krea2.SingleStreamDiT._forward": ("301d6a6387aa6150",),
    "moss.Block.forward": ("fd1d5adfb0ce01e5",),
    "moss.TextEmbedder.forward": ("f1699ca423c71254",),
    "moss.MOSSImage.rope": ("d177446a7b45c6d3",),
    "moss.MOSSImage._forward": ("93f446341685f2a0",),
    "sdxl.GEGLU.forward": ("9c83ec58703f3900",),
    "sdxl.CrossAttention.forward": ("cf68493025d7b180",),
    "sdxl.UNetModel.forward": ("469ef2033ff4f3f8",),
    "vae.VAE.decode": ("2478718d8d8459d9",),
}


def compute_source_hash(fn) -> str | None:
    """Return 16-hex-char SHA-256 of `inspect.getsource(fn)`, or None if unavailable."""
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        return None
    return hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]


def verify_targets(patch_name: str, targets: dict[str, object], allow_unverified: bool = False) -> bool:
    """Verify every `{key: fn}` against `VERIFIED_SOURCE_HASHES`.

    Returns True when all targets match (or `allow_unverified=True`).
    Logs a warning and returns False when any target has drifted from verified upstream source.
    """
    mismatches: list[str] = []
    for key, fn in targets.items():
        expected = VERIFIED_SOURCE_HASHES.get(key)
        if not expected:
            continue
        actual = compute_source_hash(fn)
        if actual is None:
            mismatches.append(f"{key} (source unavailable; expected {'|'.join(expected)})")
        elif actual not in expected:
            mismatches.append(f"{key} (expected {'|'.join(expected)}, got {actual})")

    if not mismatches:
        return True

    detail = "; ".join(mismatches)
    if allow_unverified:
        logger.warning(
            "[rtx3050_comfy_opt] %s: upstream source hash drift detected [%s], continuing because RTX3050_OPT_ALLOW_UNVERIFIED=1.",
            patch_name, detail,
        )
        return True

    logger.warning(
        "[rtx3050_comfy_opt] Skipping %s due to upstream ComfyUI source drift [%s]. "
        "Set RTX3050_OPT_ALLOW_UNVERIFIED=1 or pass --feature-flag rtx3050_allow_unverified to override.",
        patch_name, detail,
    )
    return False
