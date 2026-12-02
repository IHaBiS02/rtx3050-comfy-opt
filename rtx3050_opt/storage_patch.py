"""Patch comfy.storage.fast_storage to resolve btrfs/container-backed NVMe drives.

On Linux btrfs subvolumes (common inside distrobox/podman containers),
os.stat(path).st_dev reports an anonymous major=0 device, so
/sys/dev/block/0:XX does not exist and ComfyUI's stock fast_storage() returns
None (causing fast_disk=False even on PCIe Gen4 NVMe SSDs).

This patch falls back to /proc/self/mountinfo to find the underlying /dev/...
block device and reuses ComfyUI's own _physical_block_devices / _fast_nvme check.
"""

import functools
import logging
import os
import platform

logger = logging.getLogger("rtx3050_comfy_opt")
_INSTALLED = False


def _resolve_mount_source(real_path: str) -> str | None:
    """Find the longest-matching mount point first, then check if its source is `/dev/...`.

    Checking ALL mounts before filtering `/dev/` prevents a nested NFS/FUSE/tmpfs mount
    underneath an NVMe root filesystem from being misclassified as the parent NVMe device.
    """
    best_mount = ""
    best_source = None
    try:
        with open("/proc/self/mountinfo", "r", encoding="utf-8") as f:
            for line in f:
                sep = line.find(" - ")
                if sep == -1:
                    continue
                left = line[:sep].split()
                right = line[sep + 3 :].split()
                if len(left) < 5 or len(right) < 2:
                    continue
                mount_point = left[4].replace("\\040", " ")
                source = right[1]
                prefix = "/" if mount_point == "/" else mount_point.rstrip("/") + "/"
                if real_path == mount_point or real_path.startswith(prefix):
                    if len(mount_point) > len(best_mount):
                        best_mount = mount_point
                        best_source = source
    except OSError:
        return None
    if best_source and best_source.startswith("/dev/"):
        return best_source
    return None


@functools.lru_cache(maxsize=64)
def _btrfs_nvme_fast_check(real_path: str) -> bool | None:
    import comfy.storage as cs

    source = _resolve_mount_source(real_path)
    if not source:
        return None
    # Strip any btrfs subvolume suffix if present and resolve symlinks
    dev_path = source.split("[", 1)[0]
    try:
        dev_name = os.path.basename(os.path.realpath(dev_path))
    except OSError:
        return None
    devices = cs._physical_block_devices(dev_name)
    results = [cs._fast_nvme(x) for x in devices]
    if not results or any(x is None for x in results):
        return None
    return all(results)


def install() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True

    import comfy.model_management as mm
    from . import config

    # Dynamically cap pinned host memory budget on low-VRAM / moderate-RAM systems
    # (config.MAX_PINNED_GB < 0 leaves ComfyUI's stock MAX_PINNED_MEMORY untouched).
    if config.MAX_PINNED_GB >= 0 and mm.MAX_PINNED_MEMORY > 0:
        cap_bytes = int(config.MAX_PINNED_GB * (1024 ** 3))
        if mm.MAX_PINNED_MEMORY > cap_bytes:
            prev_mb = int(mm.MAX_PINNED_MEMORY // (1024 * 1024))
            mm.MAX_PINNED_MEMORY = cap_bytes
            logger.info(
                "[rtx3050_comfy_opt] Capped MAX_PINNED_MEMORY: %d MiB -> %d MiB.",
                prev_mb, int(cap_bytes // (1024 * 1024)),
            )

    if platform.system() != "Linux":
        _INSTALLED = True
        return True

    if config.DISABLE_STORAGE_FAST_DISK:
        _INSTALLED = True
        logger.info("[rtx3050_comfy_opt] Skipping btrfs/container fast_disk patch (--disable-fast-disk).")
        return True

    import comfy.storage as cs

    orig_fast_storage = cs.fast_storage
    fast_disk_min_bytes = int(config.FAST_DISK_MIN_GB * 1_000_000_000)

    def patched_fast_storage(path):
        res = orig_fast_storage(path)
        if res is not None:
            return res
        if config.DISABLE_STORAGE_FAST_DISK:
            return None
        try:
            real_path = os.path.realpath(path)
        except OSError:
            return None
        # Auto-enable btrfs/container NVMe fast_disk when:
        #   - pinned memory is disabled, OR explicitly forced (--fast-disk / env), OR
        #   - file size >= FAST_DISK_MIN_GB under capped pinned memory (leaving smaller
        #     checkpoints on fast Pinned DMA).
        allow_fast = mm.DISABLE_PINNED_MEMORY or config.FORCE_STORAGE_FAST_DISK
        if not allow_fast and mm.MAX_PINNED_MEMORY <= int(8 * (1024 ** 3)):
            try:
                if os.path.getsize(real_path) >= fast_disk_min_bytes:
                    allow_fast = True
            except OSError:
                pass
        if not allow_fast:
            return None
        resolved = _btrfs_nvme_fast_check(real_path)
        if resolved is not None:
            logger.debug("Resolved container/btrfs fast_storage(%s) -> %s", real_path, resolved)
        return resolved

    cs.fast_storage = patched_fast_storage
    _INSTALLED = True
    logger.info(
        "[rtx3050_comfy_opt] Installed btrfs/container NVMe fast_disk patch (min_gb=%.1f, max_pinned_gb=%.1f).",
        config.FAST_DISK_MIN_GB, config.MAX_PINNED_GB,
    )
    return True
