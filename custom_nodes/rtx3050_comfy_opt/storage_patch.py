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
                if not source.startswith("/dev/"):
                    continue
                if real_path == mount_point or real_path.startswith(mount_point.rstrip("/") + "/"):
                    if len(mount_point) > len(best_mount):
                        best_mount = mount_point
                        best_source = source
    except OSError:
        return None
    return best_source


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
    if _INSTALLED or platform.system() != "Linux":
        return _INSTALLED

    import comfy.storage as cs

    orig_fast_storage = cs.fast_storage

    def patched_fast_storage(path):
        res = orig_fast_storage(path)
        if res is not None:
            return res
        try:
            real_path = os.path.realpath(path)
        except OSError:
            return None
        resolved = _btrfs_nvme_fast_check(real_path)
        if resolved is not None:
            logger.debug("Resolved container/btrfs fast_storage(%s) -> %s", real_path, resolved)
        return resolved

    cs.fast_storage = patched_fast_storage
    _INSTALLED = True
    logger.info("[rtx3050_comfy_opt] Installed btrfs/container NVMe fast_disk detection patch.")
    return True
