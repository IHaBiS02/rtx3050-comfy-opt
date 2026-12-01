"""Custom fused Triton elementwise kernels to reduce 64-bit GDDR6 memory traffic.

On RTX 3050 Laptop (10DE:25AB, 64-bit GDDR6, ~104.5 GB/s real bandwidth),
elementwise chains like:
  - SwiGLU: F.silu(gate).mul_(up)  (reads+writes 203 MB twice + allocates 203 MB)
  - Gated Attn: out * F.sigmoid(gate) (reads+writes 76 MB twice + allocates 76 MB)
consume significant bandwidth and peak VRAM.

These in-place fused Triton kernels execute in a single pass with zero extra
tensor allocations.
"""

import logging
import torch

logger = logging.getLogger("rtx3050_comfy_opt")

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception as e:  # pragma: no cover
    TRITON_AVAILABLE = False
    logger.warning("[rtx3050_comfy_opt] Triton unavailable (%s); falling back to PyTorch in-place ops.", e)


if TRITON_AVAILABLE:

    @triton.jit
    def _silu_mul_inplace_kernel(
        gate_ptr,
        up_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask).to(tl.float32)
        out = (g * tl.sigmoid(g)) * u
        tl.store(gate_ptr + offs, out, mask=mask)

    @triton.jit
    def _sigmoid_mul_inplace_kernel(
        out_ptr,
        gate_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        o = tl.load(out_ptr + offs, mask=mask).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
        res = o * tl.sigmoid(g)
        tl.store(out_ptr + offs, res, mask=mask)


def fused_silu_mul_inplace(gate: torch.Tensor, up: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    """Computes `gate = silu(gate) * up` in-place in a single memory pass."""
    if (
        use_triton
        and TRITON_AVAILABLE
        and gate.is_cuda
        and up.is_cuda
        and gate.is_contiguous()
        and up.is_contiguous()
        and gate.dtype == up.dtype
        and gate.shape == up.shape
    ):
        n = gate.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _silu_mul_inplace_kernel[grid](gate, up, n, BLOCK_SIZE=BLOCK_SIZE)
        return gate
    torch.nn.functional.silu(gate, inplace=True)
    gate.mul_(up)
    return gate


def fused_sigmoid_mul_inplace(out: torch.Tensor, gate: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    """Computes `out = out * sigmoid(gate)` in-place in a single memory pass."""
    if (
        use_triton
        and TRITON_AVAILABLE
        and out.is_cuda
        and gate.is_cuda
        and out.is_contiguous()
        and gate.is_contiguous()
        and out.dtype == gate.dtype
        and out.shape == gate.shape
    ):
        n = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _sigmoid_mul_inplace_kernel[grid](out, gate, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
    gate.sigmoid_()
    out.mul_(gate)
    return out
