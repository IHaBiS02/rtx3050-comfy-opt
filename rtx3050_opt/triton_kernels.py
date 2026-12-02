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

    # libdevice kernels require NVIDIA CUDA (not ROCm HIP, where torch.version.hip is set)
    TRITON_AVAILABLE = (getattr(torch.version, "hip", None) is None)
except Exception as e:  # pragma: no cover
    TRITON_AVAILABLE = False
    logger.warning("[rtx3050_comfy_opt] Triton unavailable (%s); falling back to PyTorch in-place ops.", e)


_DISABLED_KERNELS: set[str] = set()


def _is_kernel_enabled(kernel_name: str) -> bool:
    return TRITON_AVAILABLE and kernel_name not in _DISABLED_KERNELS


def _disable_triton_on_error(kernel_name: str, exc: Exception) -> None:
    _DISABLED_KERNELS.add(kernel_name)
    logger.warning(
        "[rtx3050_comfy_opt] Triton JIT failed in %s (%s); disabling this kernel and falling back to PyTorch.",
        kernel_name, exc,
    )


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

    @triton.jit
    def _sigmoid_mul_inplace_2d_kernel(
        out_ptr,
        gate_ptr,
        M,
        N,
        out_stride_m,
        gate_stride_m,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (row < M) & (cols < N)
        o_offs = row * out_stride_m + cols
        g_offs = row * gate_stride_m + cols
        o = tl.load(out_ptr + o_offs, mask=mask).to(tl.float32)
        g = tl.load(gate_ptr + g_offs, mask=mask).to(tl.float32)
        res = o * tl.sigmoid(g)
        tl.store(out_ptr + o_offs, res, mask=mask)

    @triton.jit
    def _situ_two_kernel(
        hidden_ptr,
        gate_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        h = tl.load(hidden_ptr + offs, mask=mask).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
        t_g = tl.extra.cuda.libdevice.tanh(g * 0.25)
        t_h = tl.extra.cuda.libdevice.tanh(h * 0.04)
        res = (4.0 * t_g * tl.sigmoid(g)) * (25.0 * t_h)
        tl.store(out_ptr + offs, res, mask=mask)

    @triton.jit
    def _situ_packed_kernel(
        x_ptr,
        out_ptr,
        M,
        F,
        BLOCK_F: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_F + tl.arange(0, BLOCK_F)
        mask = (row < M) & (cols < F)
        base = row * (2 * F)
        h = tl.load(x_ptr + base + cols, mask=mask).to(tl.float32)
        g = tl.load(x_ptr + base + F + cols, mask=mask).to(tl.float32)
        t_g = tl.extra.cuda.libdevice.tanh(g * 0.25)
        t_h = tl.extra.cuda.libdevice.tanh(h * 0.04)
        res = (4.0 * t_g * tl.sigmoid(g)) * (25.0 * t_h)
        tl.store(out_ptr + row * F + cols, res, mask=mask)

    @triton.jit
    def _geglu_packed_kernel(
        x_ptr,
        out_ptr,
        M,
        F,
        BLOCK_F: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_F + tl.arange(0, BLOCK_F)
        mask = (row < M) & (cols < F)
        base = row * (2 * F)
        a = tl.load(x_ptr + base + cols, mask=mask).to(tl.float32)
        b = tl.load(x_ptr + base + F + cols, mask=mask).to(tl.float32)
        gelu_b = 0.5 * b * (1.0 + tl.extra.cuda.libdevice.erf(b * 0.7071067811865475))
        tl.store(out_ptr + row * F + cols, a * gelu_b, mask=mask)


def fused_silu_mul_inplace(gate: torch.Tensor, up: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    """Computes `gate = silu(gate) * up` in-place in a single memory pass."""
    if (
        use_triton
        and _is_kernel_enabled("fused_silu_mul_inplace")
        and gate.is_cuda
        and up.is_cuda
        and gate.is_contiguous()
        and up.is_contiguous()
        and gate.dtype == up.dtype
        and gate.shape == up.shape
    ):
        try:
            n = gate.numel()
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _silu_mul_inplace_kernel[grid](gate, up, n, BLOCK_SIZE=BLOCK_SIZE)
            return gate
        except Exception as e:
            _disable_triton_on_error("fused_silu_mul_inplace", e)
    torch.nn.functional.silu(gate, inplace=True)
    gate.mul_(up)
    return gate


def fused_sigmoid_mul_inplace(out: torch.Tensor, gate: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    """Computes `out = out * sigmoid(gate)` in-place in a single memory pass.

    Supports both contiguous tensors and strided `gate` slices from CombinedLinear
    (`qkvg.split(..., dim=-1)`) with zero intermediate copy.
    """
    if (
        use_triton
        and _is_kernel_enabled("fused_sigmoid_mul_inplace")
        and out.is_cuda
        and gate.is_cuda
        and out.is_contiguous()
        and out.dtype == gate.dtype
        and out.shape == gate.shape
    ):
        try:
            if gate.is_contiguous():
                n = out.numel()
                BLOCK_SIZE = 1024
                grid = (triton.cdiv(n, BLOCK_SIZE),)
                _sigmoid_mul_inplace_kernel[grid](out, gate, n, BLOCK_SIZE=BLOCK_SIZE)
                return out
            # Handle 2D/3D strided gate slice along last dim (stride(-1) == 1) without copying
            if (
                gate.stride(-1) == 1
                and (
                    gate.ndim == 2
                    or (gate.ndim == 3 and (gate.shape[0] == 1 or gate.stride(0) == gate.shape[1] * gate.stride(1)))
                )
            ):
                N = out.shape[-1]
                M = out.numel() // N
                gate_stride_m = gate.stride(-2)
                BLOCK_N = 1024
                grid = (M, triton.cdiv(N, BLOCK_N))
                _sigmoid_mul_inplace_2d_kernel[grid](out, gate, M, N, N, gate_stride_m, BLOCK_N=BLOCK_N)
                return out
        except Exception as e:
            _disable_triton_on_error("fused_sigmoid_mul_inplace", e)
    out.mul_(torch.sigmoid(gate))
    return out


def fused_situ(hidden: torch.Tensor, gate: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    """Computes MOSS-Image soft-capped gated activation:
    `(4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(hidden / 25))` in a single pass.
    """
    if (
        use_triton
        and _is_kernel_enabled("fused_situ")
        and hidden.is_cuda
        and gate.is_cuda
        and hidden.is_contiguous()
        and gate.is_contiguous()
        and hidden.dtype == gate.dtype
        and hidden.shape == gate.shape
    ):
        try:
            out = torch.empty_like(hidden)
            n = hidden.numel()
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _situ_two_kernel[grid](hidden, gate, out, n, BLOCK_SIZE=BLOCK_SIZE)
            return out
        except Exception as e:
            _disable_triton_on_error("fused_situ", e)
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def fused_situ_packed(x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    """Computes `situ` on a packed `[..., 2*F]` tensor `[hidden | gate]` in a single pass."""
    if (
        use_triton
        and _is_kernel_enabled("fused_situ_packed")
        and x.is_cuda
        and x.is_contiguous()
        and x.ndim >= 2
        and (x.shape[-1] % 2 == 0)
    ):
        try:
            F = x.shape[-1] // 2
            M = x.numel() // x.shape[-1]
            out = torch.empty((*x.shape[:-1], F), device=x.device, dtype=x.dtype)
            BLOCK_F = 1024
            grid = (M, triton.cdiv(F, BLOCK_F))
            _situ_packed_kernel[grid](x, out, M, F, BLOCK_F=BLOCK_F)
            return out
        except Exception as e:
            _disable_triton_on_error("fused_situ_packed", e)
    hidden, gate = x.chunk(2, dim=-1)
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def fused_geglu_packed(x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    """Computes exact GEGLU `x_a * gelu(x_b)` on a packed `[..., 2*F]` tensor in one pass."""
    if (
        use_triton
        and _is_kernel_enabled("fused_geglu_packed")
        and x.is_cuda
        and x.is_contiguous()
        and x.ndim >= 2
        and (x.shape[-1] % 2 == 0)
    ):
        try:
            F = x.shape[-1] // 2
            M = x.numel() // x.shape[-1]
            out = torch.empty((*x.shape[:-1], F), device=x.device, dtype=x.dtype)
            BLOCK_F = 1024
            grid = (M, triton.cdiv(F, BLOCK_F))
            _geglu_packed_kernel[grid](x, out, M, F, BLOCK_F=BLOCK_F)
            return out
        except Exception as e:
            _disable_triton_on_error("fused_geglu_packed", e)
    a, b = x.chunk(2, dim=-1)
    return a * torch.nn.functional.gelu(b)
