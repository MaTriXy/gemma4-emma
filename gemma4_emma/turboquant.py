"""TurboQuant+ Quantization-Aware Donor KV Compression (Pure PyTorch: CUDA / MPS / CPU).

Implements Walsh-Hadamard rotation + PolarQuant norm extraction + optimal
Gaussian Lloyd-Max 2/3/4-bit quantization with a Straight-Through Estimator (STE)
for the shared LastKV donor layer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

_GAUSSIAN_CODEBOOKS: dict[int, tuple[float, ...]] = {
    2: (-1.5104176, -0.4527800, 0.4527800, 1.5104176),
    3: (
        -2.1519457, -1.3439093, -0.7560053, -0.2450942,
        0.2450942, 0.7560053, 1.3439093, 2.1519457,
    ),
    4: (
        -2.7325870, -2.0690190, -1.6180490, -1.2561590,
        -0.9423430, -0.6567590, -0.3880470, -0.1283970,
        0.1283970, 0.3880470, 0.6567590, 0.9423430,
        1.2561590, 1.6180490, 2.0690190, 2.7325870,
    ),
}


def _next_power_of_two(n: int) -> int:
    return 1 if n <= 1 else (1 << (n - 1).bit_length())


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension (CUDA/MPS/CPU)."""
    orig_dim = x.shape[-1]
    pad_dim = _next_power_of_two(orig_dim)
    if pad_dim != orig_dim:
        x = F.pad(x, (0, pad_dim - orig_dim))

    orig_shape = x.shape
    h = x.reshape(-1, pad_dim)
    step = 1
    while step < pad_dim:
        h = h.view(-1, pad_dim // (2 * step), 2, step)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2).reshape(-1, pad_dim)
        step *= 2

    h = (h * (1.0 / math.sqrt(pad_dim))).view(orig_shape)
    return h[..., :orig_dim] if pad_dim != orig_dim else h


@dataclass(frozen=True)
class TurboQuantConfig:
    """Configuration for TurboQuant+ donor-layer KV fake-quantization (QAT)."""

    enabled: bool = True
    k_bits: int = 4
    v_bits: int = 3
    use_hadamard: bool = True
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        for name, bits in (("k_bits", self.k_bits), ("v_bits", self.v_bits)):
            if bits not in (2, 3, 4, 8, 16):
                raise ValueError(f"{name} must be in {{2, 3, 4, 8, 16}}, got {bits}")

    def bytes_per_element(self, bits: int) -> float:
        if bits == 16:
            return 2.0
        return (bits / 8.0) + (2.0 / 128.0)

    def compression_ratio_vs_bf16(self) -> float:
        if not self.enabled:
            return 1.0
        return 4.0 / (self.bytes_per_element(self.k_bits) + self.bytes_per_element(self.v_bits))


class TurboQuantDonorQuantizer(nn.Module):
    """Differentiable TurboQuant+ fake-quantizer with STE for the shared donor KV."""

    def __init__(self, config: TurboQuantConfig | None = None) -> None:
        super().__init__()
        self.config = config or TurboQuantConfig()
        for bits, vals in _GAUSSIAN_CODEBOOKS.items():
            self.register_buffer(f"_codebook_{bits}", torch.tensor(vals, dtype=torch.float32), persistent=False)

    def _quantize_tensor(self, x: torch.Tensor, bits: int) -> torch.Tensor:
        if not self.config.enabled or bits >= 16:
            return x

        orig_dtype = x.dtype
        xf = x.float()
        D = xf.shape[-1]

        norm = xf.norm(dim=-1, keepdim=True).clamp_min(self.config.norm_eps)
        unit = xf / norm
        rot = fwht_last_dim(unit) if self.config.use_hadamard else unit

        if bits in _GAUSSIAN_CODEBOOKS:
            cb = getattr(self, f"_codebook_{bits}").to(device=rot.device, dtype=torch.float32)
            scaled = rot * math.sqrt(D)
            midpoints = 0.5 * (cb[:-1] + cb[1:])
            idx = torch.bucketize(scaled, midpoints)
            rot_q = cb[idx] / math.sqrt(D)
        else:
            qmax = float((1 << (bits - 1)) - 1)
            max_abs = rot.abs().amax(dim=-1, keepdim=True).clamp_min(self.config.norm_eps)
            scale = max_abs / qmax
            rot_q = torch.round(rot / scale).clamp(-qmax, qmax) * scale

        unit_q = fwht_last_dim(rot_q) if self.config.use_hadamard else rot_q
        x_q = (unit_q * norm).to(orig_dtype)
        return x + (x_q - x).detach()

    def forward(self, k_donor: torch.Tensor, v_donor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.config.enabled:
            return k_donor, v_donor
        return (
            self._quantize_tensor(k_donor, self.config.k_bits),
            self._quantize_tensor(v_donor, self.config.v_bits),
        )
