"""Confidence of a standard GKP decision under an independent Gaussian shift model."""

import math

import torch

from .gkp import _check_calibration


def _widths(sigma_eff: float | tuple[float, float] | torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    if isinstance(sigma_eff, (bool, complex)) or (
        isinstance(sigma_eff, torch.Tensor) and (sigma_eff.is_complex() or sigma_eff.dtype == torch.bool)
    ):
        raise ValueError('sigma_eff must be real')
    if isinstance(sigma_eff, (tuple, list)) and any(isinstance(x, (bool, complex)) for x in sigma_eff):
        raise ValueError('sigma_eff must be real')
    sigma = torch.as_tensor(sigma_eff, dtype=like.dtype, device=like.device)
    if sigma.numel() != 1 and sigma.shape != like.shape:
        raise ValueError('sigma_eff must be scalar or match the residual shape')
    if not torch.isfinite(sigma).all() or (sigma < 0).any():
        raise ValueError('sigma_eff must be finite and nonnegative')
    return sigma.reshape(()) if sigma.numel() == 1 else sigma


def gkp_confidence(
    syndrome: torch.Tensor, spacing: float, sigma_eff: float | tuple[float, float] | torch.Tensor, *, strategy: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return odd-cell probability and log odds of no error for each centered residual.

    All inputs use the same quadrature units. 'hard' integrates the odd cells
    without using the observed distance. 'fukui' conditions on that distance.
    This only scores the standard decision. It does not select or apply feedback.
    """
    if strategy not in ('hard', 'fukui'):
        raise ValueError("strategy must be 'hard' or 'fukui'")
    _check_calibration(spacing, 1.0)
    if not syndrome.is_floating_point() or not torch.isfinite(syndrome).all():
        raise ValueError('Expected finite real floating-point residuals')
    if syndrome.dtype in (torch.float16, torch.bfloat16):
        syndrome = syndrome.float()
    half = syndrome.new_tensor(spacing) / 2
    if not (torch.isfinite(half) & (half > 0)):
        raise ValueError('Grid spacing is outside the residual precision')
    if (syndrome.abs() > half).any():
        raise ValueError('Expected residuals in the centered grid cell')
    sigma = _widths(sigma_eff, syndrome)
    if ((sigma == 0) & (syndrome != 0)).any():
        raise ValueError('Noncentral reading is incompatible with zero noise')
    # Beyond four spacings the first nonuniform Fourier term is below exp(-8*pi**2).
    # Elsewhere summing out to 40 cells covers both Gaussian tails beyond 9 sigma.
    wide = sigma >= 4 * spacing
    width = torch.where(wide | (sigma == 0), 1.0, sigma / spacing)
    width = width.clamp_min(torch.finfo(width.dtype).tiny).unsqueeze(-1)
    if strategy == 'hard':
        j = torch.arange(1, 41, 2, device=sigma.device, dtype=sigma.dtype)
        scale = width * math.sqrt(2)
        mass = (torch.erfc((j - 0.5) / scale) - torch.erfc((j + 0.5) / scale)).sum(-1)
        # For narrow noise retain the log of the first tail even when its probability underflows.
        tail = math.log(2) + torch.special.log_ndtr(-0.5 / width.squeeze(-1))
        tiny = torch.finfo(mass.dtype).tiny
        log_p = torch.where(mass >= tiny, mass.clamp_min(tiny).log(), tail)
        llr = torch.log1p(-mass) - log_p
    else:
        j = torch.arange(-40, 41, device=sigma.device, dtype=sigma.dtype)
        r = (syndrome / spacing).unsqueeze(-1)
        # Subtract the central exponent before division to avoid cancellation near half a cell.
        weights = -0.5 * j * (j - 2 * r) / width / width
        llr = torch.logsumexp(weights[..., ::2], -1) - torch.logsumexp(weights[..., 1::2], -1)
        llr = torch.where(syndrome.abs() == half, 0.0, llr)
    llr = torch.where(wide, 0.0, llr.clamp_min(0))
    llr = torch.where(sigma == 0, torch.inf, llr).expand_as(syndrome)
    odds = torch.exp(-llr)
    return odds / (1 + odds), llr
