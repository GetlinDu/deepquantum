"""Analytical conversion of finite Gaussian sums in the current quadrature units."""

import math

import torch

import deepquantum.photonic as dqp

from ._components import check_expansion
from .bargmann import BargmannPolyExp
from .state import BargmannState, BosonicState, _bosonic_dtype


def _basis(nmode: int, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    if not all(0 < v < math.inf for v in (dqp.hbar, dqp.kappa)):
        raise ValueError('Invalid quadrature units')
    scale = 2 * dqp.kappa**2 / dqp.hbar
    eye = torch.eye(2 * nmode, device=ref.device, dtype=ref.dtype)
    q, p = eye.chunk(2)
    ladder = torch.cat((q + 1j * p, q - 1j * p)) / math.sqrt(2)
    return eye, ladder, scale


def bosonic_to_bargmann(state: BosonicState) -> BargmannState:
    """Return a density kernel, retaining signed terms, interference and gradients.

    In the Husimi formula used by `gaussian_to_bargmann`, continue the real
    mean analytically: the quadratic form uses a transpose in quadrature
    coordinates even for imaginary interference displacements.
    """
    if not isinstance(state, BosonicState):
        raise TypeError('Expected BosonicState')
    dtype = torch.promote_types(_bosonic_dtype([state]), torch.cfloat)
    if state.cov.is_complex() or any(x.device != state.weight.device for x in (state.cov, state.mean)):
        raise ValueError('Expected real covariance and a common device')
    if any(x.shape[i] not in (1, state.weight.shape[i]) for x in (state.mean, state.cov) for i in (0, 1)):
        raise ValueError('Gaussian batch and component dimensions must broadcast to the weights')
    mean, weight = state.mean.to(dtype), state.weight.to(dtype)
    cov = state.cov.to(mean.real.dtype)
    if not all(torch.isfinite(x).all() for x in (cov, mean, weight)) or not torch.allclose(cov, cov.mT):
        raise ValueError('Expected finite Gaussian sums with symmetric covariance')
    eye, ladder, scale = _basis(state.nmode, mean)
    gamma = scale * cov + eye.real / 2
    precision, info = torch.linalg.inv_ex(gamma)
    if info.any() or (torch.linalg.cholesky_ex(cov).info != 0).any():
        raise ValueError('Singular or nonpositive Husimi covariance')
    # A = (I - W Gamma^-1 W^dagger) J, with W^dagger J = W^T.
    precision = precision.to(dtype)
    mat_a = ladder @ (eye - precision) @ ladder.mT
    solved = precision @ mean
    vec_b = math.sqrt(scale) * (ladder @ solved).squeeze(-1)
    log_c = -0.5 * (torch.linalg.slogdet(gamma)[1] + scale * (mean * solved).sum((-2, -1)))
    coeff = weight * (1j * log_c.imag).exp()
    kernel = BargmannPolyExp(mat_a.expand(*coeff.shape, -1, -1), vec_b.expand(*coeff.shape, -1), coeff)
    kernel.log_scale = log_c.real.expand_as(coeff)
    return BargmannState(kernel, state.nmode, state.cutoff, den_mat=True)


def bargmann_to_bosonic(state: BargmannState, *, max_bytes: int | None = None) -> BosonicState:
    """Map a ket projector or density kernel to a sum with real covariances.

    A ket with L terms contributes L² density terms. Kernels with derivatives
    or complex covariances must remain in their native representation.
    """
    if not isinstance(state, BargmannState):
        raise TypeError('Expected BargmannState')
    if state.polyexp.naux:
        raise ValueError('Derivative axes require the original Bargmann representation')
    check_expansion(state, stage='Gaussian projector', max_bytes=max_bytes, density=True)
    dm = state.to_dm()
    eye, ladder, scale = _basis(dm.nmode, dm.mat_a)
    inverse = eye - ladder.mH @ dm.mat_a @ ladder.conj()
    tol = 100 * torch.finfo(inverse.real.dtype).eps
    if not torch.isfinite(inverse).all() or (inverse.imag.abs() > tol * (1 + inverse.real.abs())).any():
        raise ValueError('Complex covariances cannot be represented by BosonicState')
    gamma, info = torch.linalg.inv_ex(inverse.real)
    cov = (gamma - eye.real / 2) / scale
    if info.any() or (torch.linalg.cholesky_ex(cov).info != 0).any():
        raise ValueError('Expected representable positive Gaussian covariances')
    solved = ladder.mH @ dm.vec_b.unsqueeze(-1) / math.sqrt(scale)
    mean = gamma.to(solved.dtype) @ solved
    log_c = -0.5 * (torch.linalg.slogdet(gamma)[1] + scale * (mean * solved).sum((-2, -1)))
    # Move the coefficient magnitude into the exponent before cancellation.
    # A zero coefficient may still carry nonzero derivatives, so preserve it.
    norm = dm.coeff_c.detach().abs()
    scale_c = torch.where(norm > 0, norm, 1)
    weight = (dm.coeff_c / scale_c) * (scale_c.log() + dm.polyexp._term_scales() - log_c).exp()
    if not torch.isfinite(weight).all() or ((weight == 0) & (dm.coeff_c != 0)).any():
        raise ValueError('Gaussian weights outside representable range; retain Bargmann log scales')
    return BosonicState([cov, mean, weight], dm.nmode, dm.cutoff)
