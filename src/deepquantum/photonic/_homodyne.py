"""Conditional quadrature projections on native Bargmann states."""

import math
from dataclasses import dataclass
from functools import cache
from numbers import Real

import numpy as np
import torch

import deepquantum.photonic as dqp

from .bargmann import BargmannPolyExp, _block_size, _vacuum_std
from .channel import PhotonLoss
from .gradient import _loss_readout, _physical_probability
from .state import BargmannState, _has_derivative


@dataclass(frozen=True)
class HomodyneDetector:
    """Efficiency and affine readout with independent *pre-gain* electronic noise.

    The raw value is gain * (sqrt(efficiency) * x + sqrt(1-efficiency) * vac + electronic) + bias.
    Divide hardware output noise variance by gain squared before supplying it here.
    """

    efficiency: float | torch.Tensor = 1.0
    noise_var: float | torch.Tensor = 0.0
    gain: float | torch.Tensor = 1.0
    bias: float | torch.Tensor = 0.0

    def __post_init__(self):
        for value in (self.efficiency, self.noise_var, self.gain, self.bias):
            if isinstance(value, torch.Tensor):
                if value.ndim or not value.is_floating_point() or not torch.isfinite(value):
                    raise ValueError('Detector tensors must be finite real scalars')
            elif not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError('Detector parameters must be finite real scalars')
        if not 0 < self.efficiency <= 1 or self.noise_var < 0 or self.gain == 0:
            raise ValueError('Expected 0 < efficiency <= 1, nonnegative electronic variance and nonzero gain')

    def calibrate(self, raw: torch.Tensor) -> torch.Tensor:
        """Refer the recorded value to the detector input."""
        return (raw - self.bias) / (self.gain * self.efficiency**0.5)

    @property
    def added_variance(self) -> float | torch.Tensor:
        """Input-referred variance in current quadrature units squared."""
        return ((1 - self.efficiency) * _vacuum_std() ** 2 + self.noise_var) / self.efficiency


class HomodyneSamplingError(ValueError):
    """Conditioning failed after a physical draw. Preserve the observation without resampling."""

    def __init__(self, message: str, raw_samples: torch.Tensor):
        super().__init__(message)
        self.raw_samples = raw_samples


def _real_batch(value: float | torch.Tensor, name: str, like: torch.Tensor) -> torch.Tensor:
    """Read one real parameter per batch entry without rounding Python scalars to FP32."""
    if isinstance(value, (bool, complex)) or (
        isinstance(value, torch.Tensor) and (value.is_complex() or value.dtype == torch.bool)
    ):
        raise ValueError(f'{name} must be real')
    value = torch.as_tensor(value, dtype=like.real.dtype, device=like.device)
    if value.ndim > 1 or not value.numel() or not bool(torch.isfinite(value).all()):
        raise ValueError(f'{name} must be a finite scalar or a nonempty vector')
    return value.reshape(-1)


def _branch_density(state: BargmannState, *, input_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Trace a projected state, bounding cancellation in a sum of Gaussian terms."""
    kernel = state.polyexp
    input_dtype = input_dtype or kernel.mat_a.real.dtype
    # The native norm budgets the derivative recurrence for heralded states.
    if kernel.nlin == 1 or kernel.naux:
        return state.norm() if input_dtype == kernel.mat_a.real.dtype else state._norm(input_dtype=input_dtype)
    pairs = [(j, j + state.nmode) for j in range(state.nmode)]

    def trace(part: BargmannPolyExp, scale: torch.Tensor | None = None) -> torch.Tensor:
        values = part._contract(pairs, scale).coeff_c
        return torch.stack([values.sum(1), values.detach().abs().sum(1)], dim=-1)

    # In particular, do not materialize the whole ket-bra outer product of a GKP comb.
    capacity = _block_size(kernel, state.den_mat, ()) * kernel.batch_size
    result = kernel._sum_chunks(capacity, trace, projector=not state.den_mat)
    density = state._check_trace(result[:, 0], input_dtype)
    if bool((density <= math.sqrt(torch.finfo(input_dtype).eps) * result[:, 1].real).any()):
        raise ValueError('Destructive interference prevents reliable normalization of the homodyne branch')
    return density


@_loss_readout
def _project(state: BargmannState, wire: int, bra: BargmannPolyExp) -> tuple[BargmannState, torch.Tensor]:
    """Apply the quadrature bra to a ket, or its projector to a density kernel."""
    kernel = state.polyexp
    pairs = [(wire, kernel.nfree)]
    if state.den_mat:
        bra = bra.tensor_product(bra.conj())
        pairs.append((wire + state.nmode, kernel.nfree + 1))
    projected = state._new(kernel.tensor_product(bra).contract(pairs))
    density = _branch_density(projected)
    if bool((density < torch.finfo(density.dtype).tiny).any()):
        raise ValueError('Conditional homodyne requires positive density above underflow in every batch entry')
    return projected._normalize(density), density


def _measurement(
    state: BargmannState, wire: int, detector: HomodyneDetector | None
) -> tuple[BargmannState, int, float | torch.Tensor, float | torch.Tensor]:
    """Reduce additive readout noise to vacuum loss and a change of output scale."""
    if not isinstance(state, BargmannState):
        raise TypeError('Expected a BargmannState')
    if state.nmode < 2:
        raise ValueError('Conditional homodyne requires at least two modes')
    if isinstance(wire, bool):
        raise ValueError('wire must be an integer mode index')
    wire = state._check_wire(wire)
    if not all(math.isfinite(unit) and unit > 0 for unit in (dqp.hbar, dqp.kappa)):
        raise ValueError('Photonic hbar and kappa must be finite and positive')
    if detector is None:
        return state, wire, 1.0, 0.0
    if not isinstance(detector, HomodyneDetector):
        raise TypeError('Expected a HomodyneDetector')
    # At the detector output, the combined noise variance is
    # gain² * (1 - efficiency + noise_var / vacuum_var) * vacuum_var.
    ratio = 1 + detector.noise_var / _vacuum_std() ** 2
    transmission = detector.efficiency / ratio
    if transmission < 1 or (isinstance(transmission, torch.Tensor) and _has_derivative(transmission)):
        power = torch.as_tensor(transmission, dtype=state.mat_a.real.dtype, device=state.mat_a.device)
        state = PhotonLoss(power, state.nmode, wire, convention='t')(state.to_dm())
    return state, wire, detector.gain * ratio**0.5, detector.bias


def _nonnegative(values: torch.Tensor, input_dtype: torch.dtype) -> torch.Tensor:
    """Allow roundoff at a dark fringe, including that of a promoted FP32 input."""
    tolerance = max(1e-10, 8 * torch.finfo(input_dtype).eps)
    scale = values.detach().abs().amax(-1, keepdim=True).clamp_min(1 / _vacuum_std())
    if bool((values < -tolerance * scale).any()):
        raise ValueError('Negative homodyne marginal exceeds roundoff')
    return _physical_probability(values)


def _raw_density(
    density: torch.Tensor, scale: float | torch.Tensor, *, grid_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Validate the density after the detector Jacobian at the output precision."""
    raw = density / abs(scale)
    if grid_dtype is not None:
        raw = raw.to(grid_dtype)
    if not torch.isfinite(raw).all() or (grid_dtype is None and (raw < torch.finfo(raw.dtype).tiny).any()):
        raise ValueError('Homodyne raw density outside representable range')
    return raw


def homodyne_density(
    state: BargmannState,
    wire: int,
    samples: float | torch.Tensor,
    phi: float | torch.Tensor = 0.0,
    *,
    detector: HomodyneDetector | None = None,
) -> torch.Tensor:
    """Evaluate a grid of raw densities without conditioning, including at zero-density records.

    The result has shape (batch, number of samples) and integrates to the input weight.
    """
    state, wire, scale, offset = _measurement(state, wire, detector)
    kernel = state._readout_kernel()
    angles = _real_batch(phi, 'phi', kernel.mat_a)
    if angles.numel() != 1:
        raise ValueError('A density grid requires one quadrature angle')
    grid = (_real_batch(samples, 'samples', kernel.mat_a) - offset) / scale
    values = state._marginal_values(kernel, wire, angles, grid)
    dtype = state.mat_a.real.dtype
    return _raw_density(_nonnegative(values, dtype), scale, grid_dtype=dtype)


def condition_homodyne(
    state: BargmannState,
    wire: int,
    sample: float | torch.Tensor,
    phi: float | torch.Tensor = 0.0,
    *,
    detector: HomodyneDetector | None = None,
) -> tuple[BargmannState, torch.Tensor]:
    r"""Condition a Bargmann state on a measurement of :math:`q\cos\phi + p\sin\phi`.

    Args:
        state: Ket or density operator on at least two modes.
        wire: Measured local mode. All other modes retain their relative order.
        sample: Raw detector value in the current photonic units.
        phi: Quadrature angle in radians. Both parameters accept scalars or batch vectors,
            broadcasting singleton batches including the input state.
        detector: Optional calibrated detector. Noise is integrated out before conditioning.

    Returns:
        The normalized remaining state and the raw density with shape ``(batch,)``.
        As in :meth:`BargmannState.marginal`, the density includes the input weight.
        Zero or numerically unresolved densities cannot be normalized.
    """
    state, wire, scale, offset = _measurement(state, wire, detector)
    raw = _real_batch(sample, 'sample', state.mat_a)
    retained, density = _condition(state, wire, (raw - offset) / scale, phi)
    return retained, _raw_density(density, scale)


def _condition(
    state: BargmannState, wire: int, sample: torch.Tensor, phi: float | torch.Tensor
) -> tuple[BargmannState, torch.Tensor]:
    """Apply an ideal projection after any detector loss, preserving raw readout precision."""
    kernel = state.polyexp
    phi = _real_batch(phi, 'phi', kernel.mat_a)
    batch = max(kernel.batch_size, sample.numel(), phi.numel())
    if any(size not in (1, batch) for size in (kernel.batch_size, sample.numel(), phi.numel())):
        raise ValueError('Incompatible batch sizes for state, sample and phi')

    # The Hermite generating function gives <x_phi|z> for an unnormalized coherent state.
    # Keep the vacuum wavefunction's exponent separate until it cancels the displacement.
    sigma = _vacuum_std()
    x = sample.expand(batch) / sigma
    turn = torch.exp(-1j * phi.expand(batch))
    bra = BargmannPolyExp._from_tensors(
        -turn.square().reshape(batch, 1, 1, 1),
        (x * turn).reshape(batch, 1, 1),
        turn.new_full((batch, 1), (2 * math.pi * sigma**2) ** -0.25),
        log_scale=-x.square().reshape(batch, 1) / 4,
    )
    return _project(state, wire, bra)


@cache
def _integration_rule() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integrate nested Chebyshev interpolants on [-1, 1] from the same 17 density evaluations."""
    cheb = np.polynomial.chebyshev
    nodes = -np.cos(np.arange(17) * (math.pi / 16))

    def rule(degree: int) -> tuple[np.ndarray, np.ndarray]:
        # Columns give the cardinal polynomials at the grid points, integrated from the left edge.
        coefficients = np.linalg.inv(cheb.chebvander(nodes[:: 16 // degree], degree))
        primitive = cheb.chebint(coefficients, lbnd=-1)
        return primitive, cheb.chebvander(nodes, degree + 1) @ primitive

    primitive, fine = rule(16)
    _, coarse = rule(8)
    return tuple(torch.from_numpy(a) for a in (nodes, primitive, fine, coarse))


def _invert_cdf(
    state: BargmannState,
    wire: int,
    phi: torch.Tensor,
    quantiles: torch.Tensor,
    tolerance: float,
    max_points: int,
    diagnostics: dict | None,
) -> torch.Tensor:
    """Invert a normalized marginal, resolving both the missing mass and the local CDF."""
    kernel = state._readout_kernel()
    if kernel.device.type == 'mps':
        kernel = kernel.to(device='cpu').to(dtype=torch.cdouble)
    if kernel.nlin == 1 and not kernel.naux:
        variance, mean = state.quadrature_moments(wire, phi)
        if not bool(torch.isfinite(variance).all() & (variance > 0).all() & torch.isfinite(mean).all()):
            raise ValueError('Invalid Gaussian quadrature moments')
        if diagnostics is not None:
            diagnostics.update(points=0, mass_error=0.0, tail_mass=0.0, interpolation_error=0.0)
        return mean.to(quantiles).reshape(()) + variance.to(quantiles).reshape(()).sqrt() * torch.special.ndtri(
            quantiles
        )

    # Promotion reduces accumulation error but cannot improve pre-existing FP32 Hermiticity.
    phi = phi.to(kernel.mat_a.real).reshape(())
    quantiles = quantiles.to(phi)
    weight = _branch_density(state._new(kernel), input_dtype=state.mat_a.real.dtype)
    if not bool((weight >= torch.finfo(weight.dtype).tiny).all()):
        raise ValueError('Homodyne sampling requires a positive state weight')
    nodes, primitive, fine, coarse = (a.to(phi) for a in _integration_rule())
    width, count = _vacuum_std(), 16
    while count * 16 + 1 <= max_points:
        centers = (torch.arange(count, device=phi.device, dtype=phi.dtype) - (count - 1) / 2) * width
        grid = centers[:, None] + (width / 2) * nodes
        # Native phase-space readout sums Gaussian terms in chunks, retaining all derivative variables.
        points = torch.cat([grid[:, :-1].flatten(), grid[-1, -1:]])
        values = state._marginal_values(kernel, wire, phi, points).flatten() / weight
        y = _nonnegative(values, state.mat_a.real.dtype).unfold(0, 17, 16) * (width / 2)
        cumulative = y @ fine.T
        masses = cumulative[:, -1]
        total = masses.sum()
        # The summed local discrepancy also bounds accumulated differences at interval junctions.
        error = (cumulative - y[:, ::2] @ coarse.T).abs().amax(-1).sum()
        tail = (1 - total).clamp_min(0)
        if diagnostics is not None:
            diagnostics.update(
                points=points.numel(),
                half_range=width * count / 2,
                mass_error=float((total - 1).abs()),
                tail_mass=float(tail),
                interpolation_error=float(error),
            )
        if error <= tolerance and (total - 1).abs() <= tolerance:
            break
        if error > tolerance or total > 1:
            width /= 2
        count *= 2
    else:
        raise ValueError(f'Homodyne CDF did not converge within {max_points} grid points')

    # The integral weights over a complete interval are positive. Invert the local
    # primitive by bisection in theta, using T_k(cos(theta)) = cos(k * theta).
    cdf = torch.nn.functional.pad(masses.cumsum(0), (1, 0))
    target = quantiles * cdf[-1]
    index = torch.searchsorted(cdf[1:], target)
    residual = target - cdf[index]
    coefficients = y[index] @ primitive.T
    orders = torch.arange(primitive.shape[0], dtype=phi.dtype, device=phi.device)
    left, right = torch.zeros_like(target), torch.full_like(target, math.pi)
    for _ in range(46):
        theta = (left + right) / 2
        integral = (coefficients * torch.cos(theta[:, None] * orders)).sum(-1)
        below = integral < residual
        left = torch.where(below, left, theta)
        right = torch.where(below, theta, right)
    return centers[index] + (width / 2) * torch.cos((left + right) / 2)


def sample_homodyne(
    state: BargmannState,
    wire: int,
    phi: float | torch.Tensor = 0.0,
    *,
    generator: torch.Generator | None = None,
    detector: HomodyneDetector | None = None,
    diagnostics: dict | None = None,
    shots: int = 1,
    tolerance: float = 1e-7,
    max_points: int = 16385,
) -> tuple[BargmannState, torch.Tensor, torch.Tensor]:
    """Draw independent quadratures of one prepared state, then condition on each raw outcome.

    Returns the normalized retained states, raw densities including the input weight, and raw
    outcomes. Each has one batch row per shot. For sequential measurements use the retained
    state from the previous draw. A failed projection raises HomodyneSamplingError without retry.

    The optional diagnostics dict records relative missing mass (tail estimate), absolute
    normalization error and nested interpolation error in probability units. A single Gaussian
    uses its exact inverse CDF. Sampling consumes one uniform per shot. Records are detached:
    for a normalized input, differentiate a smooth expected cost via its conditional derivative
    plus the cost times the derivative of the log density at the fixed observed value.
    """
    if type(shots) is not int or shots < 1:
        raise ValueError('shots must be a positive integer')
    if not 0 < tolerance < 1 or type(max_points) is not int or max_points < 257:
        raise ValueError('Expected tolerance in (0, 1) and at least 257 grid points')
    if not isinstance(state, BargmannState) or state.polyexp.batch_size != 1:
        raise ValueError('Expected one prepared Bargmann state')
    phi = _real_batch(phi, 'phi', state.mat_a)
    if phi.numel() != 1:
        raise ValueError('Sampling requires one quadrature angle')
    state, wire, scale, offset = _measurement(state, wire, detector)
    with torch.no_grad():
        device = generator.device if generator is not None else state.mat_a.device
        dtype = torch.float if device.type == 'mps' else torch.double
        uniform = torch.rand(shots, device=device, dtype=dtype, generator=generator)
        uniform.clamp_min_(torch.finfo(dtype).eps / 2)
        observed = _invert_cdf(state, wire, phi, uniform, tolerance, max_points, diagnostics)
        raw = observed.to(phi) * scale + offset
    try:
        retained, density = _condition(state, wire, (raw - offset) / scale, phi)
        density = _raw_density(density, scale)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ValueError, RuntimeError) as exc:
        raise HomodyneSamplingError(str(exc), raw) from exc
    return retained, density, raw
