"""Physical diagnostics and terminal logical readout of square GKP trajectories."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from numpy.polynomial.legendre import leggauss

from .._components import _chunked_moments
from .._gaussian_sum import bosonic_to_bargmann
from .._homodyne import _branch_density
from .._optics import translate
from ..bargmann import BargmannPolyExp, _block_size, _tracks_derivatives
from ..gradient import _loss_readout
from ..state import BargmannState, BosonicState, GKPStateBargmann
from .ideal import logical_vector
from .knill import _default_spacing

# Include the branch normalization in the full-loss power derivative, just
# as for the projected matrix and the native marginal readouts.
_readout_weight = _loss_readout(_branch_density)


@dataclass(frozen=True)
class PhysicalMoments:
    """Moments of the physical mode in circuit units before applying any pending software frame."""

    stage: str
    wire: int
    photon_mean: torch.Tensor
    photon_variance: torch.Tensor
    mean: torch.Tensor
    covariance: torch.Tensor
    phi: torch.Tensor
    angle_mean: torch.Tensor
    angle_variance: torch.Tensor


def physical_moments(
    state: BargmannState | BosonicState, *, wire: int = 0, phi: float = 0.0, stage: str = 'output'
) -> PhysicalMoments:
    """Measure one physical mode of a single trajectory without a Fock cutoff or virtual corrections."""
    if isinstance(state, BosonicState):
        state = bosonic_to_bargmann(state)
    if not isinstance(state, BargmannState) or state.polyexp.batch_size != 1:
        raise ValueError('Expected a single finite-energy trajectory')
    wire = state._check_wire(wire)
    angle = torch.as_tensor(phi, dtype=state.mat_a.real.dtype, device=state.mat_a.device)
    if not stage or angle.ndim or not torch.isfinite(angle):
        raise ValueError('Specify a stage and a finite scalar angle')
    kernel = state.polyexp
    capacity = _block_size(kernel, state.den_mat, ())
    if (kernel.nlin if state.den_mat else kernel.nlin**2) > capacity:
        n, variance, cov, mean = _chunked_moments(state, wire, capacity)
    else:
        n, variance = state.photon_number_mean_var(wire)
        cov, mean = state.quadrature_moments(wire)
    cov, mean = cov[0], mean[0, :, 0]
    vector = torch.stack([angle.cos(), angle.sin()])
    return PhysicalMoments(
        stage, wire, n.squeeze(), variance.squeeze(), mean, cov, angle, vector @ mean, vector @ cov @ vector
    )


class GKPCode:
    r"""One common isometry for finite-energy GKP probes and projection.

    The normalized damped combs form the columns of C. Since they are
    nonorthogonal, use V = C (C† C)^(-1/2) for *every* input and output.
    The user-supplied damping and envelope cutoff fix the code space.
    """

    def __init__(self, epsilon: float, env_cutoff: float = 1e-4) -> None:
        self.epsilon = epsilon
        self.env_cutoff = env_cutoff
        zero, one = (GKPStateBargmann(t, 0.0, epsilon, env_cutoff) for t in (0.0, math.pi))
        cross, scale = one.polyexp._projector(zero.polyexp)
        overlap = cross._contract([(0, 1)], scale).evaluate()[0]
        unit = torch.ones_like(overlap)
        self.gram = torch.stack([unit, overlap, overlap.conj(), unit]).reshape(2, 2)
        gap = overlap.abs()
        if 1 - gap <= math.sqrt(torch.finfo(gap.dtype).eps) * (1 + gap):
            raise ValueError('The GKP Gram matrix is ill-conditioned. Reduce epsilon')
        self.condition_number = (1 + gap) / (1 - gap)
        # The two-by-two formula avoids differentiating degenerate eigenvectors
        # as the combs become orthogonal at high squeezing.
        root = (1 - gap.square()).sqrt()
        identity = torch.eye(2, dtype=unit.dtype, device=unit.device)
        inverse_root = ((2 + root) * identity - self.gram) / (root * (2 + 2 * root).sqrt())
        # The native source keeps the same peak grid for all input angles.
        self._grid = zero
        self._coefficients = torch.cat([zero.coeff_c, one.coeff_c]).mT @ inverse_root

    def encode(self, target: str | tuple[float, float]) -> BargmannState:
        """Encode a probe using the fixed isometry, in the native Bargmann representation."""
        coeff = self._coefficients @ logical_vector(target).to(self._coefficients)
        return self._grid._with_tensors(self._grid.mat_a, self._grid.vec_b, coeff.unsqueeze(0))


@dataclass(frozen=True)
class LogicalReadout:
    """Terminal evaluation on a normalized trajectory, with the incoming weight stored separately.

    z and x hold the even/odd bin masses. missing holds the q/p tails.
    rho is the two-dimensional projection without conditioning on code-space
    retention. Its trace is retention. fidelity conditions on that event.
    """

    weight: torch.Tensor
    rho: torch.Tensor
    retention: torch.Tensor
    leakage: torch.Tensor
    overlap: torch.Tensor
    fidelity: torch.Tensor | None
    z: torch.Tensor
    x: torch.Tensor
    missing: torch.Tensor


@_loss_readout
def _projection(state: BargmannState, code: GKPCode) -> torch.Tensor:
    """Compute V† rho V by Gaussian contractions, preserving scales and herald derivatives."""
    kernel = state.polyexp._for_product()
    basis = [
        code.encode(label).polyexp._for_product(kernel.mat_a.real.dtype).to(kernel.dtype, kernel.device)
        for label in ('0', '1')
    ]
    pairs = [(0, 2), (1, 3)] if state.den_mat else [(0, 1)]
    capacity = _block_size(kernel, True, ())

    def element(test: BargmannPolyExp) -> torch.Tensor:
        # Block the physical side before multiplying by the code comb.
        width = max(1, capacity // test.nlin)
        total = kernel.coeff_c.new_zeros(())
        for part in kernel._term_blocks(slice(None), width):
            total = total + part.tensor_product(test).contract(pairs).evaluate()[0]
        return total

    if state.den_mat:
        elements = [element(left.conj().tensor_product(right)) for left in basis for right in basis]
        return torch.stack(elements).reshape(2, 2)
    amplitudes = torch.stack([element(bra.conj()) for bra in basis])
    return torch.outer(amplitudes, amplitudes.conj())


def _bin_masses(state: BargmannState, cells: int, order: int) -> torch.Tensor:
    """Integrate each complete cell by Gauss-Legendre quadrature without rescaling the finite window."""
    spacing = _default_spacing()
    kernel = state.polyexp
    nodes, weights = (kernel.mat_a.real.new_tensor(x) for x in leggauss(order))
    peaks = torch.arange(-cells, cells + 1, device=kernel.device)
    grid = ((peaks[:, None] + nodes / 2) * spacing).flatten()
    masses = []
    for phi in (0.0, math.pi / 2):
        density = state._marginal_values(kernel, 0, phi, grid)
        bins = density.reshape(-1, order) @ weights * (spacing / 2)
        masses.append(torch.stack([bins[peaks % 2 == k].sum() for k in (0, 1)]))
    return torch.stack(masses)


def logical_readout(
    state: BargmannState | BosonicState,
    code: GKPCode,
    target: str | tuple[float, float] = '0',
    *,
    continuous: tuple[float, float] | torch.Tensor = (0.0, 0.0),
    pauli: tuple[int, int] | torch.Tensor = (0, 0),
    cells: int = 10,
    order: int = 32,
) -> LogicalReadout:
    """Read one terminal data mode and evaluate the overlap with a specified logical target.

    Positive continuous frame entries are shifts still to be applied to q,p.
    Displace a readout copy only, then interpret X,Z as logical bit and phase
    flips. This does not introduce active displacement losses or change the input.
    Each axis integrates the peaks -cells through +cells at the given order.
    Increase the order and window separately to check convergence.
    """
    if isinstance(state, BosonicState):
        state = bosonic_to_bargmann(state)
    if not isinstance(state, BargmannState) or state.nmode != 1 or state.polyexp.batch_size != 1:
        raise ValueError('Expected a single one-mode finite-energy trajectory')
    if type(cells) is not int or cells < 0 or type(order) is not int or order < 2:
        raise ValueError('Expected a nonnegative number of side cells and order >= 2')
    if isinstance(continuous, tuple):
        shifts = torch.stack(
            [torch.as_tensor(x, dtype=state.mat_a.real.dtype, device=state.mat_a.device) for x in continuous]
        )
    else:
        shifts = torch.as_tensor(continuous, dtype=state.mat_a.real.dtype, device=state.mat_a.device)
    bits = torch.as_tensor(pauli, device=state.mat_a.device)
    if shifts.shape != (2,) or not torch.isfinite(shifts).all():
        raise ValueError('Expected two finite frame shifts')
    if bits.shape != (2,) or not ((bits == 0) | (bits == 1)).all():
        raise ValueError('Expected two Pauli bits')
    # Apply the readout precision before settling the frame. A displaced
    # density kernel can underflow in float32 before its Gaussian contraction.
    input_dtype = state.mat_a.real.dtype
    state = state._new(state._readout_kernel())
    probe = logical_vector(target).to(state.mat_a)
    weight = _readout_weight(state, input_dtype=input_dtype)[0]
    if not torch.isfinite(weight) or weight <= 0:
        raise ValueError('Logical readout requires positive branch weight')
    for axis, shift in enumerate(shifts):
        if _tracks_derivatives(shift) or shift != 0:
            state = translate(state, 0, axis, shift)
    rho = _projection(state, code) / weight
    z, x = _bin_masses(state, cells, order) / weight
    if bits[1]:
        signs = rho.new_tensor([1.0, -1.0])
        rho = signs[:, None] * rho * signs[None, :]
        x = x.flip(0)
    if bits[0]:
        rho = rho.flip((0, 1))
        z = z.flip(0)
    tol = max(1e-9, 200 * torch.finfo(input_dtype).eps)
    if not torch.isfinite(rho).all() or not torch.allclose(rho, rho.mH, atol=tol, rtol=0):
        raise ValueError('Projected state must be finite and Hermitian')
    rho = (rho + rho.mH) / 2
    retention = rho.trace().real
    if torch.linalg.eigvalsh(rho)[0] < -tol or retention > 1 + tol:
        raise ValueError('Invalid code-space projection')
    missing = 1 - torch.stack([z.sum(), x.sum()])
    if not torch.isfinite(missing).all() or (torch.cat([z, x, missing]) < -tol).any():
        raise ValueError('Quadrature integration out of range. Check the input and increase the order')
    # Remove roundoff only after checking positivity and the missing mass.
    retention = retention.clamp(0, 1)
    overlap = (probe.conj() @ rho @ probe).real.clamp_min(0).clamp_max(retention)
    fidelity = (overlap / retention).clamp_max(1) if retention > 100 * torch.finfo(weight.dtype).eps else None
    return LogicalReadout(
        weight, rho, retention, 1 - retention, overlap, fidelity, z.clamp(0, 1), x.clamp(0, 1), missing.clamp(0, 1)
    )


@dataclass(frozen=True)
class Estimate:
    """Sample mean and 95% interval, undefined for an empty sample."""

    count: int
    mean: float | None
    lower: float | None
    upper: float | None


@dataclass(frozen=True)
class TrajectorySummary:
    """Statistics on all completed trajectories and the explicitly selected subset."""

    full: Estimate
    selected: Estimate
    acceptance: float | None
    method: str


def _probabilities(values: Sequence[float] | torch.Tensor) -> torch.Tensor:
    if isinstance(values, torch.Tensor) and values.is_complex():
        raise ValueError('Probabilities must be real')
    sample = torch.as_tensor(values, dtype=torch.double, device='cpu').detach()
    if sample.ndim != 1 or not ((sample >= 0) & (sample <= 1)).all():
        raise ValueError('Supply one probability in [0, 1] per complete trajectory')
    return sample


def _selection(sample: torch.Tensor, accepted: Sequence[bool] | torch.Tensor | None) -> torch.Tensor:
    mask = torch.ones_like(sample, dtype=torch.bool) if accepted is None else torch.as_tensor(accepted, device='cpu')
    if mask.shape != sample.shape or (mask.numel() and mask.dtype != torch.bool):
        raise ValueError('Expected one boolean per trajectory')
    return mask.bool()


def trajectory_summary(
    values: Sequence[float] | torch.Tensor,
    *,
    accepted: Sequence[bool] | torch.Tensor | None = None,
    binary: bool = False,
    paired_with: Sequence[float] | torch.Tensor | None = None,
) -> TrajectorySummary:
    """Estimate means on complete independent trajectories, using one value per trajectory.

    For actual independent binary outcomes set binary=True to use Wilson
    intervals. For integrated conditional probabilities or matched differences
    use Hoeffding intervals on [0,1] or [-1,1]. Paired differences have sign
    values minus paired_with. A missing trajectory must be counted separately
    as a failure, not represented by a guessed probability.
    """
    sample = _probabilities(values)
    if paired_with is not None:
        other = _probabilities(paired_with)
        if other.shape != sample.shape:
            raise ValueError('Pair complete trajectories one-to-one')
        sample = sample - other
    if binary and (paired_with is not None or not ((sample == 0) | (sample == 1)).all()):
        raise ValueError('Wilson intervals require independent binary outcomes')
    mask = _selection(sample, accepted)

    def estimate(data: torch.Tensor) -> Estimate:
        n = data.numel()
        if not n:
            return Estimate(0, None, None, None)
        mean = data.mean().item()
        if binary:
            z = 1.959963984540054
            center = (n * mean + z**2 / 2) / (n + z**2)
            delta = z * math.sqrt(n * mean * (1 - mean) + z**2 / 4) / (n + z**2)
            return Estimate(n, mean, max(0, center - delta), min(1, center + delta))
        low = -1 if paired_with is not None else 0
        delta = (1 - low) * math.sqrt(math.log(40) / (2 * n))
        return Estimate(n, mean, max(low, mean - delta), min(1, mean + delta))

    full = estimate(sample)
    selected = estimate(sample[mask])
    fraction = selected.count / full.count if full.count else None
    return TrajectorySummary(full, selected, fraction, 'wilson' if binary else 'hoeffding')


def conditional_fidelity(
    overlaps: Sequence[float] | torch.Tensor,
    retentions: Sequence[float] | torch.Tensor,
    *,
    accepted: Sequence[bool] | torch.Tensor | None = None,
) -> TrajectorySummary:
    """Estimate fidelity after projecting a mixture of independent trajectories.

    Average unconditioned overlaps and retained weights before taking their
    ratio. For the population ratio F, overlap - F * retention has mean zero
    and lies in [-F, 1-F]. Invert its 95% Hoeffding bound to obtain the interval.
    A numerically unresolved mean retention leaves fidelity undefined.
    """
    overlap, retention = _probabilities(overlaps), _probabilities(retentions)
    if overlap.shape != retention.shape or (overlap > retention).any():
        raise ValueError('Expected one overlap bounded by its retention per trajectory')
    mask = _selection(overlap, accepted)

    def estimate(values: torch.Tensor, weights: torch.Tensor) -> Estimate:
        n, total = values.numel(), weights.sum().item()
        if total <= n * 100 * torch.finfo(weights.dtype).eps:
            return Estimate(n, None, None, None)
        mean = values.sum().item() / total
        delta = math.sqrt(n * math.log(40) / 2) / total
        return Estimate(n, mean, max(0, mean - delta), min(1, mean + delta))

    full = estimate(overlap, retention)
    selected = estimate(overlap[mask], retention[mask])
    fraction = selected.count / full.count if full.count else None
    return TrajectorySummary(full, selected, fraction, 'hoeffding_ratio')


@dataclass(frozen=True)
class WindowResult:
    """Fukui acceptance statistics and an independent random subset of the same size."""

    margin: float
    summary: TrajectorySummary
    random_selection: Estimate


def window_scan(
    values: Sequence[float] | torch.Tensor,
    residuals: torch.Tensor,
    *,
    spacing: float,
    margins: Sequence[float] = (0.0, 0.05, 0.5),
    seed: int = 0,
    binary: bool = False,
) -> tuple[WindowResult, ...]:
    """Compare Fukui windows on a fixed evaluation set after preparation.

    Supply one terminal result per trajectory and compensated residuals of
    shape (trajectories, ..., 2). Every recorded q and p must be reliable to
    keep a trajectory. A margin of 0.05 denotes five percent of a spacing.
    The control is a nested random subset from one separate seeded permutation.
    This diagnostic does not change the simulated trajectories. Preparation
    attempts and timeouts belong to the resource ledger, outside this sample.
    """
    sample = _probabilities(values)
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError('Expected a positive finite spacing')
    if not isinstance(residuals, torch.Tensor) or residuals.dtype not in (torch.float, torch.double):
        raise ValueError('Expected real floating residuals')
    if residuals.ndim < 2 or residuals.shape[-1] != 2 or residuals.shape[0] != sample.numel() or not residuals.numel():
        raise ValueError('Expected all q/p residuals for each trajectory')
    peaks = residuals.detach().cpu().abs().flatten(1).amax(-1)
    a = peaks.new_tensor(spacing)
    if not torch.isfinite(a) or a / 2 <= 0 or not (peaks <= a / 2).all():
        raise ValueError('Expected centered residuals in the supplied grid')
    order = torch.randperm(len(sample), generator=torch.Generator().manual_seed(seed))
    results = []
    for margin in margins:
        if not 0 <= margin <= 0.5:
            raise ValueError('Expected a fractional margin in [0, 0.5]')
        keep = peaks <= a * (0.5 - margin)
        summary = trajectory_summary(sample, accepted=keep, binary=binary)
        control = trajectory_summary(sample[order[: summary.selected.count]], binary=binary)
        results.append(WindowResult(margin, summary, control.full))
    return tuple(results)


@dataclass(frozen=True)
class Calibration:
    """Binary forecast scores with reliability bins (count, mean forecast, observed frequency)."""

    event: str
    brier: float
    log_loss_bits: float
    reliability: tuple[tuple[int, float | None, float | None], ...]


def calibration(
    forecasts: Sequence[float] | torch.Tensor,
    labels: Sequence[int] | torch.Tensor,
    *,
    forecast_event: str,
    label_event: str,
    bins: int = 10,
) -> Calibration:
    """Score probabilities against matching observed events, retaining infinite loss for impossible predictions."""
    p, y = _probabilities(forecasts), _probabilities(labels)
    if not forecast_event or forecast_event != label_event:
        raise ValueError('Forecast and observed events must match')
    if not p.numel() or p.shape != y.shape or not ((y == 0) | (y == 1)).all():
        raise ValueError('Expected one observed binary outcome for every forecast')
    if type(bins) is not int or bins < 1:
        raise ValueError('Expected a positive number of bins')
    index = (p * bins).long().clamp_max(bins - 1)
    curve = []
    for i in range(bins):
        mask = index == i
        n = int(mask.sum())
        curve.append((n, p[mask].mean().item(), y[mask].mean().item()) if n else (0, None, None))
    log_probability = torch.where(y.bool(), p.log(), torch.log1p(-p))
    return Calibration(
        forecast_event, (p - y).square().mean().item(), -log_probability.mean().item() / math.log(2), tuple(curve)
    )
