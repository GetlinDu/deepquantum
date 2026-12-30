"""Allocation guards and coherent reduction of native Bargmann sums."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from ._homodyne import HomodyneDetector, _real_batch, condition_homodyne
from .bargmann import BargmannPolyExp, _bargmann_derivative, _moment_generating, _tracks_derivatives
from .circuit import QumodeCircuit
from .gradient import _loss_readout
from .moments import quadrature_moments_ladder
from .source import SinglePhotonSource
from .state import BargmannState
from .utils import _validate_budget


def expansion_bytes(
    *states: BargmannState, density: bool = False, extra: int = 0, photon_ranks: tuple[int, ...] = ()
) -> int:
    """Account for one materialized product, including log scales, before expansion.

    No sharing discount is assumed. This is not a bound on workspace or autograd.
    'extra' counts additional free variables in a subsequent local contraction.
    """
    dm = density or any(s.den_mat for s in states)
    # Each single-photon replacement adds one binary derivative per ket or
    # bra, plus one mixture component per factor column. Thermal inputs
    # replace an existing mode without growing the kernel.
    terms = math.prod(photon_ranks)
    derivatives = len(photon_ranks) * (2 if dm else 1)
    coeff = 2**derivatives
    size = extra + derivatives
    batch = max(s.polyexp.batch_size for s in states)
    width = max(s.mat_a.element_size() for s in states)
    for s in states:
        kernel = s.polyexp
        if kernel.batch_size not in (1, batch):
            raise ValueError('Incompatible product batches')
        power = 2 if dm and not s.den_mat else 1
        terms *= kernel.nlin**power
        coeff *= math.prod(kernel.aux_shape) ** power
        size += kernel.mat_a.shape[-1] * power
    return batch * terms * ((size**2 + size + coeff) * width + width // 2)


def check_expansion(
    *states: BargmannState,
    stage: str,
    max_bytes: int | None,
    density: bool = False,
    extra: int = 0,
    photon_ranks: tuple[int, ...] = (),
) -> int:
    """Refuse an explicit tensor exceeding the known per-allocation budget."""
    _validate_budget(max_bytes)
    n = expansion_bytes(*states, density=density, extra=extra, photon_ranks=photon_ranks)
    if max_bytes is not None and n > max_bytes:
        raise MemoryError(
            f'{stage} requires {n} bytes for one dense kernel, max_bytes={max_bytes} (excludes workspace/gradients)'
        )
    return n


def check_bargmann_sources(
    circuit: QumodeCircuit, max_bytes: int | None, *, density: bool = False, extra: int = 0
) -> int:
    """Bound native source expansion before circuit execution and return the density term count."""
    sources = tuple(circuit.sources.values())
    states = [circuit.init_state, *(s for s in sources if isinstance(s, BargmannState))]
    ranks = tuple(s.components.shape[1] for s in sources if isinstance(s, SinglePhotonSource))
    check_expansion(
        *states, stage='input sources', max_bytes=max_bytes, density=density, extra=extra, photon_ranks=ranks
    )
    return math.prod(ranks) * math.prod(s.polyexp.nlin ** (1 if s.den_mat else 2) for s in states)


@dataclass(frozen=True)
class Reduction:
    """Per-trajectory counts and weight change, not a physical error bound."""

    original: int
    merged: int
    retained: int
    mass_before_normalizing: float


def reduce_components(
    state: BargmannState, threshold: float | None = 1e-10, max_components: int | None = None
) -> tuple[BargmannState, Reduction]:
    """Coherently combine identical kernels before any approximate ket truncation.

    Rank ket terms by individual Hilbert norm, including their auxiliary derivatives.
    An arbitrary subset of density terms need not define a positive operator, so
    density operators are only merged exactly. Never tie independently trainable terms.
    """
    k = state.polyexp
    if k.batch_size != 1:
        raise ValueError('Reduce each trajectory separately')
    if (
        threshold is not None
        and not 0 <= threshold < 1
        or max_components is not None
        and (type(max_components) is not int or max_components < 1)
    ):
        raise ValueError('Invalid component budget')
    a, b, c, s = k.mat_a[0], k.vec_b[0], k.coeff_c[0], k._term_scales()[0]
    n = len(c)
    moving_kernel = _tracks_derivatives(a) or _tracks_derivatives(b)
    if not moving_kernel and n > 1:
        keys = torch.view_as_real(torch.cat([a.flatten(1), b], 1)).flatten(1)
        unique, group = torch.unique(keys, dim=0, return_inverse=True)
        count = len(unique)
        if count < n:
            representatives = group.new_full((count,), n).scatter_reduce_(
                0, group, torch.arange(n, device=c.device), 'amin'
            )
            a, b = a[representatives], b[representatives]
            if k.log_scale is not None:
                # Cancel equal-scale peaks first. Aligning to the largest exponent
                # immediately can turn exp(s) + 1 - exp(s) into zero.
                levels, level = torch.unique(s.detach(), return_inverse=True)
                pairs, index = torch.unique(torch.stack((group, level), 1), dim=0, return_inverse=True)
                if _tracks_derivatives(s):
                    c = c * (s - s.detach()).exp().reshape(n, *([1] * len(k.aux_shape)))
                c = c.new_zeros(len(pairs), *k.aux_shape).index_add(0, index, c)
                group, level = pairs.unbind(1)
                s = levels[level]
                if not _tracks_derivatives(c):
                    live = (c.reshape(len(c), -1) != 0).any(1)
                    group, c, s = group[live], c[live], s[live]
            scale = s.new_full((count,), -torch.inf).scatter_reduce_(0, group, s, 'amax')
            relative = torch.exp(s - scale[group]).reshape(len(s), *([1] * len(k.aux_shape)))
            c = c.new_zeros(count, *k.aux_shape).index_add(0, group, c * relative)
            s = scale
    differentiable = moving_kernel or _tracks_derivatives(c) or _tracks_derivatives(s)
    if not differentiable:
        live = (c.reshape(len(c), -1) != 0).any(1)
        a, b, c, s = a[live], b[live], c[live], s[live]
    merged = len(c)
    if not merged:
        raise ValueError('All components cancelled')
    if state.den_mat:
        if max_components is not None and merged > max_components:
            raise MemoryError('Cannot prune density terms independently while preserving positivity')
    elif threshold or max_components:
        with torch.no_grad():
            terms = state._new(
                BargmannPolyExp._from_tensors(a[:, None], b[:, None], c[:, None], k.aux_sizes, s[:, None])
            )
            weights = terms.norm()
            keep = weights >= weights.max() * (threshold or 0.0) ** 2
            if differentiable:
                # At zero amplitude a term can still carry a first derivative.
                keep |= weights == 0
            if max_components and keep.sum() > max_components:
                keep = weights.argsort(descending=True, stable=True)[:max_components]
        # Only the discrete selection is detached, not the retained tensors.
        a, b, c, s = a[keep], b[keep], c[keep], s[keep]
    if not len(c):
        raise ValueError('Approximation removed every term')
    if len(c) == n:
        return state, Reduction(n, merged, n, 1.0)
    if len(a) > 1 and not _tracks_derivatives(a) and torch.equal(a, a[:1].expand_as(a)):
        a = a[:1].expand_as(a)
    reduced = state._new(BargmannPolyExp._from_tensors(a[None], b[None], c[None], k.aux_sizes, s[None]))
    mass = reduced.norm()
    if not mass > 0:
        raise ValueError('Reduction produced an unnormalizable state')
    return reduced._normalize(mass), Reduction(n, merged, len(c), mass.detach().item())


@_loss_readout
def _chunked_moments(state: BargmannState, wire: int, capacity: int) -> tuple[torch.Tensor, ...]:
    """Sum unnormalized derivatives first. Individual ket-bra blocks need not have real or positive trace."""
    kernel = state.polyexp

    def moments(part: BargmannPolyExp, scale: torch.Tensor | None = None) -> torch.Tensor:
        if scale is None:
            scale = part.log_scale
        generating = _moment_generating(part, [wire], scale)
        orders = ((), (1,), (0, 1), (1, 1), (0, 0, 1, 1))
        return torch.stack([_bargmann_derivative(generating, order) for order in orders], -1)

    raw = kernel._sum_chunks(capacity, moments, projector=not state.den_mat)
    weight = state._check_trace(raw[:, 0], kernel.mat_a.real.dtype)
    if not (weight > 0).all():
        raise ValueError('Moments require a positive trace')
    _, alpha, normal, anomalous, factorial = raw.unbind(-1)
    cov, mean = quadrature_moments_ladder(alpha[:, None], normal[:, None, None], anomalous[:, None, None], weight)
    n = normal.real / weight
    return n, factorial.real / weight + n - n.square(), cov, mean


def grouped_homodyne(
    states: Sequence[BargmannState],
    wire: int,
    readings: Sequence[float | torch.Tensor] | torch.Tensor,
    phi: float | torch.Tensor = 0.0,
    *,
    detector: HomodyneDetector | None = None,
    max_bytes: int | None = None,
) -> tuple[list[tuple[BargmannState, torch.Tensor]], list[dict]]:
    """Condition a heterogeneous list on fixed readings using equal-layout batches.

    Grouping is by physical layout, never by outcome. Supply a common angle or
    one per trajectory. The returned order is the original trajectory order.
    Reuse a quadratic block only on exact equality
    and only for fixed (non-trainable) matrices.
    """
    if len(states) != len(readings) or not states:
        raise ValueError('Provide one fixed reading per trajectory')
    groups = {}
    for i, state in enumerate(states):
        k = state.polyexp
        if k.batch_size != 1:
            raise ValueError('Each input represents one trajectory')
        layout = (state.den_mat, state.nmode, k.nlin, k.aux_shape, k.aux_sizes, k.dtype, k.device)
        groups.setdefault(layout, []).append(i)
    results = [None] * len(states)
    report = []
    for indices in groups.values():
        one = states[indices[0]]
        angles = _real_batch(phi, 'phi', one.mat_a)
        if angles.numel() not in (1, len(states)):
            raise ValueError('Expected one common phi or one angle per trajectory')
        cost = check_expansion(one, stage='batch homodyne', max_bytes=max_bytes, density=True, extra=4)
        width = len(indices) if max_bytes is None else min(max_bytes // cost, len(indices))
        for start in range(0, len(indices), width):
            part = indices[start : start + width]
            group = [states[idx] for idx in part]
            shared = all(not _tracks_derivatives(st.mat_a) and torch.equal(st.mat_a, group[0].mat_a) for st in group)
            batch = BargmannState._cat_batch(group, shared_matrix=shared)
            values = torch.cat([_real_batch(readings[i], 'sample', one.mat_a) for i in part])
            if values.numel() != len(part):
                raise ValueError('Provide one fixed reading per trajectory')
            angle = angles if angles.numel() == 1 else angles[part]
            kept, density = condition_homodyne(batch, wire, values, angle, detector=detector)
            report.append(dict(indices=tuple(part), shared=shared, bytes=cost * len(part)))
            for j, i in enumerate(part):
                row = kept._select_batch(j)
                row.cutoff = states[i].cutoff
                results[i] = (row, density[j : j + 1])
    return results, report
