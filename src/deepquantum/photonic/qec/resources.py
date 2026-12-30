"""Heralded GKP inputs and independent resource selection for a scheduled round."""

import math
import random
from dataclasses import dataclass, field
from itertools import permutations

import torch

import deepquantum.photonic as dqp

from .._components import check_expansion
from .._optics import _control, gaussian_noise, translate
from ..bargmann import _vacuum_std
from ..gate import BeamSplitter, ControlledX, PhaseShift
from ..state import BargmannState, _has_derivative
from .knill import _default_spacing

__all__ = [
    'PreparedResource',
    'ResourceEvent',
    'ResourceQuality',
    'ResourceSpec',
    'Selection',
    'pair_resources',
    'postselect_resource',
    'select_resources',
]


@dataclass(frozen=True)
class ResourceQuality:
    """Independently calibrated peak widths, envelope width and target overlap."""

    db: float
    width_q: float
    width_p: float
    envelope: float
    overlap: float

    def __post_init__(self):
        if not math.isfinite(self.db) or not 0 <= self.overlap <= 1:
            raise ValueError('Invalid quality calibration')
        if not all(0 < v < math.inf for v in (self.width_q, self.width_p, self.envelope)):
            raise ValueError('Expected finite positive widths')


@dataclass(frozen=True)
class ResourceSpec:
    """One resource instance. Units, offsets and times refer to the preparation output.

    The role is data, plus, zero, qunaught or an already entangled Bell pair.
    Known displacements are in circuit units after phase rotation. Quality is
    an external calibration available at preparation, never an offline fit
    on the current state. Arrival and pattern times use the schedule clock.
    """

    instance: str
    source: str
    batch: str
    role: str
    label: str
    ready: float = 0
    pattern_at: float = 0
    quality: ResourceQuality | None = None
    attempts: int = 1
    photons: float = 0
    units: tuple[float, float] = field(default_factory=lambda: (dqp.hbar, dqp.kappa))
    spacing: float = field(default_factory=_default_spacing)
    phase: float | torch.Tensor = 0
    offset: tuple[float | torch.Tensor, float | torch.Tensor] = (0, 0)
    reference_plane: str = 'source-output'

    def __post_init__(self):
        if not all(
            isinstance(s, str) and s for s in (self.instance, self.source, self.batch, self.label, self.reference_plane)
        ):
            raise ValueError('Expected a named source, instance, batch, label and reference plane')
        labels = {'plus': '+', 'zero': '0', 'qunaught': 'qunaught', 'bell': 'bell', 'data': self.label}
        if labels.get(self.role) != self.label:
            raise ValueError('Resource role and logical label do not match')
        if type(self.attempts) is not int or self.attempts < 1 or not 0 <= self.photons < math.inf:
            raise ValueError('Invalid preparation cost')
        if not all(0 <= t < math.inf for t in (self.ready, self.pattern_at)):
            raise ValueError('Invalid preparation time')
        if len(self.offset) != 2 or not all(
            math.isfinite(v.detach() if isinstance(v, torch.Tensor) else v) for v in (*self.offset, self.phase)
        ):
            raise ValueError('Invalid source calibration')
        if self.quality is not None and not isinstance(self.quality, ResourceQuality):
            raise ValueError('Expected calibrated resource quality')
        self.check_units()

    def check_units(self) -> None:
        """Require the resource and the current circuit to use the same quadrature units."""
        if self.units != (dqp.hbar, dqp.kappa) or not math.isclose(self.spacing, _default_spacing(), rel_tol=1e-7):
            raise ValueError('Resource units or logical grid spacing changed')


@dataclass(frozen=True)
class ResourceEvent:
    """Actual detector and arm order for a source. None denotes a missing report."""

    spec: ResourceSpec
    detector: str
    measured: tuple[int, ...]
    kept: tuple[int, ...]
    pattern: tuple[int, ...] | None

    def __post_init__(self):
        if self.detector not in ('pnrd', 'threshold', 'breeding'):
            raise ValueError('Unsupported herald detector')
        wires = self.measured + self.kept
        if len(self.kept) != (2 if self.spec.role == 'bell' else 1) or len(set(wires)) != len(wires):
            raise ValueError('Measured and kept arms must be distinct and consistent with the role')
        if not self.measured or any(type(w) is not int or w < 0 for w in wires):
            raise ValueError('Expected an ordered list of original detector ports')
        if self.pattern is not None and (
            len(self.pattern) != len(self.measured)
            or any(type(n) is not int or n < 0 or (self.detector == 'threshold' and n > 1) for n in self.pattern)
        ):
            raise ValueError('Invalid herald pattern')


@dataclass(frozen=True)
class PreparedResource:
    """A physical resource and its probability ledger, kept out of the decoder.

    For an external or breeding source pass its event weight, input weight
    and normalization flag explicitly. A zero-weight branch cannot be used.
    """

    state: BargmannState
    event: ResourceEvent
    weight: torch.Tensor
    input_weight: torch.Tensor
    normalized: bool

    def __post_init__(self):
        if not isinstance(self.state, BargmannState) or self.state.polyexp.batch_size != 1:
            raise ValueError('Expected one native Bargmann resource')
        if self.state.nmode != len(self.event.kept) or (self.event.detector == 'threshold' and not self.state.den_mat):
            raise ValueError('Resource modes or density representation do not match detection')
        if type(self.normalized) is not bool:
            raise ValueError('Specify whether the state is already normalized')
        for w in (self.weight, self.input_weight):
            if (
                not isinstance(w, torch.Tensor)
                or w.numel() != 1
                or not w.is_floating_point()
                or w.device != self.state.mat_a.device
                or not (torch.isfinite(w).all() and w > 0)
            ):
                raise ValueError('Invalid or zero-weight preparation event')
        tol = 100 * torch.finfo(self.state.mat_a.real.dtype).eps
        probability = self.weight / self.input_weight
        if not probability > 0:
            raise ValueError('Preparation probability is unresolved at this precision')
        if probability > 1 + tol:
            raise ValueError('Preparation event exceeds the input weight')
        norm = self.state.norm()
        target = torch.ones_like(norm) if self.normalized else self.weight.to(norm).reshape_as(norm)
        if not norm > 0 or not torch.allclose(norm, target, atol=0, rtol=max(tol, 1e-9)):
            raise ValueError('Reported event weight does not match the normalization flag')

    @property
    def probability(self) -> torch.Tensor:
        """Probability conditional on the preparation input, excluding earlier events."""
        # Only positive roundoff within the validated norm tolerance can exceed one.
        return (self.weight / self.input_weight).clamp_max(1)

    def ready_state(self, now: float, *, decay: float = 0) -> BargmannState:
        """Normalize once, undo the known calibration, then apply waiting loss."""
        spec = self.event.spec
        spec.check_units()
        if not spec.ready <= now < math.inf or not 0 <= decay < math.inf:
            raise ValueError('Resource not ready or invalid storage loss')
        state = self.state if self.normalized else self.state._normalize(self.weight.to(self.state.mat_a.real))
        transmittance = math.exp(-decay * (now - spec.ready))
        for w in range(state.nmode):
            for axis, value in enumerate(spec.offset):
                if value or (isinstance(value, torch.Tensor) and _has_derivative(value)):
                    state = translate(state, w, axis, -value)
            if spec.phase or (isinstance(spec.phase, torch.Tensor) and _has_derivative(spec.phase)):
                state = PhaseShift(_control(-spec.phase, state.mat_a.real), nmode=state.nmode, wires=w)(state)
            if transmittance < 1:
                state = gaussian_noise(state, w, transmittance)
        return state


def postselect_resource(
    circuit: dqp.QumodeCircuit,
    spec: ResourceSpec,
    wires: tuple[int, ...],
    pattern: tuple[int, ...],
    *,
    detector: str = 'pnrd',
    normalize: bool = True,
) -> PreparedResource:
    """Use the most recent circuit state without executing the preparation again."""
    if circuit.backend not in ('gaussian', 'bargmann') or detector not in ('pnrd', 'threshold'):
        raise ValueError('Expected native Gaussian or Bargmann photon counting')
    state, weight, info = circuit.post_select(wires, pattern, detector=detector, normalize=normalize, return_info=True)
    event = ResourceEvent(spec, detector, tuple(wires), info['remaining_wires'], tuple(pattern))
    return PreparedResource(state, event, weight, info['input_weight'], normalize)


def _roles(protocol: str, method: str) -> tuple[str, ...]:
    if protocol == 'steane' or (protocol == 'knill' and method == 'controlled'):
        return ('plus', 'zero')
    if protocol == 'knill' and method == 'qunaught_bs':
        return ('qunaught', 'qunaught')
    if protocol == 'knill' and method == 'bell':
        return ('bell',)
    raise ValueError('Expected a supported protocol and Bell preparation')


def pair_resources(
    resources: tuple[PreparedResource, ...],
    protocol: str,
    *,
    method: str = 'qunaught_bs',
    now: float,
    decay: float = 0,
    max_bytes: int | None = None,
) -> BargmannState:
    """Assemble the auxiliary modes only, preserving arm order and existing Bell correlations."""
    specs = [r.event.spec for r in resources]
    if tuple(s.role for s in specs) != _roles(protocol, method) or len({s.instance for s in specs}) != len(specs):
        raise ValueError('Incorrect or repeated auxiliary resource')
    mixed = decay > 0 and any(now > s.ready for s in specs)
    check_expansion(
        *(r.state for r in resources),
        stage='auxiliary pairing',
        max_bytes=max_bytes,
        density=mixed,
        extra=4 if mixed or protocol == 'knill' else 0,
    )
    first = resources[0].ready_state(now, decay=decay)
    if len(resources) == 1:
        return first
    first, second = BargmannState._common_dtype((first, resources[1].ready_state(now, decay=decay)))
    pair = first.tensor_product(second)
    if protocol == 'steane':
        return pair
    if method == 'controlled':
        return ControlledX(pair.mat_a.real.new_tensor(1), nmode=2, wires=[0, 1])(pair)
    return BeamSplitter(pair.mat_a.real.new_tensor([math.pi / 4, 0]), nmode=2, wires=[0, 1])(pair)


@dataclass(frozen=True)
class Selection:
    """A pairing with incurred cost and separate storage transmittances."""

    resources: tuple[PreparedResource, ...]
    attempts: int
    photons: float
    transmission: tuple[float, ...]


def select_resources(
    pool: list[PreparedResource],
    protocol: str,
    *,
    policy: str,
    now: float,
    decay: float,
    method: str = 'qunaught_bs',
    max_attempts: int | None = None,
    max_photons: float | None = None,
    seed: int = 0,
) -> Selection:
    """Compare random, dB-only and quality-aware pairing under the same budget.

    The pool contains prepared alternatives with independent acquisition costs.
    The quality heuristic penalizes mismatched envelopes, loss and low overlap.
    It is a selection criterion, not a predicted logical error rate.
    """
    roles = _roles(protocol, method)
    if (max_attempts is not None and (type(max_attempts) is not int or max_attempts < 1)) or (
        max_photons is not None and not 0 <= max_photons < math.inf
    ):
        raise ValueError('Invalid resource budget')
    if not 0 <= now < math.inf or not 0 <= decay < math.inf or policy not in ('random', 'db', 'quality'):
        raise ValueError('Invalid pairing policy, schedule or loss')
    if len({r.event.spec.instance for r in pool}) != len(pool):
        raise ValueError('Repeated resource in pool')
    for resource in pool:
        resource.event.spec.check_units()
    options = []
    for group in permutations(pool, len(roles)):
        specs = [r.event.spec for r in group]
        if tuple(s.role for s in specs) != roles or any(s.ready > now for s in specs):
            continue
        attempts = sum(s.attempts for s in specs)
        photons = sum(s.photons for s in specs)
        if max_attempts is not None and attempts > max_attempts or max_photons is not None and photons > max_photons:
            continue
        eta = tuple(math.exp(-decay * (now - s.ready)) for s in specs)
        if policy != 'random' and any(s.quality is None for s in specs):
            raise ValueError('A quality calibration is required for this policy')
        score = 0
        if policy == 'db':
            score = -sum(s.quality.db for s in specs)
        elif policy == 'quality':
            widths = [s.quality for s in specs]
            for i, (q, t) in enumerate(zip(widths, eta, strict=True)):
                variance = (q.width_q**2 + q.width_p**2) / 2
                if protocol == 'steane':
                    variance = (q.width_q if i == 0 else q.width_p) ** 2
                score += (t * variance + (1 - t) * _vacuum_std() ** 2) / _default_spacing() ** 2 + 1 - q.overlap
            score += abs(math.log(widths[0].envelope / widths[-1].envelope))
        options.append((score, Selection(group, attempts, photons, eta)))
    if not options:
        raise ValueError('No feasible pairing under the resource budget and schedule')
    if policy == 'random':
        return random.Random(seed).choice(options)[1]
    return min(options, key=lambda x: x[0])[1]
