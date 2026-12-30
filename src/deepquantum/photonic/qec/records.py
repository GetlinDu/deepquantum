"""Causal, state-free GKP observations, decisions and replay in circuit units."""

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch

from .._homodyne import HomodyneDetector
from ..state import _has_derivative
from .gkp import _decode_grid
from .scores import gkp_confidence


@dataclass(frozen=True)
class Frame:
    """Pending correction before readout. Positive shifts are added to observations."""

    continuous: tuple[float, float] = (0.0, 0.0)
    pauli: tuple[int, int] = (0, 0)

    def __post_init__(self):
        if (
            len(self.continuous) != 2
            or len(self.pauli) != 2
            or not all(math.isfinite(v.detach() if isinstance(v, torch.Tensor) else v) for v in self.continuous)
            or any(v not in (0, 1) for v in self.pauli)
        ):
            raise ValueError('Expected two finite displacements and two Pauli bits')

    def attenuate(self, amplitude: float, spacing: float) -> 'Frame':
        """Preserve the off-grid part of a known Pauli shift after attenuation."""
        if amplitude == 1 and not (isinstance(amplitude, torch.Tensor) and _has_derivative(amplitude)):
            return self
        # A constant empty frame is independent of loss, even at zero
        # transmission where differentiating sqrt(eta) * 0 would give NaN.
        if not any(self.pauli) and all(
            c == 0 and not (isinstance(c, torch.Tensor) and _has_derivative(c)) for c in self.continuous
        ):
            return self
        # Split the attenuated total once. A sequence of attenuators must
        # leave the same finite-envelope shift as their product.
        offsets, bits = [], []
        for c, p in zip(self.continuous, self.pauli, strict=True):
            bit = int(p and amplitude * (c + spacing) >= spacing / 2)
            offsets.append(amplitude * c + (amplitude * p - bit) * spacing)
            bits.append(bit)
        return Frame(tuple(offsets), tuple(bits))


@dataclass(frozen=True)
class VisibleRecord:
    """One observation, at exactly one reference plane. No simulator state is visible."""

    protocol: str
    axis: str
    value: float | torch.Tensor
    reference: str = 'lattice'
    spacing: float = math.sqrt(math.pi)
    trajectory_id: int = 1
    round_id: int = 1
    decision_id: int = 1
    time_s: float = 0.0
    frame: Frame = Frame()
    parity: int | None = None
    efficiency: float = 1.0
    gain: float = 1.0
    bias: float = 0.0
    scale: float = 1.0
    frame_gain: float = 1.0
    event: tuple[int, ...] | None = None
    resource_id: str | None = None
    past_actions: tuple[str, ...] = ()
    sigma: float | None = None
    damping: float = 1.0
    model_id: str = 'independent_gaussian'
    candidate_gain: float | None = None


@dataclass(frozen=True)
class DecodeAdvice:
    """Standard decision and its model risk. Does not authorize an action."""

    record: VisibleRecord
    calibrated: torch.Tensor | None
    y: torch.Tensor | None
    lattice_index: int | None
    parity: int | None
    residual: torch.Tensor
    suggested_displacement: torch.Tensor | None
    suggested_bit: int | None
    p_error: torch.Tensor
    llr: torch.Tensor
    reliable: bool | None
    saturated: bool
    sigma_eff: torch.Tensor
    strategy: str
    risk_action: str = 'standard'

    @property
    def lattice_value(self):
        """Optically scaled observation before the pending frame, if available."""
        if self.calibrated is None:
            return self.record.value if self.record.reference == 'lattice' else None
        return _optical_scale(self.calibrated, self.record)

    @property
    def candidate_displacement(self):
        """A calibrated alternative to the standard action. Its risk needs an independent model."""
        if self.record.candidate_gain is None:
            return None
        return -self.record.candidate_gain * self.residual


@dataclass(frozen=True)
class ActionReceipt:
    """Unique result of a decision. Frame changes are distinct from physical shifts."""

    trajectory_id: int
    decision_id: int
    actual_action: str | None
    output_wire: int
    displacement: tuple[float, float] = (0.0, 0.0)
    frame_delta: Frame = Frame()
    reason: str | None = None
    cost: float = 0.0

    @property
    def feedback_applied(self) -> bool:
        """Whether an action was committed, including a software update."""
        return self.actual_action is not None


@dataclass(frozen=True)
class BranchOp:
    """Pre-feedback checkpoint. Multiply its normalized density matrix by weight."""

    record: VisibleRecord
    checkpoint: object
    input_modes: tuple[int, ...]
    output_modes: tuple[int, ...]
    weight: torch.Tensor
    weight_kind: str = 'raw_density'

    @property
    def log_weight(self):
        """Logarithm of the branch weight, independent of kernel log scales."""
        return self.weight.log()


def _optical_scale(calibrated: torch.Tensor, row: VisibleRecord) -> torch.Tensor:
    return (calibrated * math.sqrt(2) if row.protocol == 'knill' else calibrated) * row.scale


def decode_record(
    row: VisibleRecord, *, strategy: str, sigma_eff=None, margin: float = 0.05, llr_limit: float | None = None
) -> DecodeAdvice:
    """Decode a single visible observation, preserving missing absolute information.

    'raw' is the detector voltage. 'calibrated' has undone detector gain, bias and efficiency.
    'lattice' already includes the optical scale. 'compensated' includes the pending frame.
    'residual' is centered and compensated and does not identify an absolute peak.
    """
    if type(row) is not VisibleRecord or row.protocol not in ('knill', 'steane') or row.axis not in ('q', 'p'):
        raise ValueError('Expected a single visible q or p observation')
    if (
        not isinstance(row.frame, Frame)
        or not isinstance(row.past_actions, tuple)
        or any(item not in ('displacement', 'continuous_frame', 'pauli_frame') for item in row.past_actions)
        or not isinstance(row.model_id, str)
        or not row.model_id
    ):
        raise ValueError('Expected a known frame, action history and model')
    if row.reference not in ('raw', 'calibrated', 'lattice', 'compensated', 'residual'):
        raise ValueError('Unknown reference plane')
    if not all(
        math.isfinite(x.detach() if isinstance(x, torch.Tensor) else x)
        for x in (row.gain, row.bias, row.scale, row.frame_gain, row.time_s, row.damping, row.spacing)
    ) or not (
        0 < row.efficiency <= 1
        and row.gain
        and row.scale > 0
        and row.spacing > 0
        and 0 <= row.damping <= 1
        and 0 <= margin <= 0.5
    ):
        raise ValueError('Invalid calibration, damping or window margin')
    if row.parity not in (None, 0, 1) or (row.protocol == 'knill' and row.damping != 1):
        raise ValueError('Invalid parity or Knill damping')
    if row.candidate_gain is not None and (row.protocol != 'steane' or not 0 <= row.candidate_gain <= 1):
        raise ValueError('Only Steane accepts a candidate gain between zero and one')
    v = row.value
    if isinstance(v, (complex, bool)) or (isinstance(v, torch.Tensor) and (v.is_complex() or v.dtype == torch.bool)):
        raise ValueError('Expected a real observation')
    if not isinstance(v, torch.Tensor) or v.dtype not in (torch.float32, torch.float64):
        v = torch.as_tensor(v, dtype=torch.double)
    if v.ndim or not torch.isfinite(v):
        raise ValueError('Expected one finite observation')
    spacing = v.new_tensor(row.spacing)
    if not torch.isfinite(spacing) or spacing / 2 <= 0:
        raise ValueError('Invalid grid precision')
    parity = row.parity
    calibrated = index = y = None
    if row.reference == 'residual':
        r = v
        if not -spacing / 2 <= r < spacing / 2:
            raise ValueError('Expected a half-open centered residual')
    else:
        y = v
        if row.reference in ('raw', 'calibrated'):
            detector = HomodyneDetector(efficiency=row.efficiency, gain=row.gain, bias=row.bias)
            calibrated = detector.calibrate(v) if row.reference == 'raw' else v
            y = _optical_scale(calibrated, row)
        if row.reference != 'compensated':
            i = 'qp'.index(row.axis)
            y = y + row.frame_gain * (row.frame.continuous[i] + row.frame.pauli[i] * row.spacing)
        if not torch.isfinite(y) or abs(y / spacing) > 1 / math.sqrt(torch.finfo(y.dtype).eps):
            raise ValueError('Grid peak parity cannot be resolved at this precision')
        peak, r = _decode_grid(y, spacing, require_peak=True)
        index = int(peak)
        if parity is not None and parity != index % 2:
            raise ValueError('Observed parity conflicts with the lattice reading')
        parity = index % 2
    width = row.sigma if sigma_eff is None else sigma_eff
    if width is None:
        raise ValueError('Missing sigma_eff')
    p, llr = gkp_confidence(r, row.spacing, width, strategy=strategy)
    if llr_limit is not None and not (0 < llr_limit < math.inf):
        raise ValueError('Invalid llr_limit')
    saturated = llr_limit is not None and bool(llr > llr_limit)
    reliable = bool(r.abs() <= spacing * (0.5 - margin)) if strategy == 'fukui' else None
    return DecodeAdvice(
        row,
        calibrated,
        y,
        index,
        parity,
        r,
        -r * row.damping if row.protocol == 'steane' else None,
        parity if row.protocol == 'knill' else None,
        p,
        llr.clamp_max(llr_limit) if saturated else llr,
        reliable,
        saturated,
        torch.as_tensor(width, dtype=v.dtype, device=v.device),
        strategy,
    )


def replay_records(
    records: Iterable[VisibleRecord], *, strategy='hard', sigma_eff=None, margin=0.05, llr_limit=None
) -> tuple[DecodeAdvice, ...]:
    """Replay interleaved trajectory records without creating states, receipts or random numbers."""
    return tuple(
        decode_record(r, strategy=strategy, sigma_eff=sigma_eff, margin=margin, llr_limit=llr_limit) for r in records
    )


def _axis_pair(items: tuple[DecodeAdvice, ...]) -> tuple[DecodeAdvice, DecodeAdvice] | None:
    """Match observations from one round and return them in q, p order."""
    if not items:
        return None
    first = items[0].record
    if len({a.strategy for a in items}) > 1 or any(a.record.spacing != first.spacing for a in items):
        raise ValueError('Cannot combine different scoring strategies or lattice units')
    axes = {a.record.axis: a for a in items}
    if len(axes) != len(items) or any(
        (r.protocol, r.trajectory_id, r.round_id) != (first.protocol, first.trajectory_id, first.round_id)
        or (r.protocol == 'knill' and r.decision_id != first.decision_id)
        for r in (a.record for a in items)
    ):
        raise ValueError('Cannot combine different rounds or duplicate axes')
    return (axes['q'], axes['p']) if len(axes) == 2 else None


def pauli_probs(advice: Iterable[DecodeAdvice]) -> torch.Tensor | None:
    """Return independent-axis standard risk (I, X, Y, Z), or None for a missing axis."""
    pair = _axis_pair(tuple(advice))
    if pair is None:
        return None
    x, z = (item.p_error for item in pair)
    return torch.stack(((1 - x) * (1 - z), x * (1 - z), x * z, (1 - x) * z))


def commit_action(
    items: Iterable[DecodeAdvice], recovery: str, wire: int, ledger: dict, *, gain: float | None = None
) -> ActionReceipt:
    """Authorize one action per trajectory and decision. The caller owns physical execution."""
    items = tuple(items)
    if not items:
        raise ValueError('Missing recovery decision')
    row = items[0].record
    key = (row.trajectory_id, row.decision_id)
    if key in ledger:
        raise ValueError('Duplicate recovery decision')
    if recovery not in ('active', 'frame', 'output_only'):
        raise ValueError('Unknown recovery')
    pair = _axis_pair(items) if row.protocol == 'knill' else None
    if row.protocol == 'knill' and pair is None:
        raise ValueError('Missing Bell measurement')
    if row.protocol == 'steane' and len(items) != 1:
        raise ValueError('Steane decisions must be sequential')
    if recovery == 'output_only':
        result = ActionReceipt(*key, None, wire, reason='output_only')
    elif pair is not None:
        bits = tuple(item.suggested_bit for item in pair)
        if None in bits:
            raise ValueError('Missing Bell measurement')
        result = (
            ActionReceipt(*key, 'pauli_frame', wire, frame_delta=Frame(pauli=bits))
            if recovery == 'frame'
            else ActionReceipt(*key, 'displacement', wire, tuple(bit * row.spacing for bit in bits), cost=sum(bits))
        )
    else:
        amount = items[0].suggested_displacement if gain is None else -gain * items[0].residual
        shift = (amount, 0.0) if row.axis == 'q' else (0.0, amount)
        result = (
            ActionReceipt(*key, 'continuous_frame', wire, frame_delta=Frame(shift))
            if recovery == 'frame'
            else ActionReceipt(*key, 'displacement', wire, shift, cost=1.0)
        )
    ledger[key] = result
    return result
