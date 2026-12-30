"""Conditional GKP trajectories on prepared Bargmann states."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch.utils.weak import WeakTensorKeyDictionary

import deepquantum.photonic as dqp

from .._components import check_bargmann_sources, check_expansion, reduce_components
from .._gaussian_sum import bargmann_to_bosonic, bosonic_to_bargmann
from .._homodyne import HomodyneDetector, _branch_density, condition_homodyne, sample_homodyne
from .._optics import gaussian_noise, optical_shear, translate
from ..gate import BeamSplitter, ControlledX
from ..state import BargmannState, BosonicState, _has_derivative
from ..utils import _check_bosonic_size
from .bosonic import _check_conditional_moments, _check_moments, _joint_input, _prepare_terms
from .knill import _check_logical_output, _default_spacing
from .records import (
    ActionReceipt,
    BranchOp,
    DecodeAdvice,
    Frame,
    VisibleRecord,
    commit_action,
    decode_record,
    pauli_probs,
)
from .scores import _widths


@dataclass(frozen=True)
class Herald:
    """A successful event available before this round. Wire refers to the joint input."""

    source: str
    wire: int
    pattern: tuple[int, ...]
    probability: float
    role: str | None = None


@dataclass(frozen=True)
class EventRule:
    """Frozen per-axis shift widths and optional Steane gains for a single event group."""

    model_id: str
    sigma_eff: tuple[float, float]
    gain: tuple[float, float] = (1.0, 1.0)


@dataclass(frozen=True)
class RoundResult:
    """Single round. Densities are p(q) and p(p|q) in raw circuit units.

    scaled_samples precede software frame compensation. advice.y includes it.
    The baseline scores are hypothetical when risk_basis is hypothetical_standard.
    """

    protocol: str
    recovery: str
    raw_samples: torch.Tensor | None
    scaled_samples: torch.Tensor | None
    densities: torch.Tensor | None
    spacing: float
    syndrome: torch.Tensor
    displacement: torch.Tensor
    frame_delta: torch.Tensor
    output_wire: int
    strategy: str
    sigma_eff: torch.Tensor
    p_error: torch.Tensor
    llr: torch.Tensor
    herald: Herald | None
    model_id: str | None
    fallback: bool
    gain_applied: bool

    advice: tuple[DecodeAdvice, ...]
    receipts: tuple[ActionReceipt, ...]
    frame: Frame
    branches: tuple[BranchOp, ...]
    diagnostics: tuple[dict, ...]
    fallback_reason: str | None = None

    @property
    def pauli_probs(self):
        """Independent-axis model, relative to the standard decision only."""
        return pauli_probs(self.advice)

    @property
    def reliable(self):
        """Whether every observed axis is inside the chosen confidence window."""
        return None if self.strategy == 'hard' else all(a.reliable for a in self.advice)

    @property
    def records(self):
        """Export only observations available to the decoder."""
        return tuple(a.record for a in self.advice)

    @property
    def risk_basis(self):
        """No calibrated post-action risk is assumed for a changed action."""
        return 'hypothetical_standard' if self.gain_applied or self.recovery == 'output_only' else 'standard'


@dataclass(frozen=True)
class DeviceNoise:
    """Online optics only. Losses are power transmissions and variances are in circuit units squared.

    For Knill, the data projections are cos(theta) and sin(theta). Calibration
    multiplies each port after referring it to the input data quadrature.
    """

    detector: HomodyneDetector = HomodyneDetector()
    gate_eta: float = 1.0
    gate_variance: tuple[float, float] = (0.0, 0.0)
    opa_eta: float = 1.0
    feedback_eta: float = 1.0
    splitter_angle: float = math.pi / 4
    calibration: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self):
        if not isinstance(self.detector, HomodyneDetector) or not all(
            0 <= v <= 1 for v in (self.gate_eta, self.opa_eta, self.feedback_eta)
        ):
            raise ValueError('Invalid optical transmission or detector')
        if len(self.gate_variance) != 2 or any(not 0 <= v < math.inf for v in self.gate_variance):
            raise ValueError('Invalid gate variance')
        if (
            len(self.calibration) != 2
            or not all(0 < v < math.inf for v in self.calibration)
            or not 0 < self.splitter_angle < math.pi / 2
        ):
            raise ValueError('Invalid splitter or optical calibration')

    def _check_protocol(self, protocol: str, damping: tuple[float, float]) -> None:
        if len(damping) != 2 or any(not 0 <= v <= 1 for v in damping):
            raise ValueError('Expected two Steane damping factors in [0, 1]')
        if protocol == 'knill' and (tuple(damping) != (1.0, 1.0) or self.opa_eta != 1):
            raise ValueError('Steane damping and OPA are not Knill parameters')
        if protocol == 'steane' and self.splitter_angle != math.pi / 4:
            raise ValueError('splitter_angle is for Knill only')

    @property
    def mixed(self) -> bool:
        """Whether a density operator may be required during the round."""
        return (
            self.detector.added_variance > 0
            or any(self.gate_variance)
            or min(self.gate_eta, self.opa_eta, self.feedback_eta) < 1
        )


class MeasurementError(ValueError):
    """A failed observation. Preserve previous actions and readings, never redraw."""

    def __init__(self, error, observed, receipts):
        super().__init__(str(error))
        self.raw_samples = tuple(x.detach().clone() for x in (*observed, *getattr(error, 'raw_samples', ())))
        self.receipts = tuple(receipts)


def _is_normalized(state: BargmannState) -> bool:
    """Check the branch trace without forming the full ket-bra product."""
    return torch.allclose(_branch_density(state), state.mat_a.real.new_ones(1), atol=1e-7, rtol=1e-5)


def _finite_input(
    value: BargmannState | BosonicState | dqp.QumodeCircuit,
    budget: int | None,
    *,
    protocol: str | None = None,
    max_terms: int | None = None,
) -> tuple[BargmannState, tuple[torch.Tensor, torch.dtype] | None]:
    """Materialize a source once and keep any Bosonic covariance for the conditional checks."""
    reference = None
    if isinstance(value, dqp.QumodeCircuit):
        if value._with_delay or value._uses_submodes:
            raise ValueError('Prepare a spatial state before conditioning submode or delayed circuits')
        if value.backend == 'bargmann':
            measurement = protocol is not None
            terms = check_bargmann_sources(value, budget, density=measurement, extra=8 if measurement else 0)
            if max_terms is not None and terms > max_terms:
                raise MemoryError('Circuit trace exceeds max_terms')
            value = value()
        elif value.backend != 'bosonic':
            raise ValueError('Expected a Bargmann or Bosonic preparation')
    if isinstance(value, (BosonicState, dqp.QumodeCircuit)):
        value, _, dtype, cov_dtype = _joint_input(
            value, value.nmode - 1, budget, WeakTensorKeyDictionary(), sampling=False, protect_tf32=True
        )
        if max_terms is not None and value.weight.shape[1] > max_terms:
            raise MemoryError('GKP trace exceeds max_terms')
        reference = value.cov, cov_dtype
        # Inverting the Husimi covariance can lose the Bell difference even
        # before the beam splitter. Promote before conversion, including its budget.
        if protocol == 'knill' and dtype == torch.cfloat and value.cov.device.type != 'mps':
            dtype = torch.cdouble
            _check_bosonic_size(value.nmode, value.weight.shape[1], dtype, budget, sampling=False)
        with torch.autocast(value.cov.device.type, enabled=False):
            value = bosonic_to_bargmann(BosonicState(_prepare_terms(value, dtype), cutoff=value.cutoff))
    if not isinstance(value, BargmannState) or value.polyexp.batch_size != 1:
        raise ValueError('Expected one prepared input')
    return value, reference


@torch.no_grad()
def _check_bosonic_branch(state, wire, spacing, budget, reference, keep, bell):
    """Retain the signed-mixture checks of the original Bosonic Bell path."""
    # Only check the diagnostic copy. The evolving kernel and its graph are unchanged.
    reduced, _ = reduce_components(state, threshold=None)
    posterior = bargmann_to_bosonic(reduced, max_bytes=budget)
    # Remove roundoff only on this diagnostic copy. The native Bell reference
    # and real-marginal checks distinguish real mixtures from interference terms.
    tol = 64 * torch.finfo(posterior.cov.dtype).eps
    if posterior.mean.imag.abs().amax() <= tol * spacing:
        posterior.mean = posterior.mean.real.to(posterior.mean.dtype)
    if (posterior.weight.imag.abs() <= tol * posterior.weight.abs()).all():
        posterior.weight = posterior.weight.real.to(posterior.weight.dtype)
    cov, cov_dtype = reference
    # Exact merging can change component order. Only reuse a matching or
    # shared input covariance for an ideal balanced Bell measurement.
    if bell is not None and cov.shape[1] in (1, posterior.weight.shape[1]):
        moments = _check_conditional_moments(posterior, cov, keep, *bell, cov_dtype)[wire]
    else:
        moments = _check_moments(posterior, wire)
    _check_logical_output(posterior, wire, spacing, moments, high_risk=True)


_NOISELESS = DeviceNoise()
_EMPTY_FRAME = Frame()


def condition_gkp(
    state: BargmannState | BosonicState | dqp.QumodeCircuit,
    samples: torch.Tensor | tuple[float | None, ...] | None = None,
    *,
    protocol: str,
    sigma_eff: float | tuple[float, float],
    strategy: str = 'hard',
    wires: tuple[int, ...] | None = None,
    recovery: str = 'active',
    herald: Herald | None = None,
    event_rules: Mapping[tuple[str, str, int, tuple[int, ...]], EventRule] | None = None,
    calibrated_rule: EventRule | None = None,
    fallback_reason: str | None = None,
    apply_gain: bool = False,
    max_terms: int | None = None,
    max_bytes: int | None = None,
    generator: torch.Generator | None = None,
    axes: str = 'qp',
    noise: DeviceNoise = _NOISELESS,
    damping: tuple[float, float] = (1.0, 1.0),
    frame: Frame = _EMPTY_FRAME,
    margin: float = 0.05,
    trajectory_id: int = 1,
    round_id: int = 1,
    decision_id: int = 1,
    times: tuple[float, float] = (0.0, 0.0),
    past_actions: tuple[str, ...] = (),
    resource_id: str | None = None,
    ledger: dict | None = None,
) -> tuple[BargmannState, RoundResult]:
    """Measure one prepared joint input. Return its surviving modes and causal records.

    A circuit is evaluated once. Bosonic Gaussian sums are converted to density
    kernels without Fock truncation. Supply a state to avoid executing the source.
    Direct Bosonic Knill inputs use double precision when supported. For extreme
    displacements that lose precision in the Bargmann trace, use KnillGKP directly.
    Specify one raw reading per requested axis. Each None draws one conditional
    sample. Wires are (data, plus, zero) or (data, Bell first, Bell second).
    For a single Steane axis use (data, auxiliary). Only 'fukui' can use a frozen
    (protocol, source, wire, pattern) table. Success probabilities are not risks.
    'apply_gain' changes Steane feedback while retaining standard reference scores.
    'frame' defers correction. 'output_only' commits no new action.
    """
    if protocol not in ('steane', 'knill') or axes not in ('q', 'p', 'qp') or (protocol == 'knill' and axes != 'qp'):
        raise ValueError('Expected Steane q/p/qp or Knill qp')
    if recovery not in ('active', 'frame', 'output_only') or strategy not in ('hard', 'fukui'):
        raise ValueError('Invalid recovery or strategy')
    if len(times) != 2 or not all(0 <= v < math.inf for v in times) or (axes == 'qp' and times[1] < times[0]):
        raise ValueError('Expected causal measurement times')
    if not isinstance(past_actions, tuple) or any(
        x not in ('displacement', 'continuous_frame', 'pauli_frame') for x in past_actions
    ):
        raise ValueError('Invalid action history')
    if not isinstance(frame, Frame) or not isinstance(noise, DeviceNoise) or not 0 <= margin <= 0.5:
        raise ValueError('Invalid frame, noise or margin')
    noise._check_protocol(protocol, damping)
    if recovery == 'output_only' and apply_gain:
        raise ValueError('output_only conflicts with apply_gain')
    wires = tuple(range(len(axes) + 1)) if wires is None else wires
    if not isinstance(state, (BargmannState, BosonicState, dqp.QumodeCircuit)):
        raise ValueError('Expected a BargmannState, BosonicState or preparation circuit')
    if (
        len(wires) != len(axes) + 1
        or any(type(w) is not int or not 0 <= w < state.nmode for w in wires)
        or len(set(wires)) != len(wires)
    ):
        raise ValueError('Expected distinct input wires for the requested axes')
    if any(not math.isfinite(u) or u <= 0 for u in (dqp.hbar, dqp.kappa)):
        raise ValueError('Invalid quadrature units')
    if max_terms is not None and (type(max_terms) is not int or max_terms < 1):
        raise ValueError('max_terms must be a positive integer')
    if ledger is not None and any(
        (trajectory_id, decision_id + i) in ledger for i in range(1 if protocol == 'knill' else len(axes))
    ):
        raise ValueError('Duplicate recovery decision')
    if type(apply_gain) is not bool:
        raise ValueError('apply_gain must be boolean')
    if apply_gain and (protocol != 'steane' or strategy != 'fukui' or event_rules is None):
        raise ValueError('apply_gain requires a Steane Fukui calibration table')

    if calibrated_rule is not None and (strategy != 'fukui' or event_rules is not None or herald is not None):
        raise ValueError('A baseline calibrated_rule requires Fukui without a pattern lookup')
    if fallback_reason is not None and (calibrated_rule is None or not fallback_reason):
        raise ValueError('A fallback reason requires the calibrated baseline rule')
    rule = calibrated_rule
    if herald is not None:
        if (
            not isinstance(herald, Herald)
            or not isinstance(herald.source, str)
            or not herald.source
            or type(herald.wire) is not int
            or herald.wire not in wires
            or not isinstance(herald.pattern, tuple)
            or not herald.pattern
            or any(type(n) is not int or n < 0 for n in herald.pattern)
            or isinstance(herald.probability, bool)
            or not 0 < herald.probability <= 1
        ):
            raise ValueError('Expected a successful herald on a participating wire')
        if herald.role is not None:
            index = wires.index(herald.wire)
            allowed = {'data'} if index == 0 else {'plus' if axes[index - 1] == 'q' else 'zero'}
            if protocol == 'knill' and index:
                allowed.add('qunaught')
                if index == 1:
                    allowed.add('bell')
            if herald.role not in allowed:
                raise ValueError('Herald role does not match the participating wire')
        if strategy == 'fukui' and event_rules is not None:
            rule = event_rules.get((protocol, herald.source, herald.wire, herald.pattern))
    if strategy == 'fukui' and event_rules is not None and rule is None:
        fallback_reason = 'missing_pattern' if herald is None else 'unseen_pattern'
    if rule is not None:
        if not isinstance(rule, EventRule) or not rule.model_id or len(rule.gain) != 2 or len(rule.sigma_eff) != 2:
            raise ValueError('Expected a named two-axis EventRule')
        if any(isinstance(g, bool) or not 0 <= g <= 1 for g in rule.gain):
            raise ValueError('Invalid event model or feedback gain')
        sigma_eff = rule.sigma_eff
    spacing = _default_spacing()
    if samples is None:
        samples = [None] * len(axes)
    if isinstance(samples, torch.Tensor):
        if samples.shape != (len(axes),) or samples.is_complex() or samples.dtype == torch.bool:
            raise ValueError('Expected one real reading per axis')
        if samples.dtype not in (torch.float32, torch.float64):
            samples = samples.double()
    elif not isinstance(samples, (tuple, list)) or len(samples) != len(axes):
        raise ValueError('Expected one real reading per axis')
    values = []
    for v in samples:
        if v is not None:
            if (
                isinstance(v, (bool, complex))
                or isinstance(v, torch.Tensor)
                and (v.is_complex() or v.dtype == torch.bool)
            ):
                raise ValueError('Expected real readings')
            v = torch.as_tensor(
                v,
                dtype=v.dtype
                if isinstance(v, torch.Tensor) and v.dtype in (torch.float32, torch.float64)
                else torch.double,
            ).clone()
            if v.ndim or not torch.isfinite(v):
                raise ValueError('Expected finite readings')
        values.append(v)
    sigma = _widths(sigma_eff, torch.zeros(2, dtype=torch.float64)).expand(2)
    state, reference = _finite_input(state, max_bytes, protocol=protocol, max_terms=max_terms)
    bell = None
    if (
        reference is not None
        and protocol == 'knill'
        and noise.splitter_angle == math.pi / 4
        and noise.gate_eta == 1
        and not any(noise.gate_variance)
        and noise.detector.added_variance == 0
    ):
        bell = wires[:2]
    ref = state.mat_a.real
    if max_terms is not None and state.polyexp.nlin ** (1 if state.den_mat else 2) > max_terms:
        raise MemoryError('GKP trace exceeds max_terms')
    values = [v.to(ref.device) if v is not None else None for v in values]
    sigma = sigma.to(ref.device)
    check_expansion(state, stage='measurement', max_bytes=max_bytes, density=True, extra=8)
    if not _is_normalized(state):
        if reference is not None and protocol == 'knill':
            raise ValueError(
                'Expected a normalized joint input with a resolvable Bargmann trace. '
                'For extreme Bosonic displacements use KnillGKP directly'
            )
        raise ValueError('Expected a normalized joint input; keep herald probability separately')
    keep = list(range(state.nmode))
    data = wires[0]
    detector = noise.detector
    ledger = {} if ledger is None else ledger
    advice, receipts, diagnostics, branches, readings = [], [], [], [], []
    shift = [0.0, 0.0]
    frame_delta = ref.new_zeros(2, dtype=torch.long)
    measuring = False
    try:
        for j, axis in enumerate(axes):
            i = 'qp'.index(axis)
            info = {}
            given = values[j]
            before = tuple(keep)
            scale = noise.calibration[i]
            angle = i * math.pi / 2
            if protocol == 'steane':
                out, aux = keep.index(data), keep.index(wires[j + 1])
                pair = [out, aux] if i == 0 else [aux, out]
                sign = 1 - 2 * i
                if noise.opa_eta == 1 and not (
                    isinstance(noise.opa_eta, torch.Tensor) and _has_derivative(noise.opa_eta)
                ):
                    state = ControlledX(ref.new_tensor(float(sign)), nmode=state.nmode, wires=pair)(state)
                else:
                    state = optical_shear(state, pair, sign, transmittance=noise.opa_eta)
                for wire in pair:
                    state = gaussian_noise(state, wire, noise.gate_eta, variance=noise.gate_variance)
                frame = frame.attenuate((noise.opa_eta * noise.gate_eta) ** 0.5, spacing)
                frame_gain = scale
            else:
                theta = torch.as_tensor(noise.splitter_angle, device=ref.device, dtype=ref.dtype)
                if not j:
                    # Measure q on D and p on A1. Apply gate noise in the original
                    # quadratures, before the p homodyne changes the reference plane.
                    state = BeamSplitter([theta, ref.new_zeros(())], nmode=state.nmode, wires=[data, wires[1]])(state)
                    for wire in (data, wires[1]):
                        state = gaussian_noise(state, wire, noise.gate_eta, variance=noise.gate_variance)
                aux = keep.index(wires[j])
                frame_gain = noise.gate_eta**0.5 * scale
                # The baseline decoder includes sqrt(2). Refer each unbalanced
                # port to its actual data amplitude, leaving detector gain separate.
                if _has_derivative(theta) or noise.splitter_angle != math.pi / 4:
                    projection = theta.cos() if i == 0 else theta.sin()
                    scale = scale / (math.sqrt(2) * projection)
            info['before_terms'] = state.polyexp.nlin
            measuring = True
            if given is None:
                state, density, raw = sample_homodyne(
                    state, aux, angle, generator=generator, detector=detector, diagnostics=info
                )
                readings.append(raw[0])
            else:
                readings.append(given)
                state, density = condition_homodyne(state, aux, given, angle, detector=detector)
            raw = readings[-1]
            info['after_terms'] = state.polyexp.nlin
            info['sampled'] = given is None
            diagnostics.append(info)
            keep.pop(aux)
            out = keep.index(data if protocol == 'steane' else wires[2])
            row = VisibleRecord(
                protocol,
                axis,
                raw,
                'raw',
                spacing,
                trajectory_id,
                round_id,
                decision_id + (j if protocol == 'steane' else 0),
                times[i],
                frame,
                gain=detector.gain,
                bias=detector.bias,
                efficiency=detector.efficiency,
                scale=scale,
                frame_gain=frame_gain,
                event=herald.pattern if herald else None,
                resource_id=resource_id,
                past_actions=past_actions,
                sigma=sigma[i],
                damping=damping[i],
                model_id=rule.model_id if rule else 'independent_gaussian',
                candidate_gain=rule.gain[i] if rule and herald and protocol == 'steane' else None,
            )
            if reference is not None and j == len(axes) - 1:
                _check_bosonic_branch(state, out, spacing, max_bytes, reference, keep, bell)
            branches.append(BranchOp(row, state, before, tuple(keep), density[0]))
            item = decode_record(row, strategy=strategy, margin=margin)
            advice.append(item)
            if protocol == 'knill':
                if j == 0:
                    continue
                # The previous correction has already entered the two measured arms.
                frame = Frame(pauli=frame.pauli) if recovery == 'output_only' else Frame()
            gain = rule.gain[i] if rule is not None and apply_gain else None
            receipt = commit_action(advice if protocol == 'knill' else [item], recovery, out, ledger, gain=gain)
            receipts.append(receipt)
            if receipt.feedback_applied:
                past_actions = (*past_actions, receipt.actual_action)
            if recovery == 'active':
                for k, d in enumerate(receipt.displacement):
                    if (protocol == 'steane' and k == i) or (protocol == 'knill' and d != 0):
                        state = translate(state, out, k, d, noise.feedback_eta)
                        frame = frame.attenuate(noise.feedback_eta**0.5, spacing)
                        shift[k] = d
            elif recovery == 'frame':
                if protocol == 'steane':
                    frame = Frame(
                        tuple(x + y for x, y in zip(frame.continuous, receipt.frame_delta.continuous, strict=True)),
                        frame.pauli,
                    )
                else:
                    frame = receipt.frame_delta
                    frame_delta = frame_delta.new_tensor(frame.pauli)
    except (ValueError, RuntimeError) as exc:
        if measuring and not isinstance(exc, torch.cuda.OutOfMemoryError):
            raise MeasurementError(exc, readings, receipts) from exc
        raise
    return state, RoundResult(
        protocol=protocol,
        recovery=recovery,
        raw_samples=torch.stack(readings),
        scaled_samples=torch.stack([a.lattice_value for a in advice]),
        densities=torch.stack([b.weight for b in branches]),
        output_wire=out,
        spacing=spacing,
        syndrome=torch.stack([a.residual for a in advice]),
        displacement=torch.stack([v if isinstance(v, torch.Tensor) else readings[0].new_tensor(v) for v in shift]),
        frame_delta=frame_delta,
        strategy=strategy,
        sigma_eff=torch.stack([a.sigma_eff for a in advice]),
        p_error=torch.stack([a.p_error for a in advice]),
        llr=torch.stack([a.llr for a in advice]),
        herald=herald,
        model_id=rule.model_id if rule else None,
        fallback=fallback_reason is not None,
        fallback_reason=fallback_reason,
        gain_applied=apply_gain and rule is not None,
        advice=tuple(advice),
        receipts=tuple(receipts),
        frame=frame,
        branches=tuple(branches),
        diagnostics=tuple(diagnostics),
    )
