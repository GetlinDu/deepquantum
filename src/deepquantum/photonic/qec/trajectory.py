"""Fixed-schedule GKP memory experiments with fresh resources and one evolving data mode."""

import math
import subprocess
import sys
import time
from dataclasses import dataclass, fields, is_dataclass
from functools import cache
from itertools import groupby
from operator import attrgetter
from pathlib import Path

import torch

import deepquantum as dq
import deepquantum.photonic as dqp

from .._components import check_expansion, reduce_components
from .._optics import gaussian_noise, translate
from ..state import BargmannState, _has_derivative
from .feedback import FrameReceipt, OuterDecoder, _active_blocks, run_concatenated
from .gkp import _decode_grid
from .heralding import EventCalibration, Use
from .ideal import IdealGKPState, random_shift, retain_bell_output
from .knill import _default_spacing
from .outer import OuterBatch, OuterObservation
from .readout import GKPCode, conditional_fidelity, logical_readout, physical_moments, trajectory_summary
from .records import Frame, VisibleRecord, commit_action, decode_record
from .resources import PreparedResource
from .scores import _widths, gkp_confidence
from .simulator import DeviceNoise, Herald, MeasurementError, RoundResult, _finite_input, _is_normalized, condition_gkp
from .steps import ProtocolStep, build_steps

_STANDARD_PIPELINE = ('calibrate', 'gaussian', 'independent', 'standard', 'suggest')


@dataclass(frozen=True)
class Arrival:
    """One resource on a fixed clock, relative to the start of its slot in seconds."""

    ready: float = 0.0
    attempts: int = 1
    success: bool = True
    photons: float | None = None

    def __post_init__(self):
        if (
            not 0 <= self.ready < math.inf
            or type(self.attempts) is not int
            or self.attempts < 1
            or type(self.success) is not bool
        ):
            raise ValueError('Invalid preparation time, success or attempts')
        if self.photons is not None and not 0 <= self.photons < math.inf:
            raise ValueError('Invalid energy expenditure')


@dataclass(frozen=True)
class Experiment:
    """Parameters for a direct trajectory. All quadratures use current photonic units.

    Data transmission, shifts and noise apply once *per slot*, including the memory
    baseline. Resource losses occur after preparation. The storage loss rate is in
    inverse seconds. Ideal grids report modular, frame-compensated readings only.
    """

    protocol: str
    state: str = 'approximate'
    initial_logical: str | tuple[float, float] = '0'
    axes: str = 'qp'
    strategy: str = 'hard'
    feedback_mode: str = 'frame'
    bell_method: str = 'qunaught_bs'
    num_rounds: int = 1
    shots: int = 1
    seed: int = 20261216
    epsilon: float = 0.54
    env_cutoff: float = 0.06
    epsilon_reg: float | None = None
    isometric: bool = False
    sigma_eff: float | tuple[float, float] = 0.35
    margin: float = 0.05
    damping: tuple[float, float] = (1.0, 1.0)
    rule: str | None = None
    pipeline: tuple[str, ...] | None = None
    decoder_mode: str = 'compare_only'
    noise: DeviceNoise = DeviceNoise()
    displacement: tuple[float, float] = (0.0, 0.0)
    data_sigma: float = 0.0
    data_eta: float = 1.0
    thermal: float = 0.0
    resource_eta: tuple[float, float] = (1.0, 1.0)
    period_s: float = 1.0
    storage_decay: float = 0.0
    arrivals: tuple[tuple[Arrival, ...], ...] = ()
    max_bytes: int = 512 * 1024**2
    prune_threshold: float | None = None
    max_components: int | None = None
    device: str = 'cpu'
    dtype: str = 'float64'
    evaluate: bool = True

    def __post_init__(self):
        if self.state not in ('ideal', 'approximate') or self.protocol not in ('steane', 'knill', 'memory'):
            raise ValueError('Invalid state or protocol')
        if self.axes not in ('q', 'p', 'qp') or self.protocol != 'steane' and self.axes != 'qp':
            raise ValueError('Only Steane supports single-axis correction')
        if (
            self.bell_method not in ('qunaught_bs', 'controlled')
            or self.protocol != 'knill'
            and self.bell_method != 'qunaught_bs'
        ):
            raise ValueError('Invalid bell_method')
        if (
            not isinstance(self.noise, DeviceNoise)
            or self.strategy not in ('hard', 'fukui')
            or self.decoder_mode not in ('apply', 'compare_only')
        ):
            raise ValueError('Invalid device or decoder')
        if self.rule is not None and self.pipeline is not None:
            raise ValueError('decoder.rule conflicts with decoder.pipeline')
        if self.feedback_mode not in ('active', 'frame', 'output_only'):
            raise ValueError('Invalid feedback_mode')
        if self.feedback_mode == 'output_only' and self.decoder_mode == 'apply':
            raise ValueError('feedback_mode=output_only conflicts with decoder.mode=apply')
        if self.pipeline and self.feedback_mode == 'output_only' and 'execute' in self.pipeline:
            raise ValueError('feedback_mode=output_only conflicts with decoder.pipeline.recovery')
        if self.rule not in (None, 'standard') or self.pipeline not in (None, _STANDARD_PIPELINE):
            raise ValueError('Unknown decoder.rule or decoder.pipeline')
        if (
            not all(type(n) is int and n > 0 for n in (self.num_rounds, self.shots, self.max_bytes))
            or type(self.seed) is not int
            or self.shots > 2**32
            or not 0 <= self.seed <= 2**63 - self.shots
        ):
            raise ValueError('Invalid round count, shots, seed or max_bytes')
        if self.dtype not in ('float64', 'float32') or torch.device(self.device).type not in ('cuda', 'cpu'):
            raise ValueError('Invalid device or dtype')
        if torch.device(self.device).type == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA unavailable')
        if not 0 < self.epsilon < math.inf or not 0 < self.env_cutoff < 1 or not 0 <= self.margin <= 0.5:
            raise ValueError('Invalid epsilon, env_cutoff or margin')
        if self.epsilon_reg is not None and (self.state != 'ideal' or not 0 < self.epsilon_reg < math.inf):
            raise ValueError('epsilon_reg is a positive regularizer for ideal inputs')
        self.noise._check_protocol(self.protocol, self.damping)
        if len(self.displacement) != 2 or not all(
            math.isfinite(v.detach() if isinstance(v, torch.Tensor) else v) for v in self.displacement
        ):
            raise ValueError('Expected a finite displacement pair')
        if len(self.resource_eta) != 2 or any(not 0 <= t <= 1 for t in (*self.resource_eta, self.data_eta)):
            raise ValueError('Invalid arm transmission')
        if not all(0 <= x < math.inf for x in (self.data_sigma, self.thermal, self.storage_decay, self.period_s)):
            raise ValueError('Invalid duration, storage or thermal model')
        if self.arrivals and (
            len(self.arrivals) != self.num_rounds
            or any(len(row) != len(self.axes) or not all(isinstance(r, Arrival) for r in row) for row in self.arrivals)
        ):
            raise ValueError('One arrival per auxiliary per round is required')
        if (
            self.prune_threshold is not None
            and not 0 <= self.prune_threshold < 1
            or self.max_components is not None
            and (type(self.max_components) is not int or self.max_components < 1)
        ):
            raise ValueError('Invalid component budget')
        if self.strict and (
            min(self.data_eta, *self.resource_eta) < 1
            or self.storage_decay
            or self.noise.detector.added_variance > 0
            or min(self.noise.gate_eta, self.noise.opa_eta, self.noise.feedback_eta) < 1
            or self.noise.splitter_angle != math.pi / 4
            or self.noise.calibration != (1.0, 1.0)
            or self.noise.detector.gain != 1
            or self.noise.detector.bias
            or self.isometric
            or self.noise.gate_variance[0] != self.noise.gate_variance[1]
        ):
            raise ValueError(
                'Strict ideal lattice requires shift noise only. Supply epsilon_reg for a finite experiment'
            )
        _widths(self.sigma_eff, torch.zeros(2, dtype=torch.double))
        if isinstance(self.sigma_eff, (tuple, list)) and len(self.sigma_eff) != 2:
            raise ValueError('Invalid sigma_eff')
        if isinstance(self.initial_logical, tuple):
            if len(self.initial_logical) != 2 or not all(math.isfinite(a) for a in self.initial_logical):
                raise ValueError('Invalid Bloch angles')
        elif self.initial_logical not in ('0', '1', '+', '-', '+i', '-i'):
            raise ValueError('Invalid logical label')

    @property
    def strict(self):
        """True only for the unregularized analytic lattice."""
        return self.state == 'ideal' and self.epsilon_reg is None


@dataclass(frozen=True)
class Trajectory:
    """One attempt, including any incomplete measurement or preparation failure."""

    seed: int
    rounds: tuple[RoundResult, ...]
    state: object
    frame: Frame
    resources: tuple[dict, ...]
    diagnostics: tuple[dict, ...]
    readout: object | None
    failure: str | None = None
    partial_samples: tuple = ()
    partial_receipts: tuple = ()
    outer_receipts: tuple[FrameReceipt, ...] = ()


@dataclass(frozen=True)
class RunResult:
    """A reproducible collection of complete trajectories and failed attempts."""

    raw_config: dict
    resolved_config: dict
    manifest: dict
    steps: tuple[ProtocolStep, ...]
    trajectories: tuple[Trajectory, ...]
    elapsed_s: float

    def analog_information(
        self, logical_id: str | None = None, *, outer_rounds=None, correlation_group: str | None = None
    ) -> OuterBatch:
        """Export the decoder-visible information for this block, preserving failed shots."""
        key = self.resolved_config['logical_id'] if logical_id is None else logical_id
        groups = None if correlation_group is None else {key: correlation_group}
        return OuterBatch.from_runs({key: self}, outer_rounds=outer_rounds, correlation_groups=groups)

    @property
    def summary(self):
        """Count failures independently of reliability, with whole-trajectory intervals."""
        complete = [t for t in self.trajectories if t.failure is None]
        selected = [all(r.reliable is not False for r in t.rounds) for t in complete]
        retained = sum(selected)
        resources = [item for t in self.trajectories for item in t.resources]
        attempts = sum(r['attempts'] for r in resources)
        success = sum(r['success'] for r in resources)
        photons = sum(r['photons'] for r in resources) if all(r['photons'] is not None for r in resources) else None
        n = len(self.trajectories)
        result = dict(
            attempts=attempts,
            successful_preparations=success,
            completed=len(complete),
            failed=n - len(complete),
            preparation_failures=sum(t.failure == 'preparation' for t in self.trajectories),
            timeouts=sum(t.failure == 'timeout' for t in self.trajectories),
            measurement_failures=sum((t.failure or '').startswith('measurement:') for t in self.trajectories),
            outer_incomplete=sum(t.failure == 'outer_incomplete' for t in self.trajectories),
            resource_photons=photons,
            photons_per_retained=photons / retained if photons is not None and retained else None,
            on_time=len(complete) / n,
            retained=retained,
            preparation_rate=success / attempts if attempts else None,
            attempts_per_retained=attempts / retained if retained else None,
            retention=retained / len(complete) if complete else None,
        )
        if complete and all(t.readout is not None for t in complete):
            measurements = [t.readout['measurement'] for t in complete if 'measurement' in t.readout]
            if measurements:
                weights = [m.retention for m in measurements]
                result['code_retention'] = trajectory_summary(weights, accepted=selected)
                result['fidelity'] = conditional_fidelity([m.overlap for m in measurements], weights, accepted=selected)
                for i, basis in enumerate('zx'):
                    result[f'missing_{basis}'] = trajectory_summary(
                        [m.missing[i] for m in measurements], accepted=selected
                    )
            for key in (
                ('overlap', 'leakage', 'logical_error') if measurements else ('overlap', 'fidelity', 'logical_error')
            ):
                values = [t.readout[key] for t in complete]
                if all(v is not None for v in values):
                    result[key] = trajectory_summary(values, accepted=selected)
        return result


def _ideal_readout(state, target):
    rho = state.logical_dm
    bits = []
    for i in range(2):
        bits.append(state.syndrome(state.displacement[i], i, 0)[1])
    if bits[0]:
        rho = rho.flip((0, 1))
    if bits[1]:
        rho = rho * rho.new_tensor([[1, -1], [-1, 1]])
    probe = IdealGKPState.from_logical(target, dtype=state.displacement.dtype, device=state.displacement.device)
    overlap = (probe.logical_dm @ rho).trace().real.clamp(0, 1)
    error = 1 - overlap if target in ('0', '1', '+', '-') else None
    return dict(rho=rho, overlap=overlap, fidelity=overlap, leakage=None, logical_error=error)


def _ideal_round(cfg, state, values, trajectory, rid, decision, ledger, rng, actions):
    """Condition ideal measurements on a modular representative, never an absolute peak."""
    spacing = math.sqrt(math.pi)
    width = math.sqrt(cfg.noise.gate_variance[0])
    v = state.displacement
    widths = _widths(cfg.sigma_eff, v.double()).expand(2)
    knill = cfg.protocol == 'knill'
    if knill:
        # Only D and A1 pass through the online splitter. Its two measured
        # ports acquire independent noise, referred back by the balanced scale.
        output = torch.zeros_like(v)
        signal = v + math.sqrt(2) * random_shift(v, width, rng)
    bits = []
    receipts = []
    items = []
    before = Frame(tuple(state.continuous_frame), tuple(state.pauli_frame.tolist()))
    for j, axis in enumerate(cfg.axes):
        i = 'qp'.index(axis)
        mean = state.displacement[i]
        if not knill:
            signal = state.displacement + random_shift(v, width, rng)
            state.displacement = state.displacement + random_shift(v, width, rng)
            before = Frame(tuple(state.continuous_frame), tuple(state.pauli_frame.tolist()))
        bit = int(torch.randint(2, (), generator=rng, device=v.device))
        r, h = state.syndrome(signal[i], i, bit)
        if values[j] is not None:
            supplied = v.new_tensor(values[j])
            expected, parity = state.syndrome(supplied, i, 0)
            if width:
                # Condition the hidden parity on the observed representative.
                delta = supplied - mean
                nearest, folded = _decode_grid(delta, delta.new_tensor(spacing), require_peak=True)
                risk, _ = gkp_confidence(folded, spacing, width * math.sqrt(2 if knill else 1), strategy='fukui')
                bit = int(nearest) % 2 ^ int(torch.bernoulli(risk, generator=rng))
            else:
                if not math.isclose(expected, r, abs_tol=8 * torch.finfo(v.dtype).eps):
                    raise ValueError('Fixed ideal outcome conflicts with the realized modular shift')
                bit ^= parity ^ h
            r, h = expected, parity
        bits.append(bit)
        sigma = widths[i]
        row = VisibleRecord(
            cfg.protocol,
            axis,
            r,
            'residual',
            spacing,
            trajectory,
            rid,
            decision + (0 if knill else j),
            rid * cfg.period_s,
            before,
            parity=h,
            sigma=sigma,
            damping=cfg.damping[i],
            past_actions=tuple(actions),
        )
        try:
            items.append(decode_record(row, strategy=cfg.strategy, margin=cfg.margin))
        except ValueError as error:
            # Ideal measurements have only modular representatives, never absolute peaks.
            observed = [a.residual for a in items] + [v.new_tensor(r)]
            raise MeasurementError(error, observed, receipts) from error
        if knill:
            if not j:
                continue
            state = retain_bell_output(state, output, bits)
        action = commit_action(items if knill else items[-1:], cfg.feedback_mode, 0, ledger)
        receipts.append(action)
        if action.feedback_applied:
            actions.append(action.actual_action)
        state.displace(*action.displacement)
        state.update_frame(*action.frame_delta.pauli)
        state.continuous_frame = state.continuous_frame + torch.stack(
            [torch.as_tensor(x, dtype=v.dtype, device=v.device) for x in action.frame_delta.continuous]
        )
    frame = Frame(tuple(state.continuous_frame), tuple(state.pauli_frame.tolist()))

    def collect(field):
        return torch.stack([getattr(a, field) for a in items])

    return state, RoundResult(
        protocol=cfg.protocol,
        recovery=cfg.feedback_mode,
        raw_samples=None,
        scaled_samples=None,
        densities=None,
        spacing=spacing,
        syndrome=collect('residual'),
        displacement=sum((v.new_tensor(a.displacement) for a in receipts), torch.zeros_like(v)),
        frame_delta=state.pauli_frame.clone() if knill else torch.zeros_like(state.pauli_frame),
        output_wire=0,
        strategy=cfg.strategy,
        sigma_eff=collect('sigma_eff'),
        p_error=collect('p_error'),
        llr=collect('llr'),
        herald=None,
        model_id=None,
        fallback=False,
        gain_applied=False,
        advice=tuple(items),
        receipts=tuple(receipts),
        frame=frame,
        branches=(),
        diagnostics=(),
    )


def _prepare(cfg, provided, code):
    epsilon = cfg.epsilon_reg or cfg.epsilon
    device = cfg.device
    dtype = getattr(torch, cfg.dtype)
    if provided is None:
        if cfg.isometric:
            data = code.encode(cfg.initial_logical)
        else:
            cir = dqp.QumodeCircuit(1, 'vac', backend='bargmann')
            params = (
                {'label': cfg.initial_logical}
                if isinstance(cfg.initial_logical, str)
                else dict(zip(('theta', 'phi'), cfg.initial_logical, strict=True))
            )
            cir.gkp(0, epsilon=epsilon, env_cutoff=cfg.env_cutoff, **params)
            data, _ = _finite_input(cir, cfg.max_bytes)
        data = data.to(device=device, dtype=dtype)
    elif isinstance(provided, PreparedResource):
        spec = provided.event.spec
        if spec.role != 'data' or spec.label != cfg.initial_logical:
            raise ValueError('Input resource role or logical target mismatch')
        data = provided.ready_state(spec.ready)
    else:
        data, _ = _finite_input(provided, cfg.max_bytes)
    if data.nmode != 1 or data.mat_a.real.dtype != dtype or data.mat_a.device != torch.empty((), device=device).device:
        raise ValueError('Expected one data mode matching configured dtype/device')
    check_expansion(data, stage='input norm', max_bytes=cfg.max_bytes, density=True)
    if not _is_normalized(data):
        raise ValueError('Input data must be normalized')
    return data


def _auxiliary(cfg: Experiment) -> BargmannState:
    opts = dict(epsilon=cfg.epsilon_reg or cfg.epsilon, env_cutoff=cfg.env_cutoff)
    cir = dqp.QumodeCircuit(len(cfg.axes), 'vac', backend='bargmann')
    if cfg.protocol == 'knill':
        cir.gkp_bell([0, 1], method=cfg.bell_method, **opts)
    else:
        for j, axis in enumerate(cfg.axes):
            cir.gkp(j, label='+' if axis == 'q' else '0', **opts)
    state, _ = _finite_input(cir, cfg.max_bytes)
    return state.to(device=cfg.device, dtype=getattr(torch, cfg.dtype))


def _snapshot(value):
    """Copy reproducible controls without deep-copying a live PyTorch graph."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if is_dataclass(value):
        return {f.name: _snapshot(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {k: _snapshot(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_snapshot(x) for x in value)
    return value


@cache
def _source_revision() -> str | None:
    """Record the source checkout once. A wheel may be installed inside an unrelated repository."""
    package = Path(dq.__file__).resolve().parent
    root = package.parent.parent
    if package.parent.name != 'src' or not (root / '.git').exists():
        return None
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=root, stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _manifest(cfg):
    return dict(
        python=sys.executable,
        torch=str(torch.__version__),
        framework=dq.__file__,
        version=getattr(dq, '__version__', None),
        revision=_source_revision(),
        device=cfg.device,
        dtype=cfg.dtype,
        seed=cfg.seed,
        hbar=dqp.hbar,
        kappa=dqp.kappa,
        path='ideal' if cfg.strict else 'bargmann.direct',
        regularization=cfg.epsilon_reg,
        units='canonical' if cfg.strict else 'circuit',
    )


class GKPQECSimulator:
    """Run one fixed experiment, or use matrix() for the sixteen integration cases.

    The optional input is an already prepared data mode or a one-mode source circuit.
    For supplied joint states including auxiliaries use condition_gkp directly.
    """

    def __init__(self, **options):
        self.raw_config = dict(options)
        self.config = Experiment(**options)
        self.units = (dqp.hbar, dqp.kappa)
        if not all(0 < v < math.inf for v in self.units):
            raise ValueError('Invalid quadrature units')
        cfg = self.config
        self.steps = build_steps(
            cfg.protocol, cfg.num_rounds, cfg.axes, cfg.bell_method, durations={'channel': cfg.period_s}
        )

    @classmethod
    def matrix(cls, **options):
        """Generate C01–C16 with a known data shift and independently disabled/enabled gate noise."""
        if any(name in options for name in ('protocol', 'strategy', 'state', 'noise')):
            raise ValueError('Cannot override a matrix dimension')
        cases = {}
        for k in range(16):
            params = dict(
                protocol='knill' if k & 8 else 'steane',
                strategy='fukui' if k & 4 else 'hard',
                state='approximate' if k & 2 else 'ideal',
                displacement=(0.16, -0.09),
                noise=DeviceNoise(gate_variance=(0.0004, 0.0004) if k & 1 else (0.0, 0.0)),
            )
            cases[f'C{k + 1:02}'] = cls(**(params | options))
        return cases

    def run(
        self,
        data=None,
        *,
        outcomes=None,
        event_rules=None,
        auxiliaries=None,
        logical_id: str = 'q0',
        outer_decoder: OuterDecoder | None = None,
        outer_syndromes=None,
    ) -> RunResult:
        """Measure or fix each round in order. No failed experiment is silently repeated.

        outcomes contains one row per round, with one element per requested axis.
        Use None to sample. For ideal grids specify a modular representative at
        lattice scale before frame compensation, consistent with the realized shifts.
        A supplied auxiliary sequence contains one prepared joint auxiliary per round.

        With an outer decoder, the single logical block follows the same callback
        contract as :func:`deepquantum.photonic.qec.feedback.run_concatenated`.
        The resulting Pauli frame is used in the next slot and terminal readout.
        """
        if not isinstance(logical_id, str) or not logical_id.strip():
            raise ValueError('Expected a nonempty logical ID')
        inputs = dict(data=data, outcomes=outcomes, event_rules=event_rules, auxiliaries=auxiliaries)
        if outer_decoder is not None:
            return run_concatenated(
                {logical_id: self}, outer_decoder, syndromes=outer_syndromes, inputs={logical_id: inputs}
            )[logical_id]
        if outer_syndromes is not None:
            raise ValueError('Outer syndromes require an outer decoder')
        return next(self._stream(self.config, logical_id, False, **inputs))

    def _check_units(self):
        if self.units != (dqp.hbar, dqp.kappa):
            raise ValueError('Photonic units changed after experiment configuration')

    def _stream(self, cfg, logical_id, outer_feedback, data=None, *, outcomes=None, event_rules=None, auxiliaries=None):
        """Yield only the final result unless the outer decoder needs round and shot barriers."""
        active = _active_blocks.get()
        if active and (outer_feedback or self in active):
            raise ValueError('Blocked reentrant GKP simulation during outer decoding')
        self._check_units()
        if cfg.strict and (data is not None or auxiliaries is not None or event_rules is not None):
            raise ValueError('Mixed finite input requires explicit epsilon_reg')
        if cfg.protocol == 'memory' and any(v is not None for v in (outcomes, auxiliaries, event_rules)):
            raise ValueError('No intermediate measurement or auxiliaries for memory')
        if auxiliaries is not None and len(auxiliaries) != cfg.num_rounds:
            raise ValueError('Expected fresh auxiliaries for every round')
        if cfg.decoder_mode == 'apply' and (event_rules is None or cfg.protocol != 'steane' or cfg.strategy != 'fukui'):
            raise ValueError('Apply requires a Steane Fukui event calibration')
        if outcomes is None:
            outcomes = [(None,) * len(cfg.axes) for _ in range(cfg.num_rounds)]
        if len(outcomes) != cfg.num_rounds or any(
            len(row) != len(cfg.axes)
            or any(v is not None and (isinstance(v, (complex, bool)) or not math.isfinite(v)) for v in row)
            for row in outcomes
        ):
            raise ValueError('Expected one finite reading or None per requested axis per round')
        started = time.perf_counter()
        if isinstance(event_rules, EventCalibration):
            if not isinstance(data, PreparedResource):
                raise ValueError('A frozen EventCalibration needs a PreparedResource data input')
            if data.event.spec.batch in event_rules.batches:
                raise ValueError('A preparation batch cannot be used for fitting and testing')
            if data.event.spec.instance in event_rules.instances:
                raise ValueError('A preparation instance cannot be used for fitting and testing')
        elif event_rules is not None and not hasattr(event_rules, 'get'):
            raise ValueError('Expected an event rule mapping or EventCalibration')

        code = (
            GKPCode(cfg.epsilon_reg or cfg.epsilon, cfg.env_cutoff)
            if not cfg.strict and (cfg.evaluate or cfg.isometric)
            else None
        )
        initial = None if cfg.strict else _prepare(cfg, data, code)
        shots = []
        for index in range(1, cfg.shots + 1):
            shot = yield from self._trajectory(
                cfg,
                index,
                initial,
                data,
                code,
                outcomes,
                event_rules,
                auxiliaries,
                logical_id if outer_feedback else None,
            )
            shots.append(shot)
            if outer_feedback:
                yield None  # End of this attempt, including early failures.
        resolved = _snapshot(cfg)
        resolved.update(
            logical_id=logical_id,
            outer_feedback=outer_feedback,
            external_data=data is not None,
            external_auxiliaries=auxiliaries is not None,
            external_rules=event_rules is not None,
        )
        if cfg.pipeline is None:
            resolved['rule'] = 'standard'
        resolved['outcomes'] = _snapshot(outcomes)
        resolved['calibration'] = getattr(event_rules, 'version', None)
        resolved['sigma_source'] = 'explicit' if 'sigma_eff' in self.raw_config else 'integration_example'
        resolved['pipeline'] = cfg.pipeline or _STANDARD_PIPELINE
        yield RunResult(
            _snapshot(self.raw_config),
            resolved,
            _manifest(cfg),
            self.steps,
            tuple(shots),
            time.perf_counter() - started,
        )

    def _trajectory(self, cfg, index, initial, data, code, outcomes, event_rules, auxiliaries, logical_id):
        seed = cfg.seed + index - 1
        rng = torch.Generator(device=cfg.device).manual_seed(seed)
        state = (
            IdealGKPState.from_logical(cfg.initial_logical, dtype=getattr(torch, cfg.dtype), device=cfg.device)
            if cfg.strict
            else initial
        )
        frame = Frame()
        ledger = {}
        actions, rounds, resources, diagnostics = [], [], [], []
        outer_receipts = []
        start = data.event.spec.ready if isinstance(data, PreparedResource) else 0.0
        if isinstance(data, PreparedResource):
            spec = data.event.spec
            resources.append(
                dict(
                    instance=spec.instance,
                    attempts=spec.attempts,
                    success=True,
                    photons=spec.photons,
                    arrival=spec.ready,
                    probability=float(data.probability.detach()),
                    normalized=data.normalized,
                    event=data.event,
                )
            )

        def finish(result=None, failure=None, partial=(), receipts=()):
            return Trajectory(
                seed,
                tuple(rounds),
                state,
                frame,
                tuple(resources),
                tuple(diagnostics),
                result,
                failure,
                partial,
                receipts,
                tuple(outer_receipts),
            )

        def failed_measurement(error):
            # No valid one-mode output exists after a partial measurement.
            nonlocal state
            state = None
            timeline.update(output_mode=None)
            diagnostics.append(timeline)
            return finish(failure=f'measurement: {error}', partial=error.raw_samples, receipts=error.receipts)

        schedule = groupby(self.steps, key=attrgetter('round_id'))
        for (rid, group), row in zip(schedule, outcomes, strict=True):
            steps = tuple(group)
            due = steps[0].cutoff_s
            decision = next((s.decision_id for s in steps if s.operation == 'decide'), None)
            timeline = dict(
                round_id=rid,
                begin=start + due - cfg.period_s,
                end=start + due,
                input_mode=steps[0].input_modes[0],
                output_mode=steps[-1].output_modes[0],
            )
            status = None
            if cfg.protocol != 'memory':
                arrivals = cfg.arrivals[rid - 1] if cfg.arrivals else (Arrival(cfg.period_s),) * len(cfg.axes)
                for j, a in enumerate(arrivals):
                    wait = max(0.0, cfg.period_s - a.ready)
                    valid = a.success and a.ready <= cfg.period_s
                    resources.append(
                        dict(
                            instance=f'{index}.{rid}.{j}',
                            attempts=a.attempts,
                            success=a.success,
                            on_time=valid,
                            arrival=timeline['begin'] + a.ready if a.success else None,
                            wait=wait if valid else None,
                            photons=a.photons,
                            release=timeline['end'] if valid else None,
                            mode=2 * rid - 1 + 'qp'.index(cfg.axes[j]),
                        )
                    )
                    if not valid:
                        status = 'timeout' if a.success else 'preparation'
            if cfg.strict:
                state.displace(*cfg.displacement)
                state.displacement += random_shift(state.displacement, cfg.data_sigma, rng)
                if not status and cfg.protocol != 'memory':
                    try:
                        state, result = _ideal_round(cfg, state, row, index, rid, decision, ledger, rng, actions)
                    except MeasurementError as error:
                        return failed_measurement(error)
                    rounds.append(result)
                    frame = result.frame
                timeline.update(moments=None)
            else:
                spacing = _default_spacing()
                transmission = cfg.data_eta
                wait_eta = math.exp(-cfg.storage_decay * cfg.period_s)
                budget = check_expansion(
                    state, stage=f'{rid}.data_channel', max_bytes=cfg.max_bytes, density=True, extra=4
                )
                state = gaussian_noise(state, 0, transmission, cfg.thermal, (cfg.data_sigma**2,) * 2)
                state = gaussian_noise(state, 0, wait_eta)
                frame = frame.attenuate((transmission * wait_eta) ** 0.5, spacing)
                for i, amount in enumerate(cfg.displacement):
                    if amount or (isinstance(amount, torch.Tensor) and _has_derivative(amount)):
                        state = translate(state, 0, i, amount)
                timeline.update(data_bytes=budget, storage_eta=wait_eta)
                if not status and cfg.protocol != 'memory':
                    if auxiliaries is None:
                        aux = _auxiliary(cfg)
                    else:
                        aux, _ = _finite_input(auxiliaries[rid - 1], cfg.max_bytes)
                    if aux.nmode != len(cfg.axes):
                        raise ValueError('Incorrect number of auxiliary modes')
                    state, aux = BargmannState._common_dtype((state, aux))
                    # Finite-grid sources share a peak grid across logical labels.
                    # Remove exact zero amplitudes before charging their Cartesian product,
                    # unless those terms participate in source-angle derivatives.
                    check_expansion(aux, stage=f'{rid}.resource', max_bytes=cfg.max_bytes, density=True)
                    if not _is_normalized(aux):
                        raise ValueError('Auxiliary resources must be normalized')
                    aux, timeline['auxiliary_reduction'] = reduce_components(aux, threshold=None)
                    budget = check_expansion(
                        state, aux, stage=f'{rid}.joint', max_bytes=cfg.max_bytes, density=True, extra=8
                    )
                    slots = resources[-len(arrivals) :]
                    if any(slot['photons'] is None for slot in slots):
                        photons = aux.photon_number_mean_var()[0][0].detach()
                        for j, slot in enumerate(slots):
                            if slot['photons'] is None:
                                slot['photons'] = float(photons[j])
                    for j, slot in enumerate(slots):
                        eta = cfg.resource_eta['qp'.index(cfg.axes[j])] * math.exp(-cfg.storage_decay * slot['wait'])
                        slot['transmission'] = eta
                        aux = gaussian_noise(aux, j, eta)
                    joint = state.tensor_product(aux)
                    timeline.update(joint_bytes=budget, components=joint.polyexp.nlin, mixed=joint.den_mat)
                    local_rules = None if isinstance(event_rules, EventCalibration) else event_rules
                    calibration = dict(
                        protocol=cfg.protocol,
                        strategy=cfg.strategy,
                        sigma_eff=cfg.sigma_eff,
                        times=(start + due,) * 2,
                        event_rules=local_rules,
                        apply_gain=cfg.decoder_mode == 'apply',
                    )
                    if isinstance(data, PreparedResource) and (cfg.protocol == 'steane' or rid == 1):
                        spec = data.event.spec
                        calibration['resource_id'] = spec.instance
                        if spec.pattern_at <= start + due and data.event.pattern is not None:
                            calibration['herald'] = Herald(
                                spec.source, 0, data.event.pattern, float(data.probability.detach()), spec.role
                            )
                        if isinstance(event_rules, EventCalibration) and cfg.strategy == 'fukui':
                            use = Use(data.event, cfg.protocol, 0, start + due, start + due)
                            decision_info = event_rules.compare([use], 'C').decisions[0]
                            timeline['calibration'] = decision_info
                            calibration = decision_info.options(
                                float(data.probability.detach()), apply=cfg.decoder_mode == 'apply'
                            )
                    try:
                        state, result = condition_gkp(
                            joint,
                            row,
                            axes=cfg.axes,
                            recovery=cfg.feedback_mode,
                            margin=cfg.margin,
                            noise=cfg.noise,
                            damping=cfg.damping,
                            frame=frame,
                            trajectory_id=index,
                            round_id=rid,
                            decision_id=decision,
                            past_actions=tuple(actions),
                            ledger=ledger,
                            generator=rng,
                            max_bytes=cfg.max_bytes,
                            **calibration,
                        )
                    except MeasurementError as error:
                        return failed_measurement(error)
                    rounds.append(result)
                    actions.extend(r.actual_action for r in result.receipts if r.feedback_applied)
                    frame = result.frame
                    state, reduction = reduce_components(state, cfg.prune_threshold, cfg.max_components)
                    timeline.update(reduction=reduction, feedback_cost=sum(r.cost for r in result.receipts))
                if cfg.evaluate:
                    timeline.update(moments=physical_moments(state, stage=f'round {rid}'))
            if status:
                timeline.update(output_mode=timeline['input_mode'])
                diagnostics.append(timeline)
                return finish(failure=status)
            if logical_id is not None:
                observation = OuterObservation.from_round(
                    result,
                    logical_id=logical_id,
                    input_mode=timeline['input_mode'],
                    output_mode=timeline['output_mode'],
                )
                update = yield observation
                if update is None:
                    diagnostics.append(timeline)
                    return finish(failure='outer_incomplete')
                checks, correction = update
                bits = tuple(a ^ b for a, b in zip(frame.pauli, correction, strict=True))
                frame = Frame(frame.continuous, bits)
                if cfg.strict:
                    state.update_frame(*correction)
                if any(correction):
                    actions.append('pauli_frame')
                outer_receipts.append(FrameReceipt(observation, checks, correction, frame))
            diagnostics.append(timeline)
        if not cfg.evaluate:
            return finish()
        if cfg.strict:
            return finish(_ideal_readout(state, cfg.initial_logical))
        target = cfg.initial_logical
        measurement = logical_readout(state, code, target, continuous=frame.continuous, pauli=frame.pauli)
        error = None
        if target in ('0', '1'):
            error = measurement.z[int(target == '0')]
        elif target in ('+', '-'):
            error = measurement.x[int(target == '+')]
        return finish(
            dict(
                overlap=measurement.overlap,
                leakage=measurement.leakage,
                fidelity=measurement.fidelity,
                logical_error=error,
                measurement=measurement,
            )
        )
