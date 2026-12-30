"""Classical GKP observations for outer decoders, without physical state or noise injection."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import NamedTuple, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .simulator import RoundResult
    from .trajectory import RunResult

_PAIR = tuple[float | None, float | None]
_BITS = tuple[int, int]
_HEADER = {
    'schema': 'deepquantum.qec.observations/1',
    'axes': 'qp',
    'pauli_order': 'IXYZ',
    'llr': 'log(P(correct)/P(error))',
    'risk': 'independent_axes_standard_decision',
    'frame': 'after_inner_before_outer',
    'time_unit': 's',
}


def _scalar(value: float | torch.Tensor | None) -> float | None:
    """Detach tensor values and convert circuit scalars to plain JSON numbers."""
    if value is None:
        return None
    return float(value.detach() if isinstance(value, torch.Tensor) else value)


def _finite(value: float) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _name(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _bits(pair: _BITS) -> bool:
    return isinstance(pair, tuple) and len(pair) == 2 and all(type(v) is int and v in (0, 1) for v in pair)


def _same_probability(a: float, b: float) -> bool:
    # A single-precision posterior may underflow while its log odds remain finite.
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=torch.finfo(torch.float32).tiny)


class PauliPosterior(NamedTuple):
    """Conditional risk for an outer decoder, distinct from an unconditional Pauli noise tuple."""

    i: float
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class OuterObservation:
    """One completed GKP round, detached from all physical and autograd state.

    Axis pairs use (q, p), with None for an unmeasured axis. The residual
    already includes the incoming frame. The reported frame follows the inner
    recovery and precedes any outer update. Probabilities describe the standard
    decision, even when the actual action differed. They are not a channel.
    """

    logical_id: str
    trajectory_id: int
    round_id: int
    outer_round: int
    input_mode: int
    output_mode: int
    correlation_group: str | None
    protocol: str
    strategy: str
    risk_basis: str
    model_id: str
    spacing: float
    event: tuple[int, ...] | None
    resource_id: str | None
    axis_times: _PAIR
    calibrated: _PAIR
    residual: _PAIR
    parity: tuple[int | None, int | None]
    sigma_eff: _PAIR
    p_error: _PAIR
    llr: _PAIR
    reliable: tuple[bool | None, bool | None]
    pauli_probs: PauliPosterior | None
    pauli_frame: _BITS
    continuous_frame: tuple[float, float]
    outer_correction: _BITS | None = None

    @classmethod
    def from_round(
        cls,
        result: RoundResult,
        *,
        logical_id: str,
        input_mode: int,
        output_mode: int,
        outer_round: int | None = None,
        correlation_group: str | None = None,
    ) -> OuterObservation:
        """Take a value snapshot of decoder-visible data after a single round."""
        if not result.advice:
            raise ValueError('A completed round requires at least one observation')
        probs = result.pauli_probs
        row = result.advice[0].record
        axes = {a.record.axis: a for a in result.advice}

        def pair(get):
            return tuple(get(axes[axis]) if axis in axes else None for axis in 'qp')

        return cls(
            logical_id=logical_id,
            trajectory_id=row.trajectory_id,
            round_id=row.round_id,
            outer_round=row.round_id if outer_round is None else outer_round,
            input_mode=input_mode,
            output_mode=output_mode,
            correlation_group=correlation_group,
            protocol=result.protocol,
            strategy=result.strategy,
            risk_basis=result.risk_basis,
            model_id=row.model_id,
            spacing=_scalar(result.spacing),
            event=row.event,
            resource_id=row.resource_id,
            axis_times=pair(lambda a: _scalar(a.record.time_s)),
            calibrated=pair(lambda a: _scalar(a.calibrated)),
            residual=pair(lambda a: _scalar(a.residual)),
            parity=pair(lambda a: a.parity),
            sigma_eff=pair(lambda a: _scalar(a.sigma_eff)),
            p_error=pair(lambda a: _scalar(a.p_error)),
            llr=pair(lambda a: _scalar(a.llr)),
            reliable=pair(lambda a: a.reliable),
            pauli_probs=PauliPosterior(*probs.detach().tolist()) if probs is not None else None,
            pauli_frame=result.frame.pauli,
            continuous_frame=tuple(map(_scalar, result.frame.continuous)),
        )

    @property
    def time_s(self) -> float:
        """Time at which all observed axes are available."""
        return max(t for t in self.axis_times if t is not None)

    @property
    def updated_pauli_frame(self) -> _BITS:
        """Pauli frame after the optional recorded outer correction."""
        x, z = self.outer_correction or (0, 0)
        return self.pauli_frame[0] ^ x, self.pauli_frame[1] ^ z

    def __post_init__(self):
        if (
            not _name(self.logical_id)
            or not _name(self.model_id)
            or any(v is not None and not _name(v) for v in (self.correlation_group, self.resource_id))
        ):
            raise ValueError('Invalid observation identifier')
        if any(type(v) is not int or v < 1 for v in (self.trajectory_id, self.round_id, self.outer_round)) or any(
            type(v) is not int or v < 0 for v in (self.input_mode, self.output_mode)
        ):
            raise ValueError('Expected positive round and trajectory IDs and nonnegative modes')
        if (
            self.protocol not in ('steane', 'knill')
            or self.strategy not in ('hard', 'fukui')
            or self.risk_basis not in ('standard', 'hypothetical_standard')
            or not _finite(self.spacing)
            or self.spacing <= 0
        ):
            raise ValueError('Invalid protocol, strategy, reference or spacing')
        if self.event is not None and (
            not isinstance(self.event, tuple) or not self.event or any(type(n) is not int or n < 0 for n in self.event)
        ):
            raise ValueError('Invalid herald pattern')
        if not _bits(self.pauli_frame) or (self.outer_correction is not None and not _bits(self.outer_correction)):
            raise ValueError('Invalid Pauli frame or correction')
        pairs = (self.axis_times, self.calibrated, self.residual, self.parity, self.sigma_eff)
        pairs += (self.p_error, self.llr, self.reliable)
        if any(not isinstance(p, tuple) or len(p) != 2 for p in (*pairs, self.continuous_frame)):
            raise ValueError('Expected q,p pairs')
        if not all(map(_finite, self.continuous_frame)):
            raise ValueError('Expected a finite continuous frame')
        for t, value, r, bit, sigma, p, llr, reliable in zip(*pairs, strict=True):
            if all(v is None for v in (t, value, r, bit, sigma, p, llr, reliable)):
                continue
            if (
                not all(map(_finite, (t, r, sigma, p)))
                or t < 0
                or sigma < 0
                or not 0 <= p <= 0.5
                or abs(r) > self.spacing * (0.5 + 1e-7)
                or (value is not None and not _finite(value))
                or type(bit) is not int
                or bit not in (0, 1)
                or type(llr) not in (int, float)
                or not llr >= 0
                or (sigma == 0 and (r != 0 or llr != math.inf))
                or (llr == math.inf and p != 0)
                or not _same_probability(p, (1 - p) * math.exp(-llr))
                or (type(reliable) is not bool if self.strategy == 'fukui' else reliable is not None)
            ):
                raise ValueError('Invalid axis observation')
        x, z = self.p_error
        if x is None or z is None:
            if self.protocol != 'steane' or (x is None and z is None) or self.pauli_probs is not None:
                raise ValueError('Only one-axis Steane reports no joint posterior')
        else:
            probs = self.pauli_probs
            if self.axis_times[0] > self.axis_times[1]:
                raise ValueError('Noncausal axis times')
            if (
                not isinstance(probs, tuple)
                or len(probs) != 4
                or not all(_finite(v) and 0 <= v <= 1 for v in probs)
                or not math.isclose(sum(probs), 1, abs_tol=1e-6)
                or not _same_probability(probs[1] + probs[2], x)
                or not _same_probability(probs[3] + probs[2], z)
                or not _same_probability(probs[2], x * z)
            ):
                raise ValueError('Invalid standard-decision Pauli posterior')
            object.__setattr__(self, 'pauli_probs', PauliPosterior(*probs))

    def _to_dict(self) -> dict:
        record = {k: list(v) if isinstance(v, tuple) else v for k, v in vars(self).items()}
        record['llr'] = ['+inf' if x == math.inf else x for x in self.llr]
        return record

    @classmethod
    def _from_dict(cls, record: dict) -> OuterObservation:
        if not isinstance(record, dict) or set(record) != {f.name for f in fields(cls)}:
            raise ValueError('Missing or unknown observation fields')
        values = {k: tuple(v) if isinstance(v, list) else v for k, v in record.items()}
        if math.inf in values['llr']:
            raise ValueError("Encode infinite log odds as '+inf'")
        values['llr'] = tuple(math.inf if x == '+inf' else x for x in values['llr'])
        return cls(**values)


@dataclass(frozen=True)
class OuterBatch:
    """A rectangular decoder history indexed by shot, inner round and logical qubit.

    Missing rounds have no observation. Numeric views are detached CPU tensors
    using NaN for missing reals and -1 for missing bits. valid_mask distinguishes
    a measured q or p from an absent axis, including failed and unfinished rounds.
    The two modes are local to each run. A shared correlation group labels a
    possible dependence, without simulating interactions or implying independence.
    """

    logical_ids: tuple[str, ...]
    outer_rounds: tuple[int, ...]
    correlation_groups: tuple[str | None, ...]
    units: str
    hbar: float
    kappa: float
    observations: tuple[tuple[tuple[OuterObservation | None, ...], ...], ...]

    @classmethod
    def from_runs(
        cls,
        runs: Mapping[str, RunResult],
        *,
        outer_rounds: Sequence[int] | None = None,
        correlation_groups: Mapping[str, str] | None = None,
    ) -> OuterBatch:
        """Align already paired shots in mapping order, preserving every failed slot.

        Use stable logical IDs as keys. The caller determines shot pairing, e.g.
        by a common experimental schedule. outer_rounds assigns each inner round
        a positive nondecreasing outer round ID. No new random draws are made.
        """
        if not isinstance(runs, Mapping) or not runs:
            raise ValueError('Expected a mapping from logical IDs to GKP runs')
        first = next(iter(runs.values()))
        n = first.resolved_config['num_rounds']
        shots = len(first.trajectories)
        units = first.manifest['units'], _scalar(first.manifest['hbar']), _scalar(first.manifest['kappa'])
        labels = tuple(range(1, n + 1)) if outer_rounds is None else tuple(outer_rounds)
        groups = {} if correlation_groups is None else correlation_groups
        if len(labels) != n or not isinstance(groups, Mapping) or not groups.keys() <= runs.keys():
            raise ValueError('Misaligned outer round IDs or correlation groups')
        rows = [[[] for _ in labels] for _ in range(shots)]
        for key, run in runs.items():
            cfg = run.resolved_config
            if (
                cfg['protocol'] == 'memory'
                or cfg['num_rounds'] != n
                or cfg['shots'] != shots
                or len(run.trajectories) != shots
                or tuple(run.manifest[k] for k in ('units', 'hbar', 'kappa')) != units
                or (cfg.get('outer_feedback') and cfg['logical_id'] != key)
            ):
                raise ValueError('Expected matching shot counts, round counts, logical IDs and units for QEC runs')
            for shot, trajectory in zip(rows, run.trajectories, strict=True):
                rounds = trajectory.rounds
                if len(rounds) > n or (len(rounds) != n and trajectory.failure is None):
                    raise ValueError('Unexpected number of completed rounds')
                receipts = trajectory.outer_receipts
                # A failed peer stops the current slot after inner recovery, before the outer update.
                completed = len(rounds) - int(trajectory.failure == 'outer_incomplete')
                if len(receipts) != (completed if cfg.get('outer_feedback') else 0) or any(
                    r.observation.round_id != i for i, r in enumerate(receipts, 1)
                ):
                    raise ValueError('Duplicate, missing or out-of-order feedback receipts')
                for i, slot in enumerate(shot):
                    if i >= len(rounds):
                        slot.append(None)
                        continue
                    if i < len(receipts):
                        receipt = receipts[i]
                        obs = replace(
                            receipt.observation,
                            outer_round=labels[i],
                            correlation_group=groups.get(key),
                            outer_correction=receipt.correction,
                        )
                        if obs.updated_pauli_frame != receipt.frame.pauli:
                            raise ValueError('Feedback frame disagrees with correction')
                    else:
                        timeline = trajectory.diagnostics[i]
                        obs = OuterObservation.from_round(
                            rounds[i],
                            logical_id=key,
                            input_mode=timeline['input_mode'],
                            output_mode=timeline['output_mode'],
                            outer_round=labels[i],
                            correlation_group=groups.get(key),
                        )
                    slot.append(obs)
        data = tuple(tuple(tuple(slot) for slot in shot) for shot in rows)
        return cls(tuple(runs), labels, tuple(groups.get(k) for k in runs), *units, data)

    def __post_init__(self):
        keys, labels, groups = self.logical_ids, self.outer_rounds, self.correlation_groups
        if (
            not keys
            or not all(map(_name, keys))
            or len(set(keys)) != len(keys)
            or not labels
            or any(type(v) is not int or v < 1 for v in labels)
            or tuple(sorted(labels)) != labels
            or len(groups) != len(keys)
            or any(g is not None and not _name(g) for g in groups)
            or self.units not in ('canonical', 'circuit')
            or not all(_finite(x) and x > 0 for x in (self.hbar, self.kappa))
            or not self.observations
        ):
            raise ValueError('Invalid logical IDs, outer rounds, groups, units or empty shots')
        # Imported snapshots use their own units, independent of the current photonic globals.
        scale = 1.0 if self.units == 'canonical' else math.sqrt(self.hbar / 2) / self.kappa
        spacing = math.sqrt(math.pi) * scale
        for s, shot in enumerate(self.observations, 1):
            if len(shot) != len(labels) or any(len(slot) != len(keys) for slot in shot):
                raise ValueError('Inconsistent observation dimensions')
            for rid, slot in enumerate(shot, 1):
                for k, obs in enumerate(slot):
                    if obs is None:
                        continue
                    ids = obs.logical_id, obs.round_id, obs.trajectory_id, obs.outer_round, obs.correlation_group
                    if ids != (keys[k], rid, s, labels[rid - 1], groups[k]):
                        raise ValueError('Observation does not match its shot, round or logical qubit')
                    if not math.isclose(obs.spacing, spacing, rel_tol=1e-7):
                        raise ValueError('Grid spacing does not match observation units')
                    if rid > 1:
                        prior = shot[rid - 2][k]
                        if (
                            prior is None
                            or prior.output_mode != obs.input_mode
                            or any(t is not None and t < prior.time_s for t in obs.axis_times)
                        ):
                            raise ValueError('Broken mode continuity or noncausal observation history')

    def _tensor(self, name: str, width: int = 2, dtype: torch.dtype = torch.double) -> torch.Tensor:
        missing = math.nan if dtype == torch.double else -1
        values = []
        for shot in self.observations:
            for slot in shot:
                for obs in slot:
                    pair = getattr(obs, name) if obs is not None else None
                    values.extend(missing if x is None else x for x in (pair or (None,) * width))
        shape = (len(self.observations), len(self.outer_rounds), len(self.logical_ids), width)
        return torch.tensor(values, dtype=dtype, device='cpu').reshape(shape)

    @property
    def residual(self) -> torch.Tensor:
        return self._tensor('residual')

    syndrome = residual

    @property
    def calibrated(self) -> torch.Tensor:
        return self._tensor('calibrated')

    @property
    def llr(self) -> torch.Tensor:
        return self._tensor('llr')

    @property
    def p_error(self) -> torch.Tensor:
        return self._tensor('p_error')

    @property
    def sigma_eff(self) -> torch.Tensor:
        return self._tensor('sigma_eff')

    @property
    def valid_mask(self) -> torch.Tensor:
        return self.residual.isfinite()

    @property
    def preparation_event(self) -> tuple:
        """Visible count patterns by shot, inner round and logical qubit, or None."""
        return tuple(
            tuple(tuple(obs.event if obs is not None else None for obs in slot) for slot in shot)
            for shot in self.observations
        )

    @property
    def pauli_probs(self) -> torch.Tensor:
        """Independent-axis posterior in I,X,Y,Z order. Missing if either axis is absent."""
        return self._tensor('pauli_probs', 4)

    @property
    def pauli_frame(self) -> torch.Tensor:
        return self._tensor('pauli_frame', dtype=torch.long)

    @property
    def updated_pauli_frame(self) -> torch.Tensor:
        return self._tensor('updated_pauli_frame', dtype=torch.long)

    @property
    def continuous_frame(self) -> torch.Tensor:
        return self._tensor('continuous_frame')

    def to_dict(self) -> dict:
        """Return JSON-safe values. Missing observations are null and positive infinite LLR is '+inf'."""
        return dict(
            _HEADER,
            logical_ids=list(self.logical_ids),
            outer_rounds=list(self.outer_rounds),
            correlation_groups=list(self.correlation_groups),
            units=self.units,
            hbar=self.hbar,
            kappa=self.kappa,
            observations=[
                [[v._to_dict() if v is not None else None for v in slot] for slot in shot] for shot in self.observations
            ],
        )

    @classmethod
    def from_dict(cls, data: Mapping) -> OuterBatch:
        """Check observation-only schema, ordering, probabilities and mode continuity before use."""
        if (
            not isinstance(data, Mapping)
            or any(data.get(k) != v for k, v in _HEADER.items())
            or set(data) != (_HEADER.keys() | {f.name for f in fields(cls)})
            or not all(
                isinstance(data[k], list) for k in ('logical_ids', 'outer_rounds', 'correlation_groups', 'observations')
            )
        ):
            raise ValueError('Invalid or unsupported GKP observations schema')
        try:
            observations = tuple(
                tuple(tuple(OuterObservation._from_dict(v) if v is not None else None for v in slot) for slot in shot)
                for shot in data['observations']
            )
            return cls(
                tuple(data['logical_ids']),
                tuple(data['outer_rounds']),
                tuple(data['correlation_groups']),
                data['units'],
                data['hbar'],
                data['kappa'],
                observations,
            )
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError('Malformed GKP observations') from exc
