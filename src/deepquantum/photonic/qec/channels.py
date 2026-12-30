"""Single-qubit logical maps and unconditional Pauli noise at the outer-code boundary."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import torch

from ...channel import mat_i, mat_x, mat_y, mat_z

if TYPE_CHECKING:
    from .trajectory import RunResult

_PAULIS = torch.stack([mat_i, mat_x, mat_y, mat_z]).to(device='cpu', dtype=torch.cdouble)
_PROBES = ('+', '-', '+i', '-i', '0', '1')
_ATOL = 1e-7


def _map_atol(matrix: torch.Tensor) -> float:
    """Scale validation by the mean survival from the Choi matrix or the image of I."""
    return _ATOL * min(1.0, matrix.trace().abs().item() / 2)


def _check_block(rounds: int, duration_s: float | None, scope: str) -> None:
    if type(rounds) is not int or rounds < 1 or not isinstance(scope, str) or not scope.strip():
        raise ValueError('Expected a positive round count and a named scope')
    if duration_s is not None and (type(duration_s) not in (int, float) or not 0 <= duration_s < math.inf):
        raise ValueError('Expected a finite nonnegative duration in seconds')


def _check_packet(packet: dict, kind: str, fields: set[str]) -> None:
    required = {'schema', 'order', 'rounds', 'duration_s', 'scope'} | fields
    if not isinstance(packet, dict) or set(packet) != required:
        raise ValueError('Missing or unsupported channel fields')
    if packet['schema'] != f'deepquantum.qec.{kind}/1' or packet['order'] != 'IXYZ':
        raise ValueError('Unsupported channel schema or Pauli order')


@dataclass(frozen=True)
class PauliNoiseModel:
    """Unconditional physical errors for one complete logical block, in I, X, Y, Z order.

    Pass an explicit probability tuple calibrated for the specified location
    and duration. A decoder posterior or known frame is not a noise source.
    Draws are independent copies of the whole block. Repeating the model
    across qubits or times requires a separately justified independence assumption.
    In the v1 schema, scope names the injection location, duration_s is the
    block duration in seconds (None if unspecified), and twirl_error records
    the discarded off-diagonal PTM norm only for explicit Pauli twirling.
    """

    probabilities: tuple[float, float, float, float]
    rounds: int = field(default=1, kw_only=True)
    duration_s: float | None = field(default=None, kw_only=True)
    scope: str = field(default='logical_output', kw_only=True)
    twirl_error: float | None = field(default=None, kw_only=True)

    def __post_init__(self):
        _check_block(self.rounds, self.duration_s, self.scope)
        p = self.probabilities
        if (
            type(p) is not tuple
            or len(p) != 4
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in p)
            or not math.isclose(math.fsum(p), 1, rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError('Expected an unconditional probability tuple (I, X, Y, Z) summing to one')
        if self.twirl_error is not None and (
            type(self.twirl_error) not in (int, float) or not 0 <= self.twirl_error < math.inf
        ):
            raise ValueError('Invalid discarded PTM norm')

    def sample(self, shots: int, *, generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample independent block errors. Indices 0, 1, 2, 3 mean I, X, Y, Z."""
        if type(shots) is not int or shots < 1:
            raise ValueError('Expected a positive number of shots')
        device = generator.device if generator is not None else 'cpu'
        p = torch.tensor(self.probabilities, dtype=torch.double, device=device)
        return torch.multinomial(p, shots, replacement=True, generator=generator)

    def append_to_stim(self, circuit: Any, qubit: int) -> None:
        """Append a single PAULI_CHANNEL_1 at the caller's chosen location in a Stim circuit."""
        if type(qubit) is not int or qubit < 0:
            raise ValueError('Expected a nonnegative target qubit')
        circuit.append('PAULI_CHANNEL_1', [qubit], self.probabilities[1:])

    def to_dict(self) -> dict:
        """Serialize one unconditional block, including the PTM norm lost on explicit twirling."""
        return dict(
            schema='deepquantum.qec.pauli/1',
            order='IXYZ',
            probabilities=list(self.probabilities),
            rounds=self.rounds,
            duration_s=self.duration_s,
            scope=self.scope,
            twirl_error=self.twirl_error,
        )

    @classmethod
    def from_dict(cls, packet: dict) -> 'PauliNoiseModel':
        """Load a versioned independent Pauli model, rejecting unsupported correlations."""
        _check_packet(packet, 'pauli', {'probabilities', 'twirl_error'})
        if not isinstance(packet['probabilities'], list):
            raise ValueError('Expected a probability array')
        return cls(
            tuple(packet['probabilities']),
            rounds=packet['rounds'],
            duration_s=packet['duration_s'],
            scope=packet['scope'],
            twirl_error=packet['twirl_error'],
        )


class LogicalChannel:
    """Completely positive, trace-nonincreasing map for one logical qubit.

    The unnormalized Choi matrix uses input then output indices in the
    logical computational basis after settling known frames. Projection loss
    remains in the trace. The v1 model describes one complete block without a
    memory interface. For GKP runs, decoding uses the ideal logical readout
    or projection onto the same isometry as the encoder.

    Reconstruction uses detached CPU complex128 data. The absolute tolerance
    for trace checks is 1e-7. Consistency, Hermiticity and complete positivity
    checks scale this tolerance by the mean retention of the block.
    """

    def __init__(
        self,
        choi: torch.Tensor,
        *,
        rounds: int = 1,
        duration_s: float | None = None,
        scope: str = 'logical_output',
        encoding: str = 'explicit',
        shots: int | None = None,
    ):
        _check_block(rounds, duration_s, scope)
        if (
            not isinstance(encoding, str)
            or not encoding.strip()
            or (shots is not None and (type(shots) is not int or shots < 1))
        ):
            raise ValueError('Invalid encoding or shots per probe')
        if not isinstance(choi, torch.Tensor) or choi.shape != (4, 4) or not torch.isfinite(choi).all():
            raise ValueError('Expected a finite 4 x 4 Choi matrix')
        self._choi = choi.detach().to(device='cpu', dtype=torch.cdouble)
        # For J + tol I >= 0, every entry is bounded by the largest diagonal
        # of its output partial trace. Reject overflow before symmetrizing J.
        if self._choi.abs().max() > 1 + 3 * _ATOL:
            raise ValueError('Logical map is trace increasing or not completely positive')
        # A small success probability must not hide a nonphysical conditional map.
        atol = _map_atol(self._choi)
        if not torch.allclose(self._choi, self._choi.mH, atol=atol, rtol=0):
            raise ValueError('Expected a Hermitian Choi matrix')
        self._choi = (self._choi + self._choi.mH) / 2
        if torch.linalg.eigvalsh(self._choi).min() < -atol:
            raise ValueError('Logical map is not completely positive')
        self._trace = torch.einsum('iaja->ij', self._choi.reshape(2, 2, 2, 2))
        if torch.linalg.eigvalsh(self._trace).max() > 1 + _ATOL:
            raise ValueError('Logical map is trace increasing')
        self.rounds = rounds
        self.duration_s = duration_s
        self.scope = scope
        self.encoding = encoding
        self.shots = shots

    @classmethod
    def from_probes(cls, outputs: Mapping[str, torch.Tensor], **metadata) -> 'LogicalChannel':
        """Reconstruct from six logical outputs before conditioning on code-space survival.

        Supply 2 x 2 matrices keyed by 0, 1, +, -, +i, -i from a common
        linear encoding and recovery. Settle known frames before averaging.
        """
        if set(outputs) != set(_PROBES):
            raise ValueError('Expected exactly six logical probes')
        states = [outputs[label] for label in _PROBES]
        if any(not isinstance(rho, torch.Tensor) or rho.shape != (2, 2) for rho in states):
            raise ValueError('Expected 2 x 2 logical outputs')
        pairs = torch.stack([rho.detach().to(device='cpu', dtype=torch.cdouble) for rho in states]).reshape(3, 2, 2, 2)
        sums = pairs.sum(1)
        identity = sums.mean(0)
        if not torch.allclose(sums, identity.expand_as(sums), atol=_map_atol(identity), rtol=0):
            raise ValueError('Opposite probe pairs disagree on the image of identity')
        images = torch.cat([identity[None], pairs[:, 0] - pairs[:, 1]])
        choi = torch.einsum('pji,pab->iajb', _PAULIS, images).reshape(4, 4) / 2
        return cls(choi, **metadata)

    @classmethod
    def from_runs(cls, runs: Mapping[str, 'RunResult']) -> 'LogicalChannel':
        """Average full, sampled trajectories of six matched ideal or isometric experiments.

        Each shot has unit Monte Carlo weight. Fixed outcomes need an
        independently weighted integral and must go through from_probes.
        """
        if set(runs) != set(_PROBES):
            raise ValueError('Expected exactly six logical probes')
        outputs = {}
        baseline = None
        for label in _PROBES:
            run = runs[label]
            cfg = dict(run.resolved_config)
            if cfg.pop('initial_logical') != label:
                raise ValueError('Probe label does not match the experiment')
            cfg.pop('seed')
            cfg.pop('logical_id', None)
            ideal = cfg['state'] == 'ideal' and cfg['epsilon_reg'] is None
            if not ideal and not cfg['isometric']:
                raise ValueError('Finite probes require a common isometric encoding')
            external = ('external_data', 'external_auxiliaries', 'external_rules', 'outer_feedback')
            if any(cfg.get(k) is not False for k in external):
                raise ValueError('Externally controlled probes require independently verified outputs')
            if any(v is not None for row in cfg['outcomes'] for v in row):
                raise ValueError('Cannot average fixed outcomes as sampled trajectories')
            settings = cfg, run.manifest['hbar'], run.manifest['kappa']
            if baseline is not None and settings != baseline:
                raise ValueError('Probes require matching experimental conditions')
            baseline = settings
            if len(run.trajectories) != cfg['shots'] or any(t.failure or t.readout is None for t in run.trajectories):
                raise ValueError('Expected every shot to have a complete logical readout')
            states = [t.readout['rho'] if ideal else t.readout['measurement'].rho for t in run.trajectories]
            outputs[label] = torch.stack([rho.detach().to(torch.cdouble) for rho in states]).mean(0)
        return cls.from_probes(
            outputs,
            rounds=cfg['num_rounds'],
            duration_s=cfg['period_s'] * cfg['num_rounds'],
            scope=f'{cfg["protocol"]}.{cfg["feedback_mode"]}.logical_output',
            encoding='ideal' if ideal else f'gram({cfg["epsilon_reg"] or cfg["epsilon"]},{cfg["env_cutoff"]})',
            shots=cfg['shots'],
        )

    @property
    def choi(self) -> torch.Tensor:
        """Unnormalized Choi matrix with trace two for a trace-preserving map."""
        return self._choi.clone()

    @property
    def ptm(self) -> torch.Tensor:
        """Pauli transfer matrix with output rows and input columns in I, X, Y, Z order."""
        return torch.einsum('pba,qij,iajb->pq', _PAULIS, _PAULIS, self._choi.reshape(2, 2, 2, 2)).real / 2

    @property
    def kraus(self) -> torch.Tensor:
        """Kraus operators stacked on the first axis, including zero modes."""
        values, vectors = torch.linalg.eigh(self._choi)
        return (vectors * values.clamp_min(0).sqrt()).mT.reshape(4, 2, 2).mT

    @property
    def retention(self) -> float:
        """Average trace retained from a maximally mixed logical input."""
        return (self._choi.trace().real / 2).clamp(0, 1).item()

    @property
    def leakage(self) -> float:
        """Mean trace lost to projection or rejection, without an assumed erasure flag."""
        return 1 - self.retention

    @property
    def trace_preserving(self) -> bool:
        """Whether every input has unit retention within numerical tolerance."""
        return torch.allclose(self._trace, torch.eye(2, dtype=self._trace.dtype, device='cpu'), atol=_ATOL, rtol=0)

    def apply(self, rho: torch.Tensor) -> torch.Tensor:
        """Apply the unconditioned map to a 2 x 2 logical matrix."""
        if rho.shape != (2, 2):
            raise ValueError('Expected a 2 x 2 logical input')
        return torch.einsum('ij,iajb->ab', rho.to(self._choi), self._choi.reshape(2, 2, 2, 2))

    def effective_pauli_channel(self, *, twirl: bool = False) -> PauliNoiseModel:
        """Require a TP Pauli map, or explicitly discard the off-diagonal PTM part with twirl=True."""
        if not self.trace_preserving:
            raise ValueError('A non-trace-preserving map cannot supply unconditional Pauli noise')
        r = self.ptm
        x, y, z = r.diag()[1:].tolist()
        discarded = torch.linalg.vector_norm(r - r.diag().diag()).item()
        if type(twirl) is not bool or not twirl and discarded > _ATOL:
            raise ValueError('Non-Pauli channel requires explicit twirl=True')
        weights = r.new_tensor([1 + x + y + z, 1 + x - y - z, 1 - x + y - z, 1 - x - y + z]) / 4
        if weights.min() < -_ATOL:
            raise ValueError('Unphysical Pauli probabilities')
        # Remove only negative roundoff admitted by the CP check above.
        weights = weights.clamp_min(0)
        return PauliNoiseModel(
            tuple((weights / weights.sum()).tolist()),
            rounds=self.rounds,
            duration_s=self.duration_s,
            scope=self.scope,
            twirl_error=discarded if twirl else None,
        )

    def to_dict(self) -> dict:
        """Export the real PTM and complex Choi matrix with its final axis ordered real, imaginary."""
        return dict(
            schema='deepquantum.qec.logical/1',
            order='IXYZ',
            choi_order='input-output/real-imag',
            choi=torch.view_as_real(self._choi).tolist(),
            ptm=self.ptm.tolist(),
            rounds=self.rounds,
            duration_s=self.duration_s,
            scope=self.scope,
            encoding=self.encoding,
            shots=self.shots,
        )

    @classmethod
    def from_dict(cls, packet: dict) -> 'LogicalChannel':
        """Load the versioned Choi matrix and revalidate the full physical map."""
        _check_packet(packet, 'logical', {'choi_order', 'choi', 'ptm', 'encoding', 'shots'})
        if packet['choi_order'] != 'input-output/real-imag':
            raise ValueError('Unsupported Choi ordering')
        try:
            data = torch.tensor(packet['choi'], dtype=torch.double, device='cpu')
            ptm = torch.tensor(packet['ptm'], dtype=torch.double, device='cpu')
        except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
            raise ValueError('Invalid logical matrix data') from exc
        if data.shape != (4, 4, 2):
            raise ValueError('Expected 4 x 4 complex matrix pairs')
        channel = cls(
            torch.view_as_complex(data),
            rounds=packet['rounds'],
            duration_s=packet['duration_s'],
            scope=packet['scope'],
            encoding=packet['encoding'],
            shots=packet['shots'],
        )
        if ptm.shape != (4, 4) or not torch.allclose(ptm, channel.ptm, atol=_ATOL * channel.retention, rtol=0):
            raise ValueError('Inconsistent PTM and Choi matrix')
        return channel
