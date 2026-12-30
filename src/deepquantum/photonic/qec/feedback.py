"""Synchronous classical feedback between independent GKP trajectories and an outer decoder."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

import torch

from .records import Frame

if TYPE_CHECKING:
    from .outer import OuterObservation
    from .trajectory import GKPQECSimulator, RunResult

Bits = tuple[int, ...]
Observations = tuple['OuterObservation', ...]
OuterDecoder = Callable[[Observations, Bits], Mapping[str, tuple[int, int]]]


@dataclass(frozen=True)
class FrameReceipt:
    """A single outer decision in the post-inner frame. The correction is an incremental (X, Z) pair."""

    observation: OuterObservation
    syndrome: Bits
    correction: tuple[int, int]
    frame: Frame


def _bits(values, name: str) -> Bits:
    if hasattr(values, 'tolist'):
        values = values.tolist()
    if not isinstance(values, (list, tuple)) or any(
        not isinstance(v, Integral) or v not in (0, 1) or (name == 'correction' and isinstance(v, bool)) for v in values
    ):
        raise ValueError(f'Expected binary {name}')
    return tuple(map(int, values))


def run_concatenated(
    simulators: Mapping[str, GKPQECSimulator],
    decoder: OuterDecoder,
    *,
    syndromes: Sequence | torch.Tensor | Callable[[Observations], Bits] | None = None,
    inputs: Mapping[str, Mapping] | None = None,
) -> dict[str, RunResult]:
    """Run clock-aligned GKP blocks with one classical outer decision per completed slot.

    The blocks exchange classical information only. This does not simulate entangling
    check circuits. Use disjoint seed ranges for independent inner noise. Supply the
    actual outer check bits in the frame *after* inner recovery.

    Args:
        simulators: A stable logical ID per block. The mapping order defines the observation order.
        decoder: Called with a tuple of immutable observations and this slot's syndrome.
            Return a mapping from every logical ID to an incremental (X, Z) bit pair.
            Return (0, 0) to defer an update. Only software frames are changed.
        syndromes: Integer or boolean bits indexed by [shot, round, check], or a callable taking
            the same observations and returning the current check bits. None gives
            an empty tuple for a decoder that obtains its own syndrome.
        inputs: Optional per-ID keyword arguments for the inner run (data, outcomes,
            auxiliaries, event_rules).

    Returns:
        Results keyed by logical ID. An incomplete block stops that shot on every
        peer before decoding. Completed inner operations and earlier receipts survive.
    """
    from .trajectory import GKPQECSimulator

    if not isinstance(simulators, Mapping) or not simulators or not callable(decoder):
        raise ValueError('Expected GKP simulators and a callable outer decoder')
    blocks = dict(simulators)
    if any(not isinstance(k, str) or not k.strip() or not isinstance(v, GKPQECSimulator) for k, v in blocks.items()):
        raise ValueError('Expected nonempty logical IDs and GKP simulators')
    inputs = {} if inputs is None else inputs
    if not isinstance(inputs, Mapping) or not inputs.keys() <= blocks.keys():
        raise ValueError('Unknown logical ID in outer inputs')
    cfg = next(iter(blocks.values())).config
    shots, rounds = cfg.shots, cfg.num_rounds
    streams = []
    for name, sim in blocks.items():
        c = sim.config
        if (c.shots, c.num_rounds, c.period_s) != (shots, rounds, cfg.period_s):
            raise ValueError('Outer blocks must share shots, rounds and clock period')
        if c.strict != cfg.strict:
            raise ValueError('Outer blocks must share canonical or circuit units')
        if c.protocol == 'memory' or c.feedback_mode == 'output_only':
            raise ValueError('Outer feedback requires an inner recovery protocol')
        options = inputs.get(name, {})
        if not isinstance(options, Mapping) or not options.keys() <= {'data', 'outcomes', 'auxiliaries', 'event_rules'}:
            raise ValueError('Unknown inner run option')
        streams.append(sim._stream(logical_id=name, outer_feedback=True, **options))
    if syndromes is not None and not callable(syndromes):
        try:
            aligned = len(syndromes) == shots and all(len(row) == rounds for row in syndromes)
        except TypeError:
            aligned = False
        if not aligned:
            raise ValueError('Expected outer syndromes indexed by shot, round and check')

    for shot in range(shots):
        observations = tuple(next(stream) for stream in streams)
        for rid in range(rounds):
            if None in observations:
                # A failed inner trajectory has reached its shot boundary.
                for stream, obs in zip(streams, observations, strict=True):
                    if obs is not None:
                        stream.send(None)
                break
            if any(
                (obs.trajectory_id, obs.round_id, obs.logical_id) != (shot + 1, rid + 1, name)
                or not math.isclose(obs.time_s, observations[0].time_s, rel_tol=1e-13, abs_tol=1e-15)
                for name, obs in zip(blocks, observations, strict=True)
            ):
                raise ValueError('Outer observations do not belong to the same slot')
            checks = ()
            if syndromes is not None:
                raw = syndromes(observations) if callable(syndromes) else syndromes[shot][rid]
                checks = _bits(raw, 'syndrome')
            result = decoder(observations, checks)
            if not isinstance(result, Mapping) or result.keys() != blocks.keys():
                raise ValueError('Return one correction for every logical ID')
            # Validate the whole block before any member can advance or commit.
            corrections = [_bits(result[k], 'correction') for k in blocks]
            if any(len(pair) != 2 for pair in corrections):
                raise ValueError('Expected an (X, Z) pair per logical ID')
            observations = tuple(stream.send((checks, pair)) for stream, pair in zip(streams, corrections, strict=True))
    return {k: next(stream) for k, stream in zip(blocks, streams, strict=True)}
