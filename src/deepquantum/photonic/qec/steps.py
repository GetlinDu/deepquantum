"""Ordered protocol plans shared by trajectory execution and estimation."""

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class ProtocolStep:
    """A scheduled operation. Mode IDs remain stable after local wire renumbering."""

    stage_id: str
    operation: str
    input_modes: tuple[int, ...]
    output_modes: tuple[int, ...]
    dependencies: tuple[str, ...]
    duration_s: float
    reference: str | None
    cutoff_s: float
    round_id: int
    axis: str | None
    decision_id: int | None
    allowed_fields: tuple[str, ...] = ('reading', 'calibration', 'frame', 'available_event')


def validate_steps(steps: tuple[ProtocolStep, ...]) -> None:
    """Check causal order, stage uniqueness and one feedback opportunity per decision."""
    seen = {}
    pending = set()
    committed = set()
    for step in steps:
        if step.stage_id in seen or any(dep not in seen for dep in step.dependencies):
            raise ValueError(f'Duplicate stage or unresolved dependency at {step.stage_id}')
        if any(seen[dep].cutoff_s > step.cutoff_s for dep in step.dependencies):
            raise ValueError(f'Noncausal cutoff at {step.stage_id}')
        if step.operation == 'decide':
            if step.decision_id is None or step.decision_id in committed or step.decision_id in pending:
                raise ValueError('Missing or duplicate decision_id')
            pending.add(step.decision_id)
        if step.operation == 'feedback':
            if step.decision_id not in pending:
                raise ValueError('Feedback without a pending decision')
            pending.remove(step.decision_id)
            committed.add(step.decision_id)
        seen[step.stage_id] = step
    if pending:
        raise ValueError('Unfinished decisions in protocol')


def build_steps(
    protocol: str,
    num_rounds: int = 1,
    axes: str = 'qp',
    bell_prep_mode: str = 'qunaught_bs',
    *,
    durations: Mapping[str, float] | None = None,
) -> tuple[ProtocolStep, ...]:
    """Expand a serial schedule in seconds. Zero durations use stage dependencies to break ties.

    Modes have stable identities across rounds. A fresh Bell pair always gets
    two new identities. Steane retains the input mode. The memory baseline
    applies only the data channel in each slot. Only homodyne stages
    supply decoder observations. Durations default to zero for an ideal device.
    """
    if protocol not in ('steane', 'knill', 'memory') or axes not in ('q', 'p', 'qp'):
        raise ValueError('Invalid protocol or axes')
    if protocol != 'steane' and axes != 'qp':
        raise ValueError('Only Steane supports single-axis correction')
    if protocol == 'knill' and bell_prep_mode not in ('qunaught_bs', 'controlled'):
        raise ValueError('Unsupported Bell preparation')
    if type(num_rounds) is not int or num_rounds < 1:
        raise ValueError('num_rounds must be a positive integer')
    durations = durations or {}
    if any(not math.isfinite(v) or v < 0 for v in durations.values()):
        raise ValueError('Expected nonnegative finite durations')
    steps = []
    data, decision, time = 0, 0, 0.0

    def add(operation, inputs, outputs, axis=None, *, reads=()):
        nonlocal time
        stage = f'{rid}.channel' if protocol == 'memory' else f'{rid}.{len(steps)}.{operation}'
        deps = (steps[-1].stage_id,) if steps else ()
        duration = durations.get(operation, 0.0)
        time += duration
        steps.append(
            ProtocolStep(
                stage,
                operation,
                inputs,
                outputs,
                tuple(dict.fromkeys((*deps, *reads))),
                duration,
                'lattice_frame_compensated' if operation == 'homodyne' else None,
                time,
                round_id=rid,
                axis=axis,
                decision_id=decision if axis else None,
            )
        )
        return stage

    for rid in range(1, num_rounds + 1):
        add('channel', (data,), (data,))
        if protocol == 'memory':
            continue
        first, second = 2 * rid - 1, 2 * rid
        if protocol == 'steane':
            for axis in axes:
                decision += 1
                aux = first if axis == 'q' else second
                modes = (data, aux) if axis == 'q' else (aux, data)
                add('prepare', (), (aux,), axis)
                add('sum', modes, modes, axis)
                read = add('homodyne', (aux,), (), axis)
                add('decide', (data,), (data,), axis, reads=(read,))
                add('feedback', (data,), (data,), axis)
        else:
            decision += 1
            add('prepare', (), (first,))
            add('prepare', (), (second,))
            gate = 'beamsplitter' if bell_prep_mode == 'qunaught_bs' else 'sum'
            add(gate, (first, second), (first, second))
            add('beamsplitter', (data, first), (data, first), 'qp')
            q = add('homodyne', (data,), (), 'q')
            p = add('homodyne', (first,), (), 'p')
            data = second
            add('decide', (data,), (data,), 'qp', reads=(q, p))
            add('feedback', (data,), (data,), 'qp')
    validate_steps(steps)
    return tuple(steps)
