"""External decoder observations, trajectory alignment and schema checks."""

import json
import math
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec.outer import OuterBatch, OuterObservation, PauliPosterior
from deepquantum.photonic.qec.simulator import EventRule, Herald, condition_gkp
from deepquantum.photonic.qec.trajectory import Arrival, GKPQECSimulator


def test_outer_batch_preserves_shots_wire_swaps_and_posterior_order():
    options = dict(
        shots=2, num_rounds=3, period_s=0.25, evaluate=False, state='ideal', strategy='fukui', data_sigma=0.1
    )
    runs = {
        'q2': GKPQECSimulator(protocol='knill', seed=33, **options).run(),
        'q0': GKPQECSimulator(protocol='steane', seed=45, **options).run(),
    }
    batch = OuterBatch.from_runs(runs, outer_rounds=(1, 1, 2), correlation_groups={'q0': 'clock', 'q2': 'clock'})
    assert batch.logical_ids == ('q2', 'q0')
    assert batch.syndrome.shape == batch.llr.shape == batch.valid_mask.shape == (2, 3, 2, 2)
    assert batch.pauli_probs.shape == (2, 3, 2, 4)
    assert batch.valid_mask.all() and batch.calibrated.isnan().all()
    assert batch.units == 'canonical'
    for shot, readings in enumerate(batch.observations):
        for i, (bell, steane) in enumerate(readings):
            assert bell.outer_round == steane.outer_round == (1, 1, 2)[i]
            assert bell.correlation_group == steane.correlation_group == 'clock'
            assert (bell.input_mode, bell.output_mode) == (2 * i, 2 * i + 2)
            assert (steane.input_mode, steane.output_mode) == (0, 0)
            assert bell.time_s == steane.time_s == (i + 1) * 0.25
            for k, run in enumerate(runs.values()):
                r = run.trajectories[shot].rounds[i]
                torch.testing.assert_close(batch.residual[shot, i, k], r.syndrome)
                torch.testing.assert_close(batch.llr[shot, i, k], r.llr)
                torch.testing.assert_close(batch.p_error[shot, i, k], r.p_error)
                torch.testing.assert_close(batch.pauli_probs[shot, i, k], r.pauli_probs)
                assert batch.pauli_frame[shot, i, k].tolist() == list(r.frame.pauli)
    payload = json.loads(json.dumps(batch.to_dict(), allow_nan=False))
    restored = OuterBatch.from_dict(payload)
    assert restored == batch
    assert isinstance(restored.observations[0][0][0].pauli_probs, PauliPosterior)
    assert 'state' not in payload and 'seed' not in payload
    assert batch.observations[0][0][0].logical_id == 'q2'


def test_outer_batch_keeps_failed_slots_single_axis_and_zero_noise():
    run = GKPQECSimulator(
        protocol='steane',
        axes='p',
        num_rounds=3,
        state='ideal',
        sigma_eff=0,
        arrivals=((Arrival(),), (Arrival(success=False),), (Arrival(),)),
    ).run()
    batch = OuterBatch.from_runs({'a': run})
    assert batch.valid_mask[0, :, 0].tolist() == [[False, True], [False, False], [False, False]]
    assert batch.observations[0][1][0] is None
    assert batch.llr[0, 0, 0, 1] == math.inf and batch.llr[0, 0, 0, 0].isnan()
    assert batch.pauli_probs.isnan().all()
    assert batch.pauli_frame[0, 1, 0].tolist() == [-1, -1]
    payload = json.loads(json.dumps(batch.to_dict(), allow_nan=False))
    assert payload['observations'][0][0][0]['llr'] == [None, '+inf']
    assert OuterBatch.from_dict(payload) == batch
    payload['observations'][0][0][0]['llr'][1] = math.inf
    with pytest.raises(ValueError):
        OuterBatch.from_dict(payload)


def test_outer_snapshot_freezes_visible_event_and_risk_without_physical_state():
    state = dqp.BargmannState('vac', nmode=3).double()
    reading = torch.tensor([0.27, -0.2], requires_grad=True, dtype=torch.double)
    event = Herald('pnrd', 0, (2,), 0.01)
    rules = {('steane', 'pnrd', 0, (2,)): EventRule('test', (0.26, 0.48), (0.65, 0.9))}
    _, result = condition_gkp(
        state,
        reading,
        protocol='steane',
        strategy='fukui',
        sigma_eff=0.35,
        herald=event,
        event_rules=rules,
        apply_gain=True,
        times=(1.0, 1.5),
    )
    obs = OuterObservation.from_round(result, logical_id='a', input_mode=0, output_mode=0)
    assert obs.axis_times == (1.0, 1.5) and obs.time_s == 1.5
    assert obs.model_id == 'test' and obs.event == (2,)
    assert obs.sigma_eff == pytest.approx((0.26, 0.48))
    assert obs.risk_basis == 'hypothetical_standard'
    assert isinstance(replace(obs, pauli_probs=tuple(obs.pauli_probs)).pauli_probs, PauliPosterior)
    assert not hasattr(obs, 'branches') and not hasattr(obs, 'state')
    with pytest.raises(FrozenInstanceError):
        obs.model_id = 'changed'
    result.advice[0].calibrated.detach().fill_(12.0)
    assert obs.calibrated == pytest.approx((0.27, -0.2))


def test_hard_and_soft_use_only_current_visible_measurements():
    def observe(strategy, state='0', last=0.3):
        run = GKPQECSimulator(protocol='steane', strategy=strategy, initial_logical=state, num_rounds=2).run(
            outcomes=[(0.0, 0.6), (last, 0.2)]
        )
        return run.analog_information().observations[0][0][0]

    hard, soft = observe('hard'), observe('fukui')
    assert soft == observe('fukui', state='1', last=-0.5)
    assert hard.residual == soft.residual and hard.parity == soft.parity
    assert hard.llr[0] == hard.llr[1] and hard.reliable == (None, None)
    assert soft.llr[0] > soft.llr[1] > 0
    for p, llr in zip(soft.p_error, soft.llr, strict=True):
        assert llr == pytest.approx(math.log((1 - p) / p))


def test_outer_view_of_finite_round_and_incompatible_runs(monkeypatch):
    monkeypatch.setattr(dqp, 'kappa', 1 / np.sqrt(2))
    run = GKPQECSimulator(protocol='steane', evaluate=False, feedback_mode='output_only').run(outcomes=[(0.2, -0.1)])
    batch = run.analog_information()
    monkeypatch.setattr(dqp, 'kappa', 0.5)
    assert OuterBatch.from_dict(json.loads(json.dumps(batch.to_dict(), allow_nan=False))) == batch
    assert batch == OuterBatch.from_runs({'q0': run})
    assert batch.units == 'circuit'
    assert batch.observations[0][0][0].risk_basis == 'hypothetical_standard'
    assert batch.calibrated[0, 0, 0].tolist() == pytest.approx([0.2, -0.1])
    with pytest.raises(ValueError):
        OuterBatch.from_runs({})
    with pytest.raises(ValueError):
        OuterBatch.from_runs({'q': run}, correlation_groups={'other': 'c'})
    with pytest.raises(ValueError):
        OuterBatch.from_runs({'q': run}, outer_rounds=(1, 2))
    for other in (
        replace(run, manifest={**run.manifest, 'kappa': run.manifest['kappa'] * 2}),
        replace(run, trajectories=run.trajectories * 2),
        GKPQECSimulator(protocol='memory', evaluate=False).run(),
    ):
        with pytest.raises(ValueError):
            OuterBatch.from_runs({'q': run, 'r': other})


def test_outer_export_rejects_dropped_shots_and_missing_or_reordered_corrections():
    sim = GKPQECSimulator(protocol='steane', state='ideal', num_rounds=2, shots=2)
    run = sim.run(outer_decoder=lambda rows, checks: {'q0': (1, 0)})
    first, second = run.trajectories
    assert run.analog_information().updated_pauli_frame[0, 0, 0].tolist() == [1, 0]
    with pytest.raises(ValueError):
        replace(run, trajectories=(first,)).analog_information()
    for receipts in ((), first.outer_receipts[::-1]):
        altered = replace(first, outer_receipts=receipts)
        with pytest.raises(ValueError):
            replace(run, trajectories=(altered, second)).analog_information()


def test_outer_packet_preserves_tiny_positive_risks():
    sim = GKPQECSimulator(protocol='steane', state='ideal', strategy='fukui', displacement=(0.1, 0.1), sigma_eff=0.25)
    batch = sim.run().analog_information()
    assert 0 < batch.p_error[0, 0, 0, 0] < 1e-8
    assert OuterBatch.from_dict(batch.to_dict()) == batch
    for name, values in (('llr', ['+inf', '+inf']), ('sigma_eff', [0, 0]), ('pauli_probs', [1, 0, 0, 0])):
        packet = batch.to_dict()
        packet['observations'][0][0][0][name] = values
        with pytest.raises(ValueError):
            OuterBatch.from_dict(packet)


def test_outer_rejects_reordered_or_invalid_decoder_data():
    run = GKPQECSimulator(protocol='knill', state='ideal', num_rounds=2).run()
    batch = OuterBatch.from_runs({'a': run})
    for field, value in (
        ('pauli_order', 'IZXY'),
        ('axes', 'pq'),
        ('schema', 'unknown'),
        ('noise_model', 'inject'),
        ('logical_ids', ['b']),
    ):
        with pytest.raises(ValueError):
            OuterBatch.from_dict({**batch.to_dict(), field: value})
    for field, value in (
        ('llr', [math.nan, 0.0]),
        ('llr', ['+inf', '+inf']),
        ('pauli_probs', [1.0, 0, 0, 0]),
        ('p_error', [0, 1.2]),
        ('input_mode', 9),
        ('spacing', 2.0),
        ('pauli_frame', [0, True]),
        ('round_id', 1),
        ('outer_round', 3),
        ('axis_times', [0.0, 0.0]),
        ('axis_times', [0.5, 2.0]),
        ('true_error', 1),
    ):
        payload = batch.to_dict()
        payload['observations'][0][1][0][field] = value
        with pytest.raises(ValueError):
            OuterBatch.from_dict(payload)
    payload = batch.to_dict()
    del payload['observations'][0][0][0]['residual']
    with pytest.raises(ValueError):
        OuterBatch.from_dict(payload)
