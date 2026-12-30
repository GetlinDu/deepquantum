"""GKP trajectories across both protocols, input models, gate noise settings and decoders."""

import math

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec.records import replay_records
from deepquantum.photonic.qec.steps import validate_steps
from deepquantum.photonic.qec.trajectory import Arrival, GKPQECSimulator


@pytest.fixture(autouse=True)
def canonical(monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', 1.0)
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)


def _check(run, n, shots):
    assert run.summary['completed'] == shots and run.summary['failed'] == 0
    assert run.manifest['framework'] and run.manifest['hbar'] == 1
    assert run.summary['overlap'].full.count == shots
    assert run.resolved_config['num_rounds'] == n
    assert [t.seed for t in run.trajectories] == list(range(run.manifest['seed'], run.manifest['seed'] + shots))
    validate_steps(run.steps)
    for k, t in enumerate(run.trajectories, 1):
        assert len(t.rounds) == n and t.failure is None
        seen = set()
        for j, r in enumerate(t.rounds, 1):
            assert len(r.advice) == 2
            assert len(r.receipts) == (2 if r.protocol == 'steane' else 1)
            assert r.output_wire == 0
            assert torch.isfinite(r.syndrome).all()
            prob = r.pauli_probs
            assert torch.isfinite(prob).all() and prob.sum().item() == pytest.approx(1.0)
            torch.testing.assert_close(prob[1] + prob[2], r.p_error[0])
            torch.testing.assert_close(prob[2] + prob[3], r.p_error[1])
            for receipt in r.receipts:
                key = (receipt.trajectory_id, receipt.decision_id)
                assert key not in seen and key[0] == k and receipt.feedback_applied
                seen.add(key)
            replay = replay_records(r.records, strategy=r.strategy)
            torch.testing.assert_close(torch.stack([a.p_error for a in replay]), r.p_error)
            assert all(rec.round_id == j for rec in r.records)
            if r.protocol == 'knill':
                assert t.diagnostics[j - 1]['output_mode'] == 2 * j
                assert r.frame.pauli == tuple(r.frame_delta.tolist())
            if run.manifest['path'] == 'ideal':
                assert r.raw_samples is r.densities is None
                assert all(a.lattice_index is None and a.parity in (0, 1) for a in r.advice)
                assert t.diagnostics[j - 1]['moments'] is None and t.readout['leakage'] is None
            else:
                assert all(b.checkpoint.norm().item() == pytest.approx(1.0) for b in r.branches)
                assert r.raw_samples.shape == r.densities.shape == (2,)
                assert (r.densities > 0).all()
                assert torch.isfinite(t.diagnostics[j - 1]['moments'].photon_mean).all()
                assert 0 <= t.readout['leakage'] <= 1
                assert t.state.nmode == 1 and t.state.norm().item() == pytest.approx(1.0)


@pytest.mark.parametrize('number', range(1, 17))
def test_full_matrix(number):
    name = f'C{number:02}'
    sim = GKPQECSimulator.matrix(num_rounds=2, shots=2)[name]
    assert (sim.config.strategy == 'fukui') == bool((number - 1) & 4)
    random = sim.run()
    _check(random, 2, 2)
    first = random.trajectories[0]
    if sim.config.strict:
        fixed = []
        for result in first.rounds:
            # A representative of the observed cell, with the old frame removed.
            fixed.append(
                tuple(
                    a.residual.item()
                    + (a.parity - a.record.frame.pauli[i]) * math.sqrt(math.pi)
                    - float(a.record.frame.continuous[i])
                    for i, a in enumerate(result.advice)
                )
            )
    else:
        fixed = [tuple(r.raw_samples.tolist()) for r in first.rounds]
    for n in (1, 2):
        run = GKPQECSimulator.matrix(num_rounds=n)[name].run(outcomes=fixed[:n])
        _check(run, n, 1)
        for before, after in zip(first.rounds[:n], run.trajectories[0].rounds, strict=True):
            torch.testing.assert_close(before.syndrome, after.syndrome, atol=1e-12, rtol=1e-12)
            assert before.frame.pauli == after.frame.pauli
            if not sim.config.strict:
                torch.testing.assert_close(before.densities, after.densities)
                torch.testing.assert_close(
                    before.branches[-1].checkpoint.to_fock(3), after.branches[-1].checkpoint.to_fock(3)
                )


@pytest.mark.parametrize('number', [1, 2, 3, 4, 9, 10, 11, 12])
def test_pipeline_does_not_control_rng(number):
    hard = GKPQECSimulator.matrix(num_rounds=2, evaluate=False)[f'C{number:02}'].run()
    soft = GKPQECSimulator.matrix(
        num_rounds=2, evaluate=True, pipeline=('calibrate', 'gaussian', 'independent', 'standard', 'suggest')
    )[f'C{number + 4:02}'].run()
    x, y = hard.trajectories[0], soft.trajectories[0]
    assert x.failure is y.failure is None
    for r, s in zip(x.rounds, y.rounds, strict=True):
        assert r.reliable is None and s.reliable is not None
        assert r.receipts == s.receipts and r.frame == s.frame
        for attr in ('syndrome', 'displacement', 'raw_samples', 'densities'):
            torch.testing.assert_close(getattr(r, attr), getattr(s, attr))
    if x.rounds[0].raw_samples is not None:
        torch.testing.assert_close(x.state.to_fock(5), y.state.to_fock(5))
    else:
        torch.testing.assert_close(x.state.logical_dm, y.state.logical_dm)


def test_no_intermediate_group_and_fixed_timing():
    runs = [
        GKPQECSimulator(protocol=p, num_rounds=2, period_s=0.4, storage_decay=0.2, data_eta=0.97).run()
        for p in ('memory', 'steane', 'knill')
    ]
    assert all(r.steps[-1].cutoff_s == pytest.approx(0.8) for r in runs)
    assert all(r.summary['completed'] == 1 for r in runs)
    validate_steps(runs[0].steps)
    first, second = runs[0].steps
    assert first.operation == second.operation == 'channel'
    assert first.dependencies == () and second.dependencies == (first.stage_id,)
    assert [s.cutoff_s for s in runs[0].steps] == [s.cutoff_s for s in runs[1].steps if s.operation == 'channel']
    mem = runs[0].trajectories[0]
    assert not mem.rounds and not mem.resources
    init = dqp.QumodeCircuit(1, 'vac', backend='bargmann')
    init.gkp(0, label='0', epsilon=0.54, env_cutoff=0.06)
    n = init().photon_number_mean_var()[0][0, 0]
    torch.testing.assert_close(mem.state.photon_number_mean_var()[0][0, 0], n * 0.97**2 * math.exp(-0.16))


def test_preparation_costs_waits_and_timeout():
    moments = (
        (Arrival(0.1, 2, photons=7), Arrival(0.5, 1, photons=3)),
        (Arrival(1.1, 4, photons=15), Arrival(0.2, 1, photons=3)),
    )
    sim = GKPQECSimulator(protocol='steane', num_rounds=2, arrivals=moments, storage_decay=0.1)
    run = sim.run()
    t = run.trajectories[0]
    assert t.failure == 'timeout' and len(t.rounds) == 1 and len(t.resources) == 4
    assert t.resources[0]['transmission'] == pytest.approx(math.exp(-0.09))
    assert t.resources[1]['transmission'] == pytest.approx(math.exp(-0.05))
    assert run.summary['attempts'] == 8 and run.summary['on_time'] == 0 and run.summary['retention'] is None
    assert sum(a['photons'] for a in t.resources) == run.summary['resource_photons'] == 28
    assert run.summary['timeouts'] == 1 and run.summary['photons_per_retained'] is None
    failed = GKPQECSimulator(protocol='knill', arrivals=((Arrival(success=False), Arrival()),)).run()
    assert not failed.trajectories[0].rounds and failed.trajectories[0].failure == 'preparation'


@pytest.mark.parametrize('mode', ['active', 'frame', 'output_only'])
def test_single_axis_and_fresh_input(mode):
    cfg = dict(protocol='steane', axes='p', feedback_mode=mode, num_rounds=2, evaluate=False)
    t = GKPQECSimulator(**cfg).run(outcomes=[(0.1,), (-0.2,)]).trajectories[0]
    assert t.state.nmode == 1 and len(t.rounds) == 2
    assert all(r.pauli_probs is None and len(r.receipts) == 1 for r in t.rounds)
    assert t.rounds[0].receipts[0].feedback_applied == (mode != 'output_only')
    if mode == 'frame':
        assert t.frame.continuous[1] == pytest.approx(0.2)
        assert t.rounds[1].syndrome.item() == pytest.approx(-0.3)
    if mode == 'output_only':
        assert t.frame.continuous == (0, 0) and not t.rounds[1].records[0].past_actions


def test_ideal_regularized_controlled_bell_and_units(monkeypatch):
    with pytest.raises(ValueError, match='epsilon_reg'):
        GKPQECSimulator(protocol='knill', state='ideal', data_eta=0.99)
    values = []
    for eps in (0.42, 0.3):
        sim = GKPQECSimulator(protocol='knill', state='ideal', epsilon_reg=eps, data_eta=0.99, bell_method='controlled')
        result = sim.run(outcomes=[(0.23, -0.16)])
        assert result.manifest['regularization'] == eps and result.manifest['path'] == 'bargmann.direct'
        values.append(result.trajectories[0].readout['overlap'])
    assert torch.isfinite(torch.stack(values)).all()
    monkeypatch.setattr(dqp, 'hbar', 2.0)
    with pytest.raises(ValueError, match='units'):
        sim.run()


def test_configuration_conflicts_before_preparation(monkeypatch):
    monkeypatch.setattr(dqp.QumodeCircuit, '__init__', lambda *a, **kw: pytest.fail('Unexpected preparation'))
    for config in (
        dict(rule='standard', pipeline=('calibrate',)),
        dict(feedback_mode='output_only', decoder_mode='apply'),
        dict(feedback_mode='output_only', pipeline=('execute',)),
        dict(num_rounds=0),
        dict(axes='p'),
        dict(damping=(0.8, 1.0)),
    ):
        with pytest.raises(ValueError):
            GKPQECSimulator(protocol='knill', **config).run()


def test_unavailable_branch_keeps_failure_and_prefix(monkeypatch):
    from deepquantum.photonic.qec import simulator

    original = simulator.condition_homodyne

    def condition(state, wire, value, angle, **kwargs):
        if angle:
            raise ValueError('unresolved')
        return original(state, wire, value, angle, **kwargs)

    monkeypatch.setattr(simulator, 'condition_homodyne', condition)
    r = GKPQECSimulator(protocol='steane').run(outcomes=[(0.2, 0.7)])
    t = r.trajectories[0]
    assert r.summary['failed'] == 1 and 'unresolved' in t.failure
    assert len(t.partial_receipts) == 1 and tuple(map(float, t.partial_samples)) == (0.2, 0.7)
    assert not t.rounds


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
def test_trajectory_herald_visibility_and_blind_fit(protocol):
    from dataclasses import replace

    from deepquantum.photonic.qec.heralding import CalibrationProbe, EventCalibration, Use
    from deepquantum.photonic.qec.resources import ResourceQuality, ResourceSpec, postselect_resource

    light = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
    light.gkp(0, label='+', epsilon=0.54, env_cutoff=0.06)
    light.bs([0, 1], inputs=[0.16, 0.0])
    light.d(1, 1.0, 0.0)
    light()
    spec = ResourceSpec('test-1', 'tap', 'test', 'data', '+', quality=ResourceQuality(7.0, 0.3, 0.4, 1.0, 0.95))
    data = postselect_resource(light, spec, (1,), (1,))
    fit_event = replace(data.event, spec=replace(spec, instance='train-1', batch='train'))
    train = CalibrationProbe(Use(fit_event, protocol, 0, 1.0, 1.0), (0.28, 0.36), (0.2, 0.2), (0.1, 0.15))
    fit = EventCalibration.fit([train], version='v1')
    sim = GKPQECSimulator(protocol=protocol, initial_logical='+', strategy='fukui', feedback_mode='active')
    row = [(0.24, -0.15)]
    compared = sim.run(data, outcomes=row, event_rules=fit).trajectories[0]
    r = compared.rounds[0]
    assert not r.gain_applied and r.model_id.startswith('v1/C')
    assert r.records[0].event == (1,) and r.records[0].resource_id == 'test-1'
    assert compared.readout['measurement'].weight == pytest.approx(1.0)
    # A late report may not enter the advice of the first decision.
    late = replace(data, event=replace(data.event, spec=replace(spec, pattern_at=2.0)))
    suppressed = sim.run(late, outcomes=row, event_rules=fit).trajectories[0]
    assert suppressed.rounds[0].records[0].event is None
    assert suppressed.diagnostics[0]['calibration'].reason == 'late_pattern'
    assert suppressed.diagnostics[0]['calibration'].level == 'B'
    assert suppressed.rounds[0].fallback and suppressed.rounds[0].fallback_reason == 'late_pattern'
    assert suppressed.rounds[0].records[0].model_id == suppressed.rounds[0].model_id
    assert suppressed.rounds[0].advice[0].candidate_displacement is None
    shifted = replace(data, event=replace(data.event, spec=replace(spec, ready=2.0, pattern_at=2.5)))
    timed = sim.run(shifted, outcomes=row, event_rules=fit).trajectories[0]
    assert timed.diagnostics[0]['begin'] == 2.0
    assert timed.resources[1]['release'] == timed.rounds[0].records[0].time_s == timed.diagnostics[0]['end'] == 3.0
    torch.testing.assert_close(r.densities, suppressed.rounds[0].densities)
    with pytest.raises(ValueError, match='batch'):
        sim.run(replace(data, event=fit_event), outcomes=row, event_rules=fit)
    if protocol == 'steane':
        changed = GKPQECSimulator(**sim.raw_config, decoder_mode='apply').run(data, outcomes=row, event_rules=fit)
        action = changed.trajectories[0].rounds[0]
        assert action.gain_applied and action.risk_basis == 'hypothetical_standard'
        assert r.advice[0].candidate_displacement == pytest.approx(-0.12)
        assert action.displacement[0] == pytest.approx(-0.12)
        assert r.displacement[0] == pytest.approx(-0.24)
        torch.testing.assert_close(r.branches[0].checkpoint.to_fock(4), action.branches[0].checkpoint.to_fock(4))


def test_knill_online_noise_does_not_disturb_offline_bell_output():
    from deepquantum.photonic.qec.simulator import DeviceNoise

    # Noise is applied only on D and A1 after the online splitter.
    run = GKPQECSimulator(
        protocol='knill', state='ideal', feedback_mode='output_only', noise=DeviceNoise(gate_variance=(0.01,) * 2)
    ).run()
    shot = run.trajectories[0]
    torch.testing.assert_close(shot.state.displacement, torch.zeros(2, dtype=torch.double))
    assert shot.rounds[0].syndrome.abs().sum() > 0


def test_conditional_fidelity_of_ensemble_and_missing_mass():
    run = GKPQECSimulator(protocol='steane', shots=3, seed=4321).run()
    measurements = [shot.readout['measurement'] for shot in run.trajectories]
    weights = torch.stack([m.retention for m in measurements])
    expected = sum(m.overlap for m in measurements) / weights.sum()
    assert run.summary['fidelity'].full.mean == pytest.approx(expected.item(), abs=1e-12)
    assert run.summary['code_retention'].full.mean == pytest.approx(weights.mean().item())
    assert run.summary['missing_z'].full.mean == pytest.approx(sum(m.missing[0] for m in measurements) / 3)


def test_scoring_failure_keeps_measurements_without_retry():
    run = GKPQECSimulator(protocol='steane', sigma_eff=(0.35, 0.0)).run(outcomes=[(0.2, 0.1)])
    t = run.trajectories[0]
    assert run.summary['measurement_failures'] == run.summary['failed'] == 1 and 'zero noise' in t.failure
    assert not t.rounds and len(t.partial_receipts) == 1
    assert tuple(map(float, t.partial_samples)) == (0.2, 0.1)
    assert t.readout is None and t.state is None


def test_ideal_scoring_failure_preserves_the_measured_prefix_and_stops_outer_decoding():
    sim = GKPQECSimulator(protocol='steane', state='ideal', sigma_eff=(0.35, 0.0), displacement=(0.2, 0.1))
    run = sim.run(outer_decoder=lambda rows, checks: pytest.fail('Incomplete observations'))
    shot = run.trajectories[0]
    assert run.summary['measurement_failures'] == 1 and 'zero noise' in shot.failure
    assert len(shot.partial_receipts) == 1 and not shot.outer_receipts
    assert tuple(map(float, shot.partial_samples)) == pytest.approx((0.2, 0.1))
    assert shot.readout is None and shot.state is None


def test_timeout_keeps_elapsed_data_channel():
    params = dict(storage_decay=0.2, data_eta=0.9, displacement=(0.3, 0.1), period_s=1.0)
    arrivals = ((Arrival(0.5), Arrival(1.2)),)
    failed = GKPQECSimulator(protocol='knill', arrivals=arrivals, **params).run().trajectories[0]
    memory = GKPQECSimulator(protocol='memory', **params).run().trajectories[0]
    assert failed.failure == 'timeout' and not failed.rounds
    torch.testing.assert_close(failed.state.to_fock(8), memory.state.to_fock(8))
    assert failed.diagnostics[-1]['output_mode'] == 0
    assert failed.resources[1]['release'] is None


@pytest.mark.parametrize('config', [dict(seed=2**63 - 1, shots=2), dict(shots=2**32 + 1), dict(sigma_eff=True)])
def test_invalid_random_stream_or_width_rejected_at_configuration(config):
    with pytest.raises(ValueError):
        GKPQECSimulator(protocol='steane', **config)


def test_zero_displacement_still_has_unit_response():
    shift = torch.tensor(0.0, dtype=torch.double, requires_grad=True)
    sim = GKPQECSimulator(protocol='memory', displacement=(shift, 0.0), evaluate=False)
    out = sim.run().trajectories[0].state
    assert torch.autograd.grad(out.quadrature_mean(0).sum(), shift)[0] == pytest.approx(1.0)
