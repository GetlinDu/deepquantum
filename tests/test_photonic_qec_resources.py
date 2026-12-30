"""Preparation, heralding and selection of finite GKP resources with displaced photon taps."""

import math
from dataclasses import replace

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec.heralding import CalibrationProbe, EventCalibration, Use
from deepquantum.photonic.qec.readout import GKPCode, logical_readout
from deepquantum.photonic.qec.records import VisibleRecord, decode_record
from deepquantum.photonic.qec.resources import (
    PreparedResource,
    ResourceEvent,
    ResourceQuality,
    ResourceSpec,
    pair_resources,
    postselect_resource,
    select_resources,
)
from deepquantum.photonic.qec.simulator import condition_gkp

# A small unpruned fixture. Detector readout is displaced before counting,
# so even one count need not produce an orthogonal, odd-parity state.
EPS = 0.48
CUTOFF = 0.13
QUALITY = ResourceQuality(8, 0.32, 0.37, 1.2, 0.97)


def _tap(role='plus'):
    source = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
    if role == 'qunaught':
        source.qunaught(0, epsilon=EPS, env_cutoff=CUTOFF)
    else:
        source.gkp(0, label='+' if role == 'plus' else '0', epsilon=EPS, env_cutoff=CUTOFF)
    source.bs([0, 1], inputs=torch.tensor([0.14, 0.0], dtype=torch.double))
    source.d(1, torch.tensor(1.0, dtype=torch.double), 0.0)
    source()
    return source


def _spec(role, key, batch):
    label = {'plus': '+', 'zero': '0', 'qunaught': 'qunaught'}[role]
    return ResourceSpec(key, 'tap-' + role, batch, role, label, quality=QUALITY, photons=2)


def _resource(role, count, key, batch='test'):
    return postselect_resource(_tap(role), _spec(role, key, batch), (1,), (count,))


@pytest.mark.parametrize('detector', ['threshold', 'pnrd'])
def test_t03_branch_normalization_and_unconditional_reduction(detector):
    source = _tap()
    spec = _spec('plus', 'tap', 'test')
    first = source.state
    # Independent, converged native Fock partial trace of the preparation.
    ket = first.to_fock(38)[0]
    assert abs(ket[:32, :32].abs().square().sum() - 1) < 1e-9
    reduced = ket @ ket.mH
    marginal = 0
    for n in range(2 if detector == 'threshold' else 15):
        normalized = postselect_resource(source, spec, (1,), (n,), detector=detector)
        weighted = postselect_resource(source, spec, (1,), (n,), detector=detector, normalize=False)
        assert source.state is first and normalized.event.kept == (0,) and normalized.event.measured == (1,)
        assert normalized.state.den_mat == (detector == 'threshold')
        if detector == 'pnrd' and n:
            assert normalized.state.polyexp.naux > 0
        torch.testing.assert_close(normalized.probability, weighted.probability)
        torch.testing.assert_close(normalized.state.to_fock(8), weighted.ready_state(0).to_fock(8))
        torch.testing.assert_close(weighted.weight, weighted.state.norm())
        marginal = marginal + normalized.probability * normalized.state.to_dm().to_fock(8)[0]
        if detector == 'pnrd':
            torch.testing.assert_close(weighted.weight[0], ket[:, n].abs().square().sum(), atol=1e-10, rtol=0)
    torch.testing.assert_close(marginal, reduced[:8, :8], atol=1e-8, rtol=0)


def test_t03_unresolved_zero_and_rare_heralds():
    vac = dqp.QumodeCircuit(2, 'vac', backend='bargmann').double()
    vac()
    spec = _spec('plus', 'vac', 'test')
    with pytest.raises(ValueError, match='zero-weight'):
        postselect_resource(vac, spec, (1,), (1,), normalize=False)
    vac.d(1, 7.0, 0.0)
    vac.double()()
    rare = postselect_resource(vac, spec, (1,), (0,), normalize=False)
    assert rare.weight.log().item() == pytest.approx(-49.0, abs=1e-8)
    assert rare.ready_state(0).norm().item() == pytest.approx(1)
    with pytest.raises(ValueError, match='normalization'):
        replace(rare, normalized=True)
    with pytest.raises(ValueError, match='exceeds'):
        replace(rare, input_weight=rare.weight / 2)
    bred = replace(rare, event=replace(rare.event, detector='breeding'), input_weight=rare.weight * 4)
    assert bred.probability.item() == pytest.approx(0.25)
    assert bred.ready_state(0).norm().item() == pytest.approx(1)


def test_t03_conditional_probability_bounds():
    r = _resource('plus', 0, 'q')
    with pytest.raises(ValueError, match='probability'):
        replace(r, weight=r.weight.new_tensor(1e-200), input_weight=r.weight.new_tensor(1e200))
    # Tiny roundoff in equivalent norms must not make a valid event unusable by the decoder.
    rounded = replace(r, weight=r.input_weight * (1 + 2 * torch.finfo(r.weight.dtype).eps))
    assert rounded.probability.item() == 1


def test_pairing_independent_source_precisions():
    q = _resource('plus', 0, 'q')
    source = _tap('zero').float()
    source()
    p = postselect_resource(source, _spec('zero', 'p', 'test'), (1,), (1,))
    assert p.state.mat_a.dtype == torch.complex64 and q.state.mat_a.dtype == torch.complex128
    pair = pair_resources((q, p), 'steane', now=0)
    expected = torch.einsum('bi,bj->bij', q.state.to_fock(8), p.state.to_fock(8).to(torch.cdouble))
    torch.testing.assert_close(pair.to_fock(8), expected, atol=2e-6, rtol=0)
    assert p.state.mat_a.dtype == torch.complex64


def test_preparation_coordinate_calibration_retains_zero_control_gradients():
    r = _resource('plus', 1, 'q')

    def means(q, p, phase):
        spec = replace(r.event.spec, offset=(q, p), phase=phase)
        aligned = replace(r, event=replace(r.event, spec=spec)).ready_state(0)
        return torch.stack([aligned.quadrature_mean(phi=angle) for angle in (0, math.pi / 2)])

    controls = tuple(torch.zeros((), dtype=torch.double, requires_grad=True) for _ in range(3))
    assert torch.autograd.gradcheck(means, controls, check_forward_ad=True)


def test_opt04_rejects_changed_units(monkeypatch):
    resources = [_resource('plus', 0, 'q'), _resource('zero', 0, 'p')]
    monkeypatch.setattr(dqp, 'hbar', 2 * dqp.hbar)
    with pytest.raises(ValueError, match='units'):
        select_resources(resources, 'steane', policy='quality', now=1, decay=0.2)


def test_pairing_and_known_offsets_cannot_be_applied_twice():
    plus = _resource('plus', 0, 'q')
    zero = _resource('zero', 0, 'p')
    with pytest.raises(MemoryError, match='auxiliary pairing'):
        pair_resources((plus, zero), 'steane', now=0, max_bytes=1)
    with pytest.raises(ValueError, match='auxiliary'):
        pair_resources((zero, plus), 'steane', now=0)
    with pytest.raises(ValueError, match='spacing'):
        replace(plus.event.spec, spacing=1.1)
    with pytest.raises(ValueError, match='role'):
        replace(plus.event.spec, label='0')
    offset = plus.event.spec.spacing / 2
    shifted = dqp.DisplacementMomentum(torch.tensor(offset, dtype=torch.double))(plus.state)
    shifted = replace(plus, state=shifted, event=replace(plus.event, spec=replace(plus.event.spec, offset=(0, offset))))
    torch.testing.assert_close(shifted.ready_state(0).to_fock(12), plus.state.to_fock(12))
    controlled = pair_resources((plus, zero), 'knill', method='controlled', now=0)
    bell = ResourceSpec('bell', 'breeding', 'test', 'bell', 'bell')
    event = ResourceEvent(bell, 'breeding', (1, 3), (2, 0), (0, 0))
    ready = PreparedResource(controlled, event, plus.weight * zero.weight, plus.input_weight * zero.input_weight, True)
    assert pair_resources((ready,), 'knill', method='bell', now=0) is controlled
    with pytest.raises(ValueError, match='auxiliary'):
        pair_resources((ready,), 'knill', now=0)
    with pytest.raises(ValueError, match='not ready'):
        ready.ready_state(-1)


def _fit(protocol):
    role = 'plus' if protocol == 'steane' else 'qunaught'
    probes = []
    # Controlled independent injected-shift calibration. This verifies the
    # candidate-action interface, not a claim of statistical improvement.
    for n, shift, gain in [(0, 0.45, 0.5), (1, 0.35, 1.0)]:
        for sign in (-1, 1):
            resource = _resource(role, n, f'train{n}/{sign}', batch='training')
            use = Use(resource.event, protocol, 1, 0, 1)
            x = sign * shift
            probes.append(CalibrationProbe(use, (x, x), (x, x), (gain * x, x)))
    return EventCalibration.fit(probes, version='tap-v1')


def _uses(protocol, resources):
    return [Use(r.event, protocol, 1, 0, 1) for r in resources]


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
def test_t24a_fixed_pairing_and_both_arms(protocol):
    role = 'plus' if protocol == 'steane' else 'qunaught'
    source = _tap(role)
    target = source.sources['0'].to_fock(42)
    assert abs(target[0, :36].abs().square().sum() - 1) < 1e-9
    cohort = [postselect_resource(source, _spec(role, f'test{n}', 'test'), (1,), (n,)) for n in (0, 1)]
    partner = _resource('zero' if protocol == 'steane' else 'qunaught', 0, 'partner')
    actual = _uses(protocol, cohort)
    model = _fit(protocol)
    comparisons = {g: model.compare(actual, g, seed=43) for g in 'ABCD'}
    assert comparisons['D'].permutation_fraction == 1
    assert comparisons['C'].coverage['C'] == 1
    assert model.compare(actual[:1], 'D').permutation_fraction is None
    # Wrong arm cannot consume the first arm's frozen calibration.
    with pytest.raises(ValueError, match='baseline'):
        model.compare([replace(actual[0], wire=2)], 'C')
    a = actual[0].event.spec.spacing
    data = GKPCode(EPS, CUTOFF).encode('0')
    for i, res in enumerate(cohort):
        assert abs((target.conj() * res.state.to_fock(42)).sum()) ** 2 > 0.95
        assert res.probability.item() > 0
        pair = pair_resources((res, partner), protocol, now=0)
        joint = data.tensor_product(pair)
        readings = (a / 4, -a / 7)
        result = {}
        for g, cohort_info in comparisons.items():
            choice = cohort_info.decisions[i]
            assert choice.resource_id == res.event.spec.instance
            assert choice.pattern == {'A': None, 'B': None, 'C': (i,), 'D': (1 - i,)}[g]
            kwargs = choice.options(res.probability.item())
            state, rec = condition_gkp(joint, readings, **kwargs)
            replay = decode_record(choice.visible(rec.records[0]), strategy='fukui')
            torch.testing.assert_close(replay.p_error, rec.p_error[0])
            result[g] = rec
            if g == 'A':
                base = state.to_fock(8)
                continue
            torch.testing.assert_close(state.to_fock(8), base)
            torch.testing.assert_close(rec.displacement, result['A'].displacement)
            torch.testing.assert_close(rec.frame_delta, result['A'].frame_delta)
        assert not torch.allclose(result['C'].llr, result['D'].llr)
        hard, rec = condition_gkp(joint, readings, protocol=protocol, strategy='hard', sigma_eff=0.35)
        torch.testing.assert_close(hard.to_fock(8), base)
        assert not torch.allclose(rec.p_error, result['C'].p_error)
        if protocol == 'steane':
            assert (result['C'].displacement[0] + a / 4).abs() < 1e-9
            action = comparisons['C'].decisions[i]
            _, done = condition_gkp(joint, readings, **action.options(res.probability.item(), apply=True))
            assert done.displacement[0].item() == pytest.approx((-a / 8, -a / 4)[i])
            assert len({r.decision_id for r in done.receipts}) == 2
            torch.testing.assert_close(
                done.branches[0].checkpoint.to_fock(5), result['C'].branches[0].checkpoint.to_fock(5)
            )
            assert action.candidate_mse[0] <= action.standard_mse[0]


def test_t24a_test_split_fallback_timing_and_coverage():
    model = _fit('steane')
    event = _resource('plus', 0, 'test0').event

    def row(i, pattern, **kwargs):
        spec = replace(event.spec, instance=f'test{i}', **kwargs)
        return Use(replace(event, spec=spec, pattern=pattern), 'steane', 1, 0, 1)

    rows = [row(0, (0,)), row(1, None), row(2, (2,)), row(3, (1,), pattern_at=2), row(4, (0,), quality=None)]
    comp = model.compare(rows, 'C')
    assert comp.coverage == {'A': 0.2, 'B': 0.6, 'C': 0.2}
    assert [a.reason for a in comp.decisions] == [
        None,
        'missing_pattern',
        'unseen_pattern',
        'late_pattern',
        'missing_quality',
    ]
    assert model.compare([row(3, (0,), pattern_at=2)], 'C').decisions[0] == comp.decisions[3]
    assert model.compare([replace(rows[3], cutoff=2)], 'C').decisions[0].pattern == (1,)
    with pytest.raises(ValueError, match='batch'):
        model.compare([row(2, (1,), batch='training')], 'C')
    with pytest.raises(ValueError, match='instance'):
        model.compare([Use(replace(event, spec=replace(event.spec, instance='train0/1')), 'steane', 1, 0, 1)], 'C')
    with pytest.raises(ValueError, match='clock'):
        comp.decisions[0].visible(VisibleRecord('steane', 'q', 0.2, time_s=0.8))
    assert model.compare([rows[0], row(2, (1,), batch='another')], 'D').permutation_fraction is None


def test_t24a_wait_matches_translated_clocks_without_merging_adjacent_calibrations():
    def use(ready, wait, batch='test', key='q', pattern_at=0):
        spec = replace(_spec('plus', key, batch), ready=ready, pattern_at=pattern_at)
        event = ResourceEvent(spec, 'pnrd', (1,), (0,), (0,))
        return Use(event, 'steane', 1, ready + wait, ready + wait)

    first = CalibrationProbe(use(0, 0.2, 'train'), (0.3, 0.3), (0.2, 0.2), (0.1, 0.1))
    model = EventCalibration.fit([first], version='clock')
    for ready in (0.0, 0.1, 1.0):
        row = use(ready, 0.2, key='held')
        decision = model.compare([row], 'C').decisions[0]
        assert decision.level == 'C' and decision.rule.gain == (0.5, 0.5)
        assert decision.cutoff == row.cutoff
    other = use(0.1, 0.21, key='held')
    assert model.compare([other], 'C').decisions[0].reason == 'unseen_quality_or_wait'
    late = use(0.1, 0.2, key='held', pattern_at=math.nextafter(0.1 + 0.2, math.inf))
    assert model.compare([late], 'C').decisions[0].reason == 'late_pattern'

    adjacent = math.nextafter(0.2, math.inf)
    second = replace(first, use=use(0, adjacent, 'train', 'other'), target=(0.2, 0.2))
    model = EventCalibration.fit([first, second], version='adjacent')
    for wait, gain in ((0.2, 0.5), (adjacent, 1.0)):
        assert model.compare([use(0, wait, key='held')], 'C').decisions[0].rule.gain == (gain, gain)
    # Both calibrated waits round to the same shifted timestamp. Neither is identifiable.
    assert model.compare([use(0.1, 0.2, key='held')], 'C').decisions[0].level == 'A'


def test_t24a_unseen_reports_stay_in_fallback_during_permutation():
    model = _fit('steane')
    cohort = _uses('steane', [_resource('plus', n, f'q{n}') for n in (0, 1, 2)])
    result = model.compare(cohort, 'D', seed=43)
    assert result.eligible == result.exchanged == 2
    assert [r.pattern for r in result.decisions] == [(1,), (0,), None]
    assert result.decisions[2].reason == 'unseen_pattern'
    assert model.compare(cohort[1:], 'D').permutation_fraction is None


def test_t24a_replay_replaces_all_event_dependent_fields():
    model = _fit('steane')
    cohort = _uses('steane', [_resource('plus', n, f'q{n}') for n in (0, 1)])
    row = VisibleRecord(
        'steane',
        'q',
        0.2,
        spacing=cohort[0].event.spec.spacing,
        time_s=1,
        resource_id='q0',
        event=(0,),
        candidate_gain=0.5,
    )
    for g, gain in zip('ABCD', (None, None, 0.5, 1.0), strict=True):
        advice = model.compare(cohort, g).decisions[0]
        visible = advice.visible(row)
        assert visible.candidate_gain == gain
        assert visible.model_id == advice.rule.model_id and visible.event == advice.pattern
    with pytest.raises(ValueError, match='resource'):
        advice.visible(replace(row, resource_id=None))
    with pytest.raises(ValueError, match='spacing'):
        advice.visible(replace(row, spacing=2 * row.spacing))


def test_t24a_round_preserves_baseline_and_fallback_models():
    resource = _resource('plus', 0, 'q')
    model = _fit('steane')
    use = _uses('steane', [resource])[0]
    late = replace(use, event=replace(use.event, spec=replace(use.event.spec, pattern_at=2)))
    pair = pair_resources((resource, _resource('zero', 0, 'p')), 'steane', now=0)
    joint = GKPCode(EPS, CUTOFF).encode('0').tensor_product(pair)
    for group in 'ABC':
        advice = model.compare([late], group).decisions[0]
        _, rec = condition_gkp(joint, (0.28, -0.14), **advice.options(resource.probability.item(), apply=True))
        assert rec.model_id == advice.rule.model_id
        assert rec.fallback == (group == 'C') and rec.fallback_reason == advice.reason
        assert not rec.gain_applied and all(r.candidate_gain is None and r.event is None for r in rec.records)
        assert all(r.model_id == rec.model_id for r in rec.records)


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
def test_t24a_calibration_checks_permuted_joint_input_wires(protocol):
    roles = ('plus', 'zero') if protocol == 'steane' else ('qunaught', 'qunaught')
    resource, partner = (_resource(role, 0, key) for role, key in zip(roles, ('a', 'b'), strict=True))
    use = _uses(protocol, [resource])
    advice = _fit(protocol).compare(use, 'C').decisions[0]
    pair = pair_resources((resource, partner), protocol, now=0)
    joint = GKPCode(EPS, CUTOFF).encode('0').tensor_product(pair)
    options = advice.options(resource.probability.item())
    # A noncanonical layout cannot turn the first auxiliary's calibration into a data calibration.
    with pytest.raises(ValueError, match='role'):
        condition_gkp(joint.reorder([1, 0, 2]), (0.2, -0.1), wires=(1, 0, 2), **options)


def test_knill_two_detector_herald_and_arm_order():
    def prepare(batch, pattern):
        source = dqp.QumodeCircuit(4, 'vac', backend='bargmann')
        for w in (0, 2):
            source.qunaught(w, epsilon=EPS, env_cutoff=CUTOFF)
            source.bs([w, w + 1], inputs=torch.tensor([0.14, 0.0], dtype=torch.double))
            source.d(w + 1, torch.tensor(1.0, dtype=torch.double), 0.0)
        source.bs([0, 2], inputs=torch.tensor([math.pi / 4, 0.0], dtype=torch.double))
        source()
        spec = ResourceSpec(f'{batch}/{pattern}', 'paired-tap', batch, 'bell', 'bell', quality=QUALITY)
        return postselect_resource(source, spec, (1, 3), pattern)

    probes = []
    for pattern in ((0, 1), (1, 0)):
        r = prepare('train', pattern)
        shift = (0.31, 0.43) if pattern[0] else (0.43, 0.31)
        probes.append(CalibrationProbe(Use(r.event, 'knill', 1, 0, 0), shift, shift, shift))
    model = EventCalibration.fit(probes, version='both-arms')
    pair = prepare('held-out', (1, 0))
    assert pair.event.kept == (0, 2)
    joint = pair_resources((pair,), 'knill', method='bell', now=0)
    # Conditioning the tapped ports commutes with entangling the two retained arms.
    others = (_resource('qunaught', 1, 'first'), _resource('qunaught', 0, 'second'))
    ref = pair_resources(others, 'knill', now=0)
    torch.testing.assert_close(joint.to_fock(6), ref.to_fock(6), atol=1e-10, rtol=0)
    torch.testing.assert_close(pair.probability, others[0].probability * others[1].probability)
    use = Use(pair.event, 'knill', 1, 0, 0)
    choice = model.compare([use], 'C').decisions[0]
    assert choice.rule.sigma_eff == pytest.approx((0.31, 0.43))
    reversed_event = replace(pair.event, measured=(3, 1), pattern=(0, 1))
    assert model.compare([replace(use, event=reversed_event)], 'C').decisions[0].level == 'A'
    state, record = condition_gkp(
        GKPCode(EPS, CUTOFF).encode('0').tensor_product(joint), (0.31, -0.27), **choice.options(pair.probability.item())
    )
    assert state.norm().item() == pytest.approx(1)
    assert all(r.event == (1, 0) for r in record.records)


def test_t24a_feedback_forks_continue_from_separate_normalized_states():
    model = _fit('steane')
    tapped = _resource('plus', 0, 'q-test')
    alternate = _resource('plus', 1, 'q-other')
    partner = _resource('zero', 0, 'p-test')
    uses = _uses('steane', [tapped, alternate])
    code = GKPCode(EPS, CUTOFF)
    initial = code.encode('0').tensor_product(pair_resources((tapped, partner), 'steane', now=0))
    fresh = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
    fresh.gkp(0, label='+', epsilon=EPS, env_cutoff=CUTOFF)
    fresh.gkp(1, label='0', epsilon=EPS, env_cutoff=CUTOFF)
    new_pair = fresh()
    trajectories = {}
    for group in 'ABCD':
        rule = model.compare(uses, group, seed=43).decisions[0]
        kwargs = rule.options(tapped.probability.item(), apply=True)
        # Share random numbers, never outcomes. After committing q, sample p
        # on this branch, then draw both next observations from its survivor.
        generator = torch.Generator().manual_seed(17)
        ledger = {}
        state, first = condition_gkp(initial, (0.41, None), **kwargs, generator=generator, ledger=ledger)
        final, second = condition_gkp(
            state.tensor_product(new_pair),
            None,
            protocol='steane',
            strategy='fukui',
            sigma_eff=0.35,
            round_id=2,
            decision_id=3,
            # This deterministic regression seed puts the two q values on
            # opposite sides of a cell boundary. It is not a performance sample.
            generator=torch.Generator().manual_seed(1011),
            frame=first.frame,
            ledger=ledger,
            times=(2, 3),
            past_actions=tuple(r.actual_action for r in first.receipts),
        )
        assert len(ledger) == 4 and sum(r.cost for r in ledger.values()) == 4
        assert all(d['sampled'] for d in second.diagnostics)
        assert first.output_wire == second.output_wire == 0
        out = logical_readout(
            final, code, continuous=second.frame.continuous, pauli=second.frame.pauli, cells=6, order=20
        )
        assert out.missing.abs().max() < 1e-7
        assert out.weight.item() == pytest.approx(1) and 0 < out.retention <= 1 and 0 < out.fidelity <= 1
        trajectories[group] = (second.raw_samples, out.overlap)
    for g in 'BD':
        torch.testing.assert_close(trajectories[g], trajectories['A'])
    assert not torch.allclose(trajectories['C'][0], trajectories['B'][0])
    assert not torch.allclose(trajectories['C'][1], trajectories['B'][1])


def test_t24a_frozen_controller_from_independent_measured_probes():
    code = GKPCode(EPS, CUTOFF)
    probes = []
    for n in (0, 1):
        for i in range(4):
            r = _resource('plus', n, f'fit{n}/{i}', batch='training')
            p = _resource('zero', 0, f'p{n}/{i}', batch='training')
            x, y = (-1) ** i * (0.17 + 0.05 * i), (-1) ** i * 0.08
            data = dqp.DisplacementPosition(torch.tensor(x, dtype=torch.double))(code.encode('0'))
            data = dqp.DisplacementMomentum(torch.tensor(y, dtype=torch.double))(data)
            joint = data.tensor_product(pair_resources((r, p), 'steane', now=0))
            generator = torch.Generator().manual_seed(2420 + n * 4 + i)
            _, rec = condition_gkp(joint, None, protocol='steane', sigma_eff=0.35, generator=generator)
            probes.append(
                CalibrationProbe(Use(r.event, 'steane', 1, 0, 1), (x, y), tuple(rec.syndrome.tolist()), (x, y))
            )
    model = EventCalibration.fit(probes, version='measured-gain-v1')
    test = [_resource('plus', i, f'held-out/{i}') for i in (0, 1)]
    options = model.compare(_uses('steane', test), 'C').decisions
    assert options[0].rule.gain != options[1].rule.gain
    for n, advice in enumerate(options):
        # Independently check the scalar least-squares projection.
        group = probes[n * 4 : n * 4 + 4]
        r = torch.tensor([p.residual for p in group], dtype=torch.double)
        y = torch.tensor([p.target for p in group], dtype=torch.double)
        optimum = ((r * y).sum(0) / r.square().sum(0)).clamp(0, 1)
        assert advice.rule.gain == pytest.approx(optimum.tolist())
        assert advice.candidate_mse == pytest.approx((r * optimum - y).square().mean(0).tolist())


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
def test_opt04_real_resource_pairing_with_storage_loss(protocol):
    roles = ('plus', 'zero') if protocol == 'steane' else ('qunaught', 'qunaught')
    pool = []
    code = GKPCode(EPS, CUTOFF)
    for i, role in enumerate(roles):
        for count in (0, 1):
            r = _resource(role, count, f'arm{i}/{count}')
            quality = QUALITY if count else ResourceQuality(9, 0.49, 0.52, 1.5, 0.89)
            spec = replace(r.event.spec, quality=quality, ready=count, attempts=2, photons=1.6)
            pool.append(replace(r, event=replace(r.event, spec=spec)))
    for budget in ({'max_attempts': 4}, {'max_photons': 3.2}):
        scores = {}
        for policy in ('random', 'db', 'quality'):
            sel = select_resources(pool, protocol, policy=policy, now=2, decay=0.03, seed=9, **budget)
            assert sel.photons == 3.2 and sel.attempts == 4
            if policy != 'random':
                target = int(policy == 'quality')
                assert all(r.event.pattern == (target,) for r in sel.resources)
                assert sel.transmission == pytest.approx((math.exp(-0.03 * (2 - target)),) * 2)
            pair = pair_resources(sel.resources, protocol, now=2, decay=0.03)
            assert pair.den_mat
            final, rec = condition_gkp(
                code.encode('0').tensor_product(pair),
                None,
                protocol=protocol,
                sigma_eff=0.35,
                generator=torch.Generator().manual_seed(13),
            )
            readout = logical_readout(final, code, cells=6, order=20)
            scores[policy] = readout.overlap
            assert len(rec.receipts) == (2 if protocol == 'steane' else 1)
        assert not torch.allclose(scores['db'], scores['quality'])
    with pytest.raises(ValueError, match='feasible'):
        select_resources(pool, protocol, policy='random', now=2, decay=0.03, max_attempts=3)
