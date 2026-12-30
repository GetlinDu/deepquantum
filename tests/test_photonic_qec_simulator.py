"""Fixed-readout GKP trajectories and state-free confidence tests."""

import math
from dataclasses import replace

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec.scores import gkp_confidence
from deepquantum.photonic.qec.simulator import EventRule, Herald, condition_gkp


def _resources(protocol):
    cir = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
    if protocol == 'steane':
        cir.gkp(0, label='+', epsilon=0.54, env_cutoff=0.06)
        cir.gkp(1, label='0', epsilon=0.54, env_cutoff=0.06)
    else:
        cir.gkp_bell([0, 1], epsilon=0.54, env_cutoff=0.06)
    return cir()


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
@pytest.mark.parametrize('hbar,kappa', [(1.0, 2**-0.5), (2.0, 0.45)])
def test_vacuum_reference_and_spectator(monkeypatch, protocol, hbar, kappa):
    monkeypatch.setattr(dqp, 'hbar', hbar)
    monkeypatch.setattr(dqp, 'kappa', kappa)
    # Wire 1 is a single-photon spectator. The survivor (wire 2) moves to index 1.
    state = dqp.BargmannState([0, 1, 0, 0]).double()
    u, v = 0.21, -0.16
    var = hbar / (4 * kappa**2)
    if protocol == 'steane':
        wires, expected_means, variances = (2, 0, 3), (-u / 2, -v / 3), (2 * var, 3 * var)
    else:
        wires, expected_means, variances = (3, 0, 2), (0.0, 0.0), (var, var)
    out, rec = condition_gkp(state, (u, v), protocol=protocol, wires=wires, sigma_eff=0.35)
    assert rec.output_wire == 1 and out.nmode == 2
    for i, (x, variance) in enumerate(zip((u, v), variances, strict=True)):
        expected = math.exp(-(x**2) / (2 * variance)) / math.sqrt(2 * math.pi * variance)
        assert rec.densities[i].item() == pytest.approx(expected, abs=1e-11)
        assert out.quadrature_mean(1, phi=i * math.pi / 2).item() == pytest.approx(expected_means[i], abs=1e-10)
    assert out.photon_number_mean_var()[0][0, 0].item() == pytest.approx(1.0)
    assert out.norm().item() == pytest.approx(1.0)


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
def test_grid_round_can_continue_and_score_without_repreparing(protocol):
    data = dqp.GKPStateBargmann(math.pi / 2, -math.pi / 2, epsilon=0.47, env_cutoff=0.02)
    pair = _resources(protocol)
    joint = data.tensor_product(pair)
    args = dict(samples=(0.28, -0.42), protocol=protocol, sigma_eff=0.35)
    out, hard = condition_gkp(joint, **args)
    soft_out, soft = condition_gkp(joint, strategy='fukui', **args)
    assert hard.p_error[0] == hard.p_error[1]
    assert not torch.equal(hard.p_error, soft.p_error)
    torch.testing.assert_close(hard.densities, soft.densities)
    torch.testing.assert_close(hard.displacement, soft.displacement)
    torch.testing.assert_close(out.to_fock(6), soft_out.to_fock(6))
    assert out.norm().item() == pytest.approx(1.0)
    # Continue from the actual output, without re-executing the first circuit.
    second, rec = condition_gkp(out.tensor_product(pair), **args)
    assert not torch.allclose(rec.densities, hard.densities, rtol=1e-8, atol=1e-11)
    assert second.norm().item() == pytest.approx(1.0)
    assert data.nmode == 1 and joint.nmode == 3


@pytest.mark.parametrize('bits', [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_knill_frame_or_physical_shift(bits):
    a = math.sqrt(math.pi * dqp.hbar / 2) / dqp.kappa
    state = dqp.BargmannState('vac', nmode=3).double()
    raw = torch.tensor(bits, dtype=torch.double) * (a / math.sqrt(2))
    for mode in ('frame', 'active'):
        out, rec = condition_gkp(state, raw, protocol='knill', recovery=mode, sigma_eff=0.3)
        expected = torch.tensor(bits) if mode == 'frame' else torch.zeros(2, dtype=torch.long)
        torch.testing.assert_close(rec.frame_delta, expected)
        torch.testing.assert_close(rec.scaled_samples, raw * math.sqrt(2))
        for axis, bit in enumerate(bits):
            shift = a * bit if mode == 'active' else 0.0
            assert out.quadrature_mean(0, phi=axis * math.pi / 2).item() == pytest.approx(shift, abs=1e-10)


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
@pytest.mark.parametrize('detector', ['pnrd', 'threshold'])
def test_heralded_input_and_visible_group_calibration(protocol, detector):
    # Tap a grid source. A PNR outcome retains derivative axes, a click is a mixture.
    cir = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
    cir.gkp(0, label='+', epsilon=0.4, env_cutoff=0.01)
    cir.bs([0, 1], inputs=[0.31, 0.0])
    cir()
    pattern = (2,) if detector == 'pnrd' else (1,)
    data, prob = cir.post_select([1], list(pattern), detector=detector)
    herald = Herald(detector, 0, pattern, prob.item())
    joint = data.tensor_product(_resources(protocol))
    args = dict(protocol=protocol, strategy='fukui', sigma_eff=0.35, samples=(0.27, -0.2))
    rule = EventRule('group-a', (0.26, 0.48), (0.65, 0.9))
    table = {(protocol, detector, 0, pattern): rule}
    base, raw = condition_gkp(joint, **args)
    out, rec = condition_gkp(joint, herald=herald, event_rules=table, **args)
    assert out.den_mat == (detector == 'threshold')
    if detector == 'pnrd':
        assert out.polyexp.naux > 0
    assert rec.herald == herald and rec.model_id == 'group-a' and not rec.fallback
    assert rec.p_error[0] < raw.p_error[0] and rec.p_error[1] > raw.p_error[1]
    torch.testing.assert_close(base.to_fock(4), out.to_fock(4))
    torch.testing.assert_close(rec.densities, raw.densities)
    _, other = condition_gkp(joint, herald=replace(herald, probability=0.75), event_rules=table, **args)
    torch.testing.assert_close(rec.p_error, other.p_error)
    _, unknown = condition_gkp(joint, herald=replace(herald, source='other'), event_rules=table, **args)
    assert unknown.fallback and unknown.model_id is None
    torch.testing.assert_close(unknown.p_error, raw.p_error)
    if protocol == 'steane':
        changed, applied = condition_gkp(joint, herald=herald, event_rules=table, apply_gain=True, **args)
        assert applied.gain_applied
        torch.testing.assert_close(applied.displacement, rec.displacement * rec.displacement.new_tensor(rule.gain))
        assert not torch.allclose(changed.to_fock(4), out.to_fock(4))
        assert changed.norm().item() == pytest.approx(1.0)


def test_independent_gaussian_scores():
    a = math.sqrt(math.pi)
    r = torch.tensor([0.0, a / 4, -a / 2], dtype=torch.double)
    hard, llr = gkp_confidence(r, a, 0.35, strategy='hard')
    torch.testing.assert_close(hard, torch.full_like(r, 0.01133891109))
    torch.testing.assert_close(llr, torch.full_like(r, 4.46811132))
    soft, llr = gkp_confidence(r, a, 0.35, strategy='fukui')
    assert soft[1].item() == pytest.approx(0.00164001115, abs=1e-10)
    assert llr[1].item() == pytest.approx(6.41141088, abs=1e-8)
    assert soft[2].item() == 0.5 and llr[2].item() == 0
    for strategy in ('hard', 'fukui'):
        assert gkp_confidence(r[:1], a, 0.0, strategy=strategy)[0].item() == 0
        assert gkp_confidence(r[:1], a, 8 * a, strategy=strategy)[0].item() == 0.5
        with pytest.raises(ValueError, match='zero noise'):
            gkp_confidence(r, a, 0.0, strategy=strategy)


def test_two_events_from_one_source_change_feedback_only_on_request():
    source = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
    source.gkp(0, label='+', epsilon=0.4, env_cutoff=0.01)
    source.bs([0, 1], inputs=[0.31, 0.0])
    source()
    pair = _resources('steane')
    table = {
        ('steane', 'tap', 0, (0,)): EventRule('group-0', (0.31, 0.32), (0.7, 0.8)),
        ('steane', 'tap', 0, (2,)): EventRule('group-2', (0.36, 0.39), (0.9, 0.6)),
    }
    for n, gain in [(0, 0.7), (2, 0.9)]:
        state, prob = source.post_select([1], [n], detector='pnrd')
        joint = state.tensor_product(pair)
        event = Herald('tap', 0, (n,), prob.item())
        args = dict(protocol='steane', sigma_eff=0.35, herald=event, event_rules=table)
        _, base = condition_gkp(joint, (0.1, 0.3), **args)
        assert base.model_id is None and base.displacement[0].item() == pytest.approx(-0.1)
        for future_p in (0.3, -0.41):
            _, rec = condition_gkp(joint, (0.1, future_p), **args, strategy='fukui', apply_gain=True)
            assert rec.model_id == f'group-{n}'
            assert rec.displacement[0].item() == pytest.approx(-0.1 * gain)
            torch.testing.assert_close(base.densities[0], rec.densities[0])


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
def test_midpoint_preserves_reading_precision(protocol):
    state = dqp.BargmannState('vac', nmode=3).float()
    a = math.sqrt(math.pi * dqp.hbar / 2) / dqp.kappa
    scale = math.sqrt(2) if protocol == 'knill' else 1.0
    sample = a / (2 * scale) - 1e-10
    _, rec = condition_gkp(state, (sample, 0.0), protocol=protocol, sigma_eff=0.3)
    assert state.mat_a.dtype == torch.cfloat
    assert rec.raw_samples[0].item() == sample and rec.syndrome[0].item() > 0
    assert rec.displacement[0].item() == (0 if protocol == 'knill' else -sample)


def test_small_static_tail_preserves_log_odds():
    _, odds = gkp_confidence(torch.tensor([0.0], dtype=torch.float32), 1.0, 0.037, strategy='hard')
    assert odds.item() == pytest.approx(94.1424, abs=0.0001)


def test_mixed_precision_input_keeps_trace_and_replay_conventions():
    cir = dqp.QumodeCircuit(3, 'vac', backend='bargmann', den_mat=True)
    cir.s(0, 0.39, 0.63)
    cir.loss_t(0, 0.88)
    state = cir.float()()
    out, rec = condition_gkp(state, (0.3, -0.5), protocol='knill', sigma_eff=0.25)
    assert out.mat_a.dtype == torch.cfloat and rec.raw_samples.dtype == torch.double
    assert out.norm().item() == pytest.approx(1.0, abs=1e-5)
    raw = torch.tensor([2.5, 0.1], dtype=torch.float32) * rec.spacing
    vacuum = dqp.BargmannState('vac', nmode=3).double()
    _, rec = condition_gkp(vacuum, raw, protocol='steane', sigma_eff=0.25)
    torch.testing.assert_close(rec.displacement, dqp.qec.gkp_decode(raw, rec.spacing).displacement)


def test_reject_invalid_inputs_before_projecting():
    state = dqp.BargmannState('vac', nmode=3).double()
    args = dict(samples=(0.1, -0.2), protocol='steane', sigma_eff=0.3)
    with pytest.raises(ValueError, match='wires'):
        condition_gkp(state, wires=(1, 1, 2), **args)
    with pytest.raises(ValueError, match='herald'):
        condition_gkp(state, herald=Herald('test', 0, (0,), 0), **args)
    with pytest.raises(ValueError, match='apply_gain'):
        condition_gkp(state, apply_gain=True, **args)
    with pytest.raises(MemoryError, match='max_terms'):
        condition_gkp(state.tensor_product(_resources('knill')), max_terms=1, **args)
    for sigma in (-0.5, math.nan, (0.2, True), (0.1, 0.2, 0.3)):
        with pytest.raises(ValueError, match='sigma_eff'):
            condition_gkp(state, (0, 0), protocol='knill', sigma_eff=sigma)


@pytest.mark.parametrize(
    ('backend', 'source'), [('bargmann', 'thermal'), ('bosonic', 'thermal'), ('bargmann', 'photon')]
)
def test_registered_nongrid_sources_preserve_native_preparation(backend, source):
    cir = dqp.QumodeCircuit(3, 'vac', backend=backend, den_mat=True)
    if source == 'thermal':
        cir.thermal(0, 0.3)
    else:
        cir.single_photon(0)
    prepared = cir()
    if backend == 'bosonic':
        prepared = dqp.BosonicState(prepared)
    params = dict(protocol='knill', sigma_eff=0.35, max_bytes=1_000_000)
    expected, ref = condition_gkp(prepared, (0.17, 0.32), **params)
    actual, trial = condition_gkp(cir, (0.17, 0.32), **params)
    torch.testing.assert_close(trial.densities, ref.densities)
    torch.testing.assert_close(actual.to_fock(6), expected.to_fock(6))


def test_balanced_port_calibration_tangent():
    from deepquantum.photonic.qec.simulator import DeviceNoise

    state = dqp.BargmannState('vac', nmode=3).double()
    theta = torch.tensor(math.pi / 4, dtype=torch.double)

    def read(angle):
        return condition_gkp(
            state, (0.2, -0.1), protocol='knill', sigma_eff=0.35, noise=DeviceNoise(splitter_angle=angle)
        )[1].scaled_samples

    _, tangent = torch.func.jvp(read, (theta,), (torch.ones_like(theta),))
    torch.testing.assert_close(tangent, (read(theta + 1e-6) - read(theta - 1e-6)) / 2e-6)


@pytest.mark.parametrize('variance', [255, 2**24 - 1])
def test_knill_bosonic_common_noise_cancels_before_readout(monkeypatch, variance):
    monkeypatch.setattr(dqp, 'hbar', 2.0)
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)
    eye = torch.eye(6, dtype=torch.float32)
    cov = eye.clone()
    for v in (eye[0] + eye[1], eye[3] - eye[4]):
        cov += variance * torch.outer(v, v)
    state = dqp.BosonicState([cov, eye.new_zeros(6, 1), eye.new_ones(1)])
    raw = torch.tensor([0.21, -0.13], dtype=torch.double)
    args = dict(protocol='knill', sigma_eff=0.35, recovery='frame')
    with pytest.raises(MemoryError, match='Bosonic measurement'):
        condition_gkp(state, raw, max_bytes=300, **args)
    _, rec = condition_gkp(state, raw, **args)
    torch.testing.assert_close(rec.densities, (-raw.square() / 2).exp() / math.sqrt(2 * math.pi))
    torch.testing.assert_close(state.cov[0, 0], cov)


def test_knill_bosonic_correlated_covariance(monkeypatch):
    from deepquantum.photonic._gaussian_sum import bargmann_to_bosonic
    from deepquantum.photonic.qec.simulator import MeasurementError

    monkeypatch.setattr(dqp, 'hbar', 2.0)
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)
    # The native Knill pure-state reference has an exactly unit conditional determinant.
    cov = torch.tensor(
        [
            [2.375, 1.875, 0, 14.25, -11.25, 1.875],
            [1.875, 2.375, 0, 11.25, -14.25, 1.875],
            [0, 0, 2.125, 0.9375, 0.9375, 0],
            [14.25, 11.25, 0.9375, 87.03125, -67.96875, 11.25],
            [-11.25, -14.25, 0.9375, -67.96875, 87.03125, -11.25],
            [1.875, 1.875, 0, 11.25, -11.25, 2.125],
        ],
        dtype=torch.double,
    )

    def measure(cov):
        state = dqp.BosonicState([cov, cov.new_zeros(6, 1), cov.new_ones(1)])
        return condition_gkp(state, (0.21, -0.13), protocol='knill', sigma_eff=0.35, recovery='frame')

    out, _ = measure(cov)
    torch.testing.assert_close(bargmann_to_bosonic(out).cov[0, 0], torch.diag(cov.new_tensor([8 / 17, 17 / 8])))
    cov[2, 2] -= 2**-40
    with pytest.raises(MeasurementError, match='covariance'):
        measure(cov)


def test_knill_bosonic_supplied_precision_and_gate_noise(monkeypatch):
    from deepquantum.photonic._gaussian_sum import bargmann_to_bosonic
    from deepquantum.photonic.qec.simulator import DeviceNoise, MeasurementError

    monkeypatch.setattr(dqp, 'hbar', 2.0)
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)
    cov = torch.eye(6, dtype=torch.float32)
    kwargs = dict(samples=(0.21, -0.13), protocol='knill', sigma_eff=0.35, recovery='frame')

    def prepare(cov):
        return dqp.BosonicState([cov, cov.new_zeros(6, 1), cov.new_ones(1)])

    # One FP32 step below vacuum is rounding at the supplied precision only.
    cov[2, 2] -= 2**-24
    condition_gkp(prepare(cov), **kwargs)
    with pytest.raises(MeasurementError, match='covariance'):
        condition_gkp(prepare(cov.double()), **kwargs)

    # A noisy measurement must not use the noiseless Bell determinant.
    a, c = 17 / 8, 15 / 8
    cov[1, 1] = cov[2, 2] = cov[4, 4] = cov[5, 5] = a
    cov[1, 2] = cov[2, 1] = c
    cov[4, 5] = cov[5, 4] = -c
    noise = DeviceNoise(gate_variance=(0.25, 0.25))
    out, _ = condition_gkp(prepare(cov), noise=noise, **kwargs)
    expected = a - c**2 / (a + 1 + 2 * 0.25)
    torch.testing.assert_close(bargmann_to_bosonic(out).cov[0, 0], torch.eye(2, dtype=torch.double) * expected)


def test_knill_signed_bosonic_input_does_not_bypass_native_checks(monkeypatch):
    from deepquantum.photonic.qec.simulator import MeasurementError

    monkeypatch.setattr(dqp, 'hbar', 2.0)
    monkeypatch.setattr(dqp, 'kappa', 2**-0.5)
    cir = dqp.QumodeCircuit(3, 'vac', backend='bosonic')
    grid = dict(epsilon=math.atanh(0.1), amp_cutoff=0.1)
    cir.gkp(0, label='+i', **grid)
    cir.gkp_bell([1, 2], **grid)
    args = dict(protocol='knill', sigma_eff=0.35, recovery='frame')
    with pytest.raises(ValueError, match='amp_cutoff'):
        condition_gkp(cir, (4.35, 1.45), **args)
    state = dqp.BosonicState(cir())
    for raw in [(4.35, 1.45), (0.0, 0.71), (0.0, 0.0)]:
        ledger = {}
        with pytest.raises(MeasurementError) as caught:
            condition_gkp(state, raw, ledger=ledger, **args)
        assert tuple(map(float, caught.value.raw_samples)) == raw
        assert not ledger


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
def test_native_bosonic_round_and_bargmann_conditioning_agree(protocol):
    from deepquantum.photonic._gaussian_sum import bosonic_to_bargmann

    cir = dqp.QumodeCircuit(3, 'vac', backend='bosonic')
    cir.gkp(0, label='+i', epsilon=0.62, amp_cutoff=1e-7)
    cir.s(1, 0.2, 0.1)
    cir.s(2, 0.5, 0.25)
    cir.bs([1, 2], [0.5, 0.1])
    cir = cir.double()
    ec = dqp.qec.SteaneGKP(0, 1, 2) if protocol == 'steane' else dqp.qec.KnillGKP(0, 1, 2, recovery='active')
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(12)
        expected, native = ec(cir)
    raw = native.samples if protocol == 'steane' else native.raw_samples
    out, row = condition_gkp(cir, raw, protocol=protocol, sigma_eff=0.35)
    torch.testing.assert_close(row.displacement, native.displacement)
    torch.testing.assert_close(row.syndrome, native.syndrome)
    torch.testing.assert_close(out.to_fock(8), bosonic_to_bargmann(expected).to_fock(8), atol=1e-7, rtol=0)
