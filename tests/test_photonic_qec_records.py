"""Causality, physical observation and exactly-once recovery checks."""

import math
from dataclasses import replace

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic._homodyne import HomodyneDetector
from deepquantum.photonic._optics import translate
from deepquantum.photonic.qec.records import (
    Frame,
    VisibleRecord,
    commit_action,
    decode_record,
    pauli_probs,
    replay_records,
)
from deepquantum.photonic.qec.simulator import DeviceNoise, condition_gkp
from deepquantum.photonic.qec.trajectory import GKPQECSimulator

A = math.sqrt(math.pi)


def test_state_free_t42(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Physical operation attempted during offline replay')

    from deepquantum.photonic.qec import simulator

    for name in ('_finite_input', 'condition_homodyne', 'sample_homodyne', 'translate', 'commit_action'):
        monkeypatch.setattr(simulator, name, forbidden)
    rng = torch.get_rng_state()
    record = VisibleRecord('steane', 'q', 1.25 * A, sigma=0.35)
    other = replace(record, trajectory_id=2, value=-A / 2)
    seq = [record, other, replace(record, axis='p', value=0.4 * A, decision_id=2)]
    out = replay_records(iter(seq), strategy='fukui')
    assert torch.equal(rng, torch.get_rng_state())
    first = out[0]
    assert first.lattice_index == first.parity == 1
    assert first.residual == pytest.approx(0.25 * A)
    assert first.suggested_displacement == pytest.approx(-0.25 * A)
    assert first.p_error == pytest.approx(0.00164001115, abs=1e-10)
    assert first.llr == pytest.approx(6.41141088, abs=1e-7)
    assert pauli_probs([first]) is None
    assert out[1].lattice_index == 0 and not out[1].reliable
    assert out[:2] == replay_records(seq[:2], strategy='fukui')
    hard = replay_records(seq[:1], strategy='hard', llr_limit=3)[0]
    assert hard.suggested_displacement == first.suggested_displacement
    assert hard.saturated and hard.llr == 3 and hard.p_error == pytest.approx(0.01133891109)
    assert hard.reliable is None
    with pytest.raises(ValueError, match='different rounds'):
        pauli_probs([first, replace(out[2], record=replace(seq[-1], trajectory_id=2))])


@pytest.mark.parametrize('parity', [0, 1])
def test_missing_peaks_and_cross_trajectory_guard(parity):
    row = VisibleRecord('knill', 'q', parity * A, sigma=0.35)
    full, missing, bit = replay_records(
        [
            row,
            replace(row, value=0.0, reference='residual'),
            replace(row, value=0.0, reference='residual', parity=parity),
        ]
    )
    assert full.suggested_bit == bit.suggested_bit == parity
    assert full.lattice_index == parity
    assert bit.lattice_index is missing.lattice_index is missing.parity is missing.suggested_bit is None
    with pytest.raises(ValueError, match='parity'):
        replay_records([replace(row, parity=1 - parity)])
    with pytest.raises(ValueError, match='half-open'):
        replay_records([replace(row, reference='residual', value=A / 2)])


@pytest.mark.parametrize('axis', ['q', 'p'])
def test_detector_references_and_calibration(axis):
    frame = Frame((0.2, -0.1), (1, 0))
    raw = VisibleRecord(
        'knill', axis, 1.37, 'raw', frame=frame, efficiency=0.93, gain=-2.0, bias=0.15, scale=1.05, sigma=0.35
    )
    a = decode_record(raw, strategy='fukui')
    for ref, value in [
        ('calibrated', a.calibrated),
        ('lattice', a.calibrated * 1.05 * math.sqrt(2)),
        ('compensated', a.y),
        ('residual', a.residual),
    ]:
        b = decode_record(replace(raw, value=value, reference=ref), strategy='fukui')
        torch.testing.assert_close(a.residual, b.residual)
        torch.testing.assert_close(a.llr, b.llr)


@pytest.mark.parametrize('amplitude', [0.0, 0.1, 0.5, 0.9, 1.0])
def test_frame_loss_scales_the_full_correction_once(amplitude):
    frame = Frame((0.2, -0.1), (1, 0))
    shrunk = frame.attenuate(amplitude, A)
    assert shrunk.pauli == (int(amplitude >= 0.5), 0)
    total = tuple(c + p * A for c, p in zip(shrunk.continuous, shrunk.pauli, strict=True))
    assert total == pytest.approx((amplitude * (0.2 + A), -0.1 * amplitude))


def test_frame_loss_composes_without_shifting_the_envelope():
    frame = Frame(pauli=(1, 1))
    split = frame.attenuate(0.6, A).attenuate(0.6, A)
    direct = frame.attenuate(0.36, A)
    assert split.pauli == direct.pauli == (0, 0)
    assert split.continuous == pytest.approx(direct.continuous)


def test_knill_receipt_requires_a_complete_decision(monkeypatch):
    row = VisibleRecord('knill', 'q', A, sigma=0.35)
    q, p = replay_records([row, replace(row, axis='p', value=0.0)])
    ledger = {}
    with pytest.raises(ValueError, match='Missing Bell'):
        commit_action([q], 'output_only', 0, ledger)
    with pytest.raises(ValueError, match='different rounds'):
        commit_action([q, q], 'output_only', 0, ledger)
    assert not ledger
    # Committing the measured bits must not calculate the joint model risk.
    monkeypatch.setattr('deepquantum.photonic.qec.records.pauli_probs', lambda _: pytest.fail('Unexpected scoring'))
    assert commit_action([p, q], 'frame', 0, ledger).frame_delta.pauli == (1, 0)


def test_t42_no_double_recovery_and_bell_output(monkeypatch):
    monkeypatch.setattr(dqp, 'hbar', 1.0)
    ledger = {}
    state = dqp.BargmannState('vac', nmode=3).double()
    opts = dict(samples=(A / math.sqrt(2), 0.0), protocol='knill', sigma_eff=0.35)
    out, r = condition_gkp(state, **opts, recovery='frame', ledger=ledger)
    same, only = condition_gkp(state, **opts, recovery='output_only')
    assert r.frame.pauli == (1, 0) and only.frame.pauli == (0, 0)
    assert len(r.receipts) == len(only.receipts) == 1
    assert r.receipts[0].actual_action == 'pauli_frame'
    assert only.receipts[0].actual_action is None and not only.receipts[0].feedback_applied
    assert r.output_wire == only.output_wire == 0 and only.branches[-1].output_modes == (2,)
    assert only.advice[0].suggested_bit == 1 and only.risk_basis == 'hypothetical_standard'
    torch.testing.assert_close(out.to_fock(4), same.to_fock(4))
    with pytest.raises(ValueError, match='Duplicate'):
        commit_action(r.advice, 'active', 0, ledger)
    with pytest.raises(ValueError, match='Duplicate'):
        condition_gkp(state, **opts, recovery='frame', ledger=ledger)


@pytest.mark.parametrize('protocol', ['knill', 'steane'])
def test_zero_loss_coupler_and_electronics(protocol):
    state = dqp.BargmannState('vac', nmode=3).double()
    opts = dict(protocol=protocol, sigma_eff=0.35, recovery='frame')
    ref, r = condition_gkp(state, (0.23, -0.12), noise=DeviceNoise(detector=HomodyneDetector(0.86, 0.12)), **opts)
    out, t = condition_gkp(
        state,
        (0.54, 1.24),
        noise=DeviceNoise(detector=HomodyneDetector(0.86, 0.12, -2.0, 1.0), feedback_eta=0.3),
        **opts,
    )
    torch.testing.assert_close(ref.to_fock(5), out.to_fock(5))
    torch.testing.assert_close(t.densities * 2, r.densities)
    torch.testing.assert_close(t.syndrome, r.syndrome)
    assert all(a.cost == 0.0 for a in t.receipts)


def test_steane_branch_before_feedback_is_immutable_and_causal():
    state = dqp.BargmannState('vac', nmode=3).double()
    opts = dict(protocol='steane', sigma_eff=0.35)
    x, r = condition_gkp(state, (0.22, 0.1), **opts)
    y, t = condition_gkp(state, (0.22, -0.4), **opts)
    assert r.receipts[0] == t.receipts[0] and r.records[0] == t.records[0]
    assert len(r.records[1].past_actions) == 1 and not r.records[0].past_actions
    pre = r.branches[-1]
    assert pre.checkpoint.nmode == 1
    torch.testing.assert_close(translate(pre.checkpoint, 0, 1, -0.1).to_fock(4), x.to_fock(4))
    assert not torch.allclose(x.to_fock(4), y.to_fock(4))
    assert pre.log_weight.exp() == pytest.approx(float(r.densities[-1]))


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
def test_mixed_readout_and_bosonic_bridge(protocol):
    cir = dqp.QumodeCircuit(3, 'vac', backend='bosonic')
    cir.d(0, r=torch.tensor(0.18, dtype=torch.double), theta=torch.tensor(0.16, dtype=torch.double))
    opts = dict(protocol=protocol, sigma_eff=0.35)
    out, record = condition_gkp(cir, (None, 0.31), **opts, generator=torch.Generator().manual_seed(21))
    assert record.diagnostics[0]['sampled'] and not record.diagnostics[1]['sampled']
    fixed, repeat = condition_gkp(dqp.BosonicState(cir()), record.raw_samples, **opts)
    torch.testing.assert_close(record.densities, repeat.densities)
    torch.testing.assert_close(out.to_fock(4), fixed.to_fock(4))
    assert out.den_mat


def test_matched_frames_and_active_recovery_across_loss():
    readings = [(0.23, 0.15), (0.16, -0.25)]
    eta = 0.88
    args = dict(protocol='steane', num_rounds=2, data_eta=eta, noise=DeviceNoise(gate_eta=0.97))
    soft = GKPQECSimulator(**args, feedback_mode='frame').run(outcomes=readings).trajectories[0]
    # Map the pending shift through the data loss and both online SUM gates.
    f = soft.rounds[0].frame.continuous
    matched = [
        readings[0],
        tuple(v + float(f[i]) * math.sqrt(eta * 0.97 ** (i + 1)) for i, v in enumerate(readings[1])),
    ]
    active = GKPQECSimulator(**args, feedback_mode='active').run(outcomes=matched).trajectories[0]
    for a, b in zip(soft.rounds, active.rounds, strict=True):
        torch.testing.assert_close(a.densities, b.densities)
        torch.testing.assert_close(a.syndrome, b.syndrome)
    torch.testing.assert_close(soft.readout['measurement'].rho, active.readout['measurement'].rho)


def test_knill_unbalanced_optical_scale_and_distinct_reference_planes():
    theta = math.pi / 6
    detector = HomodyneDetector(efficiency=0.81, gain=2.0, bias=0.1)
    noise = DeviceNoise(splitter_angle=theta, calibration=(1.1, 0.9), detector=detector)
    raw = torch.tensor([0.61, -0.28], dtype=torch.double)
    frame = Frame((0.1, -0.1))
    state = dqp.BargmannState('vac', nmode=3).double()
    _, r = condition_gkp(state, raw, protocol='knill', sigma_eff=0.3, frame=frame, noise=noise)
    calibrated = (raw - 0.1) / 1.8
    projections = raw.new_tensor([math.cos(theta), math.sin(theta)])
    scales = raw.new_tensor(noise.calibration)
    torch.testing.assert_close(r.scaled_samples, calibrated * scales / projections)
    torch.testing.assert_close(torch.stack([a.calibrated for a in r.advice]), calibrated)
    replay = replay_records(r.records)
    torch.testing.assert_close(
        torch.stack([a.y for a in replay]), r.scaled_samples + scales * raw.new_tensor(frame.continuous)
    )


def test_knill_unequal_gate_noise_uses_measured_quadratures():
    state = dqp.BargmannState('vac', nmode=3).double()
    noise = DeviceNoise(gate_variance=(0.03, 0.4))
    _, r = condition_gkp(state, (0.0, 0.0), protocol='knill', noise=noise, sigma_eff=0.3)
    variances = r.densities.new_tensor(noise.gate_variance) + dqp.hbar / (4 * dqp.kappa**2)
    torch.testing.assert_close(r.densities, (2 * math.pi * variances).rsqrt())


def test_empty_frame_skips_loss_derivative_but_preserves_trainable_shifts():
    transmission = torch.tensor(0.0, requires_grad=True)
    frame = Frame()
    assert frame.attenuate(transmission.sqrt(), A) is frame
    q = torch.tensor(0.0, requires_grad=True)
    shifted = Frame((q, 0.0)).attenuate(0.7, A)
    assert torch.autograd.grad(shifted.continuous[0], q)[0] == pytest.approx(0.7)


def test_frame_loss_endpoint_retains_known_shift_derivative():
    frame = Frame((0.2, -0.1), (1, 0))
    amplitude = torch.tensor(1.0, dtype=torch.double, requires_grad=True)
    propagated = frame.attenuate(amplitude, A)
    assert propagated.pauli == frame.pauli
    assert torch.autograd.grad(propagated.continuous[0], amplitude)[0] == pytest.approx(A + 0.2)
