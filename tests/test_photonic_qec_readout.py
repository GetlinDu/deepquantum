"""Independent physical and logical checks for terminal GKP readout."""

import math
from functools import partial

import numpy as np
import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic._gaussian_sum import bargmann_to_bosonic
from deepquantum.photonic.gate import DisplacementMomentum, DisplacementPosition
from deepquantum.photonic.qec.readout import (
    GKPCode,
    calibration,
    conditional_fidelity,
    logical_readout,
    logical_vector,
    physical_moments,
    trajectory_summary,
    window_scan,
)
from deepquantum.photonic.qec.scores import gkp_confidence
from deepquantum.photonic.qec.simulator import condition_gkp
from deepquantum.photonic.qec.trajectory import GKPQECSimulator
from deepquantum.photonic.qec.verification import verify


@pytest.mark.parametrize('label', ['0', '1', '+', '-', '+i', '-i', (0.48, -1.36)])
def test_all_logical_probes_use_a_single_isometry(label):
    code = GKPCode(0.37)
    assert 1 < code.condition_number < 10
    state = code.encode(label)
    info = logical_readout(state, code, label)
    vector = logical_vector(label)
    torch.testing.assert_close(info.rho, torch.outer(vector, vector.conj()))
    assert info.weight == pytest.approx(1.0)
    assert info.leakage < 1e-12 and info.overlap == pytest.approx(1.0) and info.fidelity == pytest.approx(1.0)
    assert info.missing.max() < 1e-12
    if label == '+i':
        torch.testing.assert_close(vector, logical_vector((math.pi / 2, -math.pi / 2)))
        assert info.rho[0, 1].imag == pytest.approx(-0.5)
    if label in ('0', '1'):
        assert info.z[int(label)] > 0.96
    if label in ('+', '-'):
        assert info.x[int(label == '-')] > 0.96


def test_gram_singularity_and_bad_inputs():
    with pytest.raises(ValueError, match='ill-conditioned'):
        GKPCode(10.0)
    code = GKPCode(0.4)
    with pytest.raises(ValueError, match='one-mode'):
        logical_readout(dqp.BargmannState([1, 2]), code)
    with pytest.raises(ValueError, match='Pauli bits'):
        logical_readout(code.encode('1'), code, pauli=(2, 0))
    with pytest.raises(ValueError, match='finite frame'):
        logical_readout(code.encode('1'), code, continuous=(math.nan, 0))
    with pytest.raises(ValueError, match='probe'):
        code.encode('qunaught')


@pytest.mark.parametrize('hbar,kappa', [(1.0, 2**-0.5), (2.0, 0.73)])
def test_alternating_cell_integrals_have_the_right_units_and_tail(monkeypatch, hbar, kappa):
    monkeypatch.setattr(dqp, 'hbar', hbar)
    monkeypatch.setattr(dqp, 'kappa', kappa)
    vacuum = dqp.BargmannState([0]).double()
    code = GKPCode(0.46)
    a = math.sqrt(math.pi * hbar / 2) / kappa
    sigma = math.sqrt(hbar) / (2 * kappa)

    def mass(edge):
        return math.erf(edge / (sigma * math.sqrt(2)))

    left, total = mass(0.5 * a), mass(1.5 * a)
    info = logical_readout(vacuum, code, cells=1)
    assert info.z.tolist() == pytest.approx([left, total - left], abs=1e-13)
    torch.testing.assert_close(info.z, info.x)
    assert info.missing.tolist() == pytest.approx([1 - total] * 2, abs=1e-13)
    refined = logical_readout(vacuum, code, cells=1, order=48)
    torch.testing.assert_close(refined.z, info.z, atol=1e-13, rtol=0)
    assert logical_readout(vacuum, code, cells=5).missing.max() < 1e-12


@pytest.mark.parametrize('pauli', [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_virtual_frame_settlement_is_read_only_and_once(pauli):
    code = GKPCode(0.38)
    target = (1.13, -0.84)
    state = code.encode(target)
    baseline = logical_readout(state, code, target)
    dq, dp = 0.4, -0.23
    shifted = DisplacementPosition(torch.tensor(dq, dtype=torch.double))(state)
    shifted = DisplacementMomentum(torch.tensor(dp, dtype=torch.double))(shifted)
    before = physical_moments(shifted, stage='after-round', phi=0.71)
    info = logical_readout(shifted, code, target, continuous=(-dq, -dp), pauli=pauli)
    assert before.stage == 'after-round'
    assert before.mean.tolist() == pytest.approx([dq, dp], abs=1e-12)
    assert before.angle_mean == pytest.approx(dq * math.cos(0.71) + dp * math.sin(0.71))
    assert before.angle_variance == pytest.approx(shifted.quadrature_moments(phi=0.71)[0].item())
    assert physical_moments(shifted).photon_mean == before.photon_mean
    assert before.photon_mean > physical_moments(state).photon_mean
    x, z = pauli
    unitary = torch.eye(2, dtype=torch.cdouble)
    if z:
        unitary[1, 1] = -1
    if x:
        unitary = unitary.flip(0)
    torch.testing.assert_close(info.rho, unitary @ baseline.rho @ unitary.mH)
    torch.testing.assert_close(info.z, baseline.z.flip(0) if x else baseline.z)
    torch.testing.assert_close(info.x, baseline.x.flip(0) if z else baseline.x)


def test_logical_readout_full_loss_power_derivatives():
    def measure(eta):
        sim = GKPQECSimulator(protocol='memory', initial_logical='1', isometric=True, data_eta=eta)
        m = sim.run().trajectories[0].readout['measurement']
        return m.weight, m.z[0], m.x[0], m.overlap

    power = torch.tensor(0.0, dtype=torch.double, requires_grad=True)
    h = 1e-6
    for value, nearby in zip(measure(power), measure(h), strict=True):
        slope = torch.autograd.grad(value, power, retain_graph=True)[0]
        torch.testing.assert_close(slope, (nearby - value.detach()) / h, atol=1e-6, rtol=1e-5)


def test_large_pending_shift_keeps_density_terms_during_readout():
    # Some displaced ket-bra coefficients underflow in float32 although the projection is resolved.
    code = GKPCode(0.3)
    settings = dict(target='+i', continuous=(6.0, 0.0))
    reference = logical_readout(code.encode('+i'), code, **settings)
    state = code.encode('+i').float().to_dm()
    info = logical_readout(state, code, **settings)
    assert state.mat_a.dtype == torch.cfloat
    torch.testing.assert_close(info.rho.cdouble(), reference.rho, atol=1e-6, rtol=0)
    torch.testing.assert_close(info.z, reference.z, atol=1e-6, rtol=0)
    assert info.fidelity == pytest.approx(reference.fidelity.item(), abs=1e-6)


@pytest.mark.parametrize('db', [12, 15])
def test_high_squeezing_precision_and_envelope_convergence(db):
    epsilon = math.atanh(10 ** (-db / 10))

    def moments(threshold, dtype):
        state = GKPCode(epsilon, threshold).encode('+i').to(dtype)
        out = physical_moments(state)
        return torch.stack([out.photon_mean, out.photon_variance, out.angle_variance]).double()

    coarse = moments(1e-3, torch.double)
    reference = moments(1e-8, torch.double)
    refined = moments(1e-6, torch.double)
    assert (coarse - reference).abs().max() > (refined - reference).abs().max()
    torch.testing.assert_close(refined, reference, rtol=0, atol=1e-7)
    torch.testing.assert_close(moments(1e-6, torch.float), reference, rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize('device', ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu'])
@pytest.mark.parametrize('db', [12, 15])
def test_high_squeezing_code_projection_keeps_small_coefficients(device, db):
    code = GKPCode(math.atanh(10 ** (-db / 10)))
    reference = logical_readout(code.encode('+i'), code, '+i', cells=16)
    trial = logical_readout(code.encode('+i').float().to(device), code, '+i', cells=16)
    assert reference.missing.max() < 1e-10
    assert abs(trial.overlap.item() - 1) < 2e-6
    torch.testing.assert_close(trial.rho.cpu().cdouble(), reference.rho, rtol=0, atol=2e-6)


@pytest.mark.parametrize('dm', [False, True])
def test_moment_blocks_keep_cross_terms(monkeypatch, dm):
    import deepquantum.photonic.qec.readout as readout

    state = GKPCode(0.35).encode((1.02, 0.63))
    state = DisplacementPosition(torch.tensor(-0.4, dtype=torch.double))(state)
    if dm:
        state = state.to_dm()
    direct = physical_moments(state)
    monkeypatch.setattr(readout, '_block_size', lambda *_: 6)
    blocked = physical_moments(state)
    for field in ('photon_mean', 'photon_variance', 'mean', 'covariance'):
        torch.testing.assert_close(getattr(blocked, field), getattr(direct, field), rtol=0, atol=1e-11)


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
def test_six_probe_outputs_preserve_unnormalized_trajectory_data(protocol):
    code = GKPCode(0.52, 0.07)
    sources = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
    if protocol == 'steane':
        sources.gkp(0, label='+', epsilon=0.56, env_cutoff=0.07)
        sources.gkp(1, label='0', epsilon=0.56, env_cutoff=0.07)
    else:
        sources.gkp_bell([0, 1], epsilon=0.56, env_cutoff=0.07)
    pair = sources()
    # The six normalized probes use one V. Each antipodal pair sums to I,
    # so the same CP branch must return the same *unnormalized* sum.
    outputs = {}
    for label in ('0', '1', '+', '-', '+i', '-i'):
        joint = code.encode(label).tensor_product(pair)
        out, record = condition_gkp(joint, (0.31, -0.24), protocol=protocol, sigma_eff=0.35)
        info = logical_readout(out, code, label)
        assert 0 <= info.overlap <= info.retention <= 1
        assert info.fidelity == pytest.approx((info.overlap / info.retention).item(), abs=1e-10)
        outputs[label] = record.densities.prod() * info.rho
    for first, second in (('+', '-'), ('+i', '-i')):
        torch.testing.assert_close(outputs[first] + outputs[second], outputs['0'] + outputs['1'], atol=1e-11, rtol=0)


def test_unresolved_code_projection_and_bosonic_round_trip():
    code = GKPCode(0.37)
    # Combs are even under oscillator parity. A single photon is orthogonal.
    empty = logical_readout(dqp.BargmannState([1]).double(), code)
    assert empty.retention < 1e-15 and empty.fidelity is None and empty.leakage == pytest.approx(1.0)
    assert conditional_fidelity([empty.overlap], [empty.retention]).full.mean is None
    state = code.encode('-i')
    bosonic = bargmann_to_bosonic(state)
    output = logical_readout(bosonic, code, '-i')
    torch.testing.assert_close(output.rho, logical_readout(state, code, '-i').rho)
    torch.testing.assert_close(physical_moments(bosonic).photon_mean, physical_moments(state).photon_mean)


@pytest.mark.parametrize('detector,number', [('pnrd', 2), ('threshold', 1)])
def test_heralded_projection_against_converged_fock_reference(detector, number):
    code = GKPCode(0.56, 0.06)
    source = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
    source.gkp(0, label='+i', epsilon=0.55, env_cutoff=0.06)
    source.bs([0, 1], inputs=[0.29, 0.0])
    source()
    state, probability = source.post_select([1], [number], detector=detector, normalize=False)

    def fock(state, cutoff):
        v = torch.stack([code.encode(label).to_fock(cutoff)[0] for label in ('0', '1')], -1)
        matrix = state.to_fock(cutoff)[0]
        if not state.den_mat:
            matrix = torch.outer(matrix, matrix.conj())
        return {'rho': v.mH @ matrix @ v / matrix.trace().real, 'weight': matrix.trace().real}

    def kernel(state):
        info = logical_readout(state, code, '+i')
        assert info.weight.item() == pytest.approx(probability.item())
        return {'rho': info.rho, 'weight': info.weight}

    checks = verify(
        f'heralded-{detector}',
        kernel,
        partial(fock, cutoff=48),
        {'state': state},
        coarse_reference=partial(fock, cutoff=36),
        version='pr03',
    )
    assert len(checks) == 2 and all(c.status == 'passed' for c in checks), checks


def test_readout_gradient_of_displaced_vacuum():
    code = GKPCode(0.48)
    x = torch.tensor(0.28, dtype=torch.double, requires_grad=True)
    state = DisplacementPosition(x)(dqp.BargmannState([0]).double())
    info = logical_readout(state, code, cells=0)
    half = math.sqrt(math.pi * dqp.hbar / 2) / (2 * dqp.kappa)
    variance = dqp.hbar / (4 * dqp.kappa**2)

    def pdf(delta):
        return math.exp(-0.5 * delta**2 / variance) / math.sqrt(2 * math.pi * variance)

    grad = torch.autograd.grad(info.z[0], x)[0]
    assert grad == pytest.approx(pdf(-half - x.item()) - pdf(half - x.item()), abs=1e-11)
    pending = logical_readout(dqp.BargmannState([0]).double(), code, cells=0, continuous=(x, 0.0))
    torch.testing.assert_close(torch.autograd.grad(pending.z[0], x)[0], grad)


def test_zero_pending_frame_preserves_forward_derivative():
    code = GKPCode(0.48)
    state = DisplacementPosition(torch.tensor(0.28, dtype=torch.double))(dqp.BargmannState([0]).double())

    def even_mass(shift):
        return logical_readout(state, code, cells=0, continuous=(shift, 0.0)).z[0]

    zero = torch.tensor(0.0, dtype=torch.double)
    _, tangent = torch.func.jvp(even_mass, (zero,), (torch.ones_like(zero),))
    difference = (even_mass(zero + 1e-6) - even_mass(zero - 1e-6)) / 2e-6
    torch.testing.assert_close(tangent, difference, atol=1e-9, rtol=0)


def test_complete_trajectory_intervals_and_empty_selection():
    binary = trajectory_summary([0] * 20, binary=True, accepted=[False] * 20)
    assert binary.method == 'wilson' and binary.full.mean == 0 and 0.15 < binary.full.upper < 0.17
    assert binary.acceptance == 0 and binary.selected.count == 0 and binary.selected.mean is None
    integrated = trajectory_summary([0.2, 0.5] * 200, accepted=[True, False] * 200)
    assert integrated.method == 'hoeffding' and integrated.full.mean == pytest.approx(0.35)
    assert integrated.selected.mean == pytest.approx(0.2) and integrated.acceptance == 0.5
    assert 0 < integrated.full.lower < 0.35 < integrated.full.upper < 0.5
    paired = trajectory_summary([0.1] * 300, paired_with=[0.5] * 300)
    assert paired.full.mean == pytest.approx(-0.4) and paired.full.upper < 0
    assert trajectory_summary([]).acceptance is None
    with pytest.raises(ValueError, match='independent'):
        trajectory_summary([0.3], binary=True)
    with pytest.raises(ValueError, match='complete trajectory'):
        trajectory_summary([[0.3], [0.1]])


def test_conditional_fidelity_of_a_mixture_uses_total_retained_weight():
    # A good branch of trace 0.9 and a bad branch of trace 0.1 produce fidelity 0.9.
    result = conditional_fidelity([0.9, 0.0] * 500, [0.9, 0.1] * 500, accepted=[False, True] * 500)
    assert result.full.count == 1000 and result.full.mean == pytest.approx(0.9)
    assert 0.8 < result.full.lower < result.full.mean < result.full.upper < 1
    assert result.acceptance == 0.5 and result.selected.count == 500 and result.selected.mean == 0
    zero = conditional_fidelity([0.0, 0.2], [0.0, 0.4], accepted=[True, False])
    assert zero.full.mean == 0.5 and zero.selected.count == 1 and zero.selected.mean is None
    assert conditional_fidelity([], []).full.mean is None
    with pytest.raises(ValueError, match='retention'):
        conditional_fidelity([0.7], [0.6])


def test_calibration_uses_only_matching_observed_events():
    settings = {'forecast_event': 'odd-q', 'label_event': 'odd-q', 'bins': 2}
    scores = calibration([0.0, 0.25, 0.5, 1.0], [0, 1, 0, 1], **settings)
    assert scores.brier == pytest.approx((0.75**2 + 0.5**2) / 4)
    assert scores.log_loss_bits == pytest.approx(0.75)
    assert scores.reliability == ((2, 0.125, 0.5), (2, 0.75, 0.5))
    assert math.isinf(calibration([0.0], [1], **settings).log_loss_bits)
    with pytest.raises(ValueError, match='must match'):
        calibration([0.25], [0], forecast_event='odd-q', label_event='known-parity')


def test_verification_locates_failures_and_refuses_unconverged_reference():
    def analytic():
        return {'parity': [0, 1], 'xz': [0.2, 0.4], 'frame': [1, 0], 'gradient': -0.7}

    def wrong():
        return {'parity': [0, 0], 'xz': [0.4, 0.2], 'frame': [0, 0], 'gradient': 0.7}

    errors = verify('bad-implementation', wrong, analytic, {}, analytic=True)
    assert all(x.status == 'failed' for x in errors)
    assert {x.field: x.index for x in errors} == {'parity': (1,), 'xz': (0,), 'frame': (0,), 'gradient': ()}
    assert next(x for x in errors if x.field == 'parity').tolerance == 0
    checks = verify('non-convergent', pytest.fail, analytic, {}, coarse_reference=wrong)
    assert all(x.status == 'reference_unconverged' and x.stage == 'reference' for x in checks)
    assert verify('missing', pytest.fail, None, {})[0].status == 'not_run'
    assert verify('nan', lambda: {'x': math.nan}, lambda: {'x': 0.0}, {}, analytic=True)[0].status == 'failed'


def test_verification_preserves_reference_when_implementation_mutates_its_input():
    def reference(x):
        return {'x': x}

    def wrong(x):
        return {'x': x.add_(1)}

    result = verify('mutated', wrong, reference, {'x': torch.tensor(0.5)}, analytic=True)[0]
    assert result.status == 'failed' and result.expected == 0.5 and result.actual == 1.5
    check = verify('mutated', pytest.fail, reference, {'x': torch.tensor(0.5)}, coarse_reference=wrong)[0]
    assert check.status == 'reference_unconverged'


@pytest.mark.parametrize('sigma', [0.16, 0.35, 0.82, 1.9])
def test_t10_gaussian_weighted_soft_risk_equals_static_probability(sigma):
    # Independent quadrature on the physical remainder density, not a uniform grid average.
    a = math.sqrt(math.pi)
    static, _ = gkp_confidence(torch.tensor(0.0, dtype=torch.double), a, sigma, strategy='hard')

    def integrate(order, span):
        nodes, weights = np.polynomial.legendre.leggauss(order)
        r = nodes * a / 2
        distances = r[:, None] - np.arange(-span, span + 1) * a
        density = np.exp(-0.5 * (distances / sigma) ** 2).sum(1) / (math.sqrt(2 * math.pi) * sigma)
        assert np.dot(density, weights) * a / 2 == pytest.approx(1.0, abs=1e-12)
        risk, _ = gkp_confidence(torch.from_numpy(r), a, sigma, strategy='fukui')
        return np.dot(risk.numpy() * density, weights) * a / 2

    coarse, refined = integrate(48, 12), integrate(88, 20)
    assert coarse == pytest.approx(refined, abs=1e-12)
    assert static.item() == pytest.approx(refined, abs=1e-12)


def test_t10_scalar_and_vector_reference_table():
    a = math.sqrt(math.pi)
    inputs = {'r': torch.tensor([0.0, 0.25, 0.45, 0.49, -0.5], dtype=torch.double) * a}

    def lookup(r):
        return {
            'probability': [0.00000539690, 0.00164001115, 0.21716190541, 0.43623496702, 0.5],
            'llr': [12.12967998, 6.41141088, 1.28228272, 0.25645654, 0.0],
        }

    def vector(r):
        p, llr = gkp_confidence(r, a, 0.35, strategy='fukui')
        return {'probability': p, 'llr': llr}

    def scalar(r):
        items = [vector(x) for x in r]
        return {field: torch.stack([item[field] for item in items]) for field in ('probability', 'llr')}

    for implementation in (scalar, vector):
        checks = verify('T10', implementation, lookup, inputs, analytic=True)
        assert len(checks) == 2 and all(x.status == 'passed' for x in checks), checks


@pytest.mark.parametrize('dtype', [torch.float, torch.double])
def test_opt03_window_scan_uses_whole_trajectories_and_matched_random_control(dtype):
    a = math.sqrt(math.pi)
    r = (
        torch.tensor(
            [
                [(0.0, 0.25), (0.1, 0.1)],
                [(0.45, 0.0), (0.0, 0.0)],
                [(0.0, 0.0), (0.0, 0.49)],
                [(-0.5, 0.1), (0.2, 0.0)],
            ],
            dtype=dtype,
        )
        * a
    )
    values = [0, 0, 1, 1]
    before = torch.get_rng_state()
    all_data, standard, empty = window_scan(values, r, spacing=a, binary=True, seed=7)
    assert torch.equal(torch.get_rng_state(), before)
    assert all_data.summary.acceptance == 1 and all_data.random_selection == all_data.summary.full
    assert standard.summary.full == empty.summary.full == all_data.summary.full
    assert standard.summary.acceptance == 0.5 and standard.summary.selected.count == 2
    assert standard.summary.full.mean == 0.5 and standard.summary.selected.mean == 0
    assert standard.random_selection.count == 2
    assert empty.summary.acceptance == 0 and empty.summary.selected.mean is None and empty.random_selection.mean is None
    assert window_scan(values, r, spacing=a, binary=True, seed=7)[1] == standard
    with pytest.raises(ValueError, match='margin'):
        window_scan(values, r, spacing=a, margins=(0.51,))
    with pytest.raises(ValueError, match='residuals'):
        window_scan(values, r[:2], spacing=a)


def test_opt03_held_out_gaussian_displacements():
    # The training split fixes sigma. The evaluation split supplies untouched
    # shifts and labels. Count a failure if either measured axis crossed an odd cell.
    a = math.sqrt(math.pi)
    calibration_batch = torch.randn((8192, 2), generator=torch.Generator().manual_seed(7), dtype=torch.double) * 0.45
    width = calibration_batch.std().item()
    shifts = torch.randn((4096, 2), generator=torch.Generator().manual_seed(52), dtype=torch.double) * 0.45
    index = torch.floor(shifts / a + 0.5)
    residuals = shifts - index * a
    failed = (index % 2 == 1).any(-1)
    soft, _ = gkp_confidence(residuals, a, width, strategy='fukui')
    p = 1 - (1 - soft).prod(-1)
    score = calibration(p, failed, forecast_event='odd-q-or-p', label_event='odd-q-or-p')
    assert 0 < score.brier < 0.1 and 0 < score.log_loss_bits < 1
    observed, predicted = (
        window_scan(y, residuals, spacing=a, binary=binary, margins=(0.1,), seed=12)[0]
        for y, binary in [(failed, True), (p, False)]
    )
    assert observed.summary.selected.count == predicted.summary.selected.count == observed.random_selection.count
    assert observed.summary.full.lower < predicted.summary.full.mean < observed.summary.full.upper
    assert observed.summary.selected.upper < observed.random_selection.lower
