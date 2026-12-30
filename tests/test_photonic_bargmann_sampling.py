"""Independent quadrature references for conditioning, noisy readout and inverse-CDF draws."""

import math

import pytest
import torch

import deepquantum as dq
import deepquantum.photonic as dqp
from deepquantum.photonic import _homodyne
from deepquantum.photonic._homodyne import (
    HomodyneDetector,
    HomodyneSamplingError,
    condition_homodyne,
    homodyne_density,
    sample_homodyne,
)
from deepquantum.photonic.gate import DisplacementPosition


@pytest.mark.parametrize('fixed', [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize('hbar, kappa', [(1.0, 2**-0.5), (2.0, 0.65)])
def test_chain_matches_joint_schur_complement(monkeypatch, fixed, hbar, kappa):
    monkeypatch.setattr(dqp, 'hbar', hbar)
    monkeypatch.setattr(dqp, 'kappa', kappa)
    circuit = dq.QumodeCircuit(3, 'vac', backend='gaussian')
    circuit.s2([0, 1], r=0.6, theta=0.28)
    circuit.d(1, r=0.18, theta=0.6)
    circuit.bs([1, 2], inputs=[0.68, -0.9])
    cov, mean = circuit.to(torch.double)()
    state = dq.BargmannState([cov, mean], den_mat=True)
    detector = (HomodyneDetector(0.84, 0.32, -2, 0.6), HomodyneDetector(0.95, 0.02, 1.6, -0.2))
    gen = torch.Generator().manual_seed(321)
    rows, noise = cov.new_zeros(2, 6), cov.new_zeros(2)
    offsets, readings, densities = [], [], []
    for j, (wire, phi) in enumerate(((2, 0.35), (0, math.pi / 2))):
        d = detector[j]
        if fixed[j]:
            x = cov.new_tensor([0.24 - 0.7 * j])
            state, p = condition_homodyne(state, wire, x, phi, detector=d)
        else:
            state, p, x = sample_homodyne(state, wire, phi, detector=d, generator=gen)
        readings.append(x)
        densities.append(p)
        offsets.append(d.bias)
        scale = d.gain * math.sqrt(d.efficiency)
        rows[j, wire], rows[j, wire + 3] = scale * math.cos(phi), scale * math.sin(phi)
        noise[j] = d.gain**2 * ((1 - d.efficiency) * hbar / (4 * kappa**2) + d.noise_var)
    retain = [1, 4]
    covariance = rows @ cov[0] @ rows.T + noise.diag()
    center = rows @ mean[0, :, 0] + cov.new_tensor(offsets)
    joint = torch.distributions.MultivariateNormal(center, covariance).log_prob(torch.cat(readings)).exp()
    torch.testing.assert_close(torch.cat(densities).prod(), joint, rtol=1e-10, atol=1e-12)
    cross = cov[0, retain] @ rows.T
    gain = torch.linalg.solve(covariance, cross.T).T
    expected_cov = cov[0, retain][:, retain] - gain @ cross.T
    expected_mean = mean[0, retain, 0] + gain @ (torch.cat(readings) - center)
    post_cov, post_mean = state.quadrature_moments()
    torch.testing.assert_close(post_cov[0], expected_cov, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(post_mean[0, :, 0], expected_mean, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('device', ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu'])
@pytest.mark.parametrize('event', ['pnrd', 'threshold'])
@pytest.mark.parametrize('efficiency, electronic', [(1.0, 0.0), (0.75, 0.09)])
def test_heralded_cdf_and_nonselective_integral(device, event, efficiency, electronic):
    # The heralded source is either a single photon or a thermal mode with its vacuum removed.
    r, angle = torch.tensor([0.51, 0.8], dtype=torch.double)
    circuit = dq.QumodeCircuit(3, 'vac', backend='bargmann')
    circuit.s2([0, 2], r=r)
    circuit.bs([0, 1], inputs=[angle, angle * 0])
    circuit.to(device, torch.double)()
    state, probability = circuit.post_select([2], [1], detector=event, normalize=False)
    detector = HomodyneDetector(efficiency, electronic, -1.6, 0.24)
    vacuum = dqp.hbar / (4 * dqp.kappa**2)
    phi = 0.47
    gen = torch.Generator(device=device).manual_seed(2077)
    diagnostics = {}
    shots = 384
    out, density, raw = sample_homodyne(
        state, 0, phi, detector=detector, generator=gen, shots=shots, diagnostics=diagnostics
    )
    for key in ('mass_error', 'interpolation_error', 'tail_mass'):
        assert 0 <= diagnostics[key] <= 1e-7
    torch.testing.assert_close(out.norm(), torch.ones_like(raw), rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(density, homodyne_density(state, 0, raw, phi, detector=detector)[0])
    variance = vacuum + electronic
    x = (raw - detector.bias) / detector.gain
    z = x / math.sqrt(variance)
    fraction = angle.cos().square() * efficiency
    if event == 'pnrd':
        cdf = torch.special.ndtr(z) - fraction * vacuum / variance * z * torch.exp(-z.square() / 2) / math.sqrt(
            2 * math.pi
        )
    else:
        thermal = variance + fraction * 2 * vacuum * r.sinh().square()
        no_click = r.cosh().square().reciprocal()
        cdf = (torch.special.ndtr(x / thermal.sqrt()) - no_click * torch.special.ndtr(z)) / (1 - no_click)
    target = torch.rand(shots, dtype=torch.double, generator=gen.manual_seed(2077), device=device)
    torch.testing.assert_close(cdf, target, atol=3e-7, rtol=0)
    # Two-sided empirical-CDF band at failure probability 1e-6.
    ranks = torch.arange(1, shots + 1, dtype=torch.double, device=device) / shots
    assert (cdf.sort().values - ranks).abs().max() + 1 / shots < math.sqrt(math.log(2e6) / (2 * shots))

    # Integrate the raw instrument, including the herald weight, on a separate uniform grid.
    radius = abs(detector.gain) * math.sqrt(variance) * 10
    grid = torch.linspace(-radius, radius, 151, dtype=torch.double, device=device) + detector.bias
    remaining, p = condition_homodyne(state, 0, grid, phi, detector=detector)
    assert remaining.den_mat == (event == 'threshold' or efficiency != 1 or electronic > 0)
    torch.testing.assert_close(torch.trapezoid(p, grid), probability.reshape(()), atol=1e-11, rtol=1e-10)
    integrated = torch.trapezoid(remaining.to_dm().to_fock(4) * p[:, None, None], grid, dim=0)
    torch.testing.assert_close(integrated, state.partial_trace(0).to_fock(4)[0], atol=1e-11, rtol=1e-10)


def test_detector_calibration_and_differentiation():
    circuit = dq.QumodeCircuit(2, 'vac', backend='bargmann')
    circuit.s2([0, 1], r=0.4, theta=0.5)
    circuit.d(0, r=0.5, theta=0.2)
    state = circuit.to(torch.double)()
    raw = torch.tensor([-0.2, 0.5], dtype=torch.double)
    detector = HomodyneDetector(0.82, 0.06, -1.9, 0.23)
    reference = HomodyneDetector(detector.efficiency, detector.noise_var)
    initial = (raw - detector.bias) / detector.gain
    assert detector.added_variance == pytest.approx(reference.added_variance)
    torch.testing.assert_close(detector.calibrate(raw), reference.calibrate(initial))
    out, prob = condition_homodyne(state, 0, raw, detector=detector)
    expected, p = condition_homodyne(state, 0, initial, detector=reference)
    torch.testing.assert_close(prob * abs(detector.gain), p)
    torch.testing.assert_close(out.to_fock(6), expected.to_fock(6))

    def measured(*values):
        out, density = condition_homodyne(state, 0, 0.36, 0.41, detector=HomodyneDetector(*values))
        return density, out.to_fock(3)

    controls = tuple(torch.tensor(x, dtype=torch.double, requires_grad=True) for x in (0.85, 0.04, -1.8, 0.35))
    assert torch.autograd.gradcheck(measured, controls, rtol=1e-4, atol=1e-8)


def test_expectation_gradient_by_likelihood_score():
    # Gaussian position shift. d E[cos(x)] / d shift = -exp(-vacuum/2) sin(shift).
    shift = torch.tensor(0.65, dtype=torch.double, requires_grad=True)
    vacuum = dqp.hbar / (4 * dqp.kappa**2)
    state = DisplacementPosition(shift, 2, 0)(dq.BargmannState('vac', nmode=2).to(torch.double))
    _, probability, raw = sample_homodyne(state, 0, shots=4096, generator=torch.Generator().manual_seed(2027))
    assert probability.requires_grad and not raw.requires_grad
    gradient = torch.autograd.grad((raw.cos() * probability.log()).mean(), shift)[0]
    independent = raw.cos() * (raw - shift.detach()) / vacuum
    torch.testing.assert_close(gradient, independent.mean(), atol=1e-10, rtol=1e-10)
    expected = -math.exp(-vacuum / 2) * math.sin(shift.item())
    assert abs(gradient - expected) < 5 * independent.std() / math.sqrt(len(raw))


def test_perfect_detector_forward_derivative():
    state = DisplacementPosition(torch.tensor(1.0, dtype=torch.double), 2, 0)(dq.BargmannState('vac', nmode=2).double())

    def density(t):
        return condition_homodyne(state, 0, 0.0, detector=HomodyneDetector(efficiency=t))[1]

    one = torch.ones((), dtype=torch.double)
    probability, derivative = torch.func.jvp(density, (one,), (one,))
    torch.testing.assert_close(derivative, -probability * 2 * dqp.kappa**2 / dqp.hbar)


def test_single_precision_odd_cat_node_and_negative_marginal():
    from deepquantum.photonic._gaussian_sum import bosonic_to_bargmann

    cat = dqp.CatState(torch.tensor(0.8, dtype=torch.float), torch.tensor(0.0, dtype=torch.float), p=1)
    state = bosonic_to_bargmann(cat).tensor_product(dq.BargmannState('vac').float())
    assert 0 <= homodyne_density(state, 0, 0.0).item() <= 1e-7
    _, p, raw = sample_homodyne(state, 0, generator=torch.Generator().manual_seed(29))
    torch.testing.assert_close(p, homodyne_density(state, 0, raw)[0])
    state.coeff_c.neg_()
    with pytest.raises(ValueError, match='Negative homodyne'):
        homodyne_density(state, 0, 1.0)


def test_detector_jacobian_cannot_return_zero_or_infinite_conditional_density():
    state = dq.BargmannState('vac', nmode=2).float()
    tiny = HomodyneDetector(gain=1e-42)
    with pytest.raises(ValueError, match='raw density'):
        homodyne_density(state, 0, 0.0, detector=tiny)
    with pytest.raises(HomodyneSamplingError, match='raw density') as error:
        sample_homodyne(state, 0, generator=torch.Generator().manual_seed(89), detector=tiny)
    assert error.value.raw_samples.numel() == 1
    sigma = math.sqrt(dqp.hbar) / (2 * dqp.kappa)
    with pytest.raises(ValueError, match='raw density'):
        condition_homodyne(state, 0, 13e10 * sigma, detector=HomodyneDetector(gain=1e10))


@pytest.mark.parametrize('device', ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_gkp_cdf_replays_fixed_readout(device, dtype):
    circuit = dq.QumodeCircuit(3, 'vac', backend='bargmann')
    for wire, label in enumerate(['+i', '+', '0']):
        circuit.gkp(wire, label=label, epsilon=0.6, env_cutoff=0.1)
    circuit.cx([0, 1], 0.7)
    state = circuit.to(device, dtype)()
    detector = HomodyneDetector(0.85, 0.03)
    generator = torch.Generator(device=device).manual_seed(42)
    after, density, raw = sample_homodyne(state, 1, 0.63, generator=generator, detector=detector)
    reference, p = condition_homodyne(state, 1, raw, 0.63, detector=detector)
    assert raw.shape == (1,) and raw.dtype == dtype and raw.device.type == device
    torch.testing.assert_close(density, p)
    torch.testing.assert_close(after.norm(), torch.ones_like(density))
    torch.testing.assert_close(after.to_fock(3), reference.to_fock(3))


def test_adaptive_tail_and_explicit_failure(monkeypatch):
    state = dq.BargmannState([1, 0]).to(torch.double)
    torch.testing.assert_close(homodyne_density(state, 0, 0), torch.zeros(1, 1, dtype=torch.double))
    sigma = math.sqrt(dqp.hbar) / (2 * dqp.kappa)
    offset = torch.tensor(14 * sigma, dtype=torch.double)
    displaced = DisplacementPosition(offset, 2, 0)(state)
    info = {}
    with pytest.raises(ValueError, match='did not converge'):
        sample_homodyne(displaced, 0, max_points=257, diagnostics=info)
    assert info['tail_mass'] > 0.9
    seed = torch.Generator().manual_seed(90)
    _, _, raw = sample_homodyne(displaced, 0, diagnostics=info, generator=seed)
    assert info['half_range'] > offset and info['mass_error'] <= 1e-7
    assert abs(raw - offset) < 5 * sigma
    rng_after_one = seed.get_state()

    def fail(*_):
        raise ValueError('projection failed')

    monkeypatch.setattr(_homodyne, '_project', fail)
    with pytest.raises(HomodyneSamplingError, match='projection failed') as error:
        sample_homodyne(displaced, 0, generator=seed.manual_seed(90))
    torch.testing.assert_close(error.value.raw_samples, raw)
    assert torch.equal(seed.get_state(), rng_after_one)


def test_sampler_does_not_count_allocation_failure_as_a_bad_shot(monkeypatch):
    def fail(*_):
        raise torch.cuda.OutOfMemoryError('projection allocation failed')

    monkeypatch.setattr(_homodyne, '_condition', fail)
    with pytest.raises(torch.cuda.OutOfMemoryError, match='projection allocation'):
        sample_homodyne(dq.BargmannState('vac', nmode=2), 0)


def test_squeezed_comb_against_refined_marginal():
    # A conjugate-quadrature readout needs the interference of distant ket terms.
    circuit = dq.QumodeCircuit(2, 'vac', backend='bargmann')
    circuit.gkp(0, label='+i', epsilon=math.atanh(10**-1.5), env_cutoff=1e-4)
    state = circuit.to(torch.double)()
    phase = math.pi / 2
    diagnostics = {}
    gen = torch.Generator().manual_seed(164)
    out, p, raw = sample_homodyne(state, 0, phase, generator=gen, diagnostics=diagnostics)
    assert diagnostics['points'] > 257 and diagnostics['mass_error'] < 1e-7
    assert out.norm().item() == pytest.approx(1.0)
    torch.testing.assert_close(p, homodyne_density(state, 0, raw, phase)[0], atol=1e-10, rtol=1e-8)
    # The unused mode is vacuum. The independent reference squares a pure one-mode wavefunction.
    source = dq.QumodeCircuit(1, 'vac', backend='bargmann')
    source.gkp(0, label='+i', epsilon=math.atanh(10**-1.5), env_cutoff=1e-4)
    initial = source.to(torch.double)()
    left = -50 * math.sqrt(dqp.hbar) / (2 * dqp.kappa)
    target = torch.rand(1, dtype=torch.double, generator=gen.manual_seed(164))
    for count in (8193, 16385):
        marginal = initial.marginal(0, phase, [left, raw.item()], count, plot=False)
        dx = (raw.item() - left) / (count - 1)
        fine = torch.trapezoid(marginal, dx=dx)
        coarse = torch.trapezoid(marginal[:, ::2], dx=2 * dx)
        torch.testing.assert_close((4 * fine - coarse) / 3, target, atol=1e-7, rtol=0)


def test_invalid_detector_and_sampling_requests():
    for kwargs in [dict(efficiency=0), dict(efficiency=1.1), dict(noise_var=-1), dict(gain=0), dict(bias=math.nan)]:
        with pytest.raises(ValueError):
            HomodyneDetector(**kwargs)
    state = dq.BargmannState('vac', nmode=2)
    gen = torch.Generator().manual_seed(77)
    before = gen.get_state()
    for kwargs in [dict(shots=0), dict(max_points=1), dict(phi=torch.tensor([0.0, 1.0])), dict(tolerance=0)]:
        with pytest.raises(ValueError):
            sample_homodyne(state, 0, generator=gen, **kwargs)
    assert torch.equal(before, gen.get_state())
