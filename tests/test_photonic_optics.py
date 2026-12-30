"""Optical shears, thermal and displacement channels against operator and moment references."""

import math

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from scipy.integrate import quad
from scipy.sparse.linalg import expm_multiply

import deepquantum as dq
import deepquantum.photonic as dqp
from deepquantum.photonic._homodyne import condition_homodyne
from deepquantum.photonic._optics import gaussian_noise, optical_shear, translate


def _two_mode_input():
    circuit = dq.QumodeCircuit(2, 'vac', backend='gaussian')
    circuit.s2([0, 1], r=0.47, theta=0.32)
    circuit.d(0, r=0.43, theta=0.7)
    circuit.d(1, r=0.32, theta=0.38)
    circuit.bs([1, 0], inputs=[0.17, -0.25])
    return circuit.to(torch.double)()


def _fock_exponential(ket, gain, cz, cutoff):
    # Exponentiate the bilinear Hamiltonian directly in an enlarged Hilbert space.
    a = sp.diags(np.sqrt(np.arange(1, cutoff)), 1)
    q, p = a + a.T, 1j * (a.T - a)
    generator = 0.5j * gain * sp.kron(q, q if cz else -p, format='csr')
    padded = np.pad(ket.numpy(), ((0, cutoff - 2), (0, cutoff - 2)))
    result = expm_multiply(generator, padded.flatten()).reshape(cutoff, cutoff)
    return torch.from_numpy(result[:4, :4])


@pytest.mark.parametrize('gain', [-1.0, 1.0])
@pytest.mark.parametrize('cz', [False, True])
def test_shear_fock_convergence_and_inverse(gain, cz):
    ket = torch.randn((2, 2), generator=torch.Generator().manual_seed(497), dtype=torch.cdouble)
    ket /= ket.norm()
    smaller = _fock_exponential(ket, gain, cz, 20)
    reference = _fock_exponential(ket, gain, cz, 24)
    torch.testing.assert_close(smaller, reference, atol=1e-11, rtol=1e-11)
    op = (dqp.ControlledZ if cz else dqp.ControlledX)(torch.tensor(gain, dtype=torch.double), cutoff=7)
    fock = op(torch.nn.functional.pad(ket, (0, 5, 0, 5))[None])
    torch.testing.assert_close(fock[0, :4, :4], reference, atol=1e-10, rtol=1e-10)
    initial = dq.BargmannState(ket, nmode=2)
    result = optical_shear(initial, [0, 1], gain, cz=cz)
    torch.testing.assert_close(result.to_fock(4)[0], reference, atol=1e-11, rtol=1e-11)
    recovered = optical_shear(result, [0, 1], -gain, cz=cz)
    torch.testing.assert_close(recovered.to_fock(2)[0], ket, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize('event', ['pnrd', 'threshold'])
@pytest.mark.parametrize('cz', [True, False])
def test_heralded_shear_conditional_state_and_gradient(event, cz):
    circuit = dq.QumodeCircuit(3, 'vac', backend='bargmann')
    circuit.s2([0, 2], r=0.4, theta=0.3)
    circuit.bs([0, 1], inputs=[0.7, -0.8])
    circuit.to(torch.double)()
    state, _ = circuit.post_select([2], [1], detector=event)
    gain = torch.tensor(-0.8, dtype=torch.double, requires_grad=True)
    direct = (dqp.ControlledZ if cz else dqp.ControlledX)(gain, wires=[1, 0])(state)
    optical = optical_shear(state, [1, 0], gain, cz=cz)
    torch.testing.assert_close(optical.to_fock(3), direct.to_fock(3), rtol=1e-10, atol=1e-11)
    results = []
    for output in (direct, optical):
        remaining, p = condition_homodyne(output, 1, 0.31, 0.72)
        covariance, mean = remaining.quadrature_moments()
        value = p.sum() + covariance.sum()
        results.append((p, covariance, mean, torch.autograd.grad(value, gain)[0]))
    torch.testing.assert_close(results[0], results[1], rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize('cz', [False, True])
@pytest.mark.parametrize('transmission', [0.0, 0.74, 1.0])
def test_opa_distributed_noise_and_backend_agreement(cz, transmission):
    cov, mean = _two_mode_input()
    state = dq.BargmannState([cov, mean], den_mat=True)
    gain = 0.85
    result = optical_shear(state, [0, 1], gain, cz=cz, transmittance=transmission)
    gate = (dqp.ControlledZ if cz else dqp.ControlledX)(mean.new_tensor(gain))
    ideal_cov, ideal_mean = gate([cov, mean])
    weight = cov.new_ones(1, 1)
    bosonic = gate([cov[:, None], mean[:, None].to(torch.cdouble), weight])
    torch.testing.assert_close(bosonic[0][:, 0], ideal_cov)
    torch.testing.assert_close(bosonic[1][:, 0].real, ideal_mean)
    torch.testing.assert_close(bosonic[2], weight)

    # Integrate vacuum injection along the amplifier length, independently of the channel kernel.
    v0 = dqp.hbar / (4 * dqp.kappa**2)
    r = math.asinh(gain / 2)
    last = math.atan(gain / 2) / 2 - math.pi / 4
    c, s = math.cos(last), math.sin(last)
    mixer = cov.new_tensor([[c, -s], [s, c]])
    transform = torch.block_diag(mixer, mixer)
    if cz:
        transform = transform[[0, 3, 2, 1]] * cov.new_tensor([[1], [-1], [1], [1]])

    def integral(strength):
        if transmission == 0:
            return v0
        attenuation = -math.log(transmission)
        return v0 * attenuation * quad(lambda u: math.exp((-attenuation + 2 * strength) * u), 0, 1)[0]

    variances = cov.new_tensor([integral(strength) for strength in (-r, r, r, -r)])
    distributed = transform @ variances.diag() @ transform.T
    expected = (transmission * ideal_cov + distributed, math.sqrt(transmission) * ideal_mean)
    torch.testing.assert_close(result.quadrature_moments(), expected, rtol=1e-10, atol=1e-11)
    concentrated = gaussian_noise(gaussian_noise(gate(state), 0, transmission), 1, transmission)
    difference = (concentrated.quadrature_moments()[0] - expected[0]).abs().max()
    if 0 < transmission < 1:
        assert difference > 0.01
    else:
        assert difference < 1e-11


@pytest.mark.parametrize('eta', [0.0, 0.63, 1.0])
@pytest.mark.parametrize('hbar, kappa', [(1.0, 2**-0.5), (2.0, 0.62)])
def test_thermal_displacement_and_cross_correlations(monkeypatch, eta, hbar, kappa):
    monkeypatch.setattr(dqp, 'hbar', hbar)
    monkeypatch.setattr(dqp, 'kappa', kappa)
    cov, mean = _two_mode_input()
    state = dq.BargmannState([cov, mean], den_mat=True)
    v0 = hbar / (4 * kappa**2)
    local = [1, 3]
    field = cov.new_tensor([1, math.sqrt(eta), 1, math.sqrt(eta)])
    attenuated_cov = field.diag() @ cov @ field.diag()
    attenuated_mean = field[:, None] * mean
    thermal = 0.43
    variance = cov.new_tensor([0.12, 0.03])
    noise = cov.new_zeros(4)
    noise[local] = (1 - eta) * (2 * thermal + 1) * v0 + variance
    output = gaussian_noise(state, 1, eta, thermal, variance)
    torch.testing.assert_close(output.quadrature_moments(), (attenuated_cov + noise.diag(), attenuated_mean))
    bare_loss = gaussian_noise(state, 1, eta)
    native = dqp.PhotonLoss(mean.new_tensor(eta), 2, 1, convention='t')
    torch.testing.assert_close(bare_loss.to_fock(3), native(state).to_fock(3))
    for axis in (0, 1):
        shifted = translate(state, 1, axis, -0.28, eta)
        expected_mean = attenuated_mean.clone()
        expected_mean[0, local[axis], 0] -= 0.28
        noise[local] = (1 - eta) * v0
        torch.testing.assert_close(shifted.quadrature_moments(), (attenuated_cov + noise.diag(), expected_mean))
    if eta == 1:
        assert bare_loss is state


@pytest.mark.parametrize('eta', [0.0, 0.57, 1.0])
def test_thermal_and_drive_endpoint_slopes(eta):
    state = dq.BargmannState([1, 0]).to(torch.double)
    t = torch.tensor(eta, dtype=torch.double, requires_grad=True)
    mixed = gaussian_noise(state, 0, t, thermal=0.25, variance=(0.1, 0.2))
    shifted = translate(state, 0, 1, -0.13, t)
    v0 = dqp.hbar / (4 * dqp.kappa**2)
    for output, slope in [(mixed, 1.5 * v0), (shifted, 2 * v0)]:
        assert output.den_mat
        torch.testing.assert_close(output.norm(), torch.ones(1, dtype=torch.double))
        variance = output.quadrature_moments()[0][0, 0, 0]
        torch.testing.assert_close(torch.autograd.grad(variance, t)[0], t.new_tensor(slope))
    if eta == 0:
        with pytest.raises(ValueError, match='singular power derivative'):
            optical_shear(state, [0, 1], transmittance=t)
    # With the pumps off, one common loss changes both the variance and the cross covariance.
    attenuated = optical_shear(state, [0, 1], gain=0, transmittance=t)
    variance = attenuated.quadrature_moments()[0][0, 0, 0]
    torch.testing.assert_close(torch.autograd.grad(variance, t)[0], t.new_tensor(2 * v0))
    cov, mean = _two_mode_input()
    paired = optical_shear(dq.BargmannState([cov, mean], den_mat=True), [0, 1], gain=0, transmittance=t)
    correlation = paired.quadrature_moments()[0][0, 0, 1]
    torch.testing.assert_close(torch.autograd.grad(correlation, t)[0], cov[0, 0, 1])


def test_thermal_channel_matches_fock_environment():
    eta, nbar = 0.43, 0.22
    ket = np.array([0.6, 0.8j])

    def reference(cutoff):
        # Mix the non-Gaussian signal with a thermal environment and trace the latter.
        a = sp.diags(np.sqrt(np.arange(1, cutoff)), 1)
        exchange = sp.kron(a, a.T, format='csr')
        generator = math.acos(math.sqrt(eta)) * (exchange - exchange.T)
        weights = (nbar / (1 + nbar)) ** np.arange(cutoff) / (1 + nbar)
        signal = np.pad(ket, (0, cutoff - 2))
        joint = np.kron(signal[:, None], np.diag(weights**0.5))
        amplitudes = expm_multiply(generator, joint).reshape(cutoff, -1)[:4]
        return torch.from_numpy(amplitudes @ amplitudes.conj().T)

    converged = reference(22)
    torch.testing.assert_close(reference(18), converged, atol=1e-11, rtol=1e-10)
    state = dq.BargmannState(torch.from_numpy(ket), nmode=1)
    output = gaussian_noise(state, 0, eta, nbar)
    torch.testing.assert_close(output.to_fock(4)[0], converged, atol=1e-11, rtol=1e-10)


def test_interior_control_gradients():
    state = dq.BargmannState(_two_mode_input(), den_mat=True)

    def experiment(gain, opa, transmission, thermal, variance, shift, drive):
        out = optical_shear(state, [0, 1], gain, transmittance=opa)
        out = gaussian_noise(out, 0, transmission, thermal, (variance, 0.0))
        out = translate(out, 0, 1, shift, drive)
        remaining, p = condition_homodyne(out, 0, 0.32, 0.83)
        return p, *remaining.quadrature_moments()

    args = tuple(
        torch.tensor(x, dtype=torch.double, requires_grad=True) for x in (0.93, 0.88, 0.76, 0.23, 0.08, -0.34, 0.93)
    )
    assert torch.autograd.gradcheck(experiment, args, rtol=1e-4, atol=1e-8)


def test_identity_noise_forward_derivatives():
    state = translate(dq.BargmannState('vac', nmode=2).double(), 0, 0, 1.0)

    def readout(x):
        noisy = gaussian_noise(state, 0, variance=(x, 0.0))
        shifted = translate(state, 0, 0, 0.2, 1 + x)
        return noisy.quadrature_moments()[0][0, 0, 0], shifted.quadrature_mean(0)[0, 0, 0]

    x = torch.zeros((), dtype=torch.double)
    _, derivatives = torch.func.jvp(readout, (x,), (torch.ones_like(x),))
    torch.testing.assert_close(derivatives, (x + 1, x + 0.5))


def test_reject_nonphysical_channels():
    state = dq.BargmannState('vac', nmode=2)
    for kwargs in [dict(eta=-0.1), dict(eta=1.1), dict(thermal=-1), dict(variance=(0, -0.1)), dict(variance=(0,))]:
        with pytest.raises(ValueError):
            gaussian_noise(state, 0, **kwargs)
    for wires, gain in [([0, 0], 1), ([0, 2], 1), ([0, 1], math.nan), ([0, 1], 1j)]:
        with pytest.raises(ValueError):
            optical_shear(state, wires, gain)
    for axis, t in [(2, 0.1), (True, 0.2), (0, -0.1), (1, 1.2)]:
        with pytest.raises(ValueError):
            translate(state, 0, axis, 0.4, t)
