import io
import math

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic._gaussian_sum import bargmann_to_bosonic, bosonic_to_bargmann


def _probe(ket, density):
    # Test pure-state overlap independently of the analytic Gaussian integrals.
    psi = ket.to_fock(40)[0]
    rho = density.to_fock(40)[0]
    assert abs(psi[:34].abs().square().sum().item() - 1) < 1e-9
    assert abs(rho[:34, :34].trace().item() - 1) < 1e-9
    assert abs((psi.conj() @ rho @ psi).item() - 1) < 1e-8
    torch.testing.assert_close(ket.quadrature_moments(), density.quadrature_moments(), atol=1e-7, rtol=0)


@pytest.mark.parametrize('label', ['0', '1', '+', '-', '+i', '-i', 'bloch', 'qunaught'])
def test_t01_signed_grid_and_independent_ket(label):
    eps = torch.tensor(0.45, dtype=torch.double)
    rng = torch.Generator().manual_seed(1207)
    angles = torch.rand(2, generator=rng, dtype=torch.double) * torch.pi

    def prepare(backend, threshold):
        source = dqp.QumodeCircuit(1, 'vac', backend=backend)
        kwargs = {'amp_cutoff' if backend == 'bosonic' else 'env_cutoff': threshold}
        if label == 'qunaught':
            source.qunaught(0, epsilon=eps, **kwargs)
        elif label == 'bloch':
            source.gkp(0, theta=angles[0], phi=angles[1], epsilon=eps, **kwargs)
        else:
            source.gkp(0, label=label, epsilon=eps, **kwargs)
        return source.sources['0']

    ket = prepare('bargmann', 1e-12)
    signed = prepare('bosonic', 1e-12)
    dm = bosonic_to_bargmann(signed)
    for earlier, refined in [(prepare('bargmann', 1e-10), ket), (bosonic_to_bargmann(prepare('bosonic', 1e-10)), dm)]:
        torch.testing.assert_close(earlier.quadrature_moments(), refined.quadrature_moments(), atol=1e-7, rtol=0)
    _probe(ket, dm)
    signed_again = bargmann_to_bosonic(dm)
    torch.testing.assert_close(signed_again.weight, signed.weight)
    torch.testing.assert_close(signed_again.mean, signed.mean)
    torch.testing.assert_close(signed_again.cov, signed.cov.expand_as(signed_again.cov))
    _probe(ket, bosonic_to_bargmann(bargmann_to_bosonic(ket)))


@pytest.mark.parametrize('hbar,kappa', [(2.0, 2**-0.5), (1.0, 0.6)])
def test_complex_interference_and_gradients(monkeypatch, hbar, kappa):
    monkeypatch.setattr(dqp, 'hbar', hbar)
    monkeypatch.setattr(dqp, 'kappa', kappa)
    radius = torch.tensor(0.72, dtype=torch.double, requires_grad=True)
    phase = torch.tensor(0.46, dtype=torch.double)
    cat = dqp.CatState(radius, phase, p=1)
    dm = bosonic_to_bargmann(cat)
    amplitude = radius * torch.exp(1j * phase)
    n = torch.arange(14, dtype=torch.double)
    ket = (1 - (-1) ** n) * amplitude**n * torch.exp(-0.5 * (radius.square() + torch.lgamma(n + 1)))
    ket = ket / torch.sqrt(2 * (1 - torch.exp(-2 * radius.square())))
    torch.testing.assert_close(dm.to_fock(14)[0], ket[:, None] * ket.conj()[None, :], atol=1e-11, rtol=0)
    mean = bosonic_to_bargmann(bargmann_to_bosonic(dm)).photon_number_mean_var()[0]
    expected = radius.square() / torch.tanh(radius.square())
    torch.testing.assert_close(torch.autograd.grad(mean, radius), torch.autograd.grad(expected, radius))


def test_batched_correlated_mixture():
    cov = torch.eye(4, dtype=torch.double).repeat(2, 2, 1, 1) * 1.4
    cov[:, 0, 0, 1] = cov[:, 0, 1, 0] = 0.12
    means = torch.linspace(-0.4, 0.7, 16, dtype=torch.double).reshape(2, 2, 4, 1)
    weights = torch.tensor([[0.3, 0.7], [0.4, 0.6]], dtype=torch.double)
    dm = bosonic_to_bargmann(dqp.BosonicState([cov, means, weights]))
    expected_mean = (means * weights[..., None, None]).sum(1)
    residual = means - expected_mean[:, None]
    expected_cov = ((cov + residual @ residual.mT) * weights[..., None, None]).sum(1)
    torch.testing.assert_close(dm.quadrature_moments(), (expected_cov, expected_mean))
    restored = bargmann_to_bosonic(dm)
    torch.testing.assert_close(restored.cov, cov)
    torch.testing.assert_close(restored.weight.real, weights)
    torch.testing.assert_close(restored.mean.real, means)


def test_archive_with_derivative_axes_and_scale_cannot_be_flattened():
    cir = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
    cir.gkp(0, label='+i', epsilon=0.4)
    cir.bs([0, 1], inputs=[0.21, 0.0])
    cir()
    state, _ = cir.post_select([1], [2])
    scale = state.mat_a.real.new_full(state.vec_b.shape[:2], 3)
    kernel = dqp.BargmannPolyExp(state.mat_a, state.vec_b, state.coeff_c * math.exp(-3))
    kernel.log_scale = scale
    state = dqp.BargmannState(kernel)
    assert state.polyexp.naux and state.polyexp.log_scale.abs().max() > 0
    with pytest.raises(ValueError, match='Derivative'):
        bargmann_to_bosonic(state)
    snapshot = io.BytesIO()
    torch.save((state.nmode, state.den_mat, state.polyexp.aux_sizes, state.state_dict()), snapshot)
    snapshot.seek(0)
    nmode, dm, sizes, tensors = torch.load(snapshot, weights_only=True)
    kernel = dqp.BargmannPolyExp(tensors['mat_a'], tensors['vec_b'], tensors['coeff_c'], aux_sizes=sizes)
    kernel.log_scale = tensors['_log_scale']
    restored = dqp.BargmannState(kernel, nmode, den_mat=dm)
    torch.testing.assert_close(restored.to_fock(20), state.to_fock(20))
    torch.testing.assert_close(restored.quadrature_moments(), state.quadrature_moments())
    from deepquantum.photonic._homodyne import condition_homodyne

    joint = restored.tensor_product(dqp.BargmannState().double()).reorder([1, 0])
    conditional, _ = condition_homodyne(joint, 0, 0.21)
    torch.testing.assert_close(conditional.to_fock(20), state.to_fock(20))


def test_unrepresentable_gaussian_covariance_keeps_original():
    with pytest.raises(MemoryError, match='projector'):
        bargmann_to_bosonic(dqp.GKPStateBargmann(0.0, 0.0, 0.3), max_bytes=1)
    a = torch.tensor([[[[0.0, 0.1j], [0.1j, 0.0]]]], dtype=torch.cdouble)
    poly = dqp.BargmannPolyExp(a, a[..., 0] * 0, a[..., 0, 0] + 1)
    with pytest.raises(ValueError, match='Complex covariances'):
        bargmann_to_bosonic(dqp.BargmannState(poly, den_mat=True))


def test_t01_high_squeezing_grid_convergence():
    epsilon = torch.tensor(math.atanh(10 ** (-1.5)), dtype=torch.double)
    grid = dqp.GKPStateBosonic(math.pi / 2, -math.pi / 2, epsilon, amp_cutoff=1e-13)
    dm = bosonic_to_bargmann(grid)
    ket = dqp.GKPStateBargmann(math.pi / 2, -math.pi / 2, epsilon, env_cutoff=1e-10)
    torch.testing.assert_close(ket.quadrature_moments(), dm.quadrature_moments(), atol=1e-7, rtol=0)
    torch.testing.assert_close(bargmann_to_bosonic(dm).weight, grid.weight)
    with pytest.raises(ValueError, match='range'):
        bargmann_to_bosonic(ket)
