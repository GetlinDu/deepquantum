"""Fixed quadrature outcomes and retained Bargmann states."""

import math

import pytest
import torch

import deepquantum as dq
import deepquantum.photonic as dqp
from deepquantum.photonic._homodyne import condition_homodyne


@pytest.mark.parametrize('hbar,kappa', [(1.0, 2**-0.5), (2.0, 2**-0.5), (2.0, 0.3)])
@pytest.mark.parametrize('den_mat', [False, True])
def test_hermite_projection_and_wire_order(monkeypatch, hbar, kappa, den_mat):
    monkeypatch.setattr(dqp, 'hbar', hbar)
    monkeypatch.setattr(dqp, 'kappa', kappa)
    # The middle mode is entangled with two distinguishable spectator states.
    # Keep the input unnormalized to test the density convention.
    ket = torch.zeros((2, 2, 2), dtype=torch.cdouble)
    ket[0, 0, 1], ket[1, 1, 0] = 0.4, 0.7j
    state = dq.BargmannState(ket, nmode=3, cutoff=2)
    if den_mat:
        state = state.to_dm()
    samples = torch.tensor([-0.4, 0.1, 0.6], dtype=torch.double)
    angles = torch.tensor([0.0, 0.36, math.pi / 2], dtype=torch.double)
    retained, density = condition_homodyne(state=state, wire=1, sample=samples, phi=angles)
    assert retained.nmode == retained.cutoff == 2
    assert retained.den_mat == den_mat
    sigma = math.sqrt(hbar) / (2 * kappa)
    vacuum = torch.exp(-0.25 * (samples / sigma).square()) / (2 * math.pi * sigma**2) ** 0.25
    first = (samples / sigma) * torch.exp(-1j * angles) * vacuum
    reference = vacuum[:, None, None] * ket[:, 0] + first[:, None, None] * ket[:, 1]
    expected = reference.abs().square().sum((1, 2))
    torch.testing.assert_close(density, expected, rtol=1e-12, atol=1e-14)
    reference = reference / expected.sqrt()[:, None, None]
    if den_mat:
        reference = torch.einsum('bij,bkl->bijkl', reference, reference.conj())
    torch.testing.assert_close(retained.to_fock(), reference, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(retained.norm(), torch.ones_like(expected))


@pytest.mark.parametrize('lossy', [False, True])
def test_heralded_state_and_nonselective_average(lossy):
    circuit = dq.QumodeCircuit(3, 'vac', backend='gaussian')
    circuit.s2([0, 2], 0.4)
    circuit.bs([0, 1], [0.6, 0.25])
    if lossy:
        circuit.loss_t(0, 0.8)
    circuit.to(torch.double)
    circuit()
    state, _ = circuit.post_select([2], [1])
    assert state.den_mat == lossy and state.polyexp.naux > 0
    sigma = math.sqrt(dqp.hbar) / (2 * dqp.kappa)
    samples = torch.linspace(-9 * sigma, 9 * sigma, 81, dtype=torch.double)
    retained, density = condition_homodyne(state, 0, samples, 0.43)
    assert retained.polyexp.aux_sizes == state.polyexp.aux_sizes
    reference = state.marginal(0, 0.43, 9 * sigma, len(samples), plot=False)[0]
    torch.testing.assert_close(density, reference, atol=1e-12, rtol=1e-10)
    conditional = retained.to_dm().to_fock(3)
    integrated = torch.trapezoid(conditional * density[:, None, None], samples, dim=0)
    torch.testing.assert_close(integrated, state.partial_trace(0).to_fock(3)[0], atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize('den_mat', [False, True])
def test_two_conditional_measurements_commute(den_mat):
    circuit = dq.QumodeCircuit(3, 'vac', backend='bargmann', den_mat=den_mat)
    circuit.s2([0, 1], 0.45)
    circuit.bs([1, 2], [0.61, -0.23])
    if den_mat:
        circuit.loss_t(1, 0.82)
    circuit.to(torch.double)
    state = circuit()
    x = torch.tensor([0.32, -0.27], dtype=torch.double)
    first, px = condition_homodyne(state, 0, x)
    forward, py_given_x = condition_homodyne(first, 0, -0.4, math.pi / 2)
    other, py = condition_homodyne(state, 1, -0.4, math.pi / 2)
    reverse, px_given_y = condition_homodyne(other, 0, x)
    torch.testing.assert_close(px * py_given_x, py * px_given_y, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(forward.to_fock(8), reverse.to_fock(8), atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(forward.norm(), torch.ones_like(px))


def test_high_squeezing_bell_interference():
    cir = dq.QumodeCircuit(2, 'vac', backend='bargmann')
    cir.gkp_bell([0, 1], epsilon=torch.tensor(math.atanh(10**-1.6), dtype=torch.double))
    bell = cir()
    dm = bell.to_dm()
    assert dm.polyexp.log_scale is not None and dm.polyexp.log_scale.abs().max() > 0
    phi = 0.38
    expected = bell.marginal(1, phi, [0.26, 0.64], 2, plot=False)[0]
    x = torch.tensor([0.26, 0.64], dtype=torch.double)
    ket, pk = condition_homodyne(bell, 1, x, phi)
    mixed, pm = condition_homodyne(dm, 1, x, phi)
    for density in (pk, pm):
        torch.testing.assert_close(density, expected, atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(ket.to_dm().to_fock(6), mixed.to_fock(6), atol=1e-10, rtol=1e-8)


def test_conditional_gradients():
    ket = torch.tensor([[1, 0], [0, 0.2j]], dtype=torch.cdouble)
    state = dq.BargmannState(ket, nmode=2)

    def readout(x, phi):
        retained, density = condition_homodyne(state, 0, x, phi)
        return density, retained.to_fock(2)

    args = tuple(torch.tensor(v, dtype=torch.double, requires_grad=True) for v in (0.41, 0.36))
    assert torch.autograd.gradcheck(readout, args)


@pytest.mark.parametrize('den_mat', [False, True])
def test_unresolved_density(den_mat):
    # A nearly dark fringe has a positive mathematical density but loses the
    # significant digits needed to normalize its retained state in FP64.
    state = dq.BargmannState(
        dqp.BargmannPolyExp(
            torch.zeros(1, 2, 2, 2, dtype=torch.cdouble),
            torch.tensor([[[1, 0], [-1, 0]]], dtype=torch.cdouble),
            torch.tensor([[1, -1]], dtype=torch.cdouble),
        )
    )
    if den_mat:
        state = state.to_dm()
    with pytest.raises(ValueError, match='interference'):
        condition_homodyne(state, 0, 1e-7)
    sigma = math.sqrt(dqp.hbar) / (2 * dqp.kappa)
    vacuum = dq.BargmannState('vac', nmode=2, den_mat=den_mat).to(torch.double)
    with pytest.raises(ValueError, match='underflow'):
        condition_homodyne(vacuum, 0, 38 * sigma)


def test_invalid_outcomes_and_inputs():
    state = dq.BargmannState([1, 0])
    with pytest.raises(ValueError, match='positive density'):
        condition_homodyne(state, 0, torch.tensor([0.0, 0.5]))
    with pytest.raises(ValueError, match='at least two modes'):
        condition_homodyne(dq.BargmannState(), 0, 0)
    with pytest.raises(ValueError, match='wire'):
        condition_homodyne(state, 2, 0)
    with pytest.raises(ValueError, match='batch'):
        condition_homodyne(state, 1, torch.zeros(2), torch.zeros(3))
    for invalid in (math.nan, torch.zeros(2, 2), 0.2j, torch.tensor([True])):
        with pytest.raises(ValueError, match='sample'):
            condition_homodyne(state, 1, invalid)
        with pytest.raises(ValueError, match='phi'):
            condition_homodyne(state, 1, 0.0, invalid)
