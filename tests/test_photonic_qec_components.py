"""Allocation bounds, coherent reductions, CPU/CUDA blocks and local derivatives."""

import math

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic._components import check_expansion, expansion_bytes, grouped_homodyne, reduce_components
from deepquantum.photonic._homodyne import condition_homodyne
from deepquantum.photonic._optics import gaussian_noise, translate
from deepquantum.photonic.bargmann import BargmannPolyExp
from deepquantum.photonic.qec.simulator import DeviceNoise, condition_gkp
from deepquantum.photonic.qec.trajectory import GKPQECSimulator


def joint():
    cir = dqp.QumodeCircuit(3, 'vac', backend='bargmann')
    cir.gkp(0, label='+i', epsilon=0.54, env_cutoff=0.06)
    cir.gkp_bell([1, 2], epsilon=0.54, env_cutoff=0.06)
    return cir()


def test_density_cost_has_auxiliary_axes_and_blocks_before_product(monkeypatch):
    fock = dqp.BargmannState([2, 1, 0]).double()
    k = fock.polyexp
    assert k.naux > 0 and k.nlin == 1
    n = 2 * k.mat_a.shape[-1]
    expected = (n * n + n + math.prod(k.aux_shape) ** 2) * 16 + 8
    assert check_expansion(fock, stage='to_dm', max_bytes=expected, density=True) == expected
    with pytest.raises(MemoryError, match='to_dm'):
        check_expansion(fock, stage='to_dm', max_bytes=expected - 1, density=True)

    def fail(*args, **kwargs):
        raise AssertionError('An over-budget tensor was allocated or a sample was drawn')

    from deepquantum.photonic.qec import simulator

    monkeypatch.setattr(simulator, 'sample_homodyne', fail)
    monkeypatch.setattr(dqp.BargmannState, 'to_dm', fail)
    with pytest.raises(MemoryError, match='measurement'):
        condition_gkp(fock, sigma_eff=0.35, protocol='knill', max_bytes=expected - 1)
    from deepquantum.photonic.qec.trajectory import _auxiliary

    sim = GKPQECSimulator(protocol='steane', max_bytes=100_000, evaluate=False)
    pair = _auxiliary(sim.config)
    monkeypatch.setattr(dqp.BargmannState, 'tensor_product', fail)
    with pytest.raises(MemoryError, match='joint'):
        sim.run(auxiliaries=[pair])


def test_source_budget_before_forward(monkeypatch):
    cir = dqp.QumodeCircuit(3, 'vac', backend='bargmann')
    cir.gkp(0, label='+', epsilon=0.1)
    cir.gkp_bell([1, 2], epsilon=0.1)
    monkeypatch.setattr(cir, 'forward', lambda *a, **kw: pytest.fail('circuit executed'))
    with pytest.raises(MemoryError, match='input sources'):
        condition_gkp(cir, None, protocol='knill', max_bytes=10000, sigma_eff=0.35)


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
@pytest.mark.parametrize('dm', [True, False])
def test_grouped_batch_respects_individual_state_and_gradients(device, dm):
    a = dqp.BargmannState('vac', nmode=2).double().to(device)
    b = translate(a, 0, 0, 0.27)
    c = dqp.BargmannState([1, 0]).double().to(device)
    states = [a, c, b, a]
    if dm:
        states = [s.to_dm() for s in states]
    budget = max(expansion_bytes(s, density=True, extra=4) for s in states)
    values = torch.tensor([0.11, -0.18, 0.27, -0.43], device=device, dtype=torch.double, requires_grad=True)
    angles = values.new_tensor([0.0, 0.3, math.pi / 2, 0.6])
    ref = [condition_homodyne(s, 0, x, phi) for s, x, phi in zip(states, values, angles, strict=True)]
    split, report = grouped_homodyne(states, 0, values, angles, max_bytes=budget)
    whole, groups = grouped_homodyne(states, 0, values, angles)
    with pytest.raises(ValueError, match='phi'):
        grouped_homodyne(states, 0, values, angles[:2])
    assert len(report) > len(groups) == 2 and all(g['bytes'] <= budget for g in report)
    assert groups[0]['shared'] and groups[0]['indices'] == (0, 2, 3)
    for results in (split, whole):
        for (st, p), (t, q) in zip(results, ref, strict=True):
            torch.testing.assert_close(p, q)
            torch.testing.assert_close(st.to_fock(4), t.to_fock(4))

    def gradient(batch):
        return torch.autograd.grad(sum(p.sum() for _, p in batch), values)[0]

    torch.testing.assert_close(gradient(split), gradient(whole))


def test_loss_endpoint_gradients_follow_each_source_and_batch_row():
    power = torch.zeros(2, dtype=torch.double, requires_grad=True)
    states = []
    for i in range(2):
        reference = dqp.BargmannState('vac', cutoff=3 + i).double()
        signal = translate(reference, 0, 0, 1.0)
        states.append(reference.tensor_product(gaussian_noise(signal, 0, power[i])))
    # A coherent signal displaced by one unit has mean photon number T * kappa^2 / hbar.
    expected = torch.full_like(power, dqp.kappa**2 / dqp.hbar)
    total = sum(state.photon_number_mean_var()[0].sum() for state in states)
    torch.testing.assert_close(torch.autograd.grad(total, power, retain_graph=True)[0], expected)
    conditioned, _ = grouped_homodyne(states, 0, [0.0, 0.0])
    total = sum(state.photon_number_mean_var()[0].sum() for state, _ in conditioned)
    torch.testing.assert_close(torch.autograd.grad(total, power)[0], expected)
    assert [state.cutoff for state, _ in conditioned] == [3, 4]


@pytest.mark.parametrize('mode', ['zero', 'coincident', 'prune'])
def test_reduction_preserves_forward_and_reverse_derivatives(mode):
    def mean(x):
        a = torch.zeros(1, 2, 1, 1, dtype=torch.cdouble)
        one, zero = torch.ones_like(x), torch.zeros_like(x)
        if mode == 'zero':
            b, c = [zero, one], [one, x]
        elif mode == 'coincident':
            b, c = [zero, x], [one, one]
        else:
            b, c = [x, one], [one, one * 1e-14]
        kernel = BargmannPolyExp(a, torch.stack(b).reshape(1, 2, 1).to(a), torch.stack(c)[None].to(a))
        state, _ = reduce_components(dqp.BargmannState(kernel))
        return state.quadrature_mean(0)[0, 0, 0]

    x = torch.zeros((), dtype=torch.double)
    expected = x.new_tensor(math.sqrt(dqp.hbar) / dqp.kappa * (0.5 if mode == 'coincident' else 1))
    _, tangent = torch.func.jvp(mean, (x,), (torch.ones_like(x),))
    torch.testing.assert_close(tangent, expected)
    torch.testing.assert_close(torch.autograd.grad(mean(x.requires_grad_()), x)[0], expected)


@pytest.mark.parametrize('number', [0, 2])
def test_coherent_cancellation_before_pruning_and_auxiliary_preservation(number):
    base = dqp.BargmannState([number]).double()
    k = base.polyexp

    def summed(vector, scales=(30.0, 30.0, 0.0)):
        c = k.coeff_c.expand(1, 3, *k.aux_shape) * k.coeff_c.new_tensor(vector).reshape(1, 3, *([1] * len(k.aux_shape)))
        return base._new(
            BargmannPolyExp._from_tensors(
                k.mat_a.expand(1, 3, -1, -1),
                k.vec_b.expand(1, 3, -1),
                c,
                k.aux_sizes,
                k.mat_a.real.new_tensor([scales]),
            )
        )

    state = summed([1.0, -1.0, 1.0])
    new, log = reduce_components(state, threshold=0.01, max_components=1)
    assert (log.original, log.merged, log.retained) == (3, 1, 1)
    assert new.polyexp.aux_sizes == k.aux_sizes
    torch.testing.assert_close(new.to_fock(5), base.to_fock(5))
    with pytest.raises(ValueError, match='cancelled'):
        reduce_components(summed([1.0, -1.0, 0.0]))
    # The smaller term must survive even when it is between two opposite peaks.
    for scale in (50.0, 1000.0):
        state = summed([1.0, 1.0, -1.0], (scale, 0.0, scale))
        new, log = reduce_components(state, threshold=None)
        assert log.mass_before_normalizing == pytest.approx(1.0)
        torch.testing.assert_close(new.to_fock(5), base.to_fock(5))


def test_real_grid_approximation_and_mixed_safety():
    input_state = joint()
    out, _ = condition_gkp(input_state, (0.14, 0.11), protocol='knill', sigma_eff=0.35)
    exact, log = reduce_components(out, threshold=None)
    assert log.retained <= log.original
    torch.testing.assert_close(out.to_fock(8), exact.to_fock(8))
    approx, report = reduce_components(out, threshold=None, max_components=1)
    assert report.retained == 1
    assert approx.norm().item() == pytest.approx(1.0)
    assert torch.isfinite((approx.to_fock(8) - exact.to_fock(8)).abs().max())
    with pytest.raises(MemoryError, match='positivity'):
        reduce_components(out.to_dm(), max_components=1)


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
def test_direct_and_chunked_match_full_gradient(monkeypatch, protocol):
    from deepquantum.photonic import _homodyne

    state = joint()

    def forward():
        raw = torch.tensor([0.14, 0.11], dtype=torch.double, requires_grad=True)
        out, r = condition_gkp(state, raw, protocol=protocol, sigma_eff=0.35)
        value = out.to_fock(3).abs().square().sum() + r.densities.prod()
        return r.densities, out.to_fock(5), torch.autograd.grad(value, raw)[0]

    direct = forward()
    monkeypatch.setattr(_homodyne, '_block_size', lambda *args: 41)
    blocked = forward()
    torch.testing.assert_close(blocked, direct, atol=1e-9, rtol=1e-8)


def test_gradient_through_damping_loss_and_reading():
    state = dqp.BargmannState('vac', nmode=3).double()

    def physical(x):
        noise = DeviceNoise(gate_eta=x[1])
        out, r = condition_gkp(state, x[2:], protocol='steane', sigma_eff=0.35, damping=(x[0], 0.89), noise=noise)
        return out.quadrature_mean(0).sum() + r.densities.prod()

    x = torch.tensor([0.79, 0.96, 0.32, -0.17], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(physical, (x,), rtol=1e-4, atol=1e-7)
    assert torch.autograd.grad(physical(x), x)[0].abs().min() > 1e-6


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
def test_batched_random_streams_and_fixed_sample_cuda(protocol):
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    options = dict(protocol=protocol, num_rounds=2, strategy='fukui')
    readings = [(0.16, 0.13), (-0.03, 0.15)]
    cpu = GKPQECSimulator(**options).run(outcomes=readings).trajectories[0]
    cuda = GKPQECSimulator(**options, device='cuda').run(outcomes=readings).trajectories[0]
    torch.testing.assert_close(
        cpu.readout['measurement'].rho, cuda.readout['measurement'].rho.cpu(), atol=1e-7, rtol=1e-7
    )
    for r, s in zip(cpu.rounds, cuda.rounds, strict=True):
        torch.testing.assert_close(r.densities, s.densities.cpu(), atol=1e-8, rtol=1e-8)
        torch.testing.assert_close(r.p_error, s.p_error.cpu())


@pytest.mark.parametrize('mode', ['frame', 'active'])
def test_gradient_survives_runtime_snapshot_and_terminal_readout(mode):
    def objective(param):
        gain = param.sigmoid()
        sim = GKPQECSimulator(protocol='steane', feedback_mode=mode, damping=(gain, gain))
        run = sim.run(outcomes=[(0.1, 0.2)])
        assert run.resolved_config['damping'][0] == gain.detach().item()
        return run.trajectories[0].readout['overlap']

    x = torch.tensor(0.4, dtype=torch.double, requires_grad=True)
    gradient = torch.autograd.grad(objective(x), x)[0]
    eps = 1e-5
    expected = (objective(x.detach() + eps) - objective(x.detach() - eps)) / (2 * eps)
    assert abs(gradient) > 1e-5
    torch.testing.assert_close(gradient, expected, rtol=1e-4, atol=1e-9)


def test_exact_zero_terms_removed_before_steane_product():
    # A |0> comb uses the common source grid; zero-weight odd peaks are not
    # independent resources. The reduced product fits without changing the cutoff.
    sim = GKPQECSimulator(protocol='steane', max_bytes=400_000, evaluate=False)
    t = sim.run(outcomes=[(0.21, -0.1)]).trajectories[0]
    info = t.diagnostics[0]
    assert info['auxiliary_reduction'].original == 9 and info['auxiliary_reduction'].retained == 3
    assert info['joint_bytes'] < 400_000
    c = dqp.QumodeCircuit(3, 'vac', backend='bargmann')
    for i, label in enumerate(('0', '+', '0')):
        c.gkp(i, label=label, epsilon=0.54, env_cutoff=0.06)
    ref, r = condition_gkp(c, (0.21, -0.1), protocol='steane', recovery='frame', sigma_eff=0.35)
    torch.testing.assert_close(t.rounds[0].densities, r.densities)
    torch.testing.assert_close(ref.to_fock(8), t.state.to_fock(8))
