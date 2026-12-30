"""Logical maps and discrete outer noise against independent one-qubit references."""

import json
import math
from dataclasses import replace

import pytest
import torch

import deepquantum as dq
from deepquantum.photonic.qec.channels import LogicalChannel, PauliNoiseModel
from deepquantum.photonic.qec.ideal import logical_vector
from deepquantum.photonic.qec.trajectory import GKPQECSimulator

LABELS = ('0', '1', '+', '-', '+i', '-i')


def _probes(transform):
    states = {}
    for label in LABELS:
        vector = logical_vector(label)
        states[label] = transform(torch.outer(vector, vector.conj()))
    return states


def _runs(**options):
    return {label: GKPQECSimulator(initial_logical=label, **options).run() for label in LABELS}


def test_pauli_noise_block_and_sampling():
    outputs = _probes(lambda rho: 0.99 * rho + 0.01 * rho.flip((0, 1)))
    channel = LogicalChannel.from_probes(outputs, rounds=3, duration_s=0.75, scope='data-4')
    torch.testing.assert_close(channel.ptm, torch.diag(torch.tensor([1, 1, 0.98, 0.98], dtype=torch.double)))
    assert channel.choi.trace().real == pytest.approx(2)
    assert channel.trace_preserving and channel.leakage == pytest.approx(0)
    model = channel.effective_pauli_channel()
    assert model.probabilities == pytest.approx((0.99, 0.01, 0, 0))
    assert (model.rounds, model.duration_s, model.scope) == (3, 0.75, 'data-4')
    loaded = PauliNoiseModel.from_dict(json.loads(json.dumps(model.to_dict(), allow_nan=False)))
    assert loaded == model
    errors = loaded.sample(100_000, generator=torch.Generator().manual_seed(24))
    assert (errors == 1).double().mean() == pytest.approx(0.01, abs=0.002)
    assert (errors <= 1).all()


def test_pauli_order_matches_native_qubit_channel():
    probabilities = (0.53, 0.17, 0.21, 0.09)
    angles = torch.tensor(probabilities, dtype=torch.double).sqrt().asin()
    channel = LogicalChannel.from_probes(_probes(dq.Pauli(inputs=angles)))
    with torch.device('meta'):
        assert channel.effective_pauli_channel().probabilities == pytest.approx(probabilities)


def test_optional_stim_pauli_location():
    stim = pytest.importorskip('stim')
    circuit = stim.Circuit()
    model = PauliNoiseModel((0.99, 0.01, 0, 0))
    model.append_to_stim(circuit, 1)
    circuit.append('M', [0, 1])
    samples = circuit.compile_sampler(seed=309).sample(100_000)
    assert not samples[:, 0].any()
    assert samples[:, 1].mean() == pytest.approx(0.01, abs=0.002)


def test_stim_matches_pure_pauli_channels_in_both_bases():
    stim = pytest.importorskip('stim')
    # Each pair contains the same fault on |0> and |+>, measured in Z and X.
    circuit = stim.Circuit('H 1 3 5 7')
    for index in range(4):
        p = tuple(int(k == index) for k in range(4))
        noise = PauliNoiseModel(p)
        assert noise.sample(1).item() == index
        noise.append_to_stim(circuit, 2 * index)
        noise.append_to_stim(circuit, 2 * index + 1)
    circuit += stim.Circuit('H 1 3 5 7\nM 0 1 2 3 4 5 6 7')
    assert circuit.compile_sampler().sample(1).tolist() == [[0, 0, 1, 0, 1, 1, 0, 1]]


def test_complex_channel_and_explicit_twirl():
    phase = torch.diag(torch.tensor([1, 1j], dtype=torch.cdouble))
    outputs = _probes(lambda rho: phase @ rho @ phase.mH)
    channel = LogicalChannel.from_probes(outputs)
    loaded = LogicalChannel.from_dict(json.loads(json.dumps(channel.to_dict(), allow_nan=False)))
    vector = torch.tensor([1, 0, 0, 1j], dtype=torch.cdouble)
    torch.testing.assert_close(loaded.choi, torch.outer(vector, vector.conj()))
    assert loaded.ptm[2, 1] == pytest.approx(1.0)
    assert loaded.ptm[1, 2] == pytest.approx(-1.0)
    with pytest.raises(ValueError, match='twirl'):
        loaded.effective_pauli_channel()
    twirled = loaded.effective_pauli_channel(twirl=True)
    assert twirled.probabilities == pytest.approx((0.5, 0, 0, 0.5))
    assert twirled.twirl_error == pytest.approx(math.sqrt(2))
    plus = torch.full((2, 2), 0.5, dtype=torch.cdouble)
    torch.testing.assert_close(loaded.apply(plus), outputs['+'])


def test_kraus_input_output_order_nonunital():
    k = torch.tensor([[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=torch.cdouble)
    inputs = _probes(lambda rho: rho)
    outputs = _probes(lambda rho: (k @ rho @ k.mH).sum(0))
    channel = LogicalChannel.from_probes(outputs)
    assert channel.trace_preserving
    assert channel.ptm[3, 0] == pytest.approx(0.36)
    operators = channel.kraus
    for label, rho in inputs.items():
        torch.testing.assert_close(channel.apply(rho), outputs[label])
        torch.testing.assert_close((operators @ rho @ operators.mH).sum(0), outputs[label])


def test_subnormalized_filter_preserves_failure_mass():
    k = torch.diag(torch.tensor([1, math.sqrt(0.5)], dtype=torch.cdouble))
    channel = LogicalChannel.from_probes(_probes(lambda rho: k @ rho @ k.mH))
    assert not channel.trace_preserving
    assert channel.retention == pytest.approx(0.75)
    assert channel.leakage == pytest.approx(0.25)
    for value, mass in enumerate([1, 0.5]):
        rho = torch.zeros(2, 2)
        rho[value, value] = 1
        assert channel.apply(rho).trace().real == pytest.approx(mass)
    with pytest.raises(ValueError, match='trace-preserving'):
        channel.effective_pauli_channel(twirl=True)


def test_rare_branches_still_require_a_consistent_physical_map():
    # An absolute 1e-7 check alone accepts even a transposition at this scale.
    mass = 1e-9
    outputs = _probes(lambda rho: mass * rho)
    channel = LogicalChannel.from_probes(outputs)
    assert channel.retention == pytest.approx(mass, abs=1e-18)
    with pytest.raises(ValueError, match='Opposite'):
        LogicalChannel.from_probes({**outputs, '0': 0.7 * outputs['0']})
    with pytest.raises(ValueError, match='completely positive'):
        LogicalChannel.from_probes({label: rho.mT for label, rho in outputs.items()})
    with pytest.raises(ValueError, match='Hermitian'):
        LogicalChannel.from_probes({label: rho * 1j for label, rho in outputs.items()})
    with pytest.raises(ValueError, match='PTM'):
        LogicalChannel.from_dict(channel.to_dict() | {'ptm': torch.zeros(4, 4).tolist()})


def test_unsupported_packets_and_physical_constraints():
    with pytest.raises(ValueError, match='six'):
        LogicalChannel.from_probes({})
    outputs = _probes(lambda rho: rho)
    with pytest.raises(ValueError, match='Opposite'):
        LogicalChannel.from_probes({**outputs, '1': 0.7 * outputs['1']})
    with pytest.raises(ValueError, match='completely positive'):
        LogicalChannel.from_probes(_probes(lambda rho: rho.mT))
    with pytest.raises(ValueError, match='trace increasing'):
        LogicalChannel.from_probes(_probes(lambda rho: rho * 1.2))
    with pytest.raises(ValueError, match='trace increasing'):
        LogicalChannel(torch.eye(4, dtype=torch.double) * 1e308)
    with pytest.raises(ValueError, match='Hermitian'):
        LogicalChannel.from_probes(_probes(lambda rho: rho * 1j))
    channel = LogicalChannel.from_probes(outputs)
    packet = channel.to_dict()
    for extra in (dict(order='IZXY'), dict(choi_order='output-input'), dict(choi=[]), dict(schema='unknown')):
        with pytest.raises(ValueError):
            LogicalChannel.from_dict(packet | extra)
    with pytest.raises(ValueError, match='PTM'):
        LogicalChannel.from_dict(packet | {'ptm': torch.zeros(4, 4).tolist()})
    with pytest.raises(ValueError):
        PauliNoiseModel.from_dict(packet)
    errors = channel.effective_pauli_channel().to_dict()
    for extra in (dict(correlated=True), dict(order='XYZI'), dict(probabilities=[0, 0.1, -0.1, 1])):
        with pytest.raises(ValueError):
            PauliNoiseModel.from_dict(errors | extra)
    errors.pop('rounds')
    with pytest.raises(ValueError):
        PauliNoiseModel.from_dict(errors)


@pytest.mark.parametrize('value', [(0, 0, 0, 0), (0.5, math.nan, 0.5, 0), (True, 0, 0, 0), torch.eye(4)[0]])
def test_no_invalid_or_posterior_tensor_as_physical_noise(value):
    with pytest.raises(ValueError, match='probability tuple'):
        PauliNoiseModel(value)


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_six_ideal_probes_through_two_rounds(protocol, dtype):
    runs = _runs(protocol=protocol, state='ideal', shots=2, num_rounds=2, period_s=0.4, dtype=dtype)
    channel = LogicalChannel.from_runs(runs)
    assert (channel.rounds, channel.duration_s, channel.shots) == (2, 0.8, 2)
    assert 0 <= channel.leakage < 1e-7
    torch.testing.assert_close(channel.ptm, torch.eye(4, dtype=torch.double))
    # Known Knill byproducts are already settled by logical readout.
    assert channel.effective_pauli_channel().probabilities == pytest.approx((1, 0, 0, 0))


def test_finite_isometry_uses_unnormalized_logical_projection():
    runs = _runs(protocol='memory', isometric=True, data_eta=0.97)
    channel = LogicalChannel.from_runs(runs)
    assert 0 < channel.retention < 1
    for label, rho in _probes(lambda state: state).items():
        expected = runs[label].trajectories[0].readout['measurement'].rho
        torch.testing.assert_close(channel.apply(rho), expected)
    with pytest.raises(ValueError, match='trace-preserving'):
        channel.effective_pauli_channel(twirl=True)


def test_probes_reject_selection_bias_and_mixed_settings():
    runs = _runs(protocol='knill', state='ideal')
    zero = runs['0']
    for update in (
        dict(outcomes=[(0.3, 0.0)]),
        dict(strategy='fukui'),
        dict(state='approximate'),
        dict(external_data=True),
        dict(outer_feedback=True),
    ):
        new = replace(zero, resolved_config=zero.resolved_config | update)
        with pytest.raises(ValueError):
            LogicalChannel.from_runs({**runs, '0': new})
    failed = replace(zero.trajectories[0], failure='timeout')
    with pytest.raises(ValueError, match='every shot'):
        LogicalChannel.from_runs({**runs, '0': replace(zero, trajectories=(failed,))})
