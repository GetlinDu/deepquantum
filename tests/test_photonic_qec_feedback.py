"""Causal classical feedback at the boundary between GKP and external codes."""

import math
from dataclasses import FrozenInstanceError, replace

import pytest
import torch

import deepquantum.photonic as dqp
from deepquantum.photonic.qec.channels import PauliNoiseModel
from deepquantum.photonic.qec.feedback import run_concatenated
from deepquantum.photonic.qec.outer import OuterBatch
from deepquantum.photonic.qec.trajectory import Arrival, GKPQECSimulator


def _block(protocol='steane', **kwargs):
    return GKPQECSimulator(protocol=protocol, state='ideal', strategy='fukui', **kwargs)


@pytest.mark.parametrize('protocol', ['steane', 'knill'])
@pytest.mark.parametrize('state', ['ideal', 'approximate'])
def test_outer_frame_reaches_next_round_and_readout(protocol, state):
    sim = GKPQECSimulator(protocol=protocol, state=state, num_rounds=2, shots=2, seed=17)
    baseline = sim.run()
    calls = []

    def decode(rows, syndrome):
        (row,) = rows
        assert not hasattr(row, 'state') and not hasattr(row, 'branches')
        assert row.logical_id == 'data' and row.outer_correction is None
        assert row.output_mode == (2 * row.round_id if protocol == 'knill' else 0)
        with pytest.raises(FrozenInstanceError):
            row.round_id = 30
        calls.append((row.trajectory_id, row.round_id, syndrome))
        return {'data': (syndrome[0], 0)}

    out = sim.run(logical_id='data', outer_decoder=decode, outer_syndromes=[[[1], [0]], [[0], [0]]])
    assert calls == [(1, 1, (1,)), (1, 2, (0,)), (2, 1, (0,)), (2, 2, (0,))]
    batch = out.analog_information()
    assert batch.logical_ids == ('data',)
    for index, (a, b) in enumerate(zip(baseline.trajectories, out.trajectories, strict=True)):
        assert b.failure is None and len(b.outer_receipts) == 2
        first, second = b.outer_receipts
        assert first.correction == (1 - index, 0)
        assert first.frame.pauli == b.rounds[1].records[0].frame.pauli
        assert second.frame.pauli == b.frame.pauli
        assert batch.updated_pauli_frame[index, 0, 0].tolist() == list(first.frame.pauli)
        # A software update changes the reference, never the physical branch.
        if state == 'ideal':
            torch.testing.assert_close(a.state.logical_dm, b.state.logical_dm)
            assert b.readout['logical_error'].item() == pytest.approx(1 - index)
        else:
            torch.testing.assert_close(a.state.to_fock(6), b.state.to_fock(6))
            expected = a.readout['measurement'].z
            torch.testing.assert_close(b.readout['measurement'].z, expected if index else expected.flip(0))


def test_repetition_code_corrects_a_logical_x_on_each_site():
    # Perfect external Z0 Z1 and Z1 Z2 checks, supplied independently of the observations.
    syndromes = ((1, 0), (1, 1), (0, 1))

    def decode(rows, bits):
        return {r.logical_id: (int(bits == pair), 0) for r, pair in zip(rows, syndromes, strict=True)}

    for site, syndrome in enumerate((*syndromes, (0, 0))):
        blocks = {f'q{i}': _block(displacement=(math.sqrt(math.pi) * (site == i), 0), seed=30 + i) for i in range(3)}
        if site < 3:
            assert blocks[f'q{site}'].run().summary['logical_error'].full.mean == pytest.approx(1.0)
        runs = run_concatenated(blocks, decode, syndromes=[[syndrome]])
        batch = OuterBatch.from_runs(runs)
        assert batch.llr.shape == (1, 1, 3, 2)
        for i, run in enumerate(runs.values()):
            tr = run.trajectories[0]
            assert tr.readout['logical_error'].item() == pytest.approx(0.0)
            assert tr.frame.pauli == (int(i == site), 0)
            assert tr.outer_receipts[0].syndrome == syndrome


def test_reentrant_feedback_and_duplicate_receipts_are_rejected():
    sim = _block()

    def decode(rows, bits):
        sim.run(outer_decoder=lambda obs, checks: {'q0': (0, 1)})

    with pytest.raises(ValueError, match='reentrant'):
        sim.run(outer_decoder=decode)
    with pytest.raises(ValueError, match='reentrant'):
        sim.run(outer_decoder=decode, outer_syndromes=lambda rows: sim.run())
    # A failing callback must release the guard for the next experiment.
    run = sim.run(outer_decoder=lambda rows, bits: {'q0': (1, 0)})
    shot = run.trajectories[0]
    assert len(shot.outer_receipts) == 1 and shot.frame.pauli == (1, 0)
    duplicate = replace(shot, outer_receipts=shot.outer_receipts * 2)
    with pytest.raises(ValueError, match='Duplicate'):
        replace(run, trajectories=(duplicate,)).analog_information()


def _match_repetition(rows, syndrome):
    import numpy as np
    import pymatching

    checks = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    matcher = pymatching.Matching(checks, weights=[row.llr[0] for row in rows])
    correction = matcher.decode(np.asarray(syndrome, dtype=np.uint8))
    return {r.logical_id: (x, 0) for r, x in zip(rows, correction, strict=True)}


def test_callback_cannot_mix_quadrature_units(monkeypatch):
    def decode(rows, checks):
        monkeypatch.setattr(dqp, 'hbar', dqp.hbar * 2)
        return {'q0': (1, 0)}

    with pytest.raises(ValueError, match='units'):
        GKPQECSimulator(protocol='steane', num_rounds=2).run(outer_decoder=decode)


def test_small_loss_does_not_convert_a_logical_frame_into_a_physical_shift():
    def run(eta):
        sim = GKPQECSimulator(protocol='steane', data_eta=eta, num_rounds=2)
        return sim.run(outcomes=[(0.0, 0.0)] * 2, outer_decoder=lambda rows, bits: {'q0': (1, 0)}).trajectories[0]

    # Two X corrections cancel. An infinitesimal loss between them must not
    # translate the finite envelope by a full lattice spacing at readout.
    ideal, lossy = run(1.0), run(1.0 - 1e-10)
    assert lossy.frame.pauli == ideal.frame.pauli == (0, 0)
    torch.testing.assert_close(lossy.readout['measurement'].rho, ideal.readout['measurement'].rho)


def test_default_blocks_have_reproducible_separate_shot_streams():
    blocks = {k: _block(data_sigma=0.14, shots=3) for k in ('a', 'b')}

    def decode(rows, bits):
        return {r.logical_id: (0, 0) for r in rows}

    runs = run_concatenated(blocks, decode)
    assert len({t.seed for run in runs.values() for t in run.trajectories}) == 6
    assert not torch.equal(runs['a'].analog_information().residual, runs['b'].analog_information().residual)
    for key, result in runs.items():
        replay = _block(data_sigma=0.14, shots=3, seed=result.manifest['seed']).run()
        torch.testing.assert_close(replay.analog_information().residual, result.analog_information().residual)
        assert result.resolved_config['seed'] == result.trajectories[0].seed
        assert 'seed' not in blocks[key].raw_config


def test_implicit_seeds_avoid_explicit_ranges_and_torch_decoder_bits_are_supported():
    implicit = _block(shots=2)
    seed = implicit.config.seed
    explicit = _block(shots=2, seed=seed - 1)
    blocks = {'a': implicit, 'b': explicit, 'c': explicit}

    def decode(rows, checks):
        bits = torch.tensor(checks)
        return {r.logical_id: (x, 0) for r, x in zip(rows, bits, strict=True)}

    runs = run_concatenated(blocks, decode, syndromes=torch.tensor([[[0, 1, 1]], [[1, 0, 0]]]))
    assert [run.manifest['seed'] for run in runs.values()] == [seed + 1, seed - 1, seed - 1]
    assert [t.frame.pauli for t in runs['a'].trajectories] == [(0, 0), (1, 0)]


def test_analog_repetition_with_pymatching():
    pytest.importorskip('pymatching')

    # The same syndrome can be caused by X1 or by X0 X2. Move the two end
    # observations near a decision boundary so their combined cost falls below X1.
    for shifts, expected in [((0, 0, 0), [0, 1, 0]), ((0.87, 0, 0.87), [1, 0, 1])]:
        blocks = {str(i): _block(displacement=(x, 0), seed=i) for i, x in enumerate(shifts)}
        runs = run_concatenated(blocks, _match_repetition, syndromes=lambda rows: (1, 1))
        assert [run.trajectories[0].frame.pauli[0] for run in runs.values()] == expected


def test_stim_checks_drive_pymatching_feedback():
    stim = pytest.importorskip('stim')
    pytest.importorskip('pymatching')

    # Two representations of the same deterministic fault, not sequential noise draws.
    circuit = stim.Circuit()
    PauliNoiseModel((0, 1, 0, 0)).append_to_stim(circuit, 1)
    circuit += stim.Circuit('MPP Z0*Z1 Z1*Z2')
    bits = circuit.compile_sampler().sample(1).reshape(1, 1, 2)
    blocks = {str(i): _block(displacement=(math.sqrt(math.pi) * (i == 1), 0), seed=i) for i in range(3)}

    runs = run_concatenated(blocks, _match_repetition, syndromes=bits)
    assert runs['1'].trajectories[0].outer_receipts[0].correction == (1, 0)
    assert all(run.trajectories[0].readout['logical_error'].item() == pytest.approx(0) for run in runs.values())


def test_failed_peer_stops_joint_decoding_and_does_not_skip_the_next_shot():
    valid = (Arrival(), Arrival())
    blocks = {
        'a': _block(num_rounds=3, shots=2, seed=11),
        'b': _block(num_rounds=3, shots=2, seed=14, arrivals=(valid, (Arrival(2), Arrival()), valid)),
    }
    seen = []

    def decode(rows, bits):
        seen.append((rows[0].trajectory_id, rows[0].round_id))
        return {'b': (0, 0), 'a': (0, 1)}

    runs = run_concatenated(blocks, decode)
    assert seen == [(1, 1), (2, 1)]
    assert runs['a'].summary['outer_incomplete'] == 2 and runs['b'].summary['outer_incomplete'] == 0
    for a, b in zip(runs['a'].trajectories, runs['b'].trajectories, strict=True):
        assert (a.failure, b.failure) == ('outer_incomplete', 'timeout')
        assert len(a.outer_receipts) == len(b.outer_receipts) == 1
        assert a.frame.pauli == (0, 1) and b.frame.pauli == (0, 0)
    batch = OuterBatch.from_runs(runs)
    assert batch.valid_mask[:, 0].all() and not batch.valid_mask[:, 2].any()


@pytest.mark.parametrize('reply', [{}, {'other': (0, 0)}, {'q0': (1,)}, {'q0': (0, 2)}, {'q0': (True, 0)}])
def test_reject_incomplete_or_invalid_decoder_output(reply):
    with pytest.raises(ValueError):
        _block().run(outer_decoder=lambda rows, checks: reply)


def test_feedback_rejects_incompatible_contracts():
    def identity(rows, checks):
        return {r.logical_id: (0, 0) for r in rows}

    with pytest.raises(ValueError, match='recovery'):
        _block(feedback_mode='output_only').run(outer_decoder=identity)
    with pytest.raises(ValueError, match='clock'):
        run_concatenated({'a': _block(), 'b': _block(period_s=2)}, identity)
    with pytest.raises(ValueError, match='units'):
        run_concatenated({'a': _block(), 'b': GKPQECSimulator(protocol='knill')}, identity)
    with pytest.raises(ValueError, match='syndrome'):
        _block().run(outer_decoder=identity, outer_syndromes=[[[0.2]]])
    with pytest.raises(ValueError, match='syndrome'):
        _block().run(outer_decoder=identity, outer_syndromes=[0])
    with pytest.raises(ValueError, match='require'):
        _block().run(outer_syndromes=[[[1]]])


def test_decoder_posterior_is_not_a_physical_pauli_channel():
    batch = _block().run().analog_information()
    posterior = batch.observations[0][0][0].pauli_probs
    assert sum(posterior) == pytest.approx(1)
    with pytest.raises(ValueError, match='unconditional'):
        PauliNoiseModel(posterior)
