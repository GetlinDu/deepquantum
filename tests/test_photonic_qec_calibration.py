"""Offline GKP calibration on independent trajectory batches."""

import math
from dataclasses import replace

import pytest

import deepquantum.photonic as dqp
from deepquantum.photonic.qec.calibration import (
    _knill_sample,
    _knill_settings,
    calibrate_knill,
    calibrate_steane,
)
from deepquantum.photonic.qec.trajectory import GKPQECSimulator


def _check_window_controls(baselines, rounds):
    hard, soft = baselines
    assert 'windows' not in hard
    scan = soft['windows']
    assert scan['decision'] == 'diagnostic_only'
    assert len(soft['samples'][0]['residuals']) == rounds
    full, standard, empty = scan['terminal_error']
    assert full['summary']['acceptance'] == 1 and full['summary']['full'] == soft['errors']
    assert standard['summary']['selected']['count'] == standard['random_selection']['count']
    assert empty['summary']['acceptance'] == 0 and empty['summary']['selected']['mean'] is None
    risk = scan['model_risk'][1]['summary']
    assert risk['full']['mean'] == pytest.approx(soft['mean_risk'])
    assert risk['selected']['count'] == standard['summary']['selected']['count']


@pytest.mark.parametrize('location', ['data', 'auxiliary', 'detector'])
def test_knill_uses_frozen_scales_and_separate_arms(location):
    result = calibrate_knill(location, shots=1, train_seed=4, test_seed=21, eta=0.91, drift_eta=0.73)
    assert result['decision'] == 'retain_baseline_insufficient_evidence'
    assert result['policies']['global_scale'] == pytest.approx((0.91**-0.5,) * 2)
    training = result['training']
    assert {s['seed'] for row in training for s in row['samples']} == set(range(4, 8))
    for i, axis in enumerate(('z_error', 'x_error')):
        scale = result['policies']['per_axis'][i]
        assert next(row[axis] for row in training if row['scale'] == scale) == min(row[axis] for row in training)
    for split, eta in (('nominal', 0.91), ('drift', 0.73)):
        setup = result['evaluation_settings'][split]
        assert setup['data_eta'] == (eta if location == 'data' else 1)
        assert setup['resource_eta'] == (eta if location == 'auxiliary' else 1, 1)
        assert setup['noise']['detector']['efficiency'] == (eta if location == 'detector' else 1)
        methods = result['evaluation'][split]
        _check_window_controls((methods[key]['none'] for key in ('hard', 'fukui')), rounds=1)
        for variant, coefficients in result['policies'].items():
            hard, soft = (methods[key][variant] for key in ('hard', 'fukui'))
            assert hard['count'] == 4 and hard['errors'] == soft['errors']
            assert hard['mean_risk'] != soft['mean_risk']
            assert hard['feedback_operations'] == 0
            assert {s['seed'] for s in hard['samples']} == set(range(21, 25))
            for s, base in zip(hard['samples'], methods['hard']['none']['samples'], strict=True):
                assert s['raw'] == base['raw']
                assert s['lattice'] == pytest.approx(
                    [math.sqrt(2) * k * x for x, k in zip(s['raw'], coefficients, strict=True)]
                )
                assert all(isinstance(index, int) for index in s['peak'])


def test_knill_software_rescoring_matches_rerun_after_peak_flip():
    settings = _knill_settings('detector', 0.9)
    detector_cell = math.sqrt(math.pi * dqp.hbar) / (2 * dqp.kappa)
    samples = [(0.44 * detector_cell, -0.7 * detector_cell)]
    gains = (1.4, 0.4)
    first = GKPQECSimulator(**settings).run(outcomes=samples).trajectories[0]
    table = _knill_sample('0', first, gains, 'fukui')
    settings['noise'] = replace(settings['noise'], calibration=tuple(g * math.sqrt(0.9) for g in gains))
    second = GKPQECSimulator(**settings).run(outcomes=samples).trajectories[0]
    assert first.frame != second.frame
    assert table['error'] == pytest.approx(second.readout['logical_error'].item(), abs=1e-10)
    assert table['risk'] == pytest.approx(second.rounds[0].p_error[0].item(), abs=1e-10)
    with pytest.raises(ValueError, match='absolute'):
        _knill_sample('0', replace(first, rounds=(replace(first.rounds[0], raw_samples=None),)), gains, 'hard')


def test_steane_holds_out_trajectories_and_resamples_after_feedback():
    result = calibrate_steane(shots=1, train_seed=10, test_seed=91, gains=(1.0, 0.4))
    assert result['policies']['unit'] == (1.0, 1.0)
    _check_window_controls((result['evaluation'][key]['unit'] for key in ('hard', 'fukui')), rounds=2)
    assert result['policies']['shared'][0] == result['policies']['shared'][1]
    assert len(result['training']) == 4
    baseline, candidate = result['training'][0]['samples'], result['training'][-1]['samples']
    assert all(b['raw'][0][0] == c['raw'][0][0] for b, c in zip(baseline, candidate, strict=True))
    assert any(b['raw'][1] != c['raw'][1] for b, c in zip(baseline, candidate, strict=True))
    for name, gains in result['policies'].items():
        hard, soft = (result['evaluation'][method][name] for method in ('hard', 'fukui'))
        assert hard['gains'] == soft['gains'] == gains
        assert hard['errors'] == soft['errors'] and hard['feedback_power'] == soft['feedback_power']
        assert hard['mean_risk'] != soft['mean_risk']
        assert hard['count'] == 4 and hard['feedback_operations'] == 4
        assert hard['output_photons'] >= 0 and hard['resource_photons'] > 0
        assert {r['seed'] for r in hard['samples']} == set(range(91, 95))
    assert result['decision'] == 'retain_baseline_insufficient_evidence'


def test_invalid_calibration_configuration_fails_before_simulation(monkeypatch):
    monkeypatch.setattr(GKPQECSimulator, 'run', lambda *args, **kwargs: pytest.fail('physical call'))
    with pytest.raises(ValueError, match='disjoint'):
        calibrate_knill('data', shots=2, train_seed=3, test_seed=10)
    with pytest.raises(ValueError, match='unit damping'):
        calibrate_steane(shots=2, train_seed=3, test_seed=11, gains=(0.6, 0.8))


@pytest.mark.parametrize('train_seed,test_seed', [(4, 2**32 + 4), (2**32 - 4, 3), (3, 2**32 - 4)])
def test_calibration_rejects_cpu_rng_aliases_before_sampling(monkeypatch, train_seed, test_seed):
    # The CPU generator initializes its stream from the low 32 bits, including when a split wraps.
    monkeypatch.setattr(GKPQECSimulator, 'run', lambda *args, **kwargs: pytest.fail('physical call'))
    with pytest.raises(ValueError, match='disjoint'):
        calibrate_knill('data', shots=2, train_seed=train_seed, test_seed=test_seed)
