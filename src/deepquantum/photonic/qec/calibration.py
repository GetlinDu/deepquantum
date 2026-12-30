"""Offline calibration experiments for single-round Knill and repeated Steane correction.

Run with ``python -m deepquantum.photonic.qec.calibration --output results.json``.
Each shot is a complete finite-energy trajectory. Candidate parameters are
frozen on the training split. All probes use the same encoding and readout.
"""

import argparse
import json
import math
import time
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from statistics import fmean

import torch

from .._homodyne import HomodyneDetector
from .knill import _default_spacing
from .readout import trajectory_summary, window_scan
from .records import Frame, decode_record
from .simulator import DeviceNoise
from .trajectory import GKPQECSimulator

_PROBES = ('0', '1', '+', '-')


def _validate_splits(shots, train_seed, test_seed):
    if type(shots) is not int or shots <= 0:
        raise ValueError('Expected positive shots per probe')
    width = len(_PROBES) * shots
    if any(type(s) is not int or not 0 <= s <= 2**63 - width for s in (train_seed, test_seed)):
        raise ValueError('Invalid trajectory seed range')
    # CPU generators seeded 2**32 apart produce identical draws. Check both
    # directions around the wrap, including a partial overlap of the splits.
    distance = (train_seed - test_seed) % 2**32
    if min(distance, 2**32 - distance) < width:
        raise ValueError('Training and evaluation trajectory seeds must be disjoint')


def _probes(options, shots, seed):
    """Match the seed for every probe across candidates and retain all attempts."""
    trajectories = []
    for index, label in enumerate(_PROBES):
        experiment = GKPQECSimulator(**options, initial_logical=label, shots=shots, seed=seed + index * shots)
        run = experiment.run()
        for t in run.trajectories:
            if t.failure is not None:
                raise RuntimeError(f'Calibration stopped at probe {label}, seed {t.seed}: {t.failure}')
            if t.readout['measurement'].missing.max() > 1e-7:
                raise ValueError(f'Unresolved terminal readout tail for probe {label}, seed {t.seed}')
            trajectories.append((label, t))
    varying = {'seed', 'initial_logical', 'damping', 'strategy'}
    manifest = {k: v for k, v in run.manifest.items() if k != 'seed'}
    manifest['settings'] = {k: v for k, v in run.resolved_config.items() if k not in varying}
    return trajectories, manifest


def _sample(label, t):
    return {
        'seed': t.seed,
        'probe': label,
        'output_photons': float(t.diagnostics[-1]['moments'].photon_mean),
        'resource_photons': sum(r['photons'] for r in t.resources),
        'feedback_operations': sum(d['feedback_cost'] for d in t.diagnostics),
        'feedback_power': sum(float(r.displacement.square().sum()) for r in t.rounds),
        'missing_mass': t.readout['measurement'].missing.tolist(),
        'leakage': float(t.readout['leakage']),
    }


def _summarize(samples, baseline=None):
    losses = [s['error'] for s in samples]
    result = dict(
        count=len(samples),
        errors=asdict(trajectory_summary(losses).full),
        z_error=fmean(s['error'] for s in samples if s['probe'] in ('0', '1')),
        x_error=fmean(s['error'] for s in samples if s['probe'] in ('+', '-')),
        mean_risk=fmean(s['risk'] for s in samples),
        max_missing_mass=max(max(s['missing_mass']) for s in samples),
        samples=samples,
    )
    for key in ('output_photons', 'resource_photons', 'feedback_operations', 'feedback_power', 'leakage'):
        result[key] = fmean(s[key] for s in samples)
    if baseline is not None:
        previous = baseline['samples']
        if [(s['seed'], s['probe']) for s in previous] != [(s['seed'], s['probe']) for s in samples]:
            raise ValueError('Mismatched trajectory pairs')
        delta = trajectory_summary([s['error'] for s in previous], paired_with=losses).full
        result['improvement'] = asdict(delta)
    return result


def _windows(samples, seed):
    """Scan only fixed Fukui baselines, with a control seed outside the evaluation split."""
    spacing = _default_spacing()
    residuals = torch.tensor([s['residuals'] for s in samples], dtype=torch.double)

    def scan(field):
        values = [s[field] for s in samples]
        return [asdict(row) for row in window_scan(values, residuals, spacing=spacing, seed=seed)]

    return dict(
        decision='diagnostic_only', seed=seed, spacing=spacing, terminal_error=scan('error'), model_risk=scan('risk')
    )


def _knill_settings(location, eta):
    # Reference the factors below to the raw output of a unit-gain detector.
    # The native decoder already removes sqrt(efficiency), so undo that
    # correction in the baseline only, without altering the physical loss.
    efficiency = eta if location == 'detector' else 1.0
    return dict(
        protocol='knill',
        strategy='fukui',
        feedback_mode='frame',
        isometric=True,
        data_eta=eta if location == 'data' else 1.0,
        resource_eta=(eta if location == 'auxiliary' else 1.0, 1.0),
        noise=DeviceNoise(detector=HomodyneDetector(efficiency=efficiency), calibration=(math.sqrt(efficiency),) * 2),
    )


def _knill_sample(label, t, gains, strategy):
    """Reinterpret a terminal software frame on the *same* physical branch."""
    if len(t.rounds) != 1 or t.rounds[0].recovery != 'frame':
        raise ValueError('Only one terminal Knill frame may be rescored without rerunning the circuit')
    row = t.rounds[0]
    if (
        row.protocol != 'knill'
        or row.raw_samples is None
        or any(record.reference != 'raw' or record.frame != Frame() for record in row.records)
    ):
        raise ValueError('Need absolute Knill readings and an empty input frame')
    advice = []
    for record, gain in zip(row.records, gains, strict=True):
        # The gain acts on the full reading, before nearest-cell reduction.
        changed = replace(record, scale=gain * math.sqrt(record.efficiency))
        advice.append(decode_record(changed, strategy=strategy))
    axis = int(label in ('+', '-'))
    expected = int(label in ('1', '-'))
    observation = t.readout['measurement']
    bins = (observation.z, observation.x)[axis]
    # Remove the baseline interpretation and apply the new one exactly once.
    flip = t.frame.pauli[axis] ^ advice[axis].parity
    return dict(
        **_sample(label, t),
        raw=row.raw_samples.tolist(),
        calibrated=[float(a.calibrated) for a in advice],
        lattice=[float(a.y) for a in advice],
        peak=[a.lattice_index for a in advice],
        residuals=[[float(a.residual) for a in advice]],
        risk=float(advice[axis].p_error),
        error=float(bins[1 ^ expected ^ flip]),
    )


@torch.no_grad()
def calibrate_knill(
    location: str,
    *,
    shots: int,
    train_seed: int,
    test_seed: int,
    eta: float = 0.9,
    drift_eta: float = 0.8,
    scales: tuple[float, ...] = (1.0, 0.9, 1.1, 1.2),
) -> dict:
    """Compare frozen coefficients of sqrt(2) times raw readings for exactly one lossy location.

    The global inverse attenuation is a comparison rule only. For a single
    lossy optical arm it cannot simultaneously undo both mode coefficients.
    Reports use mean Z/X error on four probes. Model risks score the relevant
    axis of the standard decision, not the probability of an observed logical error.
    """
    _validate_splits(shots, train_seed, test_seed)
    if location not in ('data', 'auxiliary', 'detector') or not (0 < eta <= 1 and 0 < drift_eta <= 1):
        raise ValueError('Expected a single location and positive power transmissions up to one')
    if 1.0 not in scales or any(not 0 < g < math.inf for g in scales):
        raise ValueError('Include unit gain and positive finite candidates')
    start = time.perf_counter()
    train, manifest = _probes(_knill_settings(location, eta), shots, train_seed)
    # A terminal Z readout depends only on the q bit and X only on the p bit.
    # The balanced loss objective separates, avoiding a Cartesian search.
    search = [
        dict(scale=g, **_summarize([_knill_sample(label, t, (g, g), 'fukui') for label, t in train])) for g in scales
    ]
    frozen = tuple(min(search, key=lambda s: (s[k], abs(s['scale'] - 1)))['scale'] for k in ('z_error', 'x_error'))
    policies = dict(none=(1.0, 1.0), global_scale=(eta**-0.5,) * 2, per_axis=frozen)
    tests = {}
    settings = {}
    for name, transmission in (('nominal', eta), ('drift', drift_eta)):
        held_out, setup = _probes(_knill_settings(location, transmission), shots, test_seed)
        settings[name] = setup['settings']
        tests[name] = {}
        for strategy in ('hard', 'fukui'):
            variants = {}
            for policy, gains in policies.items():
                samples = [_knill_sample(label, t, gains, strategy) for label, t in held_out]
                variants[policy] = _summarize(samples, variants.get('none'))
            tests[name][strategy] = variants
        baseline = tests[name]['fukui']['none']
        baseline['windows'] = _windows(baseline['samples'], train_seed)
    # The primary comparison is fixed beforehand. The global rule is diagnostic.
    promote = all(case['hard']['per_axis']['improvement']['lower'] > 0 for case in tests.values())
    return dict(
        location=location,
        eta=eta,
        drift_eta=drift_eta,
        shots_per_probe=shots,
        train_seed=train_seed,
        test_seed=test_seed,
        scales=scales,
        policies=policies,
        evaluation_settings=settings,
        training=search,
        evaluation=tests,
        decision='per_axis' if promote else 'retain_baseline_insufficient_evidence',
        manifest=manifest,
        elapsed_s=time.perf_counter() - start,
    )


def _steane_result(gains, strategy, seed, shots, options, baseline=None):
    # Fresh physical trajectories for every gain, including after the first
    # decision. Common seeds couple the samples, never the downstream readings.
    trajectories, manifest = _probes(dict(**options, strategy=strategy, damping=gains), shots, seed)
    samples = []
    for label, t in trajectories:
        axis = int(label in ('+', '-'))
        samples.append(
            dict(
                **_sample(label, t),
                raw=[r.raw_samples.tolist() for r in t.rounds],
                residuals=[r.syndrome.tolist() for r in t.rounds],
                risk=float(t.rounds[-1].p_error[axis]),
                error=float(t.readout['logical_error']),
            )
        )
    return dict(gains=gains, **_summarize(samples, baseline)), manifest


@torch.no_grad()
def calibrate_steane(
    *,
    shots: int,
    train_seed: int,
    test_seed: int,
    gains: tuple[float, ...] = (1.0, 0.65, 0.3),
    max_photons: float = 10.0,
    max_power: float = 8.0,
) -> dict:
    """Search two-round active feedback on a fixed, anisotropically shifted memory.

    The primary loss is the unconditional mean terminal Z/X readout error.
    Bounds constrain the mean output photon number and mean sum of squared
    displacement amplitudes, the latter in squared quadrature units.
    """
    _validate_splits(shots, train_seed, test_seed)
    if 1.0 not in gains or any(not 0 <= g <= 1 for g in gains):
        raise ValueError('Include unit damping and gains in [0, 1]')
    if not all(0 <= x < math.inf for x in (max_power, max_photons)):
        raise ValueError('Expected finite nonnegative cost limits')
    start = time.perf_counter()
    options = dict(protocol='steane', feedback_mode='active', num_rounds=2, isometric=True, displacement=(0.28, -0.12))

    def feasible(result):
        return result['output_photons'] <= max_photons and result['feedback_power'] <= max_power

    search = []
    for pair in product(gains, repeat=2):
        result, manifest = _steane_result(pair, 'hard', train_seed, shots, options)
        search.append(result)
    candidates = [s for s in search if feasible(s)]
    shared = [s for s in candidates if s['gains'][0] == s['gains'][1]]
    if not shared:
        raise ValueError('No shared Steane gain meets the frozen cost limits')

    def optimum(rows):
        return min(rows, key=lambda s: (s['errors']['mean'], s['feedback_power']))['gains']

    policies = dict(unit=(1.0, 1.0), shared=optimum(shared), per_axis=optimum(candidates))
    tests = {}
    for strategy in ('hard', 'fukui'):
        variants = {}
        for policy, pair in policies.items():
            result, _ = _steane_result(pair, strategy, test_seed, shots, options, variants.get('unit'))
            variants[policy] = dict(**result, feasible=feasible(result))
        tests[strategy] = variants
    baseline = tests['fukui']['unit']
    baseline['windows'] = _windows(baseline['samples'], train_seed)
    primary = tests['hard']['per_axis']
    promote = primary['feasible'] and primary['improvement']['lower'] > 0
    return dict(
        shots_per_probe=shots,
        train_seed=train_seed,
        test_seed=test_seed,
        gains=gains,
        options=options,
        max_power=max_power,
        max_photons=max_photons,
        policies=policies,
        training=search,
        evaluation=tests,
        decision='per_axis' if promote else 'retain_baseline_insufficient_evidence',
        manifest=manifest,
        elapsed_s=time.perf_counter() - start,
    )


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shots', type=int, default=4, help='Shots per probe and split')
    parser.add_argument('--train-seed', type=int, default=1031)
    parser.add_argument('--test-seed', type=int, default=5918)
    args = parser.parse_args()
    settings = dict(shots=args.shots, train_seed=args.train_seed, test_seed=args.test_seed)
    report = {
        'command': (
            f'python -m deepquantum.photonic.qec.calibration --shots {args.shots} --train-seed {args.train_seed} '
            f'--test-seed {args.test_seed} --output "{args.output.as_posix()}"'
        ),
        'metric': 'Unfiltered mean of terminal Z and X bin errors over 0, 1, +, - probes.',
        'intervals': '95% Hoeffding on complete conditional probabilities and paired differences.',
        'risk': 'Last-round standard decision score on the target axis, not a terminal logical error label.',
        'windows': 'Fukui baseline diagnostics on held-out trajectories. Selection does not change the physical run.',
        'adoption': 'Require positive lower improvement for the frozen per-axis rule, including drift or cost limits.',
        'knill': {loc: calibrate_knill(loc, **settings) for loc in ('data', 'auxiliary', 'detector')},
        'steane': calibrate_steane(**settings),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    _main()
