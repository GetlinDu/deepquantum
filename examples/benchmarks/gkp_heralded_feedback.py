"""Does a photon-count record improve single-axis Steane feedback on a held-out Z readout?"""

import math
from itertools import product

import deepquantum.photonic as dqp
import numpy as np
import torch
from deepquantum.photonic.qec import gkp_decode
from deepquantum.photonic.qec.readout import GKPCode
from deepquantum.photonic.qec.simulator import EventRule, Herald, condition_gkp
from scipy.integrate import cumulative_trapezoid
from scipy.stats import t

SPACING = math.sqrt(math.pi)  # hbar = 1, kappa = 1/sqrt(2)
GRID = np.linspace(-14, 14, 8193)
GAINS = np.linspace(0, 1, 21)


def prepare():
    """Tap a finite-energy plus state and displace the tapped port before photon counting."""
    epsilon, cutoff = 0.12, 1e-5
    code = GKPCode(epsilon, cutoff)
    source = dqp.QumodeCircuit(2, 'vac', backend='bargmann')
    source.gkp(0, label='+', epsilon=epsilon, env_cutoff=cutoff)
    source.bs([0, 1], inputs=torch.tensor([0.30, 0.0], dtype=torch.double))
    source.d(1, torch.tensor(1.0, dtype=torch.double), 0.0)
    source()
    arms, weights = zip(*(source.post_select([1], [n], detector='pnrd') for n in (0, 1)), strict=True)
    return [code.encode('0'), code.encode('1')], arms, np.array([w.item() for w in weights])


def cdf(state):
    density = state.marginal(0, xrange=GRID[-1], npoints=len(GRID), plot=False)[0].numpy()
    cumulative = cumulative_trapezoid(density, GRID, initial=0)
    if not math.isclose(cumulative[-1], 1, abs_tol=1e-8) or density.min() < 0:
        raise ValueError('Check marginal resolution and integration window')
    return cumulative / cumulative[-1]


def draw(distributions, labels, rng):
    values = np.empty(len(labels))
    for i, distribution in enumerate(distributions):
        mask = labels == i
        values[mask] = np.interp(rng.random(mask.sum()), distribution, GRID)
    return values


def sample(data, arms, weights, size, rng):
    """Sample the commuting q observables. Only the residual and report reach the controller."""
    bit = rng.integers(2, size=size)
    count = rng.choice(2, size=size, p=weights / weights.sum())
    x = draw(data, bit, rng) + rng.normal(0, 0.32, size)
    z = draw(arms, count, rng)
    residual = gkp_decode(torch.from_numpy(x + z), SPACING).syndrome.numpy()
    return count, residual, bit, x, rng.standard_normal(size)


def error(bit, q, residual, gain):
    """Compare the terminal cell parity with the encoded bit, used only as a label."""
    return np.floor((q - gain * residual) / SPACING + 0.5).astype(int) % 2 != bit


def fit(batch, after):
    """Choose gains by terminal Z loss on calibration shots only, with the same search grid."""
    count, residual, bit, x, noise = batch
    q = x + after * noise
    if np.unique(count).size != 2:
        raise ValueError('Calibration needs both accepted photon counts')
    losses = np.array([np.bincount(count, weights=error(bit, q, residual, g)) for g in GAINS])
    return GAINS[losses.sum(axis=1).argmin()], GAINS[losses.argmin(axis=0)]


def check_feedback(data, arms, weights, gains):
    """Check the joint density against actual Bargmann conditioning, without storage noise."""

    def density(state, offset):
        return state.marginal(0, xrange=[offset - 6, offset + 6], npoints=241, plot=False)[0]

    # The common score width is a placeholder. Only the calibrated q action is evaluated.
    rules = {('steane', 'tap', 1, (n,)): EventRule(f'tap-{n}', (0.35, 0.35), (g, 1.0)) for n, g in enumerate(gains)}
    for (bit, state), (n, arm) in product(enumerate(data), enumerate(arms)):
        residual = (-1) ** bit * 0.43
        y = n * SPACING + residual
        out, rec = condition_gkp(
            state.tensor_product(arm),
            (y,),
            protocol='steane',
            axes='q',
            strategy='fukui',
            sigma_eff=0.35,
            herald=Herald('tap', 1, (n,), weights[n], role='plus'),
            event_rules=rules,
            apply_gain=True,
        )
        shift = -gains[n] * residual
        assert rec.gain_applied and math.isclose(rec.displacement[0], shift, abs_tol=1e-12)

        # At output t, the incoming positions were x = t - shift and z = y - x.
        expected = density(state, -shift) * density(arm, y + shift).flip(0)
        torch.testing.assert_close(rec.densities[0] * density(out, 0), expected, atol=1e-10, rtol=1e-8)


@torch.no_grad()
def main():
    dqp.set_hbar(1.0)
    dqp.set_kappa(2**-0.5)
    data, arms, weights = prepare()
    print(f'P(0)={weights[0]:.6f}  P(1)={weights[1]:.6f}  accepted={weights.sum():.6f}')
    inputs = [cdf(s) for s in data], [cdf(s) for s in arms], weights
    train = sample(*inputs, 262_144, np.random.default_rng(101))
    for after in (0.0, 0.32):
        pooled, gains = fit(train, after)
        print(f'Post-feedback noise SD={after}  pooled gain={pooled:.2f}  gains by count={gains}')
        check_feedback(data, arms, weights, gains)

        # Pair the input draws and noise across both post-feedback noise settings.
        rng, shuffle = np.random.default_rng(202), np.random.default_rng(303)
        rates, changed = [], []
        for _ in range(32):
            count, residual, bit, x, noise = sample(*inputs, 32_768, rng)
            reported = shuffle.permutation(count)
            changed.append(np.mean(reported != count))
            policies = {'off': 0.0, 'unit': 1.0, 'pooled': pooled, 'true': gains[count], 'shuffled': gains[reported]}
            q = x + after * noise
            rates.append({k: error(bit, q, residual, g).mean() for k, g in policies.items()})

        print(f'Changed reports={np.mean(changed):.2%}')
        for name in rates[0]:
            print(f'  {name:8} Z error={np.mean([row[name] for row in rates]):.5%}')
        for name in ('pooled', 'shuffled'):
            delta = 100 * np.array([row['true'] - row[name] for row in rates])
            mean = delta.mean()
            half = t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / math.sqrt(len(delta))
            print(f'  true - {name}: {mean:+.4f} pp (paired 95% CI [{mean - half:+.4f}, {mean + half:+.4f}])')


if __name__ == '__main__':
    main()
