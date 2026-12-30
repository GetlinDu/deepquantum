"""Calibration and blind comparison of preparation information for GKP recovery."""

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from .records import VisibleRecord
from .resources import ResourceEvent
from .simulator import EventRule, Herald


@dataclass(frozen=True)
class Use:
    """Bind a resource event to its physical role, ordered arm and decision clock."""

    event: ResourceEvent
    protocol: str
    wire: int
    used_at: float
    cutoff: float

    def __post_init__(self):
        spec = self.event.spec
        if self.protocol not in ('steane', 'knill') or type(self.wire) is not int or self.wire < 0:
            raise ValueError('Invalid preparation binding')
        if not spec.ready <= self.used_at <= self.cutoff < math.inf:
            raise ValueError('Resource unavailable at the decision')
        if self.protocol == 'steane' and spec.role in ('bell', 'qunaught'):
            raise ValueError('Unsupported Steane resource')
        spec.check_units()

    def _key(self, level: str, pattern=None):
        s = self.event.spec
        key = (self.protocol, self.wire, s.role, s.units, s.spacing)
        if level == 'A':
            return key
        key += (
            s.source,
            s.reference_plane,
            s.quality,
            self.event.detector,
            self.event.measured,
            self.event.kept,
            self.used_at - s.ready,
        )
        return key if level == 'B' else key + (pattern,)


@dataclass(frozen=True)
class CalibrationProbe:
    """An independent shift probe. All quantities are in calibrated circuit units.

    `shift` is the injected unwrapped syndrome noise, `residual` its measured
    centered value, and `target` the data displacement to remove. Labels are
    used only when fitting. Never derive them from the current test state.
    """

    use: Use
    shift: tuple[float, float]
    residual: tuple[float, float]
    target: tuple[float, float]

    def __post_init__(self):
        for axis_pair in (self.shift, self.residual, self.target):
            if len(axis_pair) != 2 or not all(math.isfinite(v) for v in axis_pair):
                raise ValueError('Expected two finite values per calibration field')
        half = self.use.event.spec.spacing / 2
        if any(not -half <= v < half for v in self.residual):
            raise ValueError('Calibration residuals must be centered')


@dataclass(frozen=True)
class _Fit:
    key: tuple
    level: str
    rule: EventRule
    # Per-axis mean squared error of the standard and candidate recovery.
    standard_mse: tuple[float, float]
    candidate_mse: tuple[float, float]
    count: int


def _fit(version, key, level, rows, index):
    sigma, gain, standard, candidate = [], [], [], []
    for i in (0, 1):
        x = [r.residual[i] for r in rows]
        y = [r.target[i] for r in rows]
        rms = math.sqrt(sum(r.shift[i] ** 2 for r in rows) / len(rows))
        if not 0 < rms < math.inf:
            raise ValueError('Need nondegenerate shift probes')
        sigma.append(rms)
        # Fit a constrained linear controller on independent probes. Only C
        # (and its permuted-input control D) has a pattern-specific action.
        xx = sum(v**2 for v in x)
        xy = sum(v * w for v, w in zip(x, y, strict=True))
        c = min(1.0, max(0.0, xy / xx)) if xx and level == 'C' and rows[0].use.protocol == 'steane' else 1.0
        gain.append(c)
        standard.append(sum((v - w) ** 2 for v, w in zip(x, y, strict=True)) / len(x))
        candidate.append(sum((c * v - w) ** 2 for v, w in zip(x, y, strict=True)) / len(x))
    rule = EventRule(f'{version}/{level}/{index}', tuple(sigma), tuple(gain))
    return _Fit(key, level, rule, tuple(standard), tuple(candidate), len(rows))


@dataclass(frozen=True)
class EventAdvice:
    """Only visible fields plus a frozen rule. No quantum state or test labels.

    The two MSE fields measure training-set shift loss in squared circuit
    units. They do not estimate logical risk on the held-out state.
    """

    group: str
    resource_id: str
    pattern: tuple[int, ...] | None
    level: str
    reason: str | None
    rule: EventRule
    standard_mse: tuple[float, float]
    candidate_mse: tuple[float, float]
    protocol: str
    wire: int
    source: str
    cutoff: float
    spacing: float
    role: str

    def visible(self, row: VisibleRecord) -> VisibleRecord:
        """Filter a detector record before replay. Preserve the baseline action."""
        if type(row) is not VisibleRecord or row.axis not in ('q', 'p'):
            raise ValueError('Expected a visible q or p record')
        if (
            row.protocol != self.protocol
            or not self.cutoff <= row.time_s < math.inf
            or row.resource_id != self.resource_id
        ):
            raise ValueError('Wrong resource, protocol or decision clock')
        if not math.isclose(row.spacing, self.spacing, rel_tol=1e-7):
            raise ValueError('Record spacing does not match the calibration')
        axis = 'qp'.index(row.axis)
        return replace(
            row,
            event=self.pattern,
            sigma=self.rule.sigma_eff[axis],
            model_id=self.rule.model_id,
            candidate_gain=self.rule.gain[axis] if self.level == 'C' and self.protocol == 'steane' else None,
        )

    def options(self, probability: float, *, apply: bool = False) -> dict:
        """Construct simulator arguments. The original physical cost stays with the resource.

        For group D only the decoder-facing pattern is permuted. The event
        probability is passed unchanged for accounting and does not enter the fit.
        """
        kwargs = dict(
            protocol=self.protocol,
            strategy='fukui',
            sigma_eff=self.rule.sigma_eff,
            times=(self.cutoff, self.cutoff),
            resource_id=self.resource_id,
        )
        if self.level == 'C':
            herald = Herald(self.source, self.wire, self.pattern, probability, role=self.role)
            key = (self.protocol, self.source, self.wire, self.pattern)
            kwargs.update(herald=herald, event_rules={key: self.rule}, apply_gain=apply)
        else:
            kwargs.update(calibrated_rule=self.rule, fallback_reason=self.reason)
        return kwargs


@dataclass(frozen=True)
class Comparison:
    """One arm of a fixed-pairing comparison, including every fallback."""

    decisions: tuple[EventAdvice, ...]
    seed: int | None
    exchanged: int
    eligible: int

    @property
    def coverage(self) -> dict[str, float]:
        """Fraction of the full cohort actually using each model."""
        counts = Counter(r.level for r in self.decisions)
        return {g: counts[g] / len(self.decisions) for g in 'ABC'}

    @property
    def permutation_fraction(self) -> float | None:
        """None denotes an unidentifiable permutation or an unpermuted group."""
        return self.exchanged / len(self.decisions) if self.eligible else None


@dataclass(frozen=True)
class EventCalibration:
    """Immutable, stratified calibration fitted on whole preparation batches."""

    version: str
    batches: frozenset[str]
    instances: frozenset[str]
    fits: tuple[_Fit, ...]

    @classmethod
    def fit(cls, probes: list[CalibrationProbe], *, version: str) -> 'EventCalibration':
        """Freeze nested A/B/C models before touching the test cohort."""
        if not version or not probes:
            raise ValueError('Need a model version and calibration probes')
        groups = defaultdict(list)
        for r in probes:
            u = r.use
            groups[('A', u._key('A'))].append(r)
            if u.event.spec.quality is not None:
                groups[('B', u._key('B'))].append(r)
                if u.event.pattern is not None and u.event.spec.pattern_at <= u.cutoff:
                    groups[('C', u._key('C', u.event.pattern))].append(r)
        fits = tuple(_fit(version, key, level, rows, i) for i, ((level, key), rows) in enumerate(groups.items()))
        return cls(
            version,
            frozenset(r.use.event.spec.batch for r in probes),
            frozenset(r.use.event.spec.instance for r in probes),
            fits,
        )

    def compare(self, uses: list[Use], group: str, *, seed: int = 0) -> Comparison:
        """Select a visible model per decision without changing pairing or physical state.

        A uses the protocol baseline. B adds calibrated quality and storage
        time. C also uses the event. D shuffles only calibrated reports already
        visible at a common cutoff within a batch, B stratum and instrument.
        Missing, late and unseen reports keep the same fallback as in C.
        """
        if not uses or group not in ('A', 'B', 'C', 'D'):
            raise ValueError('Expected a nonempty A/B/C/D cohort')
        if any(u.event.spec.batch in self.batches for u in uses):
            raise ValueError('A preparation batch cannot be used for fitting and testing')
        if any(u.event.spec.instance in self.instances for u in uses):
            raise ValueError('A preparation instance cannot be used for fitting and testing')
        if len({u.event.spec.instance for u in uses}) != len(uses):
            raise ValueError('Duplicate preparation instance in a comparison cohort')
        models = {(f.level, f.key): f for f in self.fits}
        waits = defaultdict(list)
        for f in self.fits:
            if f.level == 'B':
                waits[f.key[:-1]].append(f.key)

        def quality_key(u: Use):
            key = u._key('B')
            ready = u.event.spec.ready
            if not ready or not key[-1]:
                return key
            # Subtracting a shifted clock origin can lose the original duration.
            # Replay the addition without rounding clocks or merging nearby fits.
            matches = [k for k in waits[key[:-1]] if ready + k[-1] == u.used_at]
            return matches[0] if len(matches) == 1 else None

        keys = [quality_key(u) for u in uses]
        patterns = [u.event.pattern if u.event.spec.pattern_at <= u.cutoff else None for u in uses]
        eligible = exchanged = 0
        if group == 'D':
            strata = defaultdict(list)
            rng = random.Random(seed)
            for i, u in enumerate(uses):
                if keys[i] is not None and ('C', (*keys[i], patterns[i])) in models:
                    strata[(u.event.spec.batch, u.cutoff, keys[i])].append(i)
            for ids in strata.values():
                if len({patterns[i] for i in ids}) < 2:
                    continue
                eligible += len(ids)
                rng.shuffle(ids)
                rotated = [patterns[i] for i in ids[1:] + ids[:1]]
                for i, value in zip(ids, rotated, strict=True):
                    exchanged += int(patterns[i] != value)
                    patterns[i] = value

        decisions = []
        for u, pattern, key in zip(uses, patterns, keys, strict=True):
            s = u.event.spec
            s.check_units()
            fit = models.get(('A', u._key('A')))
            if fit is None:
                raise ValueError('No independent baseline calibration for this resource')
            reason = None
            if group != 'A':
                quality = models.get(('B', key))
                if s.quality is None:
                    reason = 'missing_quality'
                elif quality is None:
                    reason = 'unseen_quality_or_wait'
                else:
                    fit = quality
                    if group in ('C', 'D'):
                        match = models.get(('C', (*key, pattern)))
                        if pattern is None:
                            reason = 'late_pattern' if s.pattern_at > u.cutoff else 'missing_pattern'
                        elif match is None:
                            reason = 'unseen_pattern'
                        else:
                            fit = match
            decisions.append(
                EventAdvice(
                    group,
                    s.instance,
                    pattern if fit.level == 'C' else None,
                    fit.level,
                    reason,
                    fit.rule,
                    fit.standard_mse,
                    fit.candidate_mse,
                    u.protocol,
                    u.wire,
                    s.source,
                    u.cutoff,
                    s.spacing,
                    s.role,
                )
            )
        return Comparison(tuple(decisions), seed if group == 'D' else None, exchanged, eligible)
