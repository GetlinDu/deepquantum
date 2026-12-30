"""Compare selected QEC outputs with analytic or independently converged references."""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class Comparison:
    """Worst discrepancy in one output field for one verification case."""

    case: str
    implementation: str
    stage: str
    field: str
    index: tuple[int, ...]
    expected: Any
    actual: Any
    error: float | None
    tolerance: float | None
    status: str


def _array(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().resolve_conj().resolve_neg().cpu().numpy()
    return np.asarray(value)


def _compare(
    expected: Mapping,
    actual: Mapping,
    case: str,
    implementation: str,
    stage: str,
    atol: float,
    rtol: float,
) -> list[Comparison]:
    results = []
    for field in sorted(expected.keys() | actual.keys()):
        key = case, implementation, stage, field
        if field not in expected or field not in actual or expected[field] is None or actual[field] is None:
            results.append(Comparison(*key, (), expected.get(field), actual.get(field), None, None, 'missing_field'))
            continue
        ref, result = _array(expected[field]), _array(actual[field])
        if not ref.size or ref.shape != result.shape:
            results.append(Comparison(*key, (), ref.shape, result.shape, None, None, 'invalid_shape'))
            continue
        if ref.dtype.kind in 'fc' and result.dtype.kind in 'iufc':
            ref = ref.astype(np.result_type(ref.dtype, np.float64))
            with np.errstate(invalid='ignore', over='ignore'):
                error = np.abs(result - ref)
                tolerance = atol + rtol * np.abs(ref)
                excess = np.where(np.isfinite(error) & np.isfinite(tolerance), error - tolerance, np.inf)
        else:
            # Never apply a floating tolerance to masks, integer indices or actions.
            matches = ref == result if ref.dtype.kind == result.dtype.kind else np.zeros(ref.shape, dtype=bool)
            error = excess = np.logical_not(matches).astype(float)
            tolerance = np.zeros_like(error)
        index = tuple(int(i) for i in np.unravel_index(np.argmax(excess), ref.shape))
        status = 'passed' if excess[index] <= 0 else 'failed'
        results.append(
            Comparison(
                *key,
                index,
                ref[index].item(),
                result[index].item(),
                float(error[index]),
                float(tolerance[index]),
                status,
            )
        )
    return results


def verify(
    case: str,
    implementation: Callable[..., Mapping[str, Any]],
    reference: Callable[..., Mapping[str, Any]] | None,
    inputs: Mapping[str, Any],
    *,
    analytic: bool = False,
    coarse_reference: Callable[..., Mapping[str, Any]] | None = None,
    atol: float = 1e-7,
    rtol: float = 0.0,
    version: str = '',
) -> list[Comparison]:
    """Compare named fields returned by callables on the same fixed keyword inputs.

    Supply a coarse and a refined reference or explicitly mark an analytic
    solution. Numerical references must first agree within one tenth of the
    implementation tolerance. Skip the implementation if this check fails.
    Inputs must be reusable, e.g. fresh states built from a fixed configuration.
    Test statistical estimates separately with their corresponding intervals.
    """
    if not all(math.isfinite(tol) and tol >= 0 for tol in (atol, rtol)):
        raise ValueError('Expected finite nonnegative tolerances')
    if analytic and coarse_reference is not None:
        raise ValueError('Choose an analytic or a numerical reference')
    name = getattr(implementation, '__qualname__', type(implementation).__name__)
    if version:
        name += f'@{version}'
    if reference is None or (not analytic and coarse_reference is None):
        return [Comparison(case, name, 'reference', '', (), None, None, None, None, 'not_run')]
    expected = reference(**inputs)
    if not expected:
        return [Comparison(case, name, 'reference', '', (), None, None, None, None, 'not_run')]
    # A reference may return a view of its inputs. Freeze it before another
    # call can update those buffers in place and hide its own discrepancy.
    expected = {key: None if value is None else _array(value).copy() for key, value in expected.items()}
    ref = expected if analytic else coarse_reference(**inputs)
    checks = _compare(expected, ref, case, name, 'reference', atol / 10, rtol / 10)
    if any(x.status != 'passed' for x in checks):
        return [replace(x, status='reference_unconverged') for x in checks if x.status != 'passed']
    return _compare(expected, implementation(**inputs), case, name, 'implementation', atol, rtol)
