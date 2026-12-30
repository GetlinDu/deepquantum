"""Local channel and optical shear operations for conditional optical circuits."""

import math
from collections.abc import Sequence
from numbers import Real

import torch

import deepquantum.photonic as dqp

from .bargmann import _vacuum_std, gaussian_channel_to_bargmann
from .channel import DisplacementChannel, OPA, PhotonLoss
from .gate import BeamSplitter, DisplacementMomentum, DisplacementPosition, PhaseShift, Squeezing
from .gradient import _record_loss_fields
from .operation import Channel
from .state import BargmannState, _has_derivative


def _control(value: float | torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Preserve parameter gradients and read Python scalars at the state's precision."""
    if isinstance(value, torch.Tensor):
        if value.ndim or value.is_complex() or value.dtype == torch.bool:
            raise ValueError('Expected a real scalar parameter')
    elif not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError('Expected a real scalar parameter')
    result = torch.as_tensor(value, dtype=ref.dtype, device=ref.device)
    if not torch.isfinite(result):
        raise ValueError('Expected a finite real parameter')
    return result


@_record_loss_fields
def _apply_channel(channel: Channel, state: BargmannState, excess_noise: torch.Tensor | None = None) -> BargmannState:
    """Capture endpoint field derivatives in the same way as a full photonic circuit."""
    if excess_noise is None:
        return channel(state.to_dm())
    matrix, vacuum = channel.update_transform_xy()
    kernel = gaussian_channel_to_bargmann(matrix, vacuum + excess_noise.diag())
    return state.to_dm().apply_channel(kernel, channel.wires)


@_record_loss_fields
def _paired_loss(channel: PhotonLoss, state: BargmannState, second: int) -> BargmannState:
    """Retain a single signed field for the common power when both pumps are off.

    At zero transmission the slope of an inter-mode covariance comes entirely from
    a mixed derivative. Differentiating the two square roots separately loses it.
    """
    matrix, vacuum = channel.update_transform_xy()
    kernel = gaussian_channel_to_bargmann(torch.block_diag(matrix, matrix), torch.block_diag(vacuum, vacuum))
    return state.to_dm().apply_channel(kernel, [channel.wires[0], second])


def gaussian_noise(
    state: BargmannState,
    wire: int,
    eta: float | torch.Tensor = 1.0,
    thermal: float | torch.Tensor = 0.0,
    variance: Sequence[float | torch.Tensor] = (0.0, 0.0),
) -> BargmannState:
    """Apply a thermal attenuator then independent Gaussian displacement noise in q,p.

    The local noise matrix is (1 - eta) * (2 * thermal + 1) * vacuum + diag(variance).
    A nontrivial channel promotes a ket to a density kernel, preserving its original weight.
    """
    wire = state._check_wire(wire)
    ref = state.mat_a.real
    if len(variance) != 2:
        raise ValueError('Expected q and p displacement variances')
    t, nbar = _control(eta, ref), _control(thermal, ref)
    noise = torch.stack([_control(v, ref) for v in variance])
    if not 0 <= t <= 1 or nbar < 0 or (noise < 0).any():
        raise ValueError('Invalid transmission, thermal occupation or displacement variance')
    constant_noise = not (_has_derivative(nbar) or _has_derivative(noise))
    if t == 1 and not noise.any() and constant_noise and not _has_derivative(t):
        return state
    loss = PhotonLoss(t, nmode=state.nmode, wires=wire, convention='t')
    if nbar == 0 and not noise.any() and constant_noise:
        return _apply_channel(loss, state)
    return _apply_channel(loss, state, noise + (1 - t) * 2 * nbar * _vacuum_std() ** 2)


def optical_shear(
    state: BargmannState,
    wires: Sequence[int],
    gain: float | torch.Tensor = 1.0,
    *,
    cz: bool = False,
    transmittance: float | torch.Tensor = 1.0,
) -> BargmannState:
    """Decompose SUM or CZ into rotations and opposite squeezers with distributed loss.

    Both OPAs have the same pump-off power transmittance. Equal attenuation commutes
    with the final passive mixer, but the distributed noise is not output vacuum loss.
    At complete loss the two nonzero pumps have opposite divergent power slopes.
    Use a fixed zero for the limiting output and an interior power for derivatives.
    """
    ref = state.mat_a.real
    wires = list(wires)
    if len(wires) != 2 or wires[0] == wires[1] or type(cz) is not bool:
        raise ValueError('A shear requires two distinct modes and a boolean cz flag')
    wires = [state._check_wire(w) for w in wires]
    t = _control(transmittance, ref)
    if not 0 <= t <= 1:
        raise ValueError('Invalid OPA transmittance')
    s = _control(gain, ref) / 2
    if _has_derivative(t) and t == 0:
        if s != 0:
            raise ValueError('Distributed OPA loss has a singular power derivative at zero transmission')
        loss = PhotonLoss(t, nmode=state.nmode, wires=wires[0], convention='t')
        return _paired_loss(loss, state, wires[1])
    angle = torch.atan(s) / 2
    r = torch.asinh(s)
    zero = s.new_zeros(())
    m = state.nmode
    if cz:
        state = PhaseShift(ref.new_tensor(-math.pi / 2), nmode=m, wires=wires[1])(state)
    state = BeamSplitter([angle + math.pi / 4, zero], nmode=m, wires=wires)(state)
    for wire, strength in zip(wires, (r, -r), strict=True):
        if t == 1 and not _has_derivative(t):
            state = Squeezing([strength, zero], nmode=m, wires=wire)(state)
        else:
            state = _apply_channel(OPA([strength, zero, t], nmode=m, wires=wire, convention='t'), state)
    state = BeamSplitter([angle - math.pi / 4, zero], nmode=m, wires=wires)(state)
    if cz:
        state = PhaseShift(ref.new_tensor(math.pi / 2), nmode=m, wires=wires[1])(state)
    return state


def translate(
    state: BargmannState,
    wire: int,
    axis: int,
    shift: float | torch.Tensor,
    transmittance: float | torch.Tensor = 1.0,
) -> BargmannState:
    """Shift q (0) or p (1), optionally with attenuation by a coherent coupler.

    At unit transmission the ideal displacement is used directly. For a differentiable
    transmission the one-sided limit holds the requested output shift fixed.
    """
    ref = state.mat_a.real
    wire = state._check_wire(wire)
    value = _control(shift, ref)
    t = _control(transmittance, ref)
    if type(axis) is not int or axis not in (0, 1) or not 0 <= t <= 1:
        raise ValueError('Invalid displacement channel')
    if t == 1:
        if _has_derivative(t):
            state = _apply_channel(PhotonLoss(t, nmode=state.nmode, wires=wire, convention='t'), state)
        return (DisplacementPosition, DisplacementMomentum)[axis](value, nmode=state.nmode, wires=wire)(state)
    drive = value * dqp.kappa / torch.sqrt((1 - t) * dqp.hbar)
    channel = DisplacementChannel([drive, ref.new_tensor(axis * math.pi / 2), t], nmode=state.nmode, wires=wire)
    return _apply_channel(channel, state)
