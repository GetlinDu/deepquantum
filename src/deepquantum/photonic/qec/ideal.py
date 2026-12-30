"""Analytic tracking of an ideal single-mode square GKP grid."""

from math import sqrt
from typing import Any

import torch
from torch import nn

from ...utils import apply_complex_fix
from .gkp import _decode_grid


def logical_vector(target: str | tuple[float, float]) -> torch.Tensor:
    """Six Pauli probes or (theta, phi) in the source convention with relative phase exp(-i phi)."""
    if isinstance(target, str):
        probes = {'0': [1, 0], '1': [0, 1], '+': [1, 1], '-': [1, -1], '+i': [1, 1j], '-i': [1, -1j]}
        if target not in probes:
            raise ValueError('Unknown logical probe')
        vector = torch.tensor(probes[target], dtype=torch.cdouble)
        return vector / vector.norm()
    if not isinstance(target, tuple) or len(target) != 2:
        raise ValueError('Expected a label or (theta, phi)')
    theta, phi = (torch.as_tensor(x, dtype=torch.double) for x in target)
    if any(x.ndim or not torch.isfinite(x) for x in (theta, phi)):
        raise ValueError('Expected finite scalar angles')
    return torch.stack([torch.cos(theta / 2) + 0j, torch.exp(-1j * phi) * torch.sin(theta / 2)])


def _fold_shift(shift: torch.Tensor, spacing: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold in the source precision so half-cell ties and their neighbors stay distinct."""
    cells, centered = _decode_grid(shift, shift.new_tensor(spacing), require_peak=True)
    # Retain exact offsets relative to a nearby midpoint, even if the
    # separately rounded product cells * spacing drifts by one ulp.
    middle = (shift / spacing).floor() + 0.5
    offset = shift - middle * spacing
    remainder = torch.where(offset.abs() < centered.abs(), offset + (middle - cells) * spacing, centered)
    return remainder, cells.long() % 2


class IdealGKPState(nn.Module):
    r"""Track an infinite-energy square grid in units of :math:`\hbar=1`.

    The physical shift ``displacement`` is in (q, p) order and is never rounded to
    the nearest cell. ``lattice`` is the cumulative integer symplectic transform.
    For a qubit, ``logical_dm`` describes the unshifted codeword and ``pauli_frame``
    holds the pending X and Z correction bits. A qunaught has neither logical field.

    Updates modify this tracker in place. Operations outside the displacement
    and lattice-preserving model require an explicitly regularized resource.

    Args:
        logical: Normalized logical ket of shape ``(2,)`` or ``None`` for a qunaught.
    """

    def __init__(self, logical: torch.Tensor | None) -> None:
        super().__init__()
        self.nmode = 1
        if logical is None:
            dm = frame = None
            shift = torch.zeros(2)
        else:
            if logical.shape != (2,) or not (logical.is_complex() or logical.is_floating_point()):
                raise ValueError('Expected a logical ket of shape (2,) with real or complex amplitudes')
            norm = torch.linalg.vector_norm(logical)
            if not torch.isclose(norm, norm.new_ones(())):
                raise ValueError('The logical ket must be normalized')
            ket = logical / norm + 0j
            dm = torch.outer(ket, ket.conj())
            frame = torch.zeros(2, dtype=torch.long, device=logical.device)
            shift = logical.real.new_zeros(2)
        self.register_buffer('logical_dm', dm)
        self.register_buffer('pauli_frame', frame)
        self.register_buffer('displacement', shift)
        self.register_buffer('continuous_frame', torch.zeros_like(shift))
        self.register_buffer('lattice', torch.eye(2, dtype=torch.long, device=shift.device))

    @classmethod
    def from_logical(
        cls, label: str | tuple[float, float], *, dtype: torch.dtype = torch.float64, device: str = 'cpu'
    ) -> 'IdealGKPState':
        """Prepare a logical Pauli eigenstate, Bloch direction (theta, phi), or a qunaught."""
        if dtype not in (torch.float32, torch.float64):
            raise ValueError('Expected float32 or float64')
        if label == 'qunaught':
            return cls(None).to(device=device, dtype=dtype)
        ket = logical_vector(tuple(label) if isinstance(label, list) else label)
        # Form the normalized projector before rounding the amplitudes to float32.
        return cls(ket).to(device=device, dtype=dtype)

    def _apply(self, fn: Any) -> 'IdealGKPState':
        dm = self.logical_dm
        self.logical_dm = None
        try:
            super()._apply(fn)
            self.displacement = self.displacement.real
            self.continuous_frame = self.continuous_frame.real
            if dm is not None:
                dm = apply_complex_fix(fn, {'logical_dm': dm})['logical_dm']
        finally:
            self.logical_dm = dm
        return self

    def photon_number_mean_var(self) -> tuple[None, None]:
        """Return unavailable moments for the non-normalizable ideal grid."""
        return None, None

    def displace(self, dq: float | torch.Tensor, dp: float | torch.Tensor) -> None:
        """Accumulate a physical shift or one realization of displacement noise."""
        shift = self.displacement
        if any(isinstance(x, complex) or (isinstance(x, torch.Tensor) and x.is_complex()) for x in (dq, dp)):
            raise ValueError('Expected real q and p displacements')
        delta = [torch.as_tensor(x, dtype=shift.dtype, device=shift.device) for x in (dq, dp)]
        if any(x.ndim != 0 or not torch.isfinite(x) for x in delta):
            raise ValueError('Expected finite scalar q and p displacements')
        self.displacement = shift + torch.stack(delta)

    def update_frame(self, x: int, z: int) -> None:
        """Compose a pending Pauli correction without displacing the physical grid."""
        if self.pauli_frame is None:
            raise ValueError('A qunaught has no logical Pauli frame')
        if x not in (0, 1) or z not in (0, 1):
            raise ValueError('Pauli frame updates require two bits')
        self.pauli_frame = (self.pauli_frame + self.pauli_frame.new_tensor([x, z])) % 2

    def syndrome(self, measured: torch.Tensor, axis: int, bit: int) -> tuple[float, int]:
        """Fold one syndrome at lattice scale, including both pending corrections."""
        spacing = sqrt(torch.pi)
        remainder, cell_bit = _fold_shift(measured + self.continuous_frame[axis], spacing)
        # The scalar decoder uses double precision. Transfer an exact tie only
        # after deciding which cell contains the original tensor value.
        value = -spacing / 2 if remainder == -spacing / 2 else remainder.item()
        return value, bit ^ cell_bit.item() ^ self.pauli_frame[axis].item()

    def sample_modular(
        self, quadrature: str, shots: int = 1, *, generator: torch.Generator | None = None
    ) -> dict[str, torch.Tensor | None]:
        """Sample q or p modulo one grid spacing without assigning absolute peak indices.

        The centered remainder is in [-spacing/2, spacing/2). For a qubit,
        raw and corrected values share one logical sample. Only the corrected
        values include pending continuous and Pauli corrections. A qunaught has
        spacing sqrt(2*pi) and no logical parity. Sampling leaves the tracker intact.
        """
        if quadrature not in ('q', 'p') or type(shots) is not int or shots < 1:
            raise ValueError("Specify 'q' or 'p' and a positive integer number of shots")
        axis = 0 if quadrature == 'q' else 1
        shift = self.displacement[axis]
        rho = self.logical_dm
        spacing = sqrt(2 * torch.pi if rho is None else torch.pi)
        remainder, cell_bit = _fold_shift(torch.stack((shift, shift + self.continuous_frame[axis])), spacing)
        parity = corrected = None
        if rho is not None:
            prob = rho[1, 1].real if axis == 0 else 0.5 - rho[0, 1].real
            bits = torch.bernoulli(prob.clamp(0, 1).expand(shots), generator=generator).long()
            parity = bits ^ cell_bit[0]
            corrected = bits ^ cell_bit[1] ^ self.pauli_frame[axis]
        return {
            'remainder': remainder[0].expand(shots),
            'corrected_remainder': remainder[1].expand(shots),
            'parity': parity,
            'corrected_parity': corrected,
            'peak_index': None,
        }

    def transform(self, matrix: torch.Tensor) -> None:
        r"""Apply a lattice-preserving transformation in (q, p) order.

        Args:
            matrix: A real integer-valued ``(2, 2)`` symplectic matrix. A column
                :math:`(u,v)` maps the corresponding logical generator to
                :math:`i^{uv}X^u Z^v`, including the sign of a Weyl displacement.
        """
        matrix = torch.as_tensor(matrix, device=self.lattice.device)
        if matrix.shape != (2, 2) or matrix.is_complex() or not torch.equal(matrix, matrix.long()):
            raise ValueError('Expected an integer 2x2 transform. Use a finite-energy state for other operations')
        matrix = matrix.long()
        (a, b), (c, d) = matrix.tolist()
        if a * d - b * c != 1:
            raise ValueError('An ideal grid requires a symplectic transform. Use a finite-energy state for loss')

        previous = self.lattice
        self.lattice = (matrix[:, :, None] * self.lattice).sum(1)
        self.displacement = matrix.to(self.displacement) @ self.displacement
        self.continuous_frame = matrix.to(self.continuous_frame) @ self.continuous_frame
        if self.logical_dm is None:
            # Stabilizer signs of the transformed qunaught depend on row products.
            # Recompute the half-period offset to avoid accumulating whole periods.
            old = previous.prod(dim=1) % 2
            new = self.lattice.prod(dim=1) % 2
            offset = new - (matrix * old).sum(1)
            self.displacement = self.displacement + sqrt(torch.pi / 2) * offset.to(self.displacement)
            return

        self.pauli_frame = (matrix * self.pauli_frame).sum(1) % 2
        rho = self.logical_dm
        identity = torch.eye(2, dtype=rho.dtype, device=rho.device)
        x = rho.new_tensor([[0, 1], [1, 0]])
        z = rho.new_tensor([[1, 0], [0, -1]])

        def weyl(u: int, v: int) -> torch.Tensor:
            return 1j ** ((u * v) % 4) * (x if u % 2 else identity) @ (z if v % 2 else identity)

        x_out, z_out = weyl(a, c), weyl(b, d)
        y_out = 1j * x_out @ z_out
        xy = 2 * rho[1, 0]
        self.logical_dm = (identity + xy.real * x_out + xy.imag * y_out + (rho[0, 0] - rho[1, 1]) * z_out) / 2


def couple_ideal_modes(left: torch.Tensor, right: torch.Tensor, operation: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate two (q,p) shifts through a signed SUM or the balanced Bell circuit.

    The balanced map is restricted to qunaught preparation and Bell readout.
    Its outputs need not be independent square grids. The protocol handles
    the logical correlations and measurement byproducts separately.
    """
    if left.shape != (2,) or right.shape != (2,):
        raise ValueError('Expected two (q,p) displacement vectors')
    if operation in ('sum+', 'sum-'):
        sign = 1 if operation == 'sum+' else -1
        return (
            torch.stack((left[0], left[1] - sign * right[1])),
            torch.stack((right[0] + sign * left[0], right[1])),
        )
    if operation == 'bell_bs':
        return (left - right) / sqrt(2), (left + right) / sqrt(2)
    raise ValueError('Unsupported ideal coupling. Specify a finite-energy model for this operation')


def random_shift(like: torch.Tensor, sigma: float, generator: torch.Generator) -> torch.Tensor:
    """Draw an independent additive displacement without advancing the caller's RNG."""
    if not sigma:
        return torch.zeros_like(like)
    return torch.randn(2, device=like.device, dtype=like.dtype, generator=generator) * sigma


def retain_bell_output(state: IdealGKPState, second: torch.Tensor, byproduct: tuple[int, int]) -> IdealGKPState:
    """Keep A2 in the physical Bell branch X^x Z^z rho Z^z X^x.

    The previous displacement and pending frame enter the measured arms.
    A fresh output mode starts with just its own displacement and no frame.
    """
    x, z = byproduct
    rho = state.logical_dm
    if x:
        rho = rho.flip((0, 1))
    if z:
        rho = rho * rho.new_tensor([[1, -1], [-1, 1]])
    output = IdealGKPState(None).to(device=second.device, dtype=second.dtype)
    output.logical_dm = rho.clone()
    output.pauli_frame = torch.zeros_like(state.pauli_frame)
    output.displacement = second
    return output
