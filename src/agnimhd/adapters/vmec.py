"""Direct VMEC ``wout_*.nc`` -> :class:`agnimhd.EquilibriumData` interior PEST adapter.

Evaluates a stellarator-symmetric VMEC++ ``wout`` file directly on the PEST
nodes of an :class:`~agnimhd.Basis` in SI units without requiring DESC.

VMEC++ grid and sign conventions

- Full-grid fields (``s_j = j / (ns - 1)``): ``rmnc``, ``zmns``, ``iotaf``,
  ``presf``, ``phi``, ``bsubsmns``, ``currumnc``, ``currvmnc`` (and
  ``lmns_full`` when present).
- Half-grid fields (``s_{j-1/2} = (j - 1/2) / (ns - 1)``, index ``0`` unused):
  ``lmns``, ``gmnc``, ``bmnc``, ``bsubumnc``, ``bsubvmnc``, ``bsupumnc``,
  ``bsupvmnc``.
- Right-handed PEST chart ``(rho, v, phi)`` with ``rho = sqrt(s)``,
  ``v = signgs * (u + lambda)``, ``iota_PEST = signgs * iota_VMEC``,
  ``psi_r = rho * phi[-1] / pi``, ``psi_rr = phi[-1] / pi``.
"""

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline
from scipy.io import netcdf_file

from ..backend import errorif
from ..equilibrium import EquilibriumData

__all__ = [
    "VmecDiagnostics",
    "VmecWout",
    "VmecWriterCheck",
    "from_vmec",
    "load_vmec_wout",
    "vmec_diagnostics",
]

logger = logging.getLogger(__name__)

#: Exact SI permeability constant used inside VMEC++ / VMEC2000 writers
#: (``4e-7 * pi``, matching ``kMu0`` in VMEC++ ``output_quantities.cc``).
_VMEC_MU_0 = 4.0e-7 * np.pi

#: Default relative L2 tolerance for the automatic full-grid writer check
#: reproducing stored ``currumnc`` / ``currvmnc`` from regularized radial
#: derivatives of ``bsubumnc`` / ``bsubvmnc`` and full-grid ``bsubsmns``.
WRITER_GRID_REL_TOL = 1e-8

#: Largest PEST-root residual accepted from the bracketed Newton inversion.
PEST_ROOT_TOL = 1e-13

#: Smallest ``1 + d(lambda)/du`` chart Jacobian accepted on any surface.
CHART_JACOBIAN_FLOOR = 1e-6

#: Maximum bracketed Newton iterations for ``u + lambda(s, u, phi) = sigma * v``.
_NEWTON_MAX_ITER = 64

_REQUIRED_WOUT_KEYS = (
    "ns",
    "mpol",
    "ntor",
    "nfp",
    "signgs",
    "xm",
    "xn",
    "xm_nyq",
    "xn_nyq",
    "phi",
    "iotaf",
    "presf",
    "rmnc",
    "zmns",
    "lmns",
    "gmnc",
    "bmnc",
    "bsubumnc",
    "bsubvmnc",
    "bsubsmns",
    "bsupumnc",
    "bsupvmnc",
)


@dataclass(frozen=True)
class VmecWriterCheck:
    """Result of the automatic VMEC++ full/half-grid current consistency check."""

    verified: bool
    curru_rel_l2: float
    currv_rel_l2: float
    curru_max_abs: float
    currv_max_abs: float
    lmns_full_edge_max_abs: float | None
    has_lmns_full: bool
    tolerance: float

    def to_dict(self):
        """Return a JSON-serializable dict snapshot."""
        return asdict(self)


@dataclass(frozen=True)
class VmecWout:
    """Validated, immutable VMEC ``wout`` state on full and half radial grids."""

    path: str | None
    ns: int
    mpol: int
    ntor: int
    nfp: int
    signgs: int
    lasym: bool
    lfreeb: bool
    ier_flag: int | None
    version: float
    is_axisymmetric: bool
    s_full: np.ndarray
    s_half: np.ndarray
    rho_full: np.ndarray
    rho_half: np.ndarray
    phi: np.ndarray
    iotaf: np.ndarray
    iotas: np.ndarray | None
    presf: np.ndarray
    pres: np.ndarray | None
    ctor: float | None
    aminor_p: float | None
    rmajor_p: float | None
    volume_p: float | None
    xm: np.ndarray
    xn: np.ndarray
    xm_nyq: np.ndarray
    xn_nyq: np.ndarray
    rmnc: np.ndarray
    zmns: np.ndarray
    lmns: np.ndarray
    lmns_full: np.ndarray | None
    gmnc: np.ndarray
    bmnc: np.ndarray
    bsubumnc: np.ndarray
    bsubvmnc: np.ndarray
    bsubsmns: np.ndarray
    bsupumnc: np.ndarray
    bsupvmnc: np.ndarray
    currumnc: np.ndarray | None
    currvmnc: np.ndarray | None
    writer_check: VmecWriterCheck
    a_area: float


@dataclass(frozen=True)
class VmecDiagnostics:
    """Physical, geometric, current, and force-balance diagnostics on a basis."""

    signgs: int
    nfp: int
    mpol: int
    ntor: int
    ns: int
    is_axisymmetric: bool
    ier_flag: int | None
    writer_verified: bool
    writer_curru_rel_l2: float
    writer_currv_rel_l2: float
    writer_curru_max_abs: float
    writer_currv_max_abs: float
    lmns_full_edge_max_abs: float | None
    edge_presf_pa: float
    min_presf_pa: float
    min_chart_jacobian: float
    max_newton_residual: float
    a_area_m: float
    a_minor_p_m: float | None
    ip_integrated_a: float
    ctor_a: float | None
    g_geom_vs_gmnc_rel_l2: float
    b_reconstructed_rel_l2: float
    force_balance_interior_rel_l2: float
    force_balance_interior_max_abs: float
    outer_node_rho: float
    force_balance_outer_node_rel_l2: float
    force_balance_outer_node_max_abs: float
    force_balance_outer_node_mean_gradp: float
    force_balance_outer_node_mean_jxb: float
    j2_rel_l2: float
    j2_interior_rel_l2: float
    j_vec_rel_l2: float
    max_abs_j_sup_rho: float

    def to_dict(self):
        """Return a JSON-serializable dict snapshot."""
        return asdict(self)


def _freeze(arr, dtype=np.float64):
    """Return a contiguous read-only NumPy copy of ``arr``."""
    out = np.array(arr, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def _check_tol(value, name):
    """Validate a finite, non-negative real tolerance parameter."""
    errorif(
        isinstance(value, (bool, np.bool_)),
        TypeError,
        f"{name} must be a non-negative real number, got bool ({value!r}).",
    )
    errorif(
        not isinstance(value, (int, float, np.integer, np.floating)),
        TypeError,
        f"{name} must be a non-negative real number, got "
        f"{type(value).__name__} ({value!r}).",
    )
    tol = float(value)
    errorif(
        not np.isfinite(tol) or tol < 0.0,
        ValueError,
        f"{name} must be finite and non-negative, got {value!r}.",
    )
    return tol


def _validate_mode_index_array(raw_arr, name, *, non_negative=False):
    """Validate a 1-D finite exact-integer mode index array and freeze as ``int64``."""
    arr = np.asarray(raw_arr)
    errorif(
        arr.ndim != 1 or arr.size == 0,
        ValueError,
        f"{name} must be a non-empty 1-D array, got shape {arr.shape}.",
    )
    errorif(
        np.issubdtype(arr.dtype, np.bool_),
        TypeError,
        f"{name} must contain integer mode indices, not bool.",
    )
    if np.issubdtype(arr.dtype, np.integer):
        if np.issubdtype(arr.dtype, np.unsignedinteger):
            errorif(
                bool(np.any(arr > np.iinfo(np.int64).max)),
                ValueError,
                f"{name} contains values exceeding int64 range.",
            )
        out = _freeze(arr, dtype=np.int64)
    elif np.issubdtype(arr.dtype, np.floating):
        errorif(
            not np.all(np.isfinite(arr)),
            ValueError,
            f"{name} contains non-finite mode indices.",
        )
        errorif(
            bool(np.any(np.abs(arr) > float(1 << 53))),
            ValueError,
            f"{name} contains float mode indices outside exact integer range.",
        )
        rounded = np.rint(arr)
        errorif(
            not np.array_equal(arr, rounded),
            ValueError,
            f"{name} must contain exact integer mode indices "
            "(found fractional values).",
        )
        out = _freeze(rounded, dtype=np.int64)
    else:
        raise TypeError(
            f"{name} must contain integer mode indices, got dtype {arr.dtype}."
        )

    if non_negative:
        errorif(
            bool(np.any(out < 0)),
            ValueError,
            f"VMEC poloidal mode indices {name} must be non-negative.",
        )
    return out


def _check_unique_mode_pairs(xm, xn, name_m, name_n):
    """Verify equal length and reject duplicate ``(m, n)`` mode pairs loudly."""
    errorif(
        xm.shape != xn.shape,
        ValueError,
        f"{name_m} and {name_n} must have equal length, got {xm.shape} and {xn.shape}.",
    )
    pairs = np.column_stack([xm, xn])
    errorif(
        np.unique(pairs, axis=0).shape[0] != xm.size,
        ValueError,
        f"duplicate (m, n) mode pairs found in ({name_m}, {name_n}).",
    )


def _axisymmetric(xn, *fields):
    """Ignore projection roundoff, scaled separately for each Fourier field."""
    nonzero = xn != 0
    if not np.any(nonzero):
        return True
    tol = 64 * np.finfo(np.float64).eps
    return all(
        np.max(np.abs(a[:, nonzero])) <= tol * np.max(np.abs(a))
        for a in fields
        if a is not None
    )


def _check_axisymmetric_basis(wout, basis, *, label="basis"):
    """Reject ``n_zeta == 1`` bases when ``wout`` has nonzero 3D harmonics."""
    errorif(
        int(basis.n_zeta) == 1 and not bool(wout.is_axisymmetric),
        ValueError,
        f"{label}.n_zeta == 1 is only valid for axisymmetric VMEC equilibria; "
        "this wout has nonzero 3D (n != 0) harmonics and must keep full 3D NFP "
        "resolution.",
    )


def _as_strict_int(value, name):
    """Convert a scalar VMEC metadata entry to ``int``, rejecting bools and floats."""
    arr = np.asarray(value)
    errorif(
        arr.size != 1, ValueError, f"{name} must be a scalar, got shape {arr.shape}."
    )
    scalar = arr.reshape(-1)[0].item()
    errorif(
        isinstance(scalar, bool),
        TypeError,
        f"{name} must be an integer, not bool ({scalar!r}).",
    )
    if isinstance(scalar, (int, np.integer)):
        return int(scalar)
    if isinstance(scalar, (float, np.floating)):
        errorif(
            not np.isfinite(scalar) or float(scalar) != int(scalar),
            ValueError,
            f"{name} must be an integer, got {scalar!r}.",
        )
        return int(scalar)
    raise TypeError(f"{name} must be an integer, got {type(scalar).__name__}.")


def _read_raw_wout(path):
    """Load all variables of a VMEC ``wout`` file (NetCDF3 or NetCDF4/HDF5)."""
    p = Path(path)
    errorif(not p.is_file(), FileNotFoundError, f"VMEC wout file not found: {p}")
    with p.open("rb") as fh:
        magic = fh.read(8)
    if magic[:3] == b"CDF":
        with netcdf_file(str(p), "r", mmap=False) as f:
            return {k: np.array(v.data, copy=True) for k, v in f.variables.items()}
    if magic[:4] == b"\x89HDF":
        try:
            import netCDF4
        except ImportError:
            pass
        else:
            with netCDF4.Dataset(str(p), "r") as f:
                f.set_auto_mask(False)
                return {k: np.array(v[...], copy=True) for k, v in f.variables.items()}

        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                f"{p} is NetCDF4/HDF5, which requires netCDF4 or h5py to read."
            ) from exc
        with h5py.File(str(p), "r") as f:
            return {
                k: np.array(v[...], copy=True)
                for k, v in f.items()
                if isinstance(v, h5py.Dataset)
            }
    raise ValueError(
        f"{p} is not a recognized NetCDF3 or NetCDF4/HDF5 VMEC wout file "
        f"(magic bytes {magic[:4]!r})."
    )


def _logical_flag(raw, primary, fallback=None):
    """Read a VMEC logical flag (0/1 or bool) from ``raw``."""
    key = primary if primary in raw else fallback
    if key is None or key not in raw:
        return False
    values = np.asarray(raw[key])
    if values.size != 1 or values.item() not in (0, 1):
        raise ValueError(f"{key} must be a logical scalar (0 or 1).")
    return bool(values.item())


def _regularized_half_to_full_ds(arr_half, xm_nyq, ns):
    """VMEC++ odd-``m`` ``sqrt(s)``-regularized radial derivative.

    Maps half-grid values to interior full-grid points.
    """
    h = 1.0 / (ns - 1)
    s_int = np.arange(1, ns - 1, dtype=np.float64)[:, None] * h
    odd = (xm_nyq % 2 == 1)[None, :]
    inside = arr_half[1:-1] / np.sqrt(s_int - 0.5 * h)
    outside = arr_half[2:] / np.sqrt(s_int + 0.5 * h)
    return np.where(
        odd,
        np.sqrt(s_int) * (outside - inside) / h
        + (inside + outside) / (4.0 * np.sqrt(s_int)),
        (arr_half[2:] - arr_half[1:-1]) / h,
    )


def _eval_mirrored_radial(
    arr, modes_m, rho_grid, grid_kind, parity_kind, rho_eval, *, zero_axis_m0=False
):
    """Evaluate a radial mode table and its ``(d/drho, d^2/drho^2)`` at ``rho_eval``.

    Parameters
    ----------
    arr : ndarray, shape (ns, mn)
        Raw VMEC mode table (index 0 unused for ``grid_kind == "half"``).
    modes_m : ndarray of int, shape (mn,)
        Non-negative poloidal mode numbers ``m``.
    rho_grid : ndarray
        Positive radial grid nodes: ``rho_full`` (length ``ns``) for full grid,
        ``rho_half`` (length ``ns - 1``) for half grid.
    grid_kind : {"full", "half"}
    parity_kind : {"regular", "inv_sqrt"}
        ``"regular"`` mirrors ``f(-rho) = (-1)^m f(rho)`` with ``f(0) = 0`` for
        ``m >= 1`` (smooth fields ``R, Z, lambda, g, |B|, B_u, B_v, currv``).
        On the half grid, modes vanishing at the magnetic axis (``m >= 1``, and
        ``m == 0`` when ``zero_axis_m0=True``) include the exact axis knot
        ``(rho = 0, y = 0)`` so even ``m >= 2`` and ``B_u`` cannot retain a
        spurious ``O(1)`` axis offset.
        ``"inv_sqrt"`` captures near-axis polar scaling of radial-derivative
        fields (``B_s, curru``) on the full grid:

        - ``m == 1``: ``O(1 / rho)`` pole, mirroring ``rho * f(rho)`` evenly on
          ``rho > 0`` and dividing by ``rho``;
        - ``m in (0, 2)``: ``O(1)`` finite even limit, mirrored evenly on
          ``rho > 0``;
        - ``m >= 3``: ``O(rho^{m - 2}) -> 0``, mirrored with regular ``(-1)^m``
          parity and ``f(0) = 0`` on ``rho_full``.
    rho_eval : ndarray, shape (n_rho,)
        Evaluation radii in ``[0, 1]`` for ``"regular"`` or strictly ``(0, 1]``
        for ``"inv_sqrt"``.
    zero_axis_m0 : bool, optional
        If ``True`` (valid only for ``parity_kind="regular"``), also enforce
        ``f(0) = 0`` on ``m == 0`` modes (used for ``bsubumnc`` since
        ``e_u = dr/du = 0`` identically at the magnetic axis).

    Returns
    -------
    val, d1, d2 : ndarray, shape (n_rho, mn)
        Values, first and second derivatives with respect to ``rho``.
    """
    rho_eval = np.asarray(rho_eval, dtype=np.float64)
    modes_m = np.asarray(modes_m, dtype=np.int64)
    if np.any(modes_m < 0):
        raise ValueError("modes_m must be non-negative.")
    odd = (modes_m % 2) == 1
    n_r = rho_eval.size
    n_mn = modes_m.size

    if parity_kind == "regular":
        signs = np.where(odd, -1.0, 1.0)[None, :]
        zero_mask = np.ones(n_mn, dtype=bool) if zero_axis_m0 else (modes_m > 0)
        if grid_kind == "full":
            r_mir = np.concatenate([-rho_grid[:0:-1], rho_grid])
            y_pos = arr.copy()
            # Axis regularity: m >= 1 (and m == 0 when zero_axis_m0) vanishes at
            # rho = 0.
            y_pos[0, zero_mask] = 0.0
            y_mir = np.concatenate([signs * y_pos[:0:-1], y_pos], axis=0)
            cs = CubicSpline(r_mir, y_mir, axis=0, bc_type="not-a-knot")
            return cs(rho_eval), cs(rho_eval, 1), cs(rho_eval, 2)
        if grid_kind == "half":
            val = np.empty((n_r, n_mn), dtype=np.float64)
            d1 = np.empty((n_r, n_mn), dtype=np.float64)
            d2 = np.empty((n_r, n_mn), dtype=np.float64)
            free_mask = ~zero_mask
            if np.any(free_mask):
                r_mir_free = np.concatenate([-rho_grid[::-1], rho_grid])
                y_f = arr[1:, free_mask]
                cs_f = CubicSpline(
                    r_mir_free,
                    np.concatenate([y_f[::-1], y_f], axis=0),
                    axis=0,
                    bc_type="not-a-knot",
                )
                val[:, free_mask] = cs_f(rho_eval)
                d1[:, free_mask] = cs_f(rho_eval, 1)
                d2[:, free_mask] = cs_f(rho_eval, 2)
            if np.any(zero_mask):
                r_mir_zero = np.concatenate(
                    [-rho_grid[::-1], np.array([0.0]), rho_grid]
                )
                y_z = arr[1:, zero_mask]
                signs_z = signs[:, zero_mask]
                zeros_row = np.zeros((1, y_z.shape[1]), dtype=np.float64)
                y_mir_z = np.concatenate([signs_z * y_z[::-1], zeros_row, y_z], axis=0)
                cs_z = CubicSpline(r_mir_zero, y_mir_z, axis=0, bc_type="not-a-knot")
                val[:, zero_mask] = cs_z(rho_eval)
                d1[:, zero_mask] = cs_z(rho_eval, 1)
                d2[:, zero_mask] = cs_z(rho_eval, 2)
            return val, d1, d2
        raise ValueError(f"grid_kind must be 'full' or 'half', got {grid_kind!r}.")

    if parity_kind == "inv_sqrt":
        if zero_axis_m0:
            raise ValueError(
                "zero_axis_m0=True is only defined for parity_kind='regular'."
            )
        if grid_kind != "full":
            raise ValueError("parity_kind='inv_sqrt' is only defined on the full grid.")
        val = np.empty((n_r, n_mn), dtype=np.float64)
        d1 = np.empty((n_r, n_mn), dtype=np.float64)
        d2 = np.empty((n_r, n_mn), dtype=np.float64)

        m02 = (modes_m == 0) | (modes_m == 2)
        m1 = modes_m == 1
        m_hi = modes_m >= 3

        # Drop s = 0 where VMEC++ stores a linear-in-s extrapolation for O(1)
        # and 1/rho modes.
        r_pos = rho_grid[1:]
        r_mir_pos = np.concatenate([-r_pos[::-1], r_pos])
        if np.any(m02):
            ye = arr[1:, m02]
            cs_e = CubicSpline(
                r_mir_pos,
                np.concatenate([ye[::-1], ye], axis=0),
                axis=0,
                bc_type="not-a-knot",
            )
            val[:, m02] = cs_e(rho_eval)
            d1[:, m02] = cs_e(rho_eval, 1)
            d2[:, m02] = cs_e(rho_eval, 2)
        if np.any(m1):
            yo = arr[1:, m1] * r_pos[:, None]
            cs_o = CubicSpline(
                r_mir_pos,
                np.concatenate([yo[::-1], yo], axis=0),
                axis=0,
                bc_type="not-a-knot",
            )
            g0 = cs_o(rho_eval)
            g1 = cs_o(rho_eval, 1)
            g2 = cs_o(rho_eval, 2)
            r = rho_eval[:, None]
            val[:, m1] = g0 / r
            d1[:, m1] = (g1 * r - g0) / (r**2)
            d2[:, m1] = (g2 * (r**2) - 2.0 * g1 * r + 2.0 * g0) / (r**3)
        if np.any(m_hi):
            signs_hi = np.where(odd[m_hi], -1.0, 1.0)[None, :]
            r_mir_full = np.concatenate([-rho_grid[:0:-1], rho_grid])
            y_pos = arr[:, m_hi].copy()
            y_pos[0, :] = 0.0
            y_mir = np.concatenate([signs_hi * y_pos[:0:-1], y_pos], axis=0)
            cs_hi = CubicSpline(r_mir_full, y_mir, axis=0, bc_type="not-a-knot")
            val[:, m_hi] = cs_hi(rho_eval)
            d1[:, m_hi] = cs_hi(rho_eval, 1)
            d2[:, m_hi] = cs_hi(rho_eval, 2)
        return val, d1, d2

    raise ValueError(f"unknown parity_kind {parity_kind!r}.")


def _check_writer_grid(
    ns,
    xm,
    xm_nyq,
    xn_nyq,
    rho_half,
    lmns,
    lmns_full,
    bsubumnc,
    bsubvmnc,
    bsubsmns,
    currumnc,
    currvmnc,
    verify_writer_grid,
    tol,
):
    """Check full-grid currents and whether their harmonics permit one plane."""
    lmns_edge_diff = None
    if lmns_full is not None:
        lmns_at_1 = _eval_mirrored_radial(
            lmns, xm, rho_half, "half", "regular", np.array([1.0])
        )[0][0]
        lmns_edge_diff = float(np.max(np.abs(lmns_full[-1] - lmns_at_1)))

    missing = currumnc is None or currvmnc is None
    errorif(
        missing and verify_writer_grid,
        ValueError,
        "Unsupported VMEC writer: currumnc and currvmnc are required when "
        "verify_writer_grid=True to verify full-grid bsubsmns placement.",
    )
    nonzero = xn_nyq != 0
    eps = np.finfo(float).eps

    def current_error(stored, field, sign, modes):
        """Check each supplied component even when its sibling is absent."""
        if stored is None:
            return float("nan"), float("nan"), True

        radial = sign * _regularized_half_to_full_ds(field, xm_nyq, ns)
        angular = modes * bsubsmns[1:-1]
        interior = (radial - angular) / _VMEC_MU_0
        raw_max = 0.0
        if not np.any(stored[1:-1]):
            # Curl-free fields can cancel only to arithmetic precision. Even m
            # differences are rounded after subtraction. Odd m regularizes
            # each half-grid operand before subtracting, amplifying its error.
            scale = np.where(
                xm_nyq % 2,
                (ns - 1) * (np.abs(field[1:-1]) + np.abs(field[2:])),
                np.abs(radial),
            )
            limit = 32 * eps * (scale + np.abs(angular)) / _VMEC_MU_0
            raw_max = float(np.max(np.abs(interior)))
            interior = np.where(
                np.isfinite(limit) & (np.abs(interior) <= limit), 0.0, interior
            )

        # VMEC++ ExtrapolateFullGridEnds uses the adjacent interior rows
        # at each end and zeros the m > 1 axis modes. Test the ends separately
        # so a long radial grid cannot dilute an endpoint discrepancy.
        axis = np.where(xm_nyq <= 1, 2 * stored[1] - stored[2], 0.0)
        edge = 2 * stored[-2] - stored[-3]
        errors = []
        # Radial differentiation can magnify field roundoff. Only allow it
        # when the same harmonic agrees with its own curl, and is still small
        # relative to this current component. The fields are checked separately.
        peak = np.max(np.abs(stored))
        symmetric = not np.any(np.abs(stored[:, nonzero]) > np.sqrt(eps) * peak)
        for expected, ref in (
            (interior, stored[1:-1]),
            (axis, stored[0]),
            (edge, stored[-1]),
        ):
            diff = expected - ref
            if np.any(np.abs(diff[..., nonzero]) > 64 * eps * peak):
                symmetric = False
            scale = float(np.linalg.norm(ref))
            # A wholly missing current or endpoint has unit relative error
            # unless the independent prediction is zero too.
            relative = (
                float(np.linalg.norm(diff)) / scale
                if scale
                else float(np.any(expected))
            )
            errors.append((relative, float(np.max(np.abs(diff)))))
        rel, maximum = np.max(errors, axis=0).tolist()
        return rel, max(maximum, raw_max), symmetric

    cu_rel, cu_max, symmetric_u = current_error(currumnc, bsubvmnc, -1, xn_nyq)
    cv_rel, cv_max, symmetric_v = current_error(currvmnc, bsubumnc, 1, xm_nyq)
    if missing:
        cu_rel = cv_rel = cu_max = cv_max = float("nan")
    passed = (
        np.isfinite(cu_rel) and np.isfinite(cv_rel) and cu_rel <= tol and cv_rel <= tol
    )
    if verify_writer_grid and not passed:
        raise ValueError(
            "VMEC writer-grid self-check failed: stored currumnc/currvmnc do not "
            "match the full-grid curl(B)/mu_0 and extrapolated current endpoints "
            f"(curru_rel_l2={cu_rel:.3e}, currv_rel_l2={cv_rel:.3e}, "
            f"curru_max_abs={cu_max:.3e}, currv_max_abs={cv_max:.3e}, "
            f"tol={tol:.3e}). This adapter expects the VMEC++ full-grid convention "
            "for bsubsmns/currumnc/currvmnc and half-grid for bsubumnc/bsubvmnc."
        )
    check = VmecWriterCheck(
        verified=bool(passed),
        curru_rel_l2=cu_rel,
        currv_rel_l2=cv_rel,
        curru_max_abs=cu_max,
        currv_max_abs=cv_max,
        lmns_full_edge_max_abs=lmns_edge_diff,
        has_lmns_full=lmns_full is not None,
        tolerance=float(tol),
    )
    return check, symmetric_u and symmetric_v


def _pack_toroidal_coeffs(coeff_rmn, xm, xn, parity, phi_1d):
    """Contract toroidal modes ``n`` at 1-D ``phi_1d`` into ``(r, m, z)`` trig tables.

    For ``angle = m*u - n*phi``, every series evaluates as::

        F(r, u, phi_z) = sum_m [ Ac(r, m, z) cos(m*u) + As(r, m, z) sin(m*u) ]

    Returns ``(Ac, As, Ap_c, Ap_s, App_c, App_s)`` of shape ``(n_rho, m_max+1, n_z)``
    giving ``F``, ``dF/dphi``, and ``d^2F/dphi^2`` at fixed ``(s, u)``.
    """
    coeff_arr = np.asarray(coeff_rmn, dtype=np.float64)
    errorif(
        coeff_arr.ndim != 2,
        ValueError,
        f"coeff_rmn must be a 2-D array, got shape {coeff_arr.shape}.",
    )
    xm_i = _validate_mode_index_array(xm, "xm", non_negative=True)
    xn_i = _validate_mode_index_array(xn, "xn")
    _check_unique_mode_pairs(xm_i, xn_i, "xm", "xn")
    errorif(
        coeff_arr.shape[1] != xm_i.size,
        ValueError,
        f"coeff_rmn has {coeff_arr.shape[1]} modes, expected {xm_i.size}.",
    )
    m_max = int(np.max(xm_i))
    n_uniq, n_inv = np.unique(xn_i, return_inverse=True)
    n_rho = coeff_arr.shape[0]
    c_grid = np.zeros((n_rho, m_max + 1, n_uniq.size), dtype=np.float64)
    c_grid[:, xm_i, n_inv] = coeff_arr

    n_f = n_uniq.astype(np.float64)
    nphi = np.outer(n_f, phi_1d)
    cnp = np.cos(nphi)
    snp = np.sin(nphi)
    cn1 = c_grid * n_f[None, None, :]
    cn2 = c_grid * (n_f**2)[None, None, :]

    if parity == "cos":
        ac = np.einsum("rmn,nz->rmz", c_grid, cnp)
        a_s = np.einsum("rmn,nz->rmz", c_grid, snp)
        ap_c = np.einsum("rmn,nz->rmz", -cn1, snp)
        ap_s = np.einsum("rmn,nz->rmz", cn1, cnp)
        app_c = np.einsum("rmn,nz->rmz", -cn2, cnp)
        app_s = np.einsum("rmn,nz->rmz", -cn2, snp)
    elif parity == "sin":
        ac = np.einsum("rmn,nz->rmz", -c_grid, snp)
        a_s = np.einsum("rmn,nz->rmz", c_grid, cnp)
        ap_c = np.einsum("rmn,nz->rmz", -cn1, cnp)
        ap_s = np.einsum("rmn,nz->rmz", -cn1, snp)
        app_c = np.einsum("rmn,nz->rmz", cn2, snp)
        app_s = np.einsum("rmn,nz->rmz", -cn2, cnp)
    else:
        raise ValueError(f"parity must be 'cos' or 'sin', got {parity!r}.")
    return ac, a_s, ap_c, ap_s, app_c, app_s


def _eval_packed_m_trig(ac, a_s, cmu, smu, ms):
    """Evaluate ``(f, f_u, f_uu)`` reusing precomputed ``cos(m u), sin(m u)``."""
    m1 = ms[None, :, None]
    m2 = (ms**2)[None, :, None]
    f = np.einsum("rmz,rtzm->rtz", ac, cmu) + np.einsum("rmz,rtzm->rtz", a_s, smu)
    fu = np.einsum("rmz,rtzm->rtz", -ac * m1, smu) + np.einsum(
        "rmz,rtzm->rtz", a_s * m1, cmu
    )
    fuu = np.einsum("rmz,rtzm->rtz", -ac * m2, cmu) + np.einsum(
        "rmz,rtzm->rtz", -a_s * m2, smu
    )
    return f, fu, fuu


def _compute_area_minor_radius(rmnc, zmns, xm, xn, nfp, rho_full):
    """Compute area-based minor radius ``a = sqrt(<A(phi)> / pi)`` by 2D quadrature.

    Evaluates ``A(phi) = int_0^1 drho int_0^{2*pi} du |e_rho x e_u|`` using
    Gauss-Legendre radial quadrature and uniform poloidal/toroidal quadrature
    over one field period, matching AGNI's cross-section area contract.
    """
    m_max = int(np.max(xm))
    n_max = max(-int(xn.min()), int(xn.max())) // nfp
    n_rho_q = 32
    n_u_q = max(64, 4 * (m_max + 1))
    n_p_q = 1 if n_max == 0 else max(16, 4 * (n_max + 1))

    x_gl, w_gl = np.polynomial.legendre.leggauss(n_rho_q)
    rho_q = 0.5 * (x_gl + 1.0)
    w_rho = 0.5 * w_gl
    u_q = np.linspace(0.0, 2.0 * np.pi, n_u_q, endpoint=False)
    phi_q = np.linspace(0.0, 2.0 * np.pi / nfp, n_p_q, endpoint=False)

    r_c, r_r0, _ = _eval_mirrored_radial(rmnc, xm, rho_full, "full", "regular", rho_q)
    z_c, z_r0, _ = _eval_mirrored_radial(zmns, xm, rho_full, "full", "regular", rho_q)

    rc_ac, rc_as, *_ = _pack_toroidal_coeffs(r_c, xm, xn, "cos", phi_q)
    rr_ac, rr_as, *_ = _pack_toroidal_coeffs(r_r0, xm, xn, "cos", phi_q)
    zc_ac, zc_as, *_ = _pack_toroidal_coeffs(z_c, xm, xn, "sin", phi_q)
    zr_ac, zr_as, *_ = _pack_toroidal_coeffs(z_r0, xm, xn, "sin", phi_q)

    ms = np.arange(m_max + 1, dtype=np.float64)
    mu = np.outer(u_q, ms)
    cmu, smu = np.cos(mu), np.sin(mu)
    m1 = ms[None, :, None]

    r_u = np.einsum("rmz,tm->rtz", -rc_ac * m1, smu) + np.einsum(
        "rmz,tm->rtz", rc_as * m1, cmu
    )
    z_u = np.einsum("rmz,tm->rtz", -zc_ac * m1, smu) + np.einsum(
        "rmz,tm->rtz", zc_as * m1, cmu
    )
    r_rho = np.einsum("rmz,tm->rtz", rr_ac, cmu) + np.einsum("rmz,tm->rtz", rr_as, smu)
    z_rho = np.einsum("rmz,tm->rtz", zr_ac, cmu) + np.einsum("rmz,tm->rtz", zr_as, smu)

    d_area = np.abs(r_rho * z_u - r_u * z_rho)
    area_phi = np.einsum("r,rtz->z", w_rho, d_area) * (2.0 * np.pi / n_u_q)
    area_mean = float(np.mean(area_phi))
    errorif(
        not np.isfinite(area_mean) or area_mean <= 0.0,
        ValueError,
        f"computed cross-sectional area must be finite and positive, got {area_mean}.",
    )
    return float(np.sqrt(area_mean / np.pi))


def load_vmec_wout(
    wout_path, *, verify_writer_grid=True, writer_grid_tol=WRITER_GRID_REL_TOL
):
    """Load and validate a stellarator-symmetric VMEC++ equilibrium.

    Parameters
    ----------
    wout_path : path-like or VmecWout
        NetCDF file or previously loaded equilibrium.
    verify_writer_grid : bool
        Check full-grid current coefficients against the curl of the field.
    writer_grid_tol : float
        Relative tolerance for this check. A preloaded equilibrium is checked
        again against its current arrays at the requested tolerance.

    Returns
    -------
    VmecWout
        Read-only arrays and writer diagnostics. Check ``ier_flag`` separately
        for equilibrium convergence. A missing flag is recorded as ``None``.
    """
    tol = _check_tol(writer_grid_tol, "writer_grid_tol")
    if isinstance(wout_path, VmecWout):
        # A frozen dataclass can still be copied with different arrays. Rebuild
        # derived quantities and check the live fields as for a file.
        raw = {k: v for k, v in vars(wout_path).items() if v is not None}
        raw["version_"] = wout_path.version
        if wout_path.aminor_p is not None:
            raw["Aminor_p"] = wout_path.aminor_p
        if wout_path.rmajor_p is not None:
            raw["Rmajor_p"] = wout_path.rmajor_p
        wout_path = wout_path.path
    else:
        raw = _read_raw_wout(wout_path)
    missing = [k for k in _REQUIRED_WOUT_KEYS if k not in raw]
    errorif(
        bool(missing),
        ValueError,
        f"VMEC wout {wout_path} is missing required variable(s): {sorted(missing)}.",
    )

    lasym = _logical_flag(raw, "lasym__logical__", "lasym")
    errorif(
        lasym,
        ValueError,
        f"VMEC wout {wout_path} has lasym=1 (non-stellarator-symmetric), "
        "which is unsupported by this adapter.",
    )
    lrfp = _logical_flag(raw, "lrfp__logical__", "lrfp")
    errorif(
        lrfp,
        ValueError,
        f"VMEC wout {wout_path} has lrfp=1 (poloidal-flux radial coordinate), "
        "which is unsupported by this adapter.",
    )
    lfreeb = _logical_flag(raw, "lfreeb__logical__", "lfreeb")

    ns = _as_strict_int(raw["ns"], "ns")
    mpol = _as_strict_int(raw["mpol"], "mpol")
    ntor = _as_strict_int(raw["ntor"], "ntor")
    nfp = _as_strict_int(raw["nfp"], "nfp")
    signgs = _as_strict_int(raw["signgs"], "signgs")
    ier_flag = (
        _as_strict_int(raw["ier_flag"], "ier_flag") if "ier_flag" in raw else None
    )
    version = (
        float(np.asarray(raw["version_"]).reshape(-1)[0])
        if "version_" in raw
        else float("nan")
    )

    errorif(
        ns < 5, ValueError, f"ns must be >= 5 for radial spline evaluation, got {ns}."
    )
    errorif(mpol < 1, ValueError, f"mpol must be >= 1, got {mpol}.")
    errorif(ntor < 0, ValueError, f"ntor must be >= 0, got {ntor}.")
    errorif(nfp < 1, ValueError, f"nfp must be >= 1, got {nfp}.")
    errorif(
        signgs not in (-1, 1),
        ValueError,
        f"signgs must be -1 or +1, got {signgs}.",
    )
    if ier_flag is not None and ier_flag != 0:
        logger.warning("VMEC wout %s has nonzero ier_flag=%d.", wout_path, ier_flag)

    xm = _validate_mode_index_array(raw["xm"], "xm", non_negative=True)
    xn = _validate_mode_index_array(raw["xn"], "xn")
    xm_nyq = _validate_mode_index_array(raw["xm_nyq"], "xm_nyq", non_negative=True)
    xn_nyq = _validate_mode_index_array(raw["xn_nyq"], "xn_nyq")
    _check_unique_mode_pairs(xm, xn, "xm", "xn")
    _check_unique_mode_pairs(xm_nyq, xn_nyq, "xm_nyq", "xn_nyq")
    mnmax = xm.size
    mnmax_nyq = xm_nyq.size
    # A VMEC mode table includes all poloidal orders up to its highest m.
    # Bound the packed coefficient dimension before allocating the grid.
    errorif(
        np.max(xm) >= mpol or np.max(xm) >= mnmax or np.max(xm_nyq) >= mnmax_nyq,
        ValueError,
        "Poloidal mode index exceeds the VMEC mode table.",
    )
    errorif(
        bool(np.any(xn % nfp != 0)) or bool(np.any(xn_nyq % nfp != 0)),
        ValueError,
        f"VMEC toroidal mode indices xn/xn_nyq must be multiples of nfp={nfp}.",
    )
    # A contiguous VMEC spectrum must have at least |n| + 1 entries.
    # Bound both signs before allocating the area quadrature. Taking abs
    # in NumPy can overflow for the smallest signed integer.
    for modes in (xn, xn_nyq):
        limit = (modes.size - 1) * nfp
        errorif(
            int(modes.min()) < -limit or int(modes.max()) > limit,
            ValueError,
            "Toroidal mode index exceeds the VMEC mode table.",
        )

    def _load_1d(key):
        if key not in raw:
            return None
        arr = _freeze(raw[key], dtype=np.float64)
        errorif(
            arr.shape != (ns,),
            ValueError,
            f"{key} must have shape ({ns},), got {arr.shape}.",
        )
        errorif(
            not np.all(np.isfinite(arr)),
            ValueError,
            f"{key} contains non-finite entries.",
        )
        return arr

    def _load_2d(key, ncols):
        if key not in raw:
            return None
        arr = _freeze(raw[key], dtype=np.float64)
        errorif(
            arr.shape != (ns, ncols),
            ValueError,
            f"{key} must have shape ({ns}, {ncols}), got {arr.shape}.",
        )
        errorif(
            not np.all(np.isfinite(arr)),
            ValueError,
            f"{key} contains non-finite entries.",
        )
        return arr

    phi = _load_1d("phi")
    iotaf = _load_1d("iotaf")
    iotas = _load_1d("iotas")
    presf = _load_1d("presf")
    pres = _load_1d("pres")

    rmnc = _load_2d("rmnc", mnmax)
    zmns = _load_2d("zmns", mnmax)
    lmns = _load_2d("lmns", mnmax)
    lmns_full = _load_2d("lmns_full", mnmax)

    gmnc = _load_2d("gmnc", mnmax_nyq)
    bmnc = _load_2d("bmnc", mnmax_nyq)
    bsubumnc = _load_2d("bsubumnc", mnmax_nyq)
    bsubvmnc = _load_2d("bsubvmnc", mnmax_nyq)
    bsubsmns = _load_2d("bsubsmns", mnmax_nyq)
    bsupumnc = _load_2d("bsupumnc", mnmax_nyq)
    bsupvmnc = _load_2d("bsupvmnc", mnmax_nyq)
    currumnc = _load_2d("currumnc", mnmax_nyq)
    currvmnc = _load_2d("currvmnc", mnmax_nyq)

    h = 1.0 / (ns - 1)
    s_full = _freeze(np.linspace(0.0, 1.0, ns))
    s_half = _freeze((np.arange(1, ns, dtype=np.float64) - 0.5) * h)
    rho_full = _freeze(np.sqrt(s_full))
    rho_half = _freeze(np.sqrt(s_half))

    phi_edge = float(phi[-1])
    errorif(
        not np.isfinite(phi_edge) or abs(phi_edge) == 0.0,
        ValueError,
        f"toroidal flux phi[-1] must be finite and nonzero, got {phi_edge}.",
    )
    phi_linear = s_full * phi_edge
    phi_dev = float(np.max(np.abs(phi - phi_linear)))
    errorif(
        phi_dev > 1e-8 * abs(phi_edge),
        ValueError,
        f"VMEC toroidal flux phi(s) is not linear in s (max deviation {phi_dev:.3e} vs "
        f"|phi[-1]|={abs(phi_edge):.3e}); non-identity APHI maps are unsupported.",
    )

    # Verify stored gmnc (m=0, n=0) sign agrees with signgs.
    g00_idx = np.flatnonzero((xm_nyq == 0) & (xn_nyq == 0))
    errorif(
        g00_idx.size != 1,
        ValueError,
        f"expected exactly one (m=0, n=0) Nyquist harmonic in gmnc, "
        f"found {g00_idx.size}.",
    )
    g00_half = gmnc[1:, int(g00_idx[0])]
    errorif(
        bool(np.any(signgs * g00_half <= 0.0)),
        ValueError,
        f"signgs={signgs} contradicts gmnc (m=0, n=0) on half grid "
        f"(min={float(np.min(g00_half)):.3e}, max={float(np.max(g00_half)):.3e}).",
    )

    min_presf = float(np.min(presf))
    max_presf = float(np.max(np.abs(presf)))
    if min_presf < 0.0:
        if abs(min_presf) <= 1e-3 * max(max_presf, 1.0):
            logger.info(
                "VMEC wout %s has tiny negative presf noise "
                "(min=%.4e Pa, edge=%.4e Pa).",
                wout_path,
                min_presf,
                float(presf[-1]),
            )
        else:
            logger.warning(
                "VMEC wout %s has negative presf (min=%.4e Pa, edge=%.4e Pa).",
                wout_path,
                min_presf,
                float(presf[-1]),
            )

    writer_check, symmetric_current = _check_writer_grid(
        ns=ns,
        xm=xm,
        xm_nyq=xm_nyq,
        xn_nyq=xn_nyq,
        rho_half=rho_half,
        lmns=lmns,
        lmns_full=lmns_full,
        bsubumnc=bsubumnc,
        bsubvmnc=bsubvmnc,
        bsubsmns=bsubsmns,
        currumnc=currumnc,
        currvmnc=currvmnc,
        verify_writer_grid=verify_writer_grid,
        tol=tol,
    )

    def _opt_float(key):
        if key not in raw:
            return None
        val = float(np.asarray(raw[key]).reshape(-1)[0])
        return val if np.isfinite(val) else None

    is_axisymmetric = (
        _axisymmetric(xn, rmnc, zmns, lmns[1:], lmns_full)
        and _axisymmetric(
            xn_nyq,
            gmnc[1:],
            bmnc[1:],
            bsubumnc[1:],
            bsubvmnc[1:],
            bsubsmns,
            bsupumnc[1:],
            bsupvmnc[1:],
        )
        and symmetric_current
    )

    a_area = _compute_area_minor_radius(rmnc, zmns, xm, xn, nfp, rho_full)

    return VmecWout(
        path=str(Path(wout_path).resolve()) if wout_path is not None else None,
        ns=ns,
        mpol=mpol,
        ntor=ntor,
        nfp=nfp,
        signgs=signgs,
        lasym=lasym,
        lfreeb=lfreeb,
        ier_flag=ier_flag,
        version=version,
        is_axisymmetric=is_axisymmetric,
        s_full=s_full,
        s_half=s_half,
        rho_full=rho_full,
        rho_half=rho_half,
        phi=phi,
        iotaf=iotaf,
        iotas=iotas,
        presf=presf,
        pres=pres,
        ctor=_opt_float("ctor"),
        aminor_p=_opt_float("Aminor_p"),
        rmajor_p=_opt_float("Rmajor_p"),
        volume_p=_opt_float("volume_p"),
        xm=xm,
        xn=xn,
        xm_nyq=xm_nyq,
        xn_nyq=xn_nyq,
        rmnc=rmnc,
        zmns=zmns,
        lmns=lmns,
        lmns_full=lmns_full,
        gmnc=gmnc,
        bmnc=bmnc,
        bsubumnc=bsubumnc,
        bsubvmnc=bsubvmnc,
        bsubsmns=bsubsmns,
        bsupumnc=bsupumnc,
        bsupvmnc=bsupvmnc,
        currumnc=currumnc,
        currvmnc=currvmnc,
        writer_check=writer_check,
        a_area=a_area,
    )


def _solve_pest_u(lam_ac, lam_as, lam_bound_r, theta_pest, signgs):
    """Solve ``u + lambda(rho_i, u, phi_k) = signgs * theta_pest_j``.

    Uses bracketed Newton iteration and returns
    ``(u_rtz, max_residual, min_chart_jacobian)`` where ``u_rtz`` has shape
    ``(n_rho, n_theta, n_zeta)``.
    """
    n_rho, m_size, n_zeta = lam_ac.shape
    n_theta = theta_pest.size
    ms = np.arange(m_size, dtype=np.float64)
    m1 = ms[None, :, None]

    target = np.broadcast_to(
        (float(signgs) * theta_pest)[None, :, None], (n_rho, n_theta, n_zeta)
    ).copy()
    bound = np.broadcast_to(
        (lam_bound_r[:, None, None] + 1e-3), (n_rho, n_theta, n_zeta)
    )
    lo = target - bound
    hi = target + bound
    u = target.copy()

    def _eval_fg(u_arr):
        mu = u_arr[..., None] * ms
        cmu = np.cos(mu)
        smu = np.sin(mu)
        lam = np.einsum("rmz,rtzm->rtz", lam_ac, cmu) + np.einsum(
            "rmz,rtzm->rtz", lam_as, smu
        )
        lam_u = np.einsum("rmz,rtzm->rtz", -lam_ac * m1, smu) + np.einsum(
            "rmz,rtzm->rtz", lam_as * m1, cmu
        )
        return u_arr + lam - target, 1.0 + lam_u

    # Verify strict bracket endpoints before iterating.
    g_lo, _ = _eval_fg(lo)
    g_hi, _ = _eval_fg(hi)
    errorif(
        bool(np.any(g_lo > 0.0)) or bool(np.any(g_hi < 0.0)),
        ValueError,
        "failed to bracket PEST angle root u + lambda = signgs * theta_PEST.",
    )

    max_res = float("inf")
    min_d = float("inf")
    for _ in range(_NEWTON_MAX_ITER):
        g, d = _eval_fg(u)
        max_res = float(np.max(np.abs(g)))
        min_d = float(np.min(d))
        if max_res <= 1e-14:
            break
        lo = np.where(g < 0.0, u, lo)
        hi = np.where(g > 0.0, u, hi)
        safe_d = np.where(d > 0.0, d, 1.0)
        cand = u - g / safe_d
        use_newton = (d > 0.0) & (cand > lo) & (cand < hi)
        u = np.where(use_newton, cand, 0.5 * (lo + hi))

    g_final, d_final = _eval_fg(u)
    max_res = float(np.max(np.abs(g_final)))
    min_d = float(np.min(d_final))
    errorif(
        not np.isfinite(max_res) or max_res > PEST_ROOT_TOL,
        ValueError,
        f"PEST angle inversion u + lambda = signgs * theta_PEST failed to converge "
        f"(max |res| = {max_res:.3e} > {PEST_ROOT_TOL:.3e}).",
    )
    errorif(
        not np.isfinite(min_d) or min_d <= CHART_JACOBIAN_FLOOR,
        ValueError,
        f"PEST chart Jacobian 1 + d(lambda)/du is non-positive or degenerate "
        f"(min = {min_d:.3e} <= {CHART_JACOBIAN_FLOOR:.3e}).",
    )
    return u, max_res, min_d


def _chart_sample_min(lam_c, xm, xn, n_u, n_p):
    """Sample each surface on a periodic mesh, with n in periods of the mesh."""
    phi = np.linspace(0.0, 2 * np.pi, n_p, endpoint=False)
    ac, a_s, *_ = _pack_toroidal_coeffs(lam_c, xm, xn, "sin", phi)
    ms = np.arange(ac.shape[1], dtype=np.float64)
    mu = np.outer(np.linspace(0.0, 2 * np.pi, n_u, endpoint=False), ms)
    m = ms[None, :, None]
    lam_u = np.einsum("rmz,tm->rtz", -ac * m, np.sin(mu)) + np.einsum(
        "rmz,tm->rtz", a_s * m, np.cos(mu)
    )
    return 1.0 + np.min(lam_u, axis=(1, 2))


def _check_chart_margin_surfaces(lam_c, xm, xn):
    """Check the entire angular chart at each requested radius before inversion.

    On a periodic cell, linear interpolation errs by at most h**2 max|f''| / 8.
    Applying this to each angle bounds the gap between the minimum vertex value
    and the true minimum. The reported diagnostic remains a sampled value.
    """
    period = int(np.gcd.reduce(xn)) or 1
    n = xn // period
    m = xm.astype(np.float64)
    amp = np.abs(lam_c * m)
    total = amp.sum(axis=1)
    curvature_u = amp @ (m**2)
    curvature_p = amp @ (n.astype(np.float64) ** 2)
    n_u = max(32, 4 * (int(xm.max()) + 1))
    n_p = max(16, 4 * np.unique(n).size) if np.any(n) else 1
    # Keep a margin for floating-point evaluation of the Fourier sum.
    slack = 16 * np.finfo(float).eps * xm.size * (1.0 + total)
    rows = np.arange(len(lam_c))
    minimum = np.inf
    while rows.size:
        # Limit both the sample grid and the poloidal trigonometric table.
        if n_u * max(n_p, int(xm.max()) + 1) > 2**20:
            raise ValueError("Could not establish a positive PEST chart margin.")
        # Bound temporary storage independently of the number of radii.
        batch = 2**21 // (n_u * n_p)
        sample = np.empty(rows.size)
        for start in range(0, rows.size, batch):
            block = slice(start, start + batch)
            sample[block] = _chart_sample_min(lam_c[rows[block]], xm, n, n_u, n_p)
        if not np.isfinite(sample).all():
            raise ValueError("Non-finite PEST chart derivative.")
        minimum = min(minimum, float(sample.min()))
        if minimum <= CHART_JACOBIAN_FLOOR:
            return minimum
        err_u = (2 * np.pi / n_u) ** 2 * curvature_u[rows] / 8
        err_p = (2 * np.pi / n_p) ** 2 * curvature_p[rows] / 8
        bound = np.maximum(1 - total[rows], sample - err_u - err_p)
        uncertain = ~(bound > CHART_JACOBIAN_FLOOR + slack[rows])
        rows = rows[uncertain]
        if rows.size:
            if err_u[uncertain].max() >= err_p[uncertain].max():
                n_u *= 2
            else:
                n_p *= 2
    return minimum


def _evaluate_interior(
    wout, rho_n, theta_n, phi_n, *, direct_current=False, compute_diagnostics=True
):
    """Evaluate AGNI interior PEST fields and optional diagnostics.

    Takes flat-node coordinate arrays ``(rho_n, theta_n, phi_n)``.
    """
    rho_n = np.asarray(rho_n, dtype=np.float64)
    theta_n = np.asarray(theta_n, dtype=np.float64)
    phi_n = np.asarray(phi_n, dtype=np.float64)
    n_rho, n_theta, n_zeta = rho_n.size, theta_n.size, phi_n.size
    errorif(
        bool(np.any(rho_n <= 0.0)) or bool(np.any(rho_n > 1.0 + 1e-12)),
        ValueError,
        f"AGNI radial nodes rho must lie in (0, 1], got "
        f"[{float(rho_n.min()):.3e}, {float(rho_n.max()):.3e}].",
    )
    rho_eval = np.minimum(rho_n, 1.0)
    s_eval = rho_eval**2
    sigma = float(wout.signgs)

    # 1. Radial splines of geometry (R, Z) on full grid and lambda on half grid.
    r_c, r_r0, r_rr0 = _eval_mirrored_radial(
        wout.rmnc, wout.xm, wout.rho_full, "full", "regular", rho_eval
    )
    z_c, z_r0, z_rr0 = _eval_mirrored_radial(
        wout.zmns, wout.xm, wout.rho_full, "full", "regular", rho_eval
    )
    l_c, l_r0, _ = _eval_mirrored_radial(
        wout.lmns, wout.xm, wout.rho_half, "half", "regular", rho_eval
    )

    chart_margin_grid = _check_chart_margin_surfaces(l_c, wout.xm, wout.xn)
    errorif(
        chart_margin_grid <= CHART_JACOBIAN_FLOOR,
        ValueError,
        f"PEST chart fold detected: min(1 + d(lambda)/du) = {chart_margin_grid:.3e} "
        f"<= {CHART_JACOBIAN_FLOOR:.3e}.",
    )

    # 2. Invert v = signgs * (u + lambda(rho, u, phi)) -> u(rho, v, phi).
    lam_ac, lam_as, lamp_ac, lamp_as, lampp_ac, lampp_as = _pack_toroidal_coeffs(
        l_c, wout.xm, wout.xn, "sin", phi_n
    )
    lam_bound = np.sum(np.abs(l_c), axis=1)
    u_rtz, max_res, min_d_nodes = _solve_pest_u(
        lam_ac, lam_as, lam_bound, theta_n, wout.signgs
    )
    min_chart_d = min(chart_margin_grid, min_d_nodes)

    # Precompute cos(m u), sin(m u) for the geometry/lambda mode spectrum.
    m_max = int(np.max(wout.xm))
    ms = np.arange(m_max + 1, dtype=np.float64)
    mu = u_rtz[..., None] * ms
    cmu, smu = np.cos(mu), np.sin(mu)

    # Lambda and its VMEC (rho0, u, phi0) derivatives up to 2nd order.
    _, lam_u, lam_uu = _eval_packed_m_trig(lam_ac, lam_as, cmu, smu, ms)
    lam_p0, lam_up0, _ = _eval_packed_m_trig(lamp_ac, lamp_as, cmu, smu, ms)
    lam_p0p0, _, _ = _eval_packed_m_trig(lampp_ac, lampp_as, cmu, smu, ms)
    lr0_ac, lr0_as, *_ = _pack_toroidal_coeffs(l_r0, wout.xm, wout.xn, "sin", phi_n)
    lam_r0, lam_r0u, _ = _eval_packed_m_trig(lr0_ac, lr0_as, cmu, smu, ms)

    # R, Z and their VMEC (rho0, u, phi0) derivatives up to 2nd order.
    r_ac, r_as, rp_ac, rp_as, rpp_ac, rpp_as = _pack_toroidal_coeffs(
        r_c, wout.xm, wout.xn, "cos", phi_n
    )
    rr0_ac, rr0_as, rr0p_ac, rr0p_as, *_ = _pack_toroidal_coeffs(
        r_r0, wout.xm, wout.xn, "cos", phi_n
    )
    rrr0_ac, rrr0_as, *_ = _pack_toroidal_coeffs(r_rr0, wout.xm, wout.xn, "cos", phi_n)

    z_ac, z_as, zp_ac, zp_as, zpp_ac, zpp_as = _pack_toroidal_coeffs(
        z_c, wout.xm, wout.xn, "sin", phi_n
    )
    zr0_ac, zr0_as, zr0p_ac, zr0p_as, *_ = _pack_toroidal_coeffs(
        z_r0, wout.xm, wout.xn, "sin", phi_n
    )
    zrr0_ac, zrr0_as, *_ = _pack_toroidal_coeffs(z_rr0, wout.xm, wout.xn, "sin", phi_n)

    R, R_u, R_uu = _eval_packed_m_trig(r_ac, r_as, cmu, smu, ms)
    R_p0, R_up0, _ = _eval_packed_m_trig(rp_ac, rp_as, cmu, smu, ms)
    R_p0p0, _, _ = _eval_packed_m_trig(rpp_ac, rpp_as, cmu, smu, ms)
    R_r0, R_r0u, _ = _eval_packed_m_trig(rr0_ac, rr0_as, cmu, smu, ms)
    R_r0p0, _, _ = _eval_packed_m_trig(rr0p_ac, rr0p_as, cmu, smu, ms)
    R_r0r0, _, _ = _eval_packed_m_trig(rrr0_ac, rrr0_as, cmu, smu, ms)

    Z, Z_u, Z_uu = _eval_packed_m_trig(z_ac, z_as, cmu, smu, ms)
    Z_p0, Z_up0, _ = _eval_packed_m_trig(zp_ac, zp_as, cmu, smu, ms)
    Z_p0p0, _, _ = _eval_packed_m_trig(zpp_ac, zpp_as, cmu, smu, ms)
    Z_r0, Z_r0u, _ = _eval_packed_m_trig(zr0_ac, zr0_as, cmu, smu, ms)
    Z_r0p0, _, _ = _eval_packed_m_trig(zr0p_ac, zr0p_as, cmu, smu, ms)
    Z_r0r0, _, _ = _eval_packed_m_trig(zrr0_ac, zrr0_as, cmu, smu, ms)

    # 3. Implicit PEST derivatives of u(rho, v, phi) and covariant PEST basis e_a.
    D = 1.0 + lam_u
    u_r = -lam_r0 / D
    u_v = sigma / D
    u_p = -lam_p0 / D

    D_v = u_v * lam_uu
    D_p = lam_up0 + u_p * lam_uu
    u_vv = -u_v * D_v / D
    u_vp = -u_v * D_p / D
    u_pp = -((lam_p0p0 + u_p * lam_up0) * D - lam_p0 * D_p) / (D**2)

    R_r = R_r0 + u_r * R_u
    Z_r = Z_r0 + u_r * Z_u
    R_v = u_v * R_u
    Z_v = u_v * Z_u
    R_p = R_p0 + u_p * R_u
    Z_p = Z_p0 + u_p * Z_u

    R_vv = u_vv * R_u + (u_v**2) * R_uu
    Z_vv = u_vv * Z_u + (u_v**2) * Z_uu
    R_vp = u_vp * R_u + u_v * (R_up0 + u_p * R_uu)
    Z_vp = u_vp * Z_u + u_v * (Z_up0 + u_p * Z_uu)
    R_pp = R_p0p0 + 2.0 * u_p * R_up0 + (u_p**2) * R_uu + u_pp * R_u
    Z_pp = Z_p0p0 + 2.0 * u_p * Z_up0 + (u_p**2) * Z_uu + u_pp * Z_u

    # Covariant PEST metric g_ab = e_a . e_b in cylindrical RPZ.
    g_rr = R_r**2 + Z_r**2
    g_rv = R_r * R_v + Z_r * Z_v
    g_rp = R_r * R_p + Z_r * Z_p
    g_vv = R_v**2 + Z_v**2
    g_vp = R_v * R_p + Z_v * Z_p
    g_pp = R_p**2 + R**2 + Z_p**2

    # Oriented triple product sqrtg = e_rho . (e_v x e_phi) = sigma * g_rho_u_p / D.
    det_ru = R_u * Z_r0 - R_r0 * Z_u
    g_rho_u_p = R * det_ru
    sqrtg = sigma * g_rho_u_p / D
    errorif(
        bool(np.any(sqrtg <= 0.0)),
        ValueError,
        f"PEST Jacobian sqrtg must be strictly positive everywhere; got "
        f"min={float(np.min(sqrtg)):.3e}.",
    )

    # Exact analytical partial derivatives of sqrtg at fixed PEST (rho, v, phi).
    g_r0_d = R_r0 * det_ru + R * (
        R_r0u * Z_r0 + R_u * Z_r0r0 - R_r0r0 * Z_u - R_r0 * Z_r0u
    )
    g_u_d = R_u * det_ru + R * (R_uu * Z_r0 + R_u * Z_r0u - R_r0u * Z_u - R_r0 * Z_uu)
    g_p0_d = R_p0 * det_ru + R * (
        R_up0 * Z_r0 + R_u * Z_r0p0 - R_r0p0 * Z_u - R_r0 * Z_up0
    )
    q_r0 = sigma * (g_r0_d * D - g_rho_u_p * lam_r0u) / (D**2)
    q_u = sigma * (g_u_d * D - g_rho_u_p * lam_uu) / (D**2)
    q_p0 = sigma * (g_p0_d * D - g_rho_u_p * lam_up0) / (D**2)
    sqrtg_r = q_r0 + u_r * q_u
    sqrtg_v = u_v * q_u
    sqrtg_p = q_p0 + u_p * q_u

    # grad(rho) = (e_v x e_p) / sqrtg in cylindrical RPZ, and g^{rr} = |grad(rho)|^2.
    N_R = -R * Z_v
    N_P = Z_v * R_p - R_v * Z_p
    N_Z = R * R_v
    w_R = N_R / sqrtg
    w_P = N_P / sqrtg
    w_Z = N_Z / sqrtg
    grad_rho = np.stack([w_R, w_P, w_Z], axis=-1)
    g_sup_rr = w_R**2 + w_P**2 + w_Z**2

    # 4. 1-D profiles on the PEST nodes.
    phi_edge = float(wout.phi[-1])
    rho_3d = np.broadcast_to(rho_eval[:, None, None], (n_rho, n_theta, n_zeta))
    psi_r = rho_3d * (phi_edge / np.pi)
    psi_rr = np.full((n_rho, n_theta, n_zeta), phi_edge / np.pi, dtype=np.float64)

    cs_iota = CubicSpline(wout.s_full, wout.iotaf, bc_type="not-a-knot")
    cs_pres = CubicSpline(wout.s_full, wout.presf, bc_type="not-a-knot")
    iota_1d = sigma * cs_iota(s_eval)
    p_1d = cs_pres(s_eval)
    dp_ds_1d = cs_pres(s_eval, 1)
    p_r_1d = 2.0 * rho_eval * dp_ds_1d

    iota = np.broadcast_to(iota_1d[:, None, None], (n_rho, n_theta, n_zeta))
    p = np.broadcast_to(p_1d[:, None, None], (n_rho, n_theta, n_zeta))
    p_r = np.broadcast_to(p_r_1d[:, None, None], (n_rho, n_theta, n_zeta))

    # 5. Magnetic field B in PEST coordinates and (B . grad) grad(rho) in RPZ.
    B_sup_p = psi_r / sqrtg
    B_sup_v = iota * B_sup_p

    N_R_v = -R_v * Z_v - R * Z_vv
    N_P_v = Z_vv * R_p + Z_v * R_vp - R_vv * Z_p - R_v * Z_vp
    N_Z_v = R_v**2 + R * R_vv

    N_R_p = -R_p * Z_v - R * Z_vp
    N_P_p = Z_vp * R_p + Z_v * R_pp - R_vp * Z_p - R_v * Z_pp
    N_Z_p = R_p * R_v + R * R_vp

    dw_R_v = (N_R_v - w_R * sqrtg_v) / sqrtg
    dw_P_v = (N_P_v - w_P * sqrtg_v) / sqrtg
    dw_Z_v = (N_Z_v - w_Z * sqrtg_v) / sqrtg

    # Include cylindrical basis rotation d(e_R)/dphi = +e_phi, d(e_phi)/dphi = -e_R.
    dw_R_p = (N_R_p - w_R * sqrtg_p) / sqrtg - w_P
    dw_P_p = (N_P_p - w_P * sqrtg_p) / sqrtg + w_R
    dw_Z_p = (N_Z_p - w_Z * sqrtg_p) / sqrtg

    b_dot_grad_grad_rho = np.stack(
        [
            B_sup_v * dw_R_v + B_sup_p * dw_R_p,
            B_sup_v * dw_P_v + B_sup_p * dw_P_p,
            B_sup_v * dw_Z_v + B_sup_p * dw_Z_p,
        ],
        axis=-1,
    )

    # 6. Explicit contravariant current (J^rho, J^theta_PEST, J^zeta) + diagnostics.
    # Signed VMEC Jacobian consistent with (R, Z) splines:
    # g_vmec = g_rho_u_p / (2 * rho).
    g_vmec = g_rho_u_p / (2.0 * rho_3d)

    m_max_nyq = int(np.max(wout.xm_nyq))
    ms_nyq = np.arange(m_max_nyq + 1, dtype=np.float64)
    mu_nyq = u_rtz[..., None] * ms_nyq
    cmu_n, smu_n = np.cos(mu_nyq), np.sin(mu_nyq)

    # B_u = B . e_u vanishes identically at rho = 0 for all m (including m = 0,
    # since e_u = dr/du = 0).
    bu_c, bu_r0, _ = _eval_mirrored_radial(
        wout.bsubumnc,
        wout.xm_nyq,
        wout.rho_half,
        "half",
        "regular",
        rho_eval,
        zero_axis_m0=True,
    )
    bv_c, bv_r0, _ = _eval_mirrored_radial(
        wout.bsubvmnc, wout.xm_nyq, wout.rho_half, "half", "regular", rho_eval
    )
    bu_ac, bu_as, bup_ac, bup_as, *_ = _pack_toroidal_coeffs(
        bu_c, wout.xm_nyq, wout.xn_nyq, "cos", phi_n
    )
    bv_ac, bv_as, *_ = _pack_toroidal_coeffs(
        bv_c, wout.xm_nyq, wout.xn_nyq, "cos", phi_n
    )
    _, bv_u, _ = _eval_packed_m_trig(bv_ac, bv_as, cmu_n, smu_n, ms_nyq)
    bu_p0, _, _ = _eval_packed_m_trig(bup_ac, bup_as, cmu_n, smu_n, ms_nyq)

    # J^s = (dB_phi/du - dB_u/dphi) / (mu_0 * g_vmec) — explicit radial current.
    currs = (bv_u - bu_p0) / _VMEC_MU_0

    has_supplied_curr = wout.currumnc is not None and wout.currvmnc is not None
    need_rec = compute_diagnostics or not has_supplied_curr
    if need_rec:
        bs_c, _, _ = _eval_mirrored_radial(
            wout.bsubsmns, wout.xm_nyq, wout.rho_full, "full", "inv_sqrt", rho_eval
        )
        bs_ac, bs_as, bsp_ac, bsp_as, *_ = _pack_toroidal_coeffs(
            bs_c, wout.xm_nyq, wout.xn_nyq, "sin", phi_n
        )
        bu_s_ac, bu_s_as, *_ = _pack_toroidal_coeffs(
            bu_r0 / (2.0 * rho_eval[:, None]), wout.xm_nyq, wout.xn_nyq, "cos", phi_n
        )
        bv_s_ac, bv_s_as, *_ = _pack_toroidal_coeffs(
            bv_r0 / (2.0 * rho_eval[:, None]), wout.xm_nyq, wout.xn_nyq, "cos", phi_n
        )
        _, bs_u, _ = _eval_packed_m_trig(bs_ac, bs_as, cmu_n, smu_n, ms_nyq)
        bs_p0, _, _ = _eval_packed_m_trig(bsp_ac, bsp_as, cmu_n, smu_n, ms_nyq)
        bu_s, _, _ = _eval_packed_m_trig(bu_s_ac, bu_s_as, cmu_n, smu_n, ms_nyq)
        bv_s, _, _ = _eval_packed_m_trig(bv_s_ac, bv_s_as, cmu_n, smu_n, ms_nyq)
        curru_rec = (bs_p0 - bv_s) / _VMEC_MU_0
        currv_rec = (bu_s - bs_u) / _VMEC_MU_0
    else:
        curru_rec = None
        currv_rec = None

    if has_supplied_curr:
        # curru = g_vmec * J^u has 1/rho scaling at m = 1, O(1) at m in (0, 2),
        # and O(rho^{m - 2}) -> 0 for m >= 3; currv = g_vmec * J^phi is smooth on axis.
        cu_sup_c, _, _ = _eval_mirrored_radial(
            wout.currumnc, wout.xm_nyq, wout.rho_full, "full", "inv_sqrt", rho_eval
        )
        cv_sup_c, _, _ = _eval_mirrored_radial(
            wout.currvmnc, wout.xm_nyq, wout.rho_full, "full", "regular", rho_eval
        )
        cu_ac, cu_as, *_ = _pack_toroidal_coeffs(
            cu_sup_c, wout.xm_nyq, wout.xn_nyq, "cos", phi_n
        )
        cv_ac, cv_as, *_ = _pack_toroidal_coeffs(
            cv_sup_c, wout.xm_nyq, wout.xn_nyq, "cos", phi_n
        )
        curru_sup, _, _ = _eval_packed_m_trig(cu_ac, cu_as, cmu_n, smu_n, ms_nyq)
        currv_sup, _, _ = _eval_packed_m_trig(cv_ac, cv_as, cmu_n, smu_n, ms_nyq)
    else:
        curru_sup, currv_sup = curru_rec, currv_rec

    def _to_pest_current(c_s, c_u, c_v):
        # Transform from signed-Jacobian VMEC (currs, curru, currv) = g_vmec * J^vmec
        # into right-handed PEST (J^rho, J^theta_PEST, J^zeta).
        j_s = c_s / g_vmec
        j_u = c_u / g_vmec
        j_p = c_v / g_vmec
        j_rho = j_s / (2.0 * rho_3d)
        j_v = sigma * ((lam_r0 / (2.0 * rho_3d)) * j_s + D * j_u + lam_p0 * j_p)
        return j_rho, j_v, j_p

    J_sup_rho, J_sup_theta, J_sup_zeta = _to_pest_current(currs, curru_sup, currv_sup)

    e_r = np.stack([R_r, np.zeros_like(R), Z_r], axis=-1)
    e_v = np.stack([R_v, np.zeros_like(R), Z_v], axis=-1)
    e_p = np.stack([R_p, R, Z_p], axis=-1)

    J_vec = (
        J_sup_rho[..., None] * e_r
        + J_sup_theta[..., None] * e_v
        + J_sup_zeta[..., None] * e_p
    )
    abs_J = np.linalg.norm(J_vec, axis=-1)
    j_cross_grad_rho = np.cross(J_vec, grad_rho)

    fields = dict(
        g_rr=g_rr.ravel(),
        g_rv=g_rv.ravel(),
        g_rp=g_rp.ravel(),
        g_vv=g_vv.ravel(),
        g_vp=g_vp.ravel(),
        g_pp=g_pp.ravel(),
        g_sup_rr=g_sup_rr.ravel(),
        sqrtg=sqrtg.ravel(),
        sqrtg_r=sqrtg_r.ravel(),
        sqrtg_v=sqrtg_v.ravel(),
        sqrtg_p=sqrtg_p.ravel(),
        J_sup_zeta=J_sup_zeta.ravel(),
        abs_J=abs_J.ravel(),
        iota=iota.ravel(),
        psi_r=psi_r.ravel(),
        psi_rr=psi_rr.ravel(),
        p=p.ravel(),
        p_r=p_r.ravel(),
        J_cross_grad_rho=j_cross_grad_rho.reshape(-1, 3),
        B_dot_grad_grad_rho=b_dot_grad_grad_rho.reshape(-1, 3),
    )
    if direct_current:
        fields["J_sup_rho"] = J_sup_rho.ravel()
        fields["J_sup_theta"] = J_sup_theta.ravel()

    eq_data = EquilibriumData(
        n_rho=n_rho,
        n_theta=n_theta,
        n_zeta=n_zeta,
        NFP=wout.nfp,
        a=wout.a_area,
        **fields,
    )

    if not compute_diagnostics:
        return eq_data, None

    # 7. Independent diagnostics: force balance, |J|^2 consistency, |B| vs bmnc,
    # g vs gmnc, I_p.
    J_rec_rho, J_rec_theta, J_rec_zeta = _to_pest_current(currs, curru_rec, currv_rec)
    J_rec_vec = (
        J_rec_rho[..., None] * e_r
        + J_rec_theta[..., None] * e_v
        + J_rec_zeta[..., None] * e_p
    )
    B_vec = B_sup_v[..., None] * e_v + B_sup_p[..., None] * e_p
    B_mod = np.linalg.norm(B_vec, axis=-1)

    bm_c, _, _ = _eval_mirrored_radial(
        wout.bmnc, wout.xm_nyq, wout.rho_half, "half", "regular", rho_eval
    )
    gm_c, _, _ = _eval_mirrored_radial(
        wout.gmnc, wout.xm_nyq, wout.rho_half, "half", "regular", rho_eval
    )
    bm_ac, bm_as, *_ = _pack_toroidal_coeffs(
        bm_c, wout.xm_nyq, wout.xn_nyq, "cos", phi_n
    )
    gm_ac, gm_as, *_ = _pack_toroidal_coeffs(
        gm_c, wout.xm_nyq, wout.xn_nyq, "cos", phi_n
    )
    b_wout, _, _ = _eval_packed_m_trig(bm_ac, bm_as, cmu_n, smu_n, ms_nyq)
    g_wout, _, _ = _eval_packed_m_trig(gm_ac, gm_as, cmu_n, smu_n, ms_nyq)

    b_rel_l2 = float(
        np.linalg.norm(B_mod - b_wout) / max(float(np.linalg.norm(b_wout)), 1e-300)
    )
    g_rel_l2 = float(
        np.linalg.norm(g_vmec - g_wout) / max(float(np.linalg.norm(g_wout)), 1e-300)
    )

    jxb = np.cross(J_vec, B_vec)
    grad_p = p_r[..., None] * grad_rho
    fb_res = jxb - grad_p
    fb_norm = np.linalg.norm(fb_res, axis=-1)
    gp_norm = np.linalg.norm(grad_p, axis=-1)
    jxb_norm = np.linalg.norm(jxb, axis=-1)

    int_sl = slice(1, -1) if n_rho >= 3 else slice(0, n_rho)
    fb_int_scale = max(
        float(np.linalg.norm(grad_p[int_sl])),
        float(np.linalg.norm(jxb[int_sl])),
        1e-300,
    )
    fb_int_rel = float(np.linalg.norm(fb_res[int_sl])) / fb_int_scale
    fb_int_max = float(np.max(fb_norm[int_sl]))

    fb_outer_scale = max(
        float(np.linalg.norm(grad_p[-1])), float(np.linalg.norm(jxb[-1])), 1e-300
    )
    fb_outer_rel = float(np.linalg.norm(fb_res[-1])) / fb_outer_scale
    fb_outer_max = float(np.max(fb_norm[-1]))
    fb_outer_gp = float(np.mean(gp_norm[-1]))
    fb_outer_jxb = float(np.mean(jxb_norm[-1]))

    j2_sup = np.sum(J_vec**2, axis=-1)
    j2_rec = np.sum(J_rec_vec**2, axis=-1)
    j2_rel_l2 = float(
        np.linalg.norm(j2_rec - j2_sup) / max(float(np.linalg.norm(j2_sup)), 1e-300)
    )
    resolved_mask = (rho_eval >= float(wout.rho_full[1])) & (rho_eval < 1.0 - 1e-12)
    if np.any(resolved_mask):
        j2_int_rel_l2 = float(
            np.linalg.norm(j2_rec[resolved_mask] - j2_sup[resolved_mask])
            / max(float(np.linalg.norm(j2_sup[resolved_mask])), 1e-300)
        )
    else:
        j2_int_rel_l2 = j2_rel_l2
    j_vec_rel_l2 = float(
        np.linalg.norm(J_rec_vec - J_vec) / max(float(np.linalg.norm(J_vec)), 1e-300)
    )

    # Integrated toroidal plasma current I_p = int_0^1 ds int_0^{2*pi} du J^phi |g_vmec|
    # = signgs * 2*pi * int_0^1 currv_00(s) ds (exact from stored full-grid currvmnc).
    c00_idx = np.flatnonzero((wout.xm_nyq == 0) & (wout.xn_nyq == 0))
    if wout.currvmnc is not None and c00_idx.size == 1:
        ip_integrated = float(
            wout.signgs
            * 2.0
            * np.pi
            * trapezoid(wout.currvmnc[:, int(c00_idx[0])], wout.s_full)
        )
    else:
        # Fallback: Ampere's law on the outermost half-grid surface via
        # bsubumnc(m=0,n=0).
        ip_integrated = float(
            wout.signgs * 2.0 * np.pi * wout.bsubumnc[-1, int(c00_idx[0])] / _VMEC_MU_0
        )

    diagnostics = VmecDiagnostics(
        ier_flag=wout.ier_flag,
        signgs=wout.signgs,
        nfp=wout.nfp,
        mpol=wout.mpol,
        ntor=wout.ntor,
        ns=wout.ns,
        is_axisymmetric=wout.is_axisymmetric,
        writer_verified=wout.writer_check.verified,
        writer_curru_rel_l2=wout.writer_check.curru_rel_l2,
        writer_currv_rel_l2=wout.writer_check.currv_rel_l2,
        writer_curru_max_abs=wout.writer_check.curru_max_abs,
        writer_currv_max_abs=wout.writer_check.currv_max_abs,
        lmns_full_edge_max_abs=wout.writer_check.lmns_full_edge_max_abs,
        edge_presf_pa=float(wout.presf[-1]),
        min_presf_pa=float(np.min(wout.presf)),
        min_chart_jacobian=float(min_chart_d),
        max_newton_residual=float(max_res),
        a_area_m=wout.a_area,
        a_minor_p_m=wout.aminor_p,
        ip_integrated_a=ip_integrated,
        ctor_a=wout.ctor,
        g_geom_vs_gmnc_rel_l2=g_rel_l2,
        b_reconstructed_rel_l2=b_rel_l2,
        force_balance_interior_rel_l2=fb_int_rel,
        force_balance_interior_max_abs=fb_int_max,
        outer_node_rho=float(rho_eval[-1]),
        force_balance_outer_node_rel_l2=fb_outer_rel,
        force_balance_outer_node_max_abs=fb_outer_max,
        force_balance_outer_node_mean_gradp=fb_outer_gp,
        force_balance_outer_node_mean_jxb=fb_outer_jxb,
        j2_rel_l2=j2_rel_l2,
        j2_interior_rel_l2=j2_int_rel_l2,
        j_vec_rel_l2=j_vec_rel_l2,
        max_abs_j_sup_rho=float(np.max(np.abs(J_sup_rho))),
    )
    return eq_data, diagnostics


def from_vmec(
    wout_path,
    basis,
    family=0,
    *,
    density=False,
    coarse=None,
    direct_current=False,
    verify_writer_grid=True,
):
    """Evaluate a VMEC++ equilibrium on fixed-boundary PEST nodes in SI units.

    Parameters
    ----------
    wout_path : path-like or VmecWout
        VMEC++ output or data from ``load_vmec_wout``.
    basis : Basis
        Fixed-boundary grid with poloidal angle ``signgs * (u + lambda)``.
    family : int
        Toroidal mode family for the differentiation matrix.
    density : bool
        Must be false. Supply mass density separately to the solver.
    coarse : Basis, optional
        Use ``basis.coarse(n_theta, n_zeta)`` for a two-level solve.
    direct_current : bool
        Retain the radial and poloidal current components.
    verify_writer_grid : bool
        Require the default writer-grid tolerance, including for loaded data.

    Returns
    -------
    tuple
        Equilibrium data and differentiation matrix. With ``coarse``, the
        third item is the coarse level from ``basis.coarse_level``.
    """
    errorif(
        basis.free_boundary or (coarse is not None and coarse.free_boundary),
        ValueError,
        "from_vmec requires fixed-boundary bases (free_boundary=False) "
        "because a wout file supplies no vacuum response.",
    )
    errorif(
        bool(density),
        ValueError,
        "VMEC wout files do not contain a mass-density profile; pass density=False "
        "or supply one explicitly via EquilibriumData.replace(density=...).",
    )
    wout = load_vmec_wout(wout_path, verify_writer_grid=verify_writer_grid)
    _check_axisymmetric_basis(wout, basis, label="basis")
    if coarse is not None:
        _check_axisymmetric_basis(wout, coarse, label="coarse")
        errorif(
            coarse != basis.coarse(coarse.n_theta, coarse.n_zeta),
            ValueError,
            "coarse must match basis.coarse(n_theta, n_zeta) so the equilibrium "
            "and differentiation matrices use the same grid.",
        )
    nodes, diffmat = basis.nodes_and_diffmat(wout.nfp, family)
    eq_data, _ = _evaluate_interior(
        wout,
        nodes["rho"],
        nodes["theta"],
        nodes["zeta"],
        direct_current=direct_current,
        compute_diagnostics=False,
    )
    if coarse is None:
        return eq_data, diffmat
    eq_coarse = from_vmec(
        wout,
        coarse,
        family=family,
        density=density,
        direct_current=direct_current,
        verify_writer_grid=verify_writer_grid,
    )[0]
    return eq_data, diffmat, basis.coarse_level(eq_coarse, family)


def vmec_diagnostics(wout_path, basis, *, verify_writer_grid=True):
    """Measure consistency on the family-zero PEST grid.

    Parameters
    ----------
    wout_path : path-like or VmecWout
        VMEC++ output or data from ``load_vmec_wout``.
    basis : Basis
        Grid for the equilibrium fields.
    verify_writer_grid : bool
        Require the default writer-grid tolerance.

    Returns
    -------
    VmecDiagnostics
        Writer status, chart residuals, radii, current, field and metric
        checks, and force-balance residuals on the interior and outermost
    grid node. The latter is at ``outer_node_rho``, which can be below 1.
    The edge pressure comes directly from the last VMEC flux surface.
    """
    wout = load_vmec_wout(wout_path, verify_writer_grid=verify_writer_grid)
    _check_axisymmetric_basis(wout, basis, label="basis")
    nodes, _ = basis.nodes_and_diffmat(wout.nfp, family=0)
    _, diagnostics = _evaluate_interior(
        wout,
        nodes["rho"],
        nodes["theta"],
        nodes["zeta"],
        direct_current=True,
    )
    return diagnostics
