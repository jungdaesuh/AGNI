"""Closed toroidal conducting wall surface for free-boundary ideal-MHD solves.

A :class:`FourierWall` represents a smooth closed toroidal surface ``(R(u, phi),
Z(u, phi))`` in cylindrical coordinates by its double-Fourier harmonics, always
oriented with outward normal ``n dS``, for use as the enclosing conducting shell
in the two-surface annular vacuum boundary-integral solve.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from ._enclosure import Surface, check_nested, exclude_zero
from .backend import errorif

__all__ = ["FourierWall"]


def _mode_indices(values, name):
    """Normalize scalar integer-valued harmonics without silently losing a mode."""
    modes = []
    for value in values:
        v = np.asarray(value)
        errorif(
            v.ndim != 0
            or v.dtype.kind not in "iuf"
            or (v.dtype.kind == "f" and (not np.isfinite(v) or v != np.trunc(v))),
            ValueError,
            f"FourierWall {name} modes must be finite integers, got {value!r}.",
        )
        modes.append(int(v))
    return tuple(modes)


def _periodic_dips(values):
    """Find 1-D minima strictly below at least one of their periodic neighbors."""
    left, right = np.roll(values, 1), np.roll(values, -1)
    return np.flatnonzero(
        (values <= left) & (values <= right) & ((values < left) | (values < right))
    )


def _bounded_minimum(f, center, step):
    """Refine a sampled minimum within one grid step in either direction."""
    bounds = (center - step, center + step)
    result = minimize_scalar(
        f, bounds=bounds, method="bounded", options={"xatol": 1e-12}
    )
    return float(result.fun)


def _normal_components(R, R_t, Z_t, R_p, Z_p):
    """Cross (R_t, 0, Z_t) with (R_p, R, Z_p) in the right-handed RPZ frame."""
    return -R * Z_t, Z_t * R_p - R_t * Z_p, R * R_t


def _local_minima_candidates(arr):
    """Return flat indices of periodic 2-D minima and toroidal envelope dips."""
    n_t, n_p = arr.shape
    tol = 1e-13 * max(float(np.max(np.abs(arr))), 1.0)
    if float(np.ptp(arr)) <= tol:
        return np.array([int(np.argmin(arr))], dtype=int)

    le_all = np.ones(arr.shape, dtype=bool)
    lt_any = np.zeros(arr.shape, dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                neighbor = np.roll(arr, (di, dj), axis=(0, 1))
                le_all &= arr <= neighbor
                lt_any |= arr < neighbor
    mask = le_all & lt_any
    # Keep one representative per flat ridge.
    if n_t > 1:
        mask[1:, np.ptp(arr, axis=0) <= tol] = False
    if n_p > 1:
        mask[np.ptp(arr, axis=1) <= tol, 1:] = False
        envelope = np.min(arr, axis=0)
        if float(np.ptp(envelope)) > tol:
            dips = _periodic_dips(envelope)
            mask[np.argmin(arr, axis=0)[dips], dips] = True
    flat = np.flatnonzero(mask.ravel())
    if flat.size == 0:
        return np.array([int(np.argmin(arr))], dtype=int)
    return flat[np.argsort(arr.ravel()[flat])]


@dataclass(frozen=True)
class FourierWall:
    """Closed toroidal conducting wall in cylindrical Fourier harmonics.

    Parametrized on ``(theta, phi) in [0, 2 pi)^2`` as

        R(theta, phi) = sum_k [ R_cos[k] cos(m[k]*theta - n[k]*phi)
                              + R_sin[k] sin(m[k]*theta - n[k]*phi) ]
        Z(theta, phi) = sum_k [ Z_sin[k] sin(m[k]*theta - n[k]*phi)
                              + Z_cos[k] cos(m[k]*theta - n[k]*phi) ]

    Both ``m[k]`` and ``n[k]`` must be integers. The ``n[k]`` are full-torus
    toroidal mode numbers (``0`` for axisymmetric walls, or multiples of
    ``NFP`` for ``NFP``-period stellarator walls).

    Both clockwise (DESC) and counter-clockwise (VMEC) poloidal
    orientations are accepted; :meth:`geometry` automatically orients the
    surface normal vector outward from the enclosed torus.

    Supported entry points: :func:`agnimhd.from_desc`,
    :meth:`agnimhd.sources.DescSource.evaluate`,
    :func:`agnimhd.adapters.desc_vacuum.phi_scaffold` /
    :func:`~agnimhd.adapters.desc_vacuum.phi_matrix`, and
    :class:`agnimhd.adapters.desc_objective.AgniStability`. For
    :func:`agnimhd.solve`, pass a pre-evaluated ``EquilibriumData`` built with
    ``wall=...`` (as for ``phi_*``).
    """

    m: tuple
    n: tuple
    R_cos: tuple
    Z_sin: tuple
    R_sin: tuple = None
    Z_cos: tuple = None
    _outward_sign: float = 1.0

    def __post_init__(self):
        m = _mode_indices(self.m, "m")
        n = _mode_indices(self.n, "n")
        R_cos = tuple(float(v) for v in self.R_cos)
        Z_sin = tuple(float(v) for v in self.Z_sin)
        R_sin = None if self.R_sin is None else tuple(float(v) for v in self.R_sin)
        Z_cos = None if self.Z_cos is None else tuple(float(v) for v in self.Z_cos)

        k = len(m)
        if not k:
            raise ValueError("FourierWall requires at least one mode.")
        if not (len(n) == len(R_cos) == len(Z_sin) == k):
            raise ValueError(
                f"m, n, R_cos, Z_sin must have the same length; got {k}, {len(n)}, "
                f"{len(R_cos)}, {len(Z_sin)}."
            )
        for name, values in (("R_sin", R_sin), ("Z_cos", Z_cos)):
            if values is not None and len(values) != k:
                raise ValueError(
                    f"{name} length {len(values)} does not match mode count {k}."
                )
        for values in (R_cos, Z_sin, R_sin, Z_cos):
            if values is not None and not np.all(np.isfinite(values)):
                raise ValueError("FourierWall coefficients must all be finite.")

        object.__setattr__(self, "m", m)
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "R_cos", R_cos)
        object.__setattr__(self, "Z_sin", Z_sin)
        object.__setattr__(self, "R_sin", R_sin)
        object.__setattr__(self, "Z_cos", Z_cos)

        object.__setattr__(self, "_outward_sign", self._validate_geometry())

    def _validate_geometry(self):
        """Check the wall and infer the outward normal sign from signed volume."""
        m_max = max(map(abs, self.m))
        n_max = max(map(abs, self.n))
        n_t = max(64, 8 * (m_max + 1))
        n_p = 1 if n_max == 0 else max(32, 8 * (n_max + 1))
        th = np.linspace(0.0, 2.0 * np.pi, n_t, endpoint=False)
        ph = np.linspace(0.0, 2.0 * np.pi, n_p, endpoint=False)
        T, P = np.meshgrid(th, ph, indexing="ij")
        R, _, R_t, Z_t, R_p, Z_p = self._eval_raw(T.ravel(), P.ravel())

        # A continuous radius with a positive sample stays positive if
        # (R, 0) never reaches the origin, even between nearby local minima.
        radius_error = "FourierWall reaches R <= 0 or is too close to the axis."
        errorif(np.min(R) <= 0, ValueError, radius_error)
        surface = Surface.from_wall(self)
        exclude_zero(
            surface.modes,
            surface.coefficients * [1, 0],
            np.array([np.pi, np.pi]),
            surface.tol,
            radius_error,
        )

        self._check_tangents((R_t**2 + Z_t**2).reshape(n_t, n_p), th, ph)
        nr, nphi, nz = _normal_components(R, R_t, Z_t, R_p, Z_p)
        n_norm = np.sqrt(nr**2 + nphi**2 + nz**2)
        if float(np.min(n_norm)) <= 1e-12 * float(np.max(n_norm)):
            raise ValueError(
                "FourierWall has a vanishing surface Jacobian (degenerate surface)."
            )
        dvol = np.mean(0.5 * R**2 * (-Z_t)) * (2.0 * np.pi) ** 2
        if abs(float(dvol)) < 1e-15:
            raise ValueError(
                "FourierWall has zero enclosed volume (degenerate surface)."
            )

        self._check_section_areas(m_max, ph)
        self._check_simple_sections()
        return 1.0 if dvol > 0.0 else -1.0

    def _check_tangents(self, speed2, theta, phi):
        """Refine local minima of squared poloidal speed to catch off-grid cusps."""
        message = (
            "FourierWall has a degenerate poloidal tangent "
            "(cusp or collapsed cross-section)."
        )
        peak = float(np.max(speed2))
        if peak <= 1e-30:
            raise ValueError(message)
        minimum = float(np.min(speed2))
        dt, dp = 2.0 * np.pi / len(theta), 2.0 * np.pi / len(phi)
        for index in _local_minima_candidates(speed2):
            i, j = np.unravel_index(int(index), speed2.shape)
            if len(phi) == 1:
                refined = _bounded_minimum(
                    lambda t: self._pol_speed2(t, 0.0), theta[i], dt
                )
                minimum = min(minimum, refined)
            else:
                for seed in (phi[j], phi[j] - 0.5 * dp, phi[j] + 0.5 * dp):
                    res = minimize(
                        lambda x: self._pol_speed2(x[0], x[1]),
                        [theta[i], seed],
                        method="Nelder-Mead",
                        options={"xatol": 1e-11, "fatol": 1e-16, "maxiter": 250},
                    )
                    minimum = min(minimum, float(res.fun))
                    if minimum <= 1e-16 * peak:
                        break
            if minimum <= 1e-16 * peak:
                raise ValueError(message)

    def _check_section_areas(self, m_max, phi):
        """Check signed area with exact poloidal quadrature and toroidal refinement."""
        theta = np.linspace(0.0, 2.0 * np.pi, max(32, 2 * m_max + 4), endpoint=False)

        def slice_area(p):
            """Return the signed area inside one poloidal cross section."""
            r, z, rt, zt, _, _ = self._eval_raw(theta, np.full_like(theta, p))
            return float(0.5 * np.mean(r * zt - z * rt) * 2.0 * np.pi)

        areas = np.array([slice_area(p) for p in phi])
        scale = float(np.max(np.abs(areas)))
        sign = 1.0 if areas[0] >= 0.0 else -1.0
        signed = sign * areas
        minimum = float(np.min(signed))
        if len(phi) > 1 and scale >= 1e-15 and minimum > 0.0:
            dp = 2.0 * np.pi / len(phi)
            if float(np.ptp(signed)) <= 1e-13 * scale:
                dips = [0]
            else:
                dips = _periodic_dips(signed)
                if not dips.size:
                    dips = [np.argmin(signed)]
            for j in dips:
                refined = _bounded_minimum(lambda p: sign * slice_area(p), phi[j], dp)
                minimum = min(minimum, refined)
                if minimum <= 1e-12 * scale:
                    break
        if scale < 1e-15 or minimum <= 1e-12 * scale or np.any(areas * areas[0] <= 0.0):
            raise ValueError(
                "FourierWall cross-section pinches or reverses orientation."
            )

    @property
    def is_axisymmetric(self):
        """bool : True when all toroidal mode numbers are zero."""
        return all(v == 0 for v in self.n)

    @property
    def stellsym(self):
        """bool : True when ``R_sin`` and ``Z_cos`` are absent or identically zero."""
        return (self.R_sin is None or all(v == 0.0 for v in self.R_sin)) and (
            self.Z_cos is None or all(v == 0.0 for v in self.Z_cos)
        )

    def check_nfp(self, nfp):
        """Check that the wall repeats over one field period.

        Parameters
        ----------
        nfp : int
            Number of field periods.

        Raises
        ------
        ValueError
            If a toroidal mode number is not a multiple of ``nfp``.
        """
        nfp = int(nfp)
        bad = [v for v in self.n if v % nfp != 0]
        errorif(
            bool(bad),
            ValueError,
            f"FourierWall toroidal modes {bad} are not multiples of NFP = {nfp}.",
        )

    def check_encloses(self, R, phi, Z, label="plasma boundary"):
        """Check points against the wall at their toroidal angles.

        Parameters
        ----------
        R, phi, Z : array_like
            Equal-length cylindrical coordinates in metres and radians.
        label : str
            Name of the point set in error messages.

        Raises
        ------
        ValueError
            If coordinates are invalid or a point is not strictly inside.
        """
        coords = [np.asarray(v, dtype=np.float64).ravel() for v in (R, phi, Z)]
        r, angles, z = coords
        errorif(
            not (r.size == angles.size == z.size and r.size > 0),
            ValueError,
            f"{label} arrays R, phi, Z must be non-empty and have matching sizes.",
        )
        errorif(
            not all(np.all(np.isfinite(v)) for v in coords),
            ValueError,
            f"{label} coordinates must all be finite.",
        )
        Surface.from_wall(self).check_points(np.column_stack((r, z)), angles, label)

    def check_encloses_surface(
        self, eval_plasma_rz, n_theta, n_zeta, nfp, label="plasma boundary"
    ):
        """Check the periodic interpolant of a resolved plasma boundary.

        Parameters
        ----------
        eval_plasma_rz : callable
            Return R and Z in metres at paired poloidal and toroidal angles.
        n_theta, n_zeta : int
            Samples resolving both angular spectra over one common period.
        nfp : int
            Number of common field periods.
        label : str
            Name of the surface in error messages.

        Raises
        ------
        ValueError
            If the surfaces touch, intersect or have unresolved clearance.
        """
        nt = max(64, int(n_theta))
        nz = 1 if int(n_zeta) == 1 else max(32, int(n_zeta))
        t, phi = np.meshgrid(
            np.arange(nt) * (2 * np.pi / nt),
            np.arange(nz) * (2 * np.pi / (nfp * nz)),
            indexing="ij",
        )
        r, z = eval_plasma_rz(t.ravel(), phi.ravel())
        plasma = Surface.from_grid(
            np.asarray(r).reshape(nt, nz), np.asarray(z).reshape(nt, nz), nfp
        )
        check_nested(plasma, Surface.from_wall(self), nfp, label)

    def _pol_speed2(self, theta, phi):
        """Scalar ``R_theta^2 + Z_theta^2`` at ``(theta, phi)``."""
        _, _, rt, zt, _, _ = self._eval_raw([theta], [phi])
        return float(rt[0] ** 2 + zt[0] ** 2)

    def _check_simple_sections(self):
        """Exclude zeros of the normalized chord between every pair of angles.

        For X = (R, Z) at fixed phi, every unordered pair is u +/- v with
        0 < v <= pi/2. Divide X(u+v) - X(u-v) by 2 sin(v) to remove the
        coincident-angle diagonal. At v = 0 this extends to the tangent.
        """
        # Each harmonic contributes sin(m*v)/sin(v) times its derivative
        # with respect to phase. Expand that ratio as a sum of exponentials
        # with frequencies 1-|m|, 3-|m|, ..., |m|-1 and overall sign(m).
        # This avoids division near v = 0 and gives global derivative bounds.
        frequencies, cos_coeff, sin_coeff = [], [], []
        for i, (m, n) in enumerate(zip(self.m, self.n)):
            rs = self.R_sin[i] if self.R_sin is not None else 0.0
            zc = self.Z_cos[i] if self.Z_cos is not None else 0.0
            sign = 1 if m > 0 else -1
            for k in range(1 - abs(m), abs(m), 2):
                frequencies.append((m, k, -n))
                cos_coeff.append((sign * rs, sign * self.Z_sin[i]))
                sin_coeff.append((-sign * self.R_cos[i], -sign * zc))

        coeff = np.asarray(cos_coeff) - 1j * np.asarray(sin_coeff)
        exclude_zero(
            np.asarray(frequencies, dtype=float),
            coeff,
            np.array([np.pi, np.pi / 4, np.pi]),
            1e-12 * np.abs(coeff).sum(axis=0),
            "FourierWall cross-section self-intersects or is too close "
            "to self-contact to resolve.",
        )

    def _eval_raw(self, theta, phi):
        """Evaluate ``(R, Z, R_t, Z_t, R_p, Z_p)`` at 1-D arrays ``(theta, phi)``."""
        theta = np.asarray(theta, dtype=np.float64)
        phi = np.asarray(phi, dtype=np.float64)
        m = np.asarray(self.m, dtype=np.float64)[:, None]
        n = np.asarray(self.n, dtype=np.float64)[:, None]
        ang = m * theta[None, :] - n * phi[None, :]
        c, s = np.cos(ang), np.sin(ang)

        rc = np.asarray(self.R_cos, dtype=np.float64)[:, None]
        zs = np.asarray(self.Z_sin, dtype=np.float64)[:, None]
        R = np.sum(rc * c, axis=0)
        Z = np.sum(zs * s, axis=0)
        R_t = np.sum((-m * rc) * s, axis=0)
        Z_t = np.sum((m * zs) * c, axis=0)
        R_p = np.sum((n * rc) * s, axis=0)
        Z_p = np.sum((-n * zs) * c, axis=0)

        if self.R_sin is not None:
            rs = np.asarray(self.R_sin, dtype=np.float64)[:, None]
            R = R + np.sum(rs * s, axis=0)
            R_t = R_t + np.sum((m * rs) * c, axis=0)
            R_p = R_p + np.sum((-n * rs) * c, axis=0)
        if self.Z_cos is not None:
            zc = np.asarray(self.Z_cos, dtype=np.float64)[:, None]
            Z = Z + np.sum(zc * c, axis=0)
            Z_t = Z_t + np.sum((-m * zc) * s, axis=0)
            Z_p = Z_p + np.sum((n * zc) * s, axis=0)

        return R, Z, R_t, Z_t, R_p, Z_p

    def geometry(self, theta, zeta):
        """Evaluate the wall geometry dict expected by AGNI's vacuum integrals.

        Parameters
        ----------
        theta, zeta : array_like, shape (n_nodes,)
            Poloidal and toroidal angles on the wall grid (``phi == zeta``).

        Returns
        -------
        dict
            Keys ``R``, ``Z``, ``phi``, ``theta``, ``zeta``, ``omega``,
            ``e_theta_PEST x e_phi|r,v`` (outward normal times area Jacobian,
            in cylindrical RPZ components), and ``|e_theta_PEST x e_phi|r,v|``.
        """
        theta = np.asarray(theta, dtype=np.float64)
        zeta = np.asarray(zeta, dtype=np.float64)
        R, Z, R_t, Z_t, R_p, Z_p = self._eval_raw(theta, zeta)
        normal = _normal_components(R, R_t, Z_t, R_p, Z_p)
        n_vec = self._outward_sign * np.column_stack(normal)
        n_norm = np.linalg.norm(n_vec, axis=-1)
        return {
            "R": R,
            "Z": Z,
            "phi": zeta,
            "theta": theta,
            "zeta": zeta,
            "omega": np.zeros_like(zeta),
            "e_theta_PEST x e_phi|r,v": n_vec,
            "|e_theta_PEST x e_phi|r,v|": n_norm,
        }

    def aspect_ratio_params(self, n_theta=64, n_zeta=16, nfp=1):
        """Estimate the aspect ratio for the singular quadrature.

        Parameters
        ----------
        n_theta, n_zeta : int
            Numbers of poloidal and toroidal samples per field period.
        nfp : int
            Number of field periods.

        Returns
        -------
        float
            Area-weighted mean of ``|e_phi| / |e_theta|``.
        """
        th = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
        ze = np.linspace(0.0, 2.0 * np.pi / nfp, n_zeta, endpoint=False)
        T, Z = np.meshgrid(th, ze, indexing="ij")
        R, _, R_t, Z_t, R_p, Z_p = self._eval_raw(T.ravel(), Z.ravel())
        e_t = np.sqrt(R_t**2 + Z_t**2)
        e_p = np.sqrt(R_p**2 + R**2 + Z_p**2)
        nr, nphi, nz = _normal_components(R, R_t, Z_t, R_p, Z_p)
        dA = np.sqrt(nr**2 + nphi**2 + nz**2)
        return float(np.sum(dA * (e_p / np.maximum(e_t, 1e-30))) / np.sum(dA))

    @classmethod
    def circular_torus(cls, R0, a_wall):
        """Build an axisymmetric torus with circular cross-section.

        Parameters
        ----------
        R0, a_wall : float
            Major and minor radii in metres, with 0 < a_wall < R0.

        Returns
        -------
        FourierWall
            Wall centred on the midplane.
        """
        errorif(
            not (a_wall > 0.0 and R0 > a_wall),
            ValueError,
            f"circular_torus needs 0 < a_wall < R0; got R0={R0}, a_wall={a_wall}.",
        )
        return cls(
            m=(0, 1),
            n=(0, 0),
            R_cos=(float(R0), float(a_wall)),
            Z_sin=(0.0, -float(a_wall)),
        )
