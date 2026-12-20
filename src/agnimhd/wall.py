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


def _local_minima_candidates(arr):
    """Flat indices of all distinct periodic local minima (2-D basins plus 1-D
    toroidal-envelope dips), collapsing flat plateaus/ridges, sorted by value."""
    n_t, n_p = arr.shape
    scale = max(float(np.max(np.abs(arr))), 1.0)
    if float(np.ptp(arr)) <= 1e-13 * scale:
        return np.array([int(np.argmin(arr))], dtype=int)

    le_all = np.ones((n_t, n_p), dtype=bool)
    lt_any = np.zeros((n_t, n_p), dtype=bool)
    for di in (-1, 0, 1):
        if n_t == 1 and di != 0:
            continue
        for dj in (-1, 0, 1):
            if (di == 0 and dj == 0) or (n_p == 1 and dj != 0):
                continue
            nb = np.roll(np.roll(arr, di, axis=0), dj, axis=1)
            le_all &= arr <= nb
            lt_any |= arr < nb
    mask = le_all & lt_any
    # Collapse constant-in-theta or constant-in-phi flat ridges to one representative
    if n_t > 1:
        const_t = np.ptp(arr, axis=0) <= 1e-13 * scale
        if np.any(const_t):
            mask[1:, const_t] = False
    if n_p > 1:
        const_p = np.ptp(arr, axis=1) <= 1e-13 * scale
        if np.any(const_p):
            mask[const_p, 1:] = False
        env = np.min(arr, axis=0)
        if float(np.ptp(env)) > 1e-13 * scale:
            env_i = np.argmin(arr, axis=0)
            env_le = (env <= np.roll(env, 1)) & (env <= np.roll(env, -1))
            env_lt = (env < np.roll(env, 1)) | (env < np.roll(env, -1))
            env_dips = np.flatnonzero(env_le & env_lt)
            mask[env_i[env_dips], env_dips] = True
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

        errorif(len(m) == 0, ValueError, "FourierWall requires at least one mode.")
        k = len(m)
        errorif(
            len(n) != k or len(R_cos) != k or len(Z_sin) != k,
            ValueError,
            f"m, n, R_cos, Z_sin must have the same length; got {len(m)}, {len(n)}, "
            f"{len(R_cos)}, {len(Z_sin)}.",
        )
        if R_sin is not None:
            errorif(
                len(R_sin) != k,
                ValueError,
                f"R_sin length {len(R_sin)} does not match mode count {k}.",
            )
        if Z_cos is not None:
            errorif(
                len(Z_cos) != k,
                ValueError,
                f"Z_cos length {len(Z_cos)} does not match mode count {k}.",
            )

        arrays = [R_cos, Z_sin] + [a for a in (R_sin, Z_cos) if a is not None]
        errorif(
            any(not np.all(np.isfinite(a)) for a in arrays),
            ValueError,
            "FourierWall coefficients must all be finite.",
        )

        object.__setattr__(self, "m", m)
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "R_cos", R_cos)
        object.__setattr__(self, "Z_sin", Z_sin)
        object.__setattr__(self, "R_sin", R_sin)
        object.__setattr__(self, "Z_cos", Z_cos)

        # Check R > 0 and exclude cusps, pinches, and self-intersections.
        # Determine the outward-normal sign via signed enclosed volume
        # V_signed = int (1/2) R^2 (-dZ/dtheta) dtheta dphi.
        m_max = max(abs(v) for v in m)
        n_max = max(abs(v) for v in n)
        is_ax = all(v == 0 for v in n)
        n_t = max(64, 8 * (m_max + 1))
        n_p = 1 if is_ax else max(32, 8 * (n_max + 1))
        th = np.linspace(0.0, 2.0 * np.pi, n_t, endpoint=False)
        ph = np.linspace(0.0, 2.0 * np.pi, n_p, endpoint=False)
        dt = 2.0 * np.pi / n_t
        dp = 2.0 * np.pi / n_p
        T, P = np.meshgrid(th, ph, indexing="ij")
        R, _, R_t, Z_t, R_p, Z_p = self._eval_raw(T.ravel(), P.ravel())

        # 1. A continuous radius with a positive sample stays positive if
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

        # 2. Continuous minimum of poloidal speed |d(R,Z)/dtheta| and surface Jacobian
        spd2_2d = (R_t**2 + Z_t**2).reshape(n_t, n_p)
        max_spd2 = float(np.max(spd2_2d))
        errorif(
            max_spd2 <= 1e-30,
            ValueError,
            "FourierWall has a degenerate poloidal tangent "
            "(cusp or collapsed cross-section).",
        )
        min_spd2 = float(np.min(spd2_2d))
        # Refine every grid local minimum of spd2 continuously to catch shifted cusps.
        for k_flat in _local_minima_candidates(spd2_2d):
            i0, j0 = np.unravel_index(int(k_flat), spd2_2d.shape)
            if is_ax:
                res = minimize_scalar(
                    lambda t: float(self._pol_speed2(t, 0.0)),
                    bounds=(th[i0] - dt, th[i0] + dt),
                    method="bounded",
                    options={"xatol": 1e-12},
                )
                if float(res.fun) < min_spd2:
                    min_spd2 = float(res.fun)
            else:
                for ph_init in (ph[j0], ph[j0] - 0.5 * dp, ph[j0] + 0.5 * dp):
                    res = minimize(
                        lambda x: float(self._pol_speed2(x[0], x[1])),
                        [th[i0], ph_init],
                        method="Nelder-Mead",
                        options={"xatol": 1e-11, "fatol": 1e-16, "maxiter": 250},
                    )
                    if float(res.fun) < min_spd2:
                        min_spd2 = float(res.fun)
                    if min_spd2 <= 1e-16 * max_spd2:
                        break
            if min_spd2 <= 1e-16 * max_spd2:
                break
        errorif(
            min_spd2 <= 1e-16 * max_spd2,
            ValueError,
            "FourierWall has a degenerate poloidal tangent "
            "(cusp or collapsed cross-section).",
        )

        n_norm = np.sqrt(
            (-R * Z_t) ** 2 + (Z_t * R_p - R_t * Z_p) ** 2 + (R * R_t) ** 2
        )
        errorif(
            float(np.min(n_norm)) <= 1e-12 * float(np.max(n_norm)),
            ValueError,
            "FourierWall has a vanishing surface Jacobian (degenerate surface).",
        )
        dvol = np.mean(0.5 * R**2 * (-Z_t)) * (2.0 * np.pi) ** 2
        errorif(
            abs(float(dvol)) < 1e-15,
            ValueError,
            "FourierWall has zero enclosed volume (degenerate surface).",
        )

        # 3. Cross-section signed area consistency (exact in theta, continuous in phi)
        n_t_area = max(32, 2 * m_max + 4)
        th_area = np.linspace(0.0, 2.0 * np.pi, n_t_area, endpoint=False)

        def _slice_area(phi_val):
            Ra, Za, Rta, Zta, _, _ = self._eval_raw(
                th_area, np.full_like(th_area, phi_val)
            )
            return float(0.5 * np.mean(Ra * Zta - Za * Rta) * 2.0 * np.pi)

        slice_areas = np.array([_slice_area(pv) for pv in ph])
        area_scale = float(np.max(np.abs(slice_areas)))
        area_sign = 1.0 if slice_areas[0] >= 0.0 else -1.0
        min_signed_area = float(np.min(area_sign * slice_areas))
        if not is_ax and area_scale >= 1e-15 and min_signed_area > 0.0:
            signed_a = area_sign * slice_areas
            if float(np.ptp(signed_a)) <= 1e-13 * area_scale:
                a_dips = np.array([0], dtype=int)
            else:
                a_dips = np.flatnonzero(
                    (signed_a <= np.roll(signed_a, 1))
                    & (signed_a <= np.roll(signed_a, -1))
                    & (
                        (signed_a < np.roll(signed_a, 1))
                        | (signed_a < np.roll(signed_a, -1))
                    )
                )
                if a_dips.size == 0:
                    a_dips = np.array([int(np.argmin(signed_a))], dtype=int)
            for j_a in a_dips:
                res_a = minimize_scalar(
                    lambda p_v: area_sign * _slice_area(p_v),
                    bounds=(ph[j_a] - dp, ph[j_a] + dp),
                    method="bounded",
                    options={"xatol": 1e-12},
                )
                min_signed_area = min(min_signed_area, float(res_a.fun))
                if min_signed_area <= 1e-12 * area_scale:
                    break
        errorif(
            area_scale < 1e-15
            or min_signed_area <= 1e-12 * area_scale
            or bool(np.any(slice_areas * slice_areas[0] <= 0.0)),
            ValueError,
            "FourierWall cross-section pinches or reverses orientation.",
        )

        # 4. Exclude coincident points over the full toroidal angle range.
        self._check_simple_sections()

        object.__setattr__(self, "_outward_sign", 1.0 if dvol > 0.0 else -1.0)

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
        """Raise ``ValueError`` unless the wall is ``nfp``-period periodic."""
        nfp = int(nfp)
        bad = [v for v in self.n if v % nfp != 0]
        errorif(
            bool(bad),
            ValueError,
            f"FourierWall toroidal modes {bad} are not multiples of NFP = {nfp}.",
        )

    def check_encloses(self, R, phi, Z, label="plasma boundary"):
        """Raise ``ValueError`` unless all cylindrical points ``(R, phi, Z)`` are
        finite and lie strictly inside the toroidal domain enclosed by this wall."""
        R_arr = np.asarray(R, dtype=np.float64).ravel()
        phi_arr = np.asarray(phi, dtype=np.float64).ravel()
        Z_arr = np.asarray(Z, dtype=np.float64).ravel()
        errorif(
            not (R_arr.size == phi_arr.size == Z_arr.size and R_arr.size > 0),
            ValueError,
            f"{label} arrays R, phi, Z must be non-empty and have matching sizes.",
        )
        errorif(
            not (
                np.all(np.isfinite(R_arr))
                and np.all(np.isfinite(phi_arr))
                and np.all(np.isfinite(Z_arr))
            ),
            ValueError,
            f"{label} coordinates must all be finite.",
        )

        Surface.from_wall(self).check_points(
            np.column_stack((R_arr, Z_arr)), phi_arr, label
        )

    def _signed_clearance_point(self, r_p, z_p, phi_p, th_init):
        """Exact smooth signed clearance from ``(r_p, z_p)`` to the wall slice at
        ``phi_p`` (positive strictly inside, zero on wall, negative outside), with
        zero polygon sagitta error."""
        Rw, Zw, _, _, _, _ = self._eval_raw(th_init, np.full_like(th_init, phi_p))
        d2_g = (Rw - r_p) ** 2 + (Zw - z_p) ** 2
        u0 = float(th_init[int(np.argmin(d2_g))])
        du = 2.0 * np.pi / th_init.size
        res = minimize_scalar(
            lambda u: float(
                (lambda rv: (rv[0][0] - r_p) ** 2 + (rv[1][0] - z_p) ** 2)(
                    self._eval_raw([u], [phi_p])
                )
            ),
            bounds=(u0 - du, u0 + du),
            method="bounded",
            options={"xatol": 1e-12},
        )
        u_star = float(res.x)
        r_w, z_w, rt_w, zt_w, _, _ = self._eval_raw([u_star], [phi_p])
        dr = r_p - float(r_w[0])
        dz = z_p - float(z_w[0])
        # Outward normal in the (R, Z) plane is _outward_sign * (-Z_t, R_t) / |tangent|.
        nt_norm = max(float(np.hypot(rt_w[0], zt_w[0])), 1e-30)
        n_r = self._outward_sign * (-float(zt_w[0])) / nt_norm
        n_z = self._outward_sign * float(rt_w[0]) / nt_norm
        return -(dr * n_r + dz * n_z)

    def check_encloses_surface(
        self, eval_plasma_rz, n_theta, n_zeta, nfp, label="plasma boundary"
    ):
        """Check the periodic interpolant of a resolved plasma boundary.

        Supply enough nodes to resolve both angular spectra over one period
        of the joint geometry. Contact and unresolved clearance are rejected.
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
        # Right-handed cylindrical (R_hat, phi_hat, Z_hat):
        # e_theta = (R_t, 0, Z_t), e_phi = (R_p, R, Z_p),
        # e_theta x e_phi = (-R * Z_t, Z_t * R_p - R_t * Z_p, R * R_t).
        n_vec = self._outward_sign * np.column_stack(
            [-R * Z_t, Z_t * R_p - R_t * Z_p, R * R_t]
        )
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
        """Area-weighted mean ``|e_phi| / |e_theta|`` on the wall for BIEST support."""
        th = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
        ze = np.linspace(0.0, 2.0 * np.pi / nfp, n_zeta, endpoint=False)
        T, Z = np.meshgrid(th, ze, indexing="ij")
        R, _, R_t, Z_t, R_p, Z_p = self._eval_raw(T.ravel(), Z.ravel())
        e_t = np.sqrt(R_t**2 + Z_t**2)
        e_p = np.sqrt(R_p**2 + R**2 + Z_p**2)
        dA = np.sqrt((-R * Z_t) ** 2 + (Z_t * R_p - R_t * Z_p) ** 2 + (R * R_t) ** 2)
        return float(np.sum(dA * (e_p / np.maximum(e_t, 1e-30))) / np.sum(dA))

    @classmethod
    def circular_torus(cls, R0, a_wall):
        """Axisymmetric circular-cross-section torus of major radius ``R0`` and
        minor radius ``a_wall``."""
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
