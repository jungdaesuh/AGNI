"""Closed toroidal conducting wall surface for free-boundary ideal-MHD solves.

A :class:`FourierWall` represents a smooth closed toroidal surface ``(R(u, phi),
Z(u, phi))`` in cylindrical coordinates by its double-Fourier harmonics, always
oriented with outward normal ``n dS``, for use as the enclosing conducting shell
in the two-surface annular vacuum boundary-integral solve.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize, minimize_scalar

from .backend import errorif

__all__ = ["FourierWall"]


def _cross2d(u, v):
    """2-D scalar cross product ``u_x v_y - u_y v_x``."""
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _polygon_self_intersects(poly):
    """Return True if closed 2-D polygon ``poly`` (shape ``(n, 2)``) self-intersects,
    has zero-length edges, or touches itself at non-adjacent edges."""
    n = poly.shape[0]
    p1 = poly
    p2 = np.roll(poly, -1, axis=0)
    edge = p2 - p1
    edge_len = np.linalg.norm(edge, axis=-1)
    scale = float(np.max(np.ptp(poly, axis=0)))
    tol = 1e-12 * max(scale, 1.0)
    if np.any(edge_len <= tol):
        return True

    # Non-adjacent pairs (i, j) with j > i + 1, excluding wrap-around (0, n - 1).
    ii, jj = np.triu_indices(n, k=2)
    keep = ~((ii == 0) & (jj == n - 1))
    ii, jj = ii[keep], jj[keep]

    a1, a2 = p1[ii], p2[ii]
    b1, b2 = p1[jj], p2[jj]

    # Bounding-box prefilter (also handles collinear overlap).
    box = (
        (np.minimum(a1[:, 0], a2[:, 0]) <= np.maximum(b1[:, 0], b2[:, 0]) + tol)
        & (np.minimum(b1[:, 0], b2[:, 0]) <= np.maximum(a1[:, 0], a2[:, 0]) + tol)
        & (np.minimum(a1[:, 1], a2[:, 1]) <= np.maximum(b1[:, 1], b2[:, 1]) + tol)
        & (np.minimum(b1[:, 1], b2[:, 1]) <= np.maximum(a1[:, 1], a2[:, 1]) + tol)
    )
    if not np.any(box):
        return False

    a1, a2, b1, b2 = a1[box], a2[box], b1[box], b2[box]
    ab = a2 - a1
    cd = b2 - b1
    d1 = _cross2d(cd, a1 - b1)
    d2 = _cross2d(cd, a2 - b1)
    d3 = _cross2d(ab, b1 - a1)
    d4 = _cross2d(ab, b2 - a1)
    area_tol2 = (tol * max(scale, 1.0)) ** 2
    return bool(np.any((d1 * d2 <= area_tol2) & (d3 * d4 <= area_tol2)))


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


def _winding_and_min_distance(pts, poly):
    """Exact 2-D winding number and minimum distance from ``pts`` (M, 2) to the
    closed polygon ``poly`` (N, 2)."""
    a = poly[None, :, :]  # (1, N, 2)
    b = np.roll(poly, -1, axis=0)[None, :, :]  # (1, N, 2)
    p = pts[:, None, :]  # (M, 1, 2)

    va = a - p
    vb = b - p
    angles = np.arctan2(_cross2d(va, vb), np.sum(va * vb, axis=-1))
    winding = np.sum(angles, axis=-1) / (2.0 * np.pi)

    ab = b - a
    ab2 = np.maximum(np.sum(ab * ab, axis=-1), 1e-300)
    t = np.clip(np.sum((p - a) * ab, axis=-1) / ab2, 0.0, 1.0)
    proj = a + t[..., None] * ab
    min_dist = np.min(np.linalg.norm(p - proj, axis=-1), axis=-1)
    return winding, min_dist


@dataclass(frozen=True)
class FourierWall:
    """Closed toroidal conducting wall in cylindrical Fourier harmonics.

    Parametrized on ``(theta, phi) in [0, 2 pi)^2`` as

        R(theta, phi) = sum_k [ R_cos[k] cos(m[k]*theta - n[k]*phi)
                              + R_sin[k] sin(m[k]*theta - n[k]*phi) ]
        Z(theta, phi) = sum_k [ Z_sin[k] sin(m[k]*theta - n[k]*phi)
                              + Z_cos[k] cos(m[k]*theta - n[k]*phi) ]

    where ``n[k]`` are full-torus toroidal mode numbers (``0`` for axisymmetric
    walls, or multiples of ``NFP`` for ``NFP``-period stellarator walls).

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
        m = tuple(int(v) for v in self.m)
        n = tuple(int(v) for v in self.n)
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

        # Verify R > 0, non-degenerate embedding (no cusps, pinches, or
        # self-intersections — checked both on a dense grid and continuously
        # via local optimization + Hopf turning number), and determine the
        # outward-normal sign via signed enclosed volume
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
        R, Z, R_t, Z_t, R_p, Z_p = self._eval_raw(T.ravel(), P.ravel())
        R_2d = R.reshape(n_t, n_p)
        Z_2d = Z.reshape(n_t, n_p)

        # 1. Continuous minimum of R(theta, phi) > 0 across every grid local minimum
        r_min = float(np.min(R_2d))
        if r_min > 0.0:
            for k_flat in _local_minima_candidates(R_2d):
                i0, j0 = np.unravel_index(int(k_flat), R_2d.shape)
                if is_ax:
                    res = minimize_scalar(
                        lambda t: float(self._eval_raw([t], [0.0])[0][0]),
                        bounds=(th[i0] - dt, th[i0] + dt),
                        method="bounded",
                        options={"xatol": 1e-12},
                    )
                    r_min = min(r_min, float(res.fun))
                else:
                    for ph_init in (ph[j0], ph[j0] - 0.5 * dp, ph[j0] + 0.5 * dp):
                        res = minimize(
                            lambda x: float(self._eval_raw([x[0]], [x[1]])[0][0]),
                            [th[i0], ph_init],
                            method="Nelder-Mead",
                            options={"xatol": 1e-11, "fatol": 1e-13, "maxiter": 200},
                        )
                        r_min = min(r_min, float(res.fun))
                        if r_min <= 0.0:
                            break
                if r_min <= 0.0:
                    break
        errorif(
            r_min <= 0.0,
            ValueError,
            f"FourierWall crosses or reaches R <= 0 (min R = {r_min:.6g}).",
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
        min_spd_phi = float(
            ph[int(np.unravel_index(int(np.argmin(spd2_2d)), spd2_2d.shape)[1])]
        )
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
                        min_spd_phi = float(np.mod(res.x[1], 2.0 * np.pi))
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

        # 4. Non-self-intersection on every toroidal slice + continuous Hopf
        # turning number |rot| == 1 (catches arbitrarily small shifted loops).
        for k_phi in range(n_p):
            poly = np.column_stack([R_2d[:, k_phi], Z_2d[:, k_phi]])
            errorif(
                _polygon_self_intersects(poly),
                ValueError,
                f"FourierWall cross-section self-intersects at "
                f"phi = {ph[k_phi]:.6g} rad.",
            )

        if is_ax:
            turn_phis = [0.0]
        else:
            n_turn = min(n_p, max(8, 2 * n_max + 1))
            turn_phis = list(np.linspace(0.0, 2.0 * np.pi, n_turn, endpoint=False))
            turn_phis.append(min_spd_phi)

        for phi_v in turn_phis:
            self._check_slice_simple_continuous(phi_v, th, max_spd2)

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

        n_t = max(128, 16 * (max(abs(v) for v in self.m) + 1))
        th = np.linspace(0.0, 2.0 * np.pi, n_t, endpoint=False)

        if self.is_axisymmetric:
            Rw, Zw, _, _, _, _ = self._eval_raw(th, np.zeros_like(th))
            poly = np.column_stack([Rw, Zw])
            scale = float(np.max(np.ptp(poly, axis=0)))
            tol = 1e-12 * max(scale, 1.0)
            max_edge = float(
                np.max(np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=-1))
            )
            winding, min_dist = _winding_and_min_distance(
                np.column_stack([R_arr, Z_arr]), poly
            )
            outside = ~(np.abs(np.abs(winding) - 1.0) <= 0.1) | ~(min_dist > tol)
            # Confirm all near-boundary points against the exact smooth curve so
            # convex-arc sagitta never falsely rejects and concave-arc sagitta
            # never falsely accepts.
            near_bnd = np.flatnonzero(min_dist <= 2.0 * max_edge)
            for idx in near_bnd:
                sc = self._signed_clearance_point(
                    float(R_arr[idx]), float(Z_arr[idx]), 0.0, th
                )
                is_inside = bool(np.isfinite(sc) and sc > tol)
                outside[idx] = not is_inside
                min_dist[idx] = (
                    sc if is_inside else (abs(sc) if np.isfinite(sc) else 0.0)
                )
            n_bad = int(np.sum(outside))
            d_min = float(np.min(min_dist))
        else:
            phi_mod = np.mod(phi_arr, 2.0 * np.pi)
            _, first_idx, inv = np.unique(
                np.round(phi_mod, 12), return_index=True, return_inverse=True
            )
            n_bad = 0
            d_min = float("inf")
            for g_idx, rep in enumerate(first_idx):
                mask = inv == g_idx
                phi_val = float(phi_arr[rep])
                Rw, Zw, _, _, _, _ = self._eval_raw(th, np.full_like(th, phi_val))
                poly = np.column_stack([Rw, Zw])
                scale = float(np.max(np.ptp(poly, axis=0)))
                tol = 1e-12 * max(scale, 1.0)
                max_edge = float(
                    np.max(np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=-1))
                )
                R_m, Z_m = R_arr[mask], Z_arr[mask]
                winding, min_dist = _winding_and_min_distance(
                    np.column_stack([R_m, Z_m]), poly
                )
                outside = ~(np.abs(np.abs(winding) - 1.0) <= 0.1) | ~(min_dist > tol)
                near_bnd = np.flatnonzero(min_dist <= 2.0 * max_edge)
                for idx in near_bnd:
                    sc = self._signed_clearance_point(
                        float(R_m[idx]), float(Z_m[idx]), phi_val, th
                    )
                    is_inside = bool(np.isfinite(sc) and sc > tol)
                    outside[idx] = not is_inside
                    min_dist[idx] = (
                        sc if is_inside else (abs(sc) if np.isfinite(sc) else 0.0)
                    )
                n_bad += int(np.sum(outside))
                d_min = min(d_min, float(np.min(min_dist)))

        errorif(
            n_bad > 0,
            ValueError,
            f"FourierWall does not strictly enclose {label}: {n_bad} of {R_arr.size} "
            f"points lie on or outside the wall (min wall distance = {d_min:.6g}).",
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
        """Continuously verify that a smooth periodic plasma surface
        ``eval_plasma_rz(th, phi)`` lies strictly inside this wall (catches
        off-grid crossings between slices)."""
        n_t = max(64, int(n_theta))
        max_n = max((abs(v) for v in self.n), default=0)
        n_p = (
            1
            if (self.is_axisymmetric and int(n_zeta) == 1)
            else max(32, int(n_zeta), 8 * max(1, max_n // max(int(nfp), 1)))
        )
        th_p = np.linspace(0.0, 2.0 * np.pi, n_t, endpoint=False)
        ph_p = np.linspace(0.0, 2.0 * np.pi / max(int(nfp), 1), n_p, endpoint=False)
        T, P = np.meshgrid(th_p, ph_p, indexing="ij")
        R_g, Z_g = eval_plasma_rz(T.ravel(), P.ravel())
        self.check_encloses(R_g, P.ravel(), Z_g, label=label)

        # Continuous signed-clearance refinement from the tightest grid points +
        # toroidal half-step midpoints so off-grid crossings cannot slip through.
        n_tw = max(64, 8 * (max(abs(v) for v in self.m) + 1))
        th_w = np.linspace(0.0, 2.0 * np.pi, n_tw, endpoint=False)
        R_2d = np.asarray(R_g, dtype=np.float64).reshape(n_t, n_p)
        Z_2d = np.asarray(Z_g, dtype=np.float64).reshape(n_t, n_p)
        # Fast approximate clearance on grid to pick tightest seeds
        approx_d = np.empty((n_t, n_p), dtype=np.float64)
        for j in range(n_p):
            Rw, Zw, _, _, _, _ = self._eval_raw(th_w, np.full_like(th_w, ph_p[j]))
            d2 = (R_2d[:, j : j + 1] - Rw[None, :]) ** 2 + (
                Z_2d[:, j : j + 1] - Zw[None, :]
            ) ** 2
            approx_d[:, j] = np.sqrt(np.min(d2, axis=-1))

        scale = float(np.max(np.ptp(R_2d)) + np.max(np.ptp(Z_2d)))
        tol = 1e-12 * max(scale, 1.0)
        dp = (2.0 * np.pi / max(int(nfp), 1)) / n_p
        min_clear = float("inf")
        worst_pt = (0.0, 0.0)

        def _obj(x):
            rp, zp = eval_plasma_rz(np.array([x[0]]), np.array([x[1]]))
            return self._signed_clearance_point(
                float(rp[0]), float(zp[0]), float(x[1]), th_w
            )

        for k_flat in _local_minima_candidates(approx_d):
            i0, j0 = np.unravel_index(int(k_flat), approx_d.shape)
            shifts = (0.0,) if n_p == 1 else (0.0, 0.5 * dp, -0.5 * dp)
            for sp in shifts:
                if n_p == 1:
                    r = minimize_scalar(
                        lambda t: _obj([t, 0.0]),
                        bounds=(
                            th_p[i0] - 2.0 * np.pi / n_t,
                            th_p[i0] + 2.0 * np.pi / n_t,
                        ),
                        method="bounded",
                        options={"xatol": 1e-10},
                    )
                    val, pt = float(r.fun), (float(r.x), 0.0)
                else:
                    r = minimize(
                        _obj,
                        [th_p[i0], ph_p[j0] + sp],
                        method="Nelder-Mead",
                        options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 100},
                    )
                    val, pt = float(r.fun), (float(r.x[0]), float(r.x[1]))
                if val < min_clear:
                    min_clear, worst_pt = val, pt
                if min_clear <= tol:
                    break
            if min_clear <= tol:
                break

        errorif(
            not np.isfinite(min_clear) or min_clear <= tol,
            ValueError,
            f"FourierWall does not strictly enclose {label}: continuous clearance "
            f"reached {min_clear:.6g} at "
            f"(theta={worst_pt[0]:.6g}, phi={worst_pt[1]:.6g}).",
        )

    def _pol_speed2(self, theta, phi):
        """Scalar ``R_theta^2 + Z_theta^2`` at ``(theta, phi)``."""
        _, _, rt, zt, _, _ = self._eval_raw([theta], [phi])
        return float(rt[0] ** 2 + zt[0] ** 2)

    def _eval_d2_theta(self, theta, phi):
        """Evaluate ``(R_t, Z_t, R_tt, Z_tt)`` at 1-D arrays ``(theta, phi)``."""
        theta = np.asarray(theta, dtype=np.float64)
        phi = np.asarray(phi, dtype=np.float64)
        m = np.asarray(self.m, dtype=np.float64)[:, None]
        n = np.asarray(self.n, dtype=np.float64)[:, None]
        ang = m * theta[None, :] - n * phi[None, :]
        c, s = np.cos(ang), np.sin(ang)
        rc = np.asarray(self.R_cos, dtype=np.float64)[:, None]
        zs = np.asarray(self.Z_sin, dtype=np.float64)[:, None]
        R_t = np.sum((-m * rc) * s, axis=0)
        Z_t = np.sum((m * zs) * c, axis=0)
        R_tt = np.sum((-(m**2) * rc) * c, axis=0)
        Z_tt = np.sum((-(m**2) * zs) * s, axis=0)
        if self.R_sin is not None:
            rs = np.asarray(self.R_sin, dtype=np.float64)[:, None]
            R_t = R_t + np.sum((m * rs) * c, axis=0)
            R_tt = R_tt + np.sum((-(m**2) * rs) * s, axis=0)
        if self.Z_cos is not None:
            zc = np.asarray(self.Z_cos, dtype=np.float64)[:, None]
            Z_t = Z_t + np.sum((-m * zc) * s, axis=0)
            Z_tt = Z_tt + np.sum((-(m**2) * zc) * c, axis=0)
        return R_t, Z_t, R_tt, Z_tt

    def _check_slice_simple_continuous(self, phi_v, th_grid, max_spd2):
        """Check that the cross-section at ``phi_v`` has no hidden cusp/loop via
        continuous speed-minimum refinement and Hopf's turning-number theorem."""
        dt = 2.0 * np.pi / th_grid.size
        _, _, rt_g, zt_g, _, _ = self._eval_raw(th_grid, np.full_like(th_grid, phi_v))
        sp_g = rt_g**2 + zt_g**2
        if float(np.ptp(sp_g)) <= 1e-13 * max_spd2:
            dips = np.array([], dtype=int)
        else:
            dips = np.where(
                (sp_g <= np.roll(sp_g, 1))
                & (sp_g <= np.roll(sp_g, -1))
                & ((sp_g < np.roll(sp_g, 1)) | (sp_g < np.roll(sp_g, -1)))
            )[0]
        pts = []
        for idx in dips:
            r_opt = minimize_scalar(
                lambda t: self._pol_speed2(t, phi_v),
                bounds=(th_grid[idx] - dt, th_grid[idx] + dt),
                method="bounded",
                options={"xatol": 1e-12},
            )
            errorif(
                float(r_opt.fun) <= 1e-16 * max_spd2,
                ValueError,
                f"FourierWall has a degenerate poloidal tangent (cusp) at "
                f"phi = {phi_v:.6g} rad.",
            )
            pts.append(float(np.mod(r_opt.x, 2.0 * np.pi)))

        def _dtheta_turn(t):
            rt, zt, rtt, ztt = self._eval_d2_theta([t], [phi_v])
            return float((rt[0] * ztt[0] - zt[0] * rtt[0]) / (rt[0] ** 2 + zt[0] ** 2))

        rot, _ = quad(
            _dtheta_turn,
            0.0,
            2.0 * np.pi,
            points=pts,
            limit=200,
            epsabs=1e-6,
            epsrel=1e-6,
        )
        rot /= 2.0 * np.pi
        errorif(
            abs(abs(rot) - 1.0) > 1e-2,
            ValueError,
            f"FourierWall cross-section self-intersects "
            f"(turning number = {rot:.4f} != +-1 at phi = {phi_v:.6g} rad).",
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
