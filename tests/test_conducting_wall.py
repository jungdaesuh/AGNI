"""Tests for :class:`agnimhd.FourierWall` and the two-surface conducting-wall
vacuum response (``phi_matrix_pest_walled``).

Pure geometry tests run without DESC; boundary-integral and equilibrium tests
guard DESC with ``pytest.importorskip``.
"""

from pathlib import Path

import jax
import numpy as np
import pytest

from agnimhd import AssemblyConfig, Basis, FourierWall, SolverConfig, eigenpair

DATA = Path(__file__).parent / "data"
QH_DESC_FILE = DATA / "AGNI_QH_lowres.h5"


# ---------------------------------------------------------------------------
# Pure FourierWall geometry tests (no DESC required)
# ---------------------------------------------------------------------------


def test_fourier_wall_outward_normal_orientation_invariant():
    """Both clockwise (DESC) and counter-clockwise (VMEC) poloidal
    orientations produce identical outward normal vectors."""
    w_cw = FourierWall.circular_torus(R0=1.0, a_wall=0.2)
    w_ccw = FourierWall(m=(0, 1), n=(0, 0), R_cos=(1.0, 0.2), Z_sin=(0.0, 0.2))
    th = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    ze = np.zeros_like(th)

    g_cw = w_cw.geometry(th, ze)
    g_ccw = w_ccw.geometry(th, ze)
    # At theta = 0 (outboard midplane, R = 1.2, Z = 0), outward normal is +R_hat.
    n_cw = g_cw["e_theta_PEST x e_phi|r,v"]
    n_ccw = g_ccw["e_theta_PEST x e_phi|r,v"]
    assert n_cw[0, 0] > 0.0 and abs(n_cw[0, 2]) < 1e-14
    assert n_ccw[0, 0] > 0.0 and abs(n_ccw[0, 2]) < 1e-14
    # At theta = pi (inboard midplane, R = 0.8, Z = 0), outward normal is -R_hat.
    assert n_cw[8, 0] < 0.0 and n_ccw[8, 0] < 0.0
    # Radial projection (R - R0) * n_R + Z * n_Z > 0 everywhere on both.
    for g in (g_cw, g_ccw):
        nv = g["e_theta_PEST x e_phi|r,v"]
        dot_out = (g["R"] - 1.0) * nv[:, 0] + g["Z"] * nv[:, 2]
        assert np.all(dot_out > 0.0)


def test_fourier_wall_shaped_axisymmetric_and_3d():
    """Shaped multi-harmonic axisymmetric and 3D stellarator-symmetric walls."""
    wall_2d = FourierWall(
        m=(0, 1, 2),
        n=(0, 0, 0),
        R_cos=(2.0, 0.45, 0.04),
        Z_sin=(0.0, -0.55, 0.0),
    )
    assert wall_2d.is_axisymmetric and wall_2d.stellsym
    wall_2d.check_nfp(1)
    wall_2d.check_nfp(4)
    u = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    g = wall_2d.geometry(u, np.zeros_like(u))
    want_R = 2.0 + 0.45 * np.cos(u) + 0.04 * np.cos(2.0 * u)
    want_Z = -0.55 * np.sin(u)
    np.testing.assert_allclose(g["R"], want_R, atol=1e-14)
    np.testing.assert_allclose(g["Z"], want_Z, atol=1e-14)

    wall_3d = FourierWall(
        m=(0, 1, 1),
        n=(0, 0, 4),
        R_cos=(3.0, 0.5, 0.05),
        Z_sin=(0.0, -0.55, -0.04),
    )
    assert (not wall_3d.is_axisymmetric) and wall_3d.stellsym
    wall_3d.check_nfp(4)
    with pytest.raises(ValueError, match="NFP"):
        wall_3d.check_nfp(3)


def test_fourier_wall_checks_modes_before_coercion():
    """Neither fractional nor boolean indices may change the wall harmonics."""
    for bad in (0.5, -0.5, True, np.bool_(False), np.nan, np.inf, 1j, "1"):
        with pytest.raises(ValueError, match="integer"):
            FourierWall((0, 1, bad), (0, 0, 0), (3, 0.5, 0.02), (0, -0.5, -0.02))
        with pytest.raises(ValueError, match="integer"):
            FourierWall((0, 1, 1), (0, 0, bad), (3, 0.5, 0.02), (0, -0.5, -0.02))

    wall = FourierWall((0.0, np.int64(-1)), (0, 0.0), (3, 0.5), (0, 0.5))
    assert wall.m == (0, -1) and wall.n == (0, 0)
    wall.check_nfp(4)


@pytest.mark.parametrize("ripple", [0.0, 0.1])
def test_fourier_wall_paired_crossings(ripple):
    """A pair of crossings can have zero net effect on the turning number.

    With t = theta - shift and R = 3 + cos(t), opposite angles coincide at
    each interior root of (cos(t) - c)^2 - delta + ripple*(1 - cos(phi - p)).
    For ripple = 0.1 the offending phi lies between regular grid slices.
    """
    c, p = 0.05, np.pi / 32

    def wall(shift, delta):
        m = np.array([0, 1, 2, 3])
        n = np.zeros_like(m)
        z = np.array([0, 0.25 + c**2 - delta + ripple, -c, 0.25])
        if ripple:
            m = np.append(m, [1, 1])
            n = np.append(n, [1, -1])
            z = np.append(z, [-ripple / 2, -ripple / 2])
        phase = m * shift - n * p
        r = np.zeros_like(z)
        r[:2] = (3.0, 1.0)
        return FourierWall(
            m=m,
            n=n,
            R_cos=r * np.cos(phase),
            R_sin=r * np.sin(phase),
            Z_sin=z * np.cos(phase),
            Z_cos=-z * np.sin(phase),
        )

    for shift, delta in ((0.0, 0.0004), (0.037, 1e-9), (1.5, 0.0)):
        with pytest.raises(ValueError, match="self-intersects"):
            wall(shift, delta)

    t = np.arccos(c)
    valid = wall(0.037, -1e-9)
    g = valid.geometry(np.array([t, -t]) + 0.037, np.array([p, p]))
    np.testing.assert_allclose(
        g["Z"], [1e-9 * np.sin(t), -1e-9 * np.sin(t)], atol=1e-15
    )


def test_fourier_wall_validation_errors():
    """Invalid wall geometries (R <= 0, degenerate, self-intersecting,
    double-wound, incompatible NFP) and non-enclosing points are rejected."""
    with pytest.raises(ValueError, match="R <= 0"):
        FourierWall(m=(0, 1), n=(0, 0), R_cos=(0.1, 0.2), Z_sin=(0.0, 0.2))
    # Two nearby minima compete within one sample interval. The samples at
    # 10 and 11 times pi/32 are positive, but the radius at 10.15 is negative.
    m = np.arange(5)
    rc = np.array(
        [
            1.2194036476648433,
            -2.0551820415413005,
            1.2776090395349935,
            -0.5094930980263301,
            0.125,
        ]
    )
    theta = np.array([10.0, 10.15, 11.0]) * np.pi / 32
    r = np.cos(np.outer(theta, m)) @ rc
    assert r[0] > 0 > r[1] and r[2] > 0
    with pytest.raises(ValueError, match="R <= 0"):
        FourierWall(m, (0,) * 5, rc, (0, 1, 0, 0, 0))
    rc[0] += 2e-7
    shifted = FourierWall(m, (0,) * 5, rc, (0, 1, 0, 0, 0))
    np.testing.assert_allclose(
        shifted.geometry(theta, np.zeros(3))["R"], r + 2e-7, atol=1e-15
    )
    with pytest.raises(ValueError, match="degenerate|zero enclosed volume"):
        FourierWall(m=(0, 1), n=(0, 0), R_cos=(1.0, 0.2), Z_sin=(0.0, 0.0))
    # Figure-8 self-intersecting cross-section (zero area)
    with pytest.raises(
        ValueError, match="self-intersects|zero enclosed volume|pinches"
    ):
        FourierWall(
            m=(0, 1, 2), n=(0, 0, 0), R_cos=(2.0, 0.4, 0.0), Z_sin=(0.0, 0.0, 0.4)
        )
    # Limacon with inner self-intersecting loop and nonzero signed volume
    with pytest.raises(ValueError, match="self-intersects"):
        FourierWall(
            m=(0, 1, 2), n=(0, 0, 0), R_cos=(2.0, 0.3, 0.5), Z_sin=(0.0, 0.3, 0.5)
        )
    # Double-wound torus (traces same circle twice)
    with pytest.raises(ValueError, match="self-intersects"):
        FourierWall(m=(0, 2), n=(0, 0), R_cos=(2.0, 0.3), Z_sin=(0.0, 0.3))
    # Cusped cross-section (astroid: dR/dt = dZ/dt = 0 at t = 0, pi/2, ...)
    with pytest.raises(ValueError, match="degenerate|self-intersects"):
        FourierWall(
            m=(0, 1, 3), n=(0, 0, 0), R_cos=(2.0, 0.45, 0.15), Z_sin=(0.0, 0.45, -0.15)
        )
    # Phase-shifted counterexamples hiding features between fixed grid samples:
    # (a) Shifted limacon with tiny inner loop (u = theta - pi/64)
    a1 = np.pi / 64.0
    with pytest.raises(ValueError, match="self-intersects|degenerate"):
        FourierWall(
            m=(0, 1, 2),
            n=(0, 0, 0),
            R_cos=(2.0, 0.3 * np.cos(a1), 0.15003 * np.cos(2 * a1)),
            Z_sin=(0.0, 0.3 * np.cos(a1), 0.15003 * np.cos(2 * a1)),
            R_sin=(0.0, 0.3 * np.sin(a1), 0.15003 * np.sin(2 * a1)),
            Z_cos=(0.0, -0.3 * np.sin(a1), -0.15003 * np.sin(2 * a1)),
        )
    # (b) Shifted astroid cusp (u = theta - pi/128)
    a2 = np.pi / 128.0
    with pytest.raises(ValueError, match="degenerate|self-intersects"):
        FourierWall(
            m=(0, 1, 3),
            n=(0, 0, 0),
            R_cos=(2.0, 0.45 * np.cos(a2), 0.15 * np.cos(3 * a2)),
            Z_sin=(0.0, 0.45 * np.cos(a2), -0.15 * np.cos(3 * a2)),
            R_sin=(0.0, 0.45 * np.sin(a2), 0.15 * np.sin(3 * a2)),
            Z_cos=(0.0, -0.45 * np.sin(a2), 0.15 * np.sin(3 * a2)),
        )
    # (c) Shifted negative radius R = 0.9999 + cos(theta - pi/64)
    with pytest.raises(ValueError, match="R <= 0"):
        FourierWall(
            m=(0, 1),
            n=(0, 0),
            R_cos=(0.9999, np.cos(a1)),
            Z_sin=(0.0, -np.cos(a1)),
            R_sin=(0.0, np.sin(a1)),
            Z_cos=(0.0, np.sin(a1)),
        )
    # (d) 3-D pinched ellipse R = 4 + (1 + cos(phi - pi/32))*cos(theta)
    a4 = np.pi / 32.0
    with pytest.raises(ValueError, match="degenerate|pinches|self-intersects"):
        FourierWall(
            m=(0, 1, 1, 1),
            n=(0, 0, 1, -1),
            R_cos=(4.0, 1.0, 0.5 * np.cos(a4), 0.5 * np.cos(a4)),
            Z_sin=(0.0, 0.5, 0.0, 0.0),
            R_sin=(0.0, 0.0, -0.5 * np.sin(a4), 0.5 * np.sin(a4)),
        )
    # (e) Multi-basin negative radius hiding in a secondary toroidal local minimum:
    # R = 1.06 - d(phi) + 1.03*cos(theta) reaches R = -1e-5 at (pi, pi + pi/32).
    ks_mb = (1, 2, 3)
    amps_mb = (0.00489, 0.01, -0.0049)
    with pytest.raises(ValueError, match="R <= 0"):
        FourierWall(
            m=(0, 1, 0, 0, 0),
            n=(0, 0, 1, 2, 3),
            R_cos=(1.06 - 0.02, 1.03)
            + tuple(-a * np.cos(k * a4) for k, a in zip(ks_mb, amps_mb)),
            Z_sin=(0.0, -1.03, 0.0, 0.0, 0.0),
            R_sin=(0.0, 0.0)
            + tuple(a * np.sin(k * a4) for k, a in zip(ks_mb, amps_mb)),
        )
    w3d = FourierWall(
        m=(0, 1, 1), n=(0, 0, 5), R_cos=(1.0, 0.2, 0.01), Z_sin=(0.0, 0.2, 0.01)
    )
    w3d.check_nfp(5)
    with pytest.raises(ValueError, match="not multiples of NFP"):
        w3d.check_nfp(4)
    # Enclosure checks (axisymmetric, 3-D, and nonfinite rejection)
    w_circ = FourierWall.circular_torus(R0=2.0, a_wall=0.5)
    w_circ.check_encloses([2.0, 2.2, 1.8], [0.0, 1.0, 2.0], [0.0, 0.2, -0.2])
    with pytest.raises(ValueError, match="does not strictly enclose"):
        w_circ.check_encloses([2.0, 2.6], [0.0, 0.0], [0.0, 0.0])
    with pytest.raises(ValueError, match="does not strictly enclose"):
        w_circ.check_encloses([2.5], [0.0], [0.0])  # on wall boundary
    with pytest.raises(ValueError, match="finite"):
        w_circ.check_encloses([np.nan], [0.0], [0.0])
    with pytest.raises(ValueError, match="finite"):
        w_circ.check_encloses([2.0], [0.0], [np.nan])
    with pytest.raises(ValueError, match="finite"):
        w_circ.check_encloses([2.0], [np.inf], [0.0])
    w3d.check_encloses([1.0, 1.05], [0.0, 0.3], [0.0, 0.05])
    with pytest.raises(ValueError, match="does not strictly enclose"):
        w3d.check_encloses([1.3], [0.0], [0.0])

    # Concave-arc chord sagitta must NOT silently accept outside points
    # (axisymmetric and 3-D bean-shaped walls).
    w_bean = FourierWall(
        m=(0, 1, 2), n=(0, 0, 0), R_cos=(3.0, 0.5, 0.18), Z_sin=(0.0, -0.7, 0.0)
    )
    th_128 = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    k0 = 64  # theta = pi (inboard concave indentation)
    g_b = w_bean.geometry(np.array([th_128[k0], th_128[k0 + 1]]), np.zeros(2))
    r_cres = float(0.5 * (g_b["R"][0] + g_b["R"][1]) + 1e-5)
    z_cres = float(0.5 * (g_b["Z"][0] + g_b["Z"][1]))
    assert w_bean._signed_clearance_point(r_cres, z_cres, 0.0, th_128) < -1e-6
    with pytest.raises(ValueError, match="does not strictly enclose"):
        w_bean.check_encloses([r_cres], [0.0], [z_cres])

    w_bean_3d = FourierWall(
        m=(0, 1, 2, 1),
        n=(0, 0, 0, 4),
        R_cos=(3.0, 0.5, 0.18, 0.05),
        Z_sin=(0.0, -0.7, 0.0, -0.05),
    )
    g_b3 = w_bean_3d.geometry(np.array([th_128[k0], th_128[k0 + 1]]), np.zeros(2))
    r_cres3 = float(0.5 * (g_b3["R"][0] + g_b3["R"][1]) + 1e-5)
    z_cres3 = float(0.5 * (g_b3["Z"][0] + g_b3["Z"][1]))
    assert w_bean_3d._signed_clearance_point(r_cres3, z_cres3, 0.0, th_128) < -1e-6
    with pytest.raises(ValueError, match="does not strictly enclose"):
        w_bean_3d.check_encloses([r_cres3], [0.0], [z_cres3])


def test_wall_clearance_is_independent_of_angular_origin():
    """The farthest point on the plasma is halfway between sample angles."""
    gamma = np.pi / 64

    def plasma(t, phi):
        return 20 + np.cos(t), -np.sin(t)

    for phase in (0.025, 0.0, 1.7, -0.023):
        for gap in (-5e-5, 0.0, 5e-5):
            b = 1.1 + gap
            wall = FourierWall(
                m=(0, 1),
                n=(0, 0),
                R_cos=(20 - 0.1 * np.cos(gamma), b * np.cos(phase)),
                R_sin=(0, -b * np.sin(phase)),
                Z_sin=(0, -b * np.cos(phase)),
                Z_cos=(0.1 * np.sin(gamma), -b * np.sin(phase)),
            )
            if gap > 0:
                wall.check_encloses_surface(plasma, 64, 1, 1)
            else:
                with pytest.raises(ValueError, match="does not strictly enclose"):
                    wall.check_encloses_surface(plasma, 64, 1, 1)


# ---------------------------------------------------------------------------
# Analytical & limiting-case 2-surface vacuum BIE tests (DESC required)
# ---------------------------------------------------------------------------


def _circular_torus_eq(R0=50.0, a=1.0, NFP=1):
    """Exact large-aspect-ratio circular-cross-section DESC Equilibrium."""
    Equilibrium = pytest.importorskip("desc.equilibrium").Equilibrium
    FourierRZToroidalSurface = pytest.importorskip(
        "desc.geometry"
    ).FourierRZToroidalSurface
    surf = FourierRZToroidalSurface(
        R_lmn=[R0, a],
        Z_lmn=[-a],
        modes_R=[[0, 0], [1, 0]],
        modes_Z=[[-1, 0]],
        NFP=NFP,
    )
    return Equilibrium(surface=surf, L=4, M=4, N=0, NFP=NFP)


@pytest.mark.parametrize("n_theta", [17, 16])
@pytest.mark.parametrize("b_over_a", [1.25, 1.5, 3.0])
def test_concentric_torus_matches_cylindrical_wall_factor(n_theta, b_over_a):
    """On a large-aspect-ratio circular torus (R0/a = 20), on both odd/square
    (``n_theta=17``) and even/wide (``n_theta=16``) grids, the walled vacuum
    energy for cos(m theta) exceeds the no-wall energy by the exact cylindrical
    factor ``(1 + (a/b)^(2m)) / (1 - (a/b)^(2m))`` across m = 1..4."""
    pytest.importorskip("desc")
    from agnimhd.adapters.desc_vacuum import phi_matrix, phi_scaffold

    R0, a = 20.0, 1.0
    eq = _circular_torus_eq(R0=R0, a=a, NFP=1)
    theta = 2.0 * np.pi * np.arange(n_theta) / n_theta
    zeta = np.array([0.0])
    rtz = np.column_stack([np.ones(n_theta), theta, np.zeros(n_theta)])

    wall = FourierWall.circular_torus(R0=R0, a_wall=b_over_a * a)
    nfp_surf = 512 if b_over_a < 1.4 else 256
    sc_free = phi_scaffold(
        eq,
        theta,
        zeta,
        NFP_surf=nfp_surf,
        n_theta_src=34,
        st=11,
        sz=13,
        q=10,
        verbose=False,
    )
    sc_wall = phi_scaffold(
        eq,
        theta,
        zeta,
        NFP_surf=nfp_surf,
        n_theta_src=34,
        st=11,
        sz=13,
        q=10,
        wall=wall,
        wall_n_theta=n_theta,
        wall_n_zeta=1,
        wall_n_theta_src=48,
        wall_st=15,
        wall_sz=13,
        wall_q=10,
        verbose=False,
    )
    P_free = np.asarray(phi_matrix(eq, eq.params_dict, sc_free, rtz, family=0))
    P_wall = np.asarray(phi_matrix(eq, eq.params_dict, sc_wall, rtz, family=0))
    assert np.isfinite(P_wall).all() and np.isrealobj(P_wall)

    # Surface area element on the circular torus: dA ~ a * (R0 + a cos theta)
    dA = a * (R0 + a * np.cos(theta)) * (2.0 * np.pi / n_theta)
    # Check positivity on the physical zero-net-flux subspace (int B_n dA = 0).
    H = np.diag(dA) @ P_wall
    H_sym = 0.5 * (H + H.T)
    q_mean = dA / np.linalg.norm(dA)
    proj = np.eye(n_theta) - np.outer(q_mean, q_mean)
    eigs = np.linalg.eigvalsh(proj @ H_sym @ proj)
    assert eigs.min() > -1e-6 * eigs.max()

    for m in (1, 2, 3, 4):
        bn = np.cos(m * theta)
        # Subtract tiny O(a/R0) surface-mean so int B_n dA = 0 exactly.
        bn = bn - np.sum(dA * bn) / np.sum(dA)
        W_free = float(bn @ (dA * (P_free @ bn)))
        W_wall = float(bn @ (dA * (P_wall @ bn)))
        ratio_got = W_wall / W_free
        ratio_exact = (1.0 + b_over_a ** (-2 * m)) / (1.0 - b_over_a ** (-2 * m))
        # Toroidal corrections are O((a/R0)^2) ~ 2.5e-3; allow 1.5% margin.
        assert ratio_got == pytest.approx(ratio_exact, rel=1.5e-2), (
            f"n_theta={n_theta}, b/a={b_over_a}, m={m}: "
            f"got {ratio_got:.6f}, exact {ratio_exact:.6f}"
        )


def test_cross_surface_smooth_across_voronoi_node_boundary():
    """Smooth inverse-distance dipole subtraction has no jump across source-node
    Voronoi boundaries, preserves D[1] = dipole_target to roundoff, and its JAX
    autodiff derivative matches centered finite differences across the boundary."""
    LinearGrid = pytest.importorskip("desc.grid").LinearGrid
    import jax.numpy as jnp

    from agnimhd.adapters._vacuum.laplace import _cross_surface_matrix

    n_src_t, nfp = 24, 64
    wall = FourierWall.circular_torus(R0=10.0, a_wall=1.2)
    src_grid = LinearGrid(rho=1.0, theta=n_src_t, zeta=1, NFP=nfp, sym=False)
    src_data = {
        k: jnp.asarray(v)
        for k, v in wall.geometry(src_grid.nodes[:, 1], src_grid.nodes[:, 2]).items()
    }
    phi_src = jnp.column_stack(
        [jnp.ones(n_src_t), jnp.sin(jnp.asarray(src_grid.nodes[:, 1]))]
    )
    # Exact midpoint (Voronoi boundary) between source nodes 0 and 1.
    th0 = np.pi / n_src_t

    def eval_op(dth):
        th = jnp.array([th0 + dth])
        ev = {
            "R": 10.0 + 1.0 * jnp.cos(th),
            "Z": -1.0 * jnp.sin(th),
            "phi": jnp.zeros_like(th),
        }
        return _cross_surface_matrix(
            ev, src_data, src_grid, phi_src, kind="dipole", dipole_target=-1.0
        )[0]

    val0 = np.asarray(eval_op(0.0))
    assert val0[0] == pytest.approx(-1.0, abs=1e-13)  # D[1] = -1 exact

    # Near-contact cancellation resistance: D[1] = -1 down to gap = 1e-12!
    for gap in (1e-3, 1e-6, 1e-7, 1e-8, 1e-12):
        ev_near = {
            "R": jnp.array([11.2 - gap]),
            "Z": jnp.array([0.0]),
            "phi": jnp.array([0.0]),
        }
        val_near = np.asarray(
            _cross_surface_matrix(
                ev_near, src_data, src_grid, phi_src, kind="dipole", dipole_target=-1.0
            )[0]
        )
        assert val_near[0] == pytest.approx(
            -1.0, abs=1e-12
        ), f"gap={gap}: {val_near[0]}"

    ad_deriv = float(jax.grad(lambda d: eval_op(d)[1])(0.0))
    assert np.isfinite(ad_deriv) and abs(ad_deriv) > 1e-3
    for h in (1e-5, 1e-7, 1e-8):
        jump = float(eval_op(h)[1] - eval_op(-h)[1])
        fd_deriv = jump / (2.0 * h)
        assert abs(jump) < 10.0 * abs(ad_deriv) * h
        assert fd_deriv == pytest.approx(ad_deriv, rel=1e-6)

    # Also verify non-zero period (p=1) and nonzero Bloch family (family=7) AD == FD
    def eval_op_f7(dth):
        th = jnp.array([th0 + dth])
        ev = {
            "R": 10.0 + 1.0 * jnp.cos(th),
            "Z": -1.0 * jnp.sin(th),
            "phi": jnp.array([2.0 * np.pi / nfp]),
        }
        return _cross_surface_matrix(
            ev, src_data, src_grid, phi_src, kind="dipole", family=7, dipole_target=-1.0
        )[0, 1].real

    ad_f7 = float(jax.grad(eval_op_f7)(0.0))
    fd_f7 = float(eval_op_f7(1e-7) - eval_op_f7(-1e-7)) / 2e-7
    assert fd_f7 == pytest.approx(ad_f7, rel=1e-6)


def test_invalid_wall_plasma_containment_rejected():
    """Inner walls, intersecting walls, and plasmas expanded past a wall are
    rejected loudly by both ``phi_scaffold`` and direct ``phi_matrix_pest_walled``."""
    pytest.importorskip("desc")
    import jax.numpy as jnp

    from agnimhd.adapters._vacuum.laplace import phi_matrix_pest_walled
    from agnimhd.adapters.desc_vacuum import (
        _boundary_geometry,
        phi_matrix,
        phi_scaffold,
    )

    R0, a = 20.0, 1.0
    eq = _circular_torus_eq(R0=R0, a=a, NFP=1)
    n_theta = 13
    theta = 2.0 * np.pi * np.arange(n_theta) / n_theta
    zeta = np.array([0.0])
    rtz = np.column_stack([np.ones(n_theta), theta, np.zeros(n_theta)])

    w_inner = FourierWall.circular_torus(R0=R0, a_wall=0.8)
    w_intersect = FourierWall.circular_torus(R0=R0 + 0.7, a_wall=1.3)
    w_valid = FourierWall.circular_torus(R0=R0, a_wall=1.25)

    for bad_wall in (w_inner, w_intersect):
        with pytest.raises(ValueError, match="does not strictly enclose"):
            phi_scaffold(
                eq,
                theta,
                zeta,
                NFP_surf=128,
                n_theta_src=26,
                st=9,
                sz=9,
                q=6,
                wall=bad_wall,
                wall_st=9,
                wall_sz=9,
                wall_q=6,
                verbose=False,
            )

    # Eager phi_matrix rejects params perturbed so plasma crosses an initial wall
    sc_ok = phi_scaffold(
        eq,
        theta,
        zeta,
        NFP_surf=128,
        n_theta_src=26,
        st=9,
        sz=9,
        q=6,
        wall=w_valid,
        wall_st=9,
        wall_sz=9,
        wall_q=6,
        verbose=False,
    )
    bad_params = {
        k: v.copy() if hasattr(v, "copy") else v for k, v in eq.params_dict.items()
    }
    # Expand plasma minor radius beyond wall radius 1.25 (R_lmn[1] is cos(theta))
    bad_params["R_lmn"] = jnp.asarray(bad_params["R_lmn"]).at[1].set(1.4)
    with pytest.raises(ValueError, match="does not strictly enclose"):
        phi_matrix(eq, bad_params, sc_ok, rtz, family=0)

    # Direct low-level phi_matrix_pest_walled(..., wall=None) also rejects inner wall
    ws = sc_ok.wall
    geom = _boundary_geometry(
        eq,
        bad_params,
        np.column_stack(
            [np.ones(26), np.linspace(0, 2 * np.pi, 26, endpoint=False), np.zeros(26)]
        ),
        False,
        26,
        1,
    )
    with pytest.raises(ValueError, match="does not strictly enclose"):
        phi_matrix_pest_walled(
            geom,
            sc_ok.interpolator,
            sc_ok.source_transform,
            sc_ok.eval_transform,
            ws.source_data,
            ws.eval_data,
            ws.interpolator,
            ws.source_transform,
            ws.eval_transform,
            family=0,
            wall=None,
        )

    # Off-grid 3-D wall/plasma intersection hiding between sample slices (phi = pi/16
    # and pi/32) is rejected by phi_scaffold and direct phi_matrix_pest_walled.
    eq10 = _circular_torus_eq(R0=10.0, a=1.0, NFP=1)
    th9 = 2.0 * np.pi * np.arange(9) / 9
    ze4 = 2.0 * np.pi * np.arange(4) / 4
    for phi_shift in (np.pi / 16.0, np.pi / 32.0):
        w_offgrid = FourierWall(
            m=(0, 1, 0),
            n=(0, 0, 1),
            R_cos=(10.0, 1.03, 0.0303 * np.cos(phi_shift)),
            Z_sin=(0.0, -1.03, 0.0),
            R_sin=(0.0, 0.0, -0.0303 * np.sin(phi_shift)),
        )
        with pytest.raises(ValueError, match="does not strictly enclose"):
            phi_scaffold(
                eq10,
                th9,
                ze4,
                NFP_surf=1,
                st=6,
                sz=2,
                q=3,
                wall=w_offgrid,
                wall_st=6,
                wall_sz=2,
                wall_q=3,
                verbose=False,
            )

    # Direct wall=None path also catches the off-grid intersection
    w_valid_10 = FourierWall.circular_torus(R0=10.0, a_wall=1.03)
    sc10 = phi_scaffold(
        eq10,
        th9,
        ze4,
        NFP_surf=1,
        st=6,
        sz=2,
        q=3,
        wall=w_valid_10,
        wall_st=6,
        wall_sz=2,
        wall_q=3,
        verbose=False,
    )
    w_off = FourierWall(
        m=(0, 1, 0),
        n=(0, 0, 1),
        R_cos=(10.0, 1.03, 0.0303 * np.cos(np.pi / 16.0)),
        Z_sin=(0.0, -1.03, 0.0),
        R_sin=(0.0, 0.0, -0.0303 * np.sin(np.pi / 16.0)),
    )
    ws10 = sc10.wall
    w_off_src = {
        k: jnp.asarray(v)
        for k, v in w_off.geometry(
            ws10.src_grid.nodes[:, 1], ws10.src_grid.nodes[:, 2]
        ).items()
    }
    w_off_ev = {
        k: jnp.asarray(v)
        for k, v in w_off.geometry(
            ws10.eval_grid.nodes[:, 1], ws10.eval_grid.nodes[:, 2]
        ).items()
        if k in ("R", "Z", "phi", "theta", "zeta")
    }
    sn10 = np.transpose(sc10.src_nodes.reshape(18, 8, 3), (1, 0, 2)).reshape(-1, 3)
    geom10 = _boundary_geometry(eq10, eq10.params_dict, sn10, False, 18, 8)
    with pytest.raises(ValueError, match="does not strictly enclose"):
        phi_matrix_pest_walled(
            geom10,
            sc10.interpolator,
            sc10.source_transform,
            sc10.eval_transform,
            w_off_src,
            w_off_ev,
            ws10.interpolator,
            ws10.source_transform,
            ws10.eval_transform,
            family=0,
            wall=None,
        )

    # Multi-basin secondary-minimum off-grid crossing (clearance -1e-5 at pi+pi/32)
    s_mb = np.pi / 32.0
    ks_mb = (1, 2, 3)
    amps_mb = (0.00489, 0.01, -0.0049)
    w_mb = FourierWall(
        m=(0, 1, 0, 0, 0),
        n=(0, 0, 1, 2, 3),
        R_cos=(10.02, 1.03)
        + tuple(a * np.cos(k * s_mb) for k, a in zip(ks_mb, amps_mb)),
        Z_sin=(0.0, -1.03, 0.0, 0.0, 0.0),
        R_sin=(0.0, 0.0) + tuple(-a * np.sin(k * s_mb) for k, a in zip(ks_mb, amps_mb)),
    )
    with pytest.raises(ValueError, match="does not strictly enclose"):
        phi_scaffold(
            eq10,
            th9,
            ze4,
            NFP_surf=1,
            st=6,
            sz=2,
            q=3,
            wall=w_mb,
            wall_st=6,
            wall_sz=2,
            wall_q=3,
            verbose=False,
        )
    w_mb_src = {
        k: jnp.asarray(v)
        for k, v in w_mb.geometry(
            ws10.src_grid.nodes[:, 1], ws10.src_grid.nodes[:, 2]
        ).items()
    }
    w_mb_ev = {
        k: jnp.asarray(v)
        for k, v in w_mb.geometry(
            ws10.eval_grid.nodes[:, 1], ws10.eval_grid.nodes[:, 2]
        ).items()
        if k in ("R", "Z", "phi", "theta", "zeta")
    }
    for w_arg in (w_mb, None):
        with pytest.raises(ValueError, match="does not strictly enclose"):
            phi_matrix_pest_walled(
                geom10,
                sc10.interpolator,
                sc10.source_transform,
                sc10.eval_transform,
                w_mb_src,
                w_mb_ev,
                ws10.interpolator,
                ws10.source_transform,
                ws10.eval_transform,
                family=0,
                wall=w_arg,
            )

    # Valid ultra-close concentric wall (a=1, a_wall=1.0001; clearance 1e-4 <
    # 128-gon sagitta 3e-4) must be accepted by phi_scaffold, eager phi_matrix,
    # and direct phi_matrix_pest_walled for both wall=FourierWall and wall=None.
    w_ultra = FourierWall.circular_torus(R0=10.0, a_wall=1.0001)
    sc_ultra = phi_scaffold(
        eq10,
        th9,
        ze4,
        NFP_surf=1,
        st=6,
        sz=2,
        q=3,
        wall=w_ultra,
        wall_st=6,
        wall_sz=2,
        wall_q=3,
        verbose=False,
    )
    T9, Z4 = np.meshgrid(th9, ze4, indexing="ij")
    rtz10 = np.stack([np.ones(T9.size), T9.ravel(), Z4.ravel()], axis=-1)
    P_ultra = np.asarray(phi_matrix(eq10, eq10.params_dict, sc_ultra, rtz10, family=0))
    assert np.isfinite(P_ultra).all()
    ws_u = sc_ultra.wall
    for w_arg in (w_ultra, None):
        _, P_u_dir = phi_matrix_pest_walled(
            geom10,
            sc_ultra.interpolator,
            sc_ultra.source_transform,
            sc_ultra.eval_transform,
            ws_u.source_data,
            ws_u.eval_data,
            ws_u.interpolator,
            ws_u.source_transform,
            ws_u.eval_transform,
            family=0,
            wall=w_arg,
        )
        assert np.isfinite(np.asarray(P_u_dir)).all()

    # Nonfinite wall-source (R, Z, phi) rejected for both wall object and wall=None
    for key, bad_val in (
        ("R", np.nan),
        ("Z", np.inf),
        ("phi", np.nan),
        ("phi", -np.inf),
    ):
        for w_arg in (w_valid_10, None):
            bad_wsrc = dict(ws10.source_data)
            bad_wsrc[key] = jnp.asarray(bad_wsrc[key]).at[0].set(bad_val)
            with pytest.raises(ValueError, match="finite"):
                phi_matrix_pest_walled(
                    geom10,
                    sc10.interpolator,
                    sc10.source_transform,
                    sc10.eval_transform,
                    bad_wsrc,
                    ws10.eval_data,
                    ws10.interpolator,
                    ws10.source_transform,
                    ws10.eval_transform,
                    family=0,
                    wall=w_arg,
                )

    # Tracing ONLY Z (keeping R concrete) must succeed under jax.jit and jax.grad
    # for both wall=FourierWall and wall=None.

    w_z = FourierWall.circular_torus(R0=10.0, a_wall=1.6)
    sc_z = phi_scaffold(
        eq10,
        th9,
        ze4,
        NFP_surf=1,
        n_theta_src=9,
        n_zeta_src=4,
        st=4,
        sz=2,
        q=3,
        wall=w_z,
        wall_n_theta_src=9,
        wall_n_zeta_src=4,
        wall_st=4,
        wall_sz=2,
        wall_q=3,
        verbose=False,
    )
    T_z, Z_z = np.meshgrid(th9, ze4, indexing="ij")
    sn_z = np.transpose(
        np.stack([np.ones(T_z.size), T_z.ravel(), Z_z.ravel()], axis=-1).reshape(
            9, 4, 3
        ),
        (1, 0, 2),
    ).reshape(-1, 3)
    geom_z = _boundary_geometry(eq10, eq10.params_dict, sn_z, False, 9, 4)
    ws_z = sc_z.wall
    for w_arg in (w_z, None):

        def _only_z(dz):
            g_mod = dict(geom_z)
            g_mod["Z"] = geom_z["Z"] + dz
            _, P_z = phi_matrix_pest_walled(
                g_mod,
                sc_z.interpolator,
                sc_z.source_transform,
                sc_z.eval_transform,
                ws_z.source_data,
                ws_z.eval_data,
                ws_z.interpolator,
                ws_z.source_transform,
                ws_z.eval_transform,
                family=0,
                wall=w_arg,
            )
            return jnp.sum(P_z**2)

        compiled = jax.jit(_only_z)
        val_z = float(compiled(0.0))
        assert np.isnan(float(compiled(0.7)))
        assert float(compiled(0.0)) == pytest.approx(val_z)
        grad_z = float(jax.grad(_only_z)(0.0))
        assert np.isfinite(val_z) and np.isfinite(grad_z)

    # Regression: bare-assert replacements (ValueError enforced under python -O)
    desc_load = pytest.importorskip("desc.io").load
    LinearGrid = pytest.importorskip("desc.grid").LinearGrid
    from agnimhd.adapters._vacuum.laplace import (
        _check_wall_encloses_plasma,
        _cross_surface_matrix,
    )

    sym_grid = LinearGrid(rho=1.0, theta=8, zeta=4, NFP=4, sym=True)
    with pytest.raises(ValueError, match="can_fft2"):
        _cross_surface_matrix(
            ws_z.eval_data, ws_z.source_data, sym_grid, jnp.ones((1, 1)), "monopole"
        )

    eq_qh = desc_load(str(QH_DESC_FILE))
    eq_qh = eq_qh[-1] if hasattr(eq_qh, "__getitem__") else eq_qh
    g_qh_bnd = LinearGrid(rho=1.0, theta=16, zeta=8, NFP=int(eq_qh.NFP), sym=False)
    d_qh = eq_qh.compute(["R", "Z"], grid=g_qh_bnd)
    R_qh = np.asarray(d_qh["R"], dtype=np.float64)
    Z_qh = np.asarray(d_qh["Z"], dtype=np.float64)
    R_c_qh = 0.5 * float(R_qh.min() + R_qh.max())
    r_max_qh = float(np.max(np.hypot(R_qh - R_c_qh, Z_qh)))
    th_q = 2.0 * np.pi * np.arange(9) / 9
    ze_q = 2.0 * np.pi * np.arange(4) / (4 * int(eq_qh.NFP))
    w_q = FourierWall.circular_torus(R0=R_c_qh, a_wall=1.5 * r_max_qh)
    sc_q = phi_scaffold(
        eq_qh,
        th_q,
        ze_q,
        NFP_surf=int(eq_qh.NFP),
        n_theta_src=9,
        n_zeta_src=4,
        st=4,
        sz=2,
        q=3,
        wall=w_q,
        wall_n_theta_src=9,
        wall_n_zeta_src=4,
        wall_st=4,
        wall_sz=2,
        wall_q=3,
        verbose=False,
    )
    with pytest.raises(ValueError, match="share NFP"):
        phi_matrix_pest_walled(
            geom_z,
            sc_z.interpolator,
            sc_z.source_transform,
            sc_z.eval_transform,
            sc_q.wall.source_data,
            sc_q.wall.eval_data,
            sc_q.wall.interpolator,
            sc_q.wall.source_transform,
            sc_q.wall.eval_transform,
            family=0,
            wall=None,
        )

    # Regression: chunk_size=0 (unchunked) vs None (wall 4 GiB auto budget)
    sc_unchunk = phi_scaffold(
        eq10,
        th9,
        np.array([0.0]),
        NFP_surf=None,
        n_theta_src=9,
        n_zeta_src=1,
        st=4,
        sz=1,
        q=3,
        chunk_size=0,
        wall=w_z,
        wall_n_theta_src=9,
        wall_n_zeta_src=1,
        wall_st=4,
        wall_sz=1,
        wall_q=3,
        verbose=False,
    )
    assert sc_unchunk.chunk_size is None and sc_unchunk.wall.chunk_size is None

    from agnimhd.adapters.desc_vacuum import _phi_chunk_from_budget

    ze_q7 = 2.0 * np.pi * np.arange(7) / (7 * int(eq_qh.NFP))
    sc_fine_wall = phi_scaffold(
        eq_qh,
        th_q,
        ze_q7,
        NFP_surf=int(eq_qh.NFP),
        n_theta_src=9,
        n_zeta_src=7,
        st=4,
        sz=2,
        q=3,
        chunk_size=None,
        wall=w_q,
        wall_n_theta=41,
        wall_n_zeta=25,
        wall_n_theta_src=82,
        wall_n_zeta_src=50,
        wall_st=6,
        wall_sz=4,
        wall_q=4,
        verbose=False,
    )
    want_wall_chunk = _phi_chunk_from_budget(
        41 * 25, 82 * 50, sc_fine_wall.wall.Phi_basis.num_modes
    )
    assert sc_fine_wall.chunk_size == 63
    assert sc_fine_wall.wall.chunk_size == want_wall_chunk < sc_fine_wall.chunk_size

    # Regression: concave bean wall=None fallback rejects sagitta-crescent point
    w_bean = FourierWall(
        m=(0, 1, 2), n=(0, 0, 0), R_cos=(3.0, 0.5, 0.18), Z_sin=(0.0, -0.7, 0.0)
    )
    th_128 = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    g_b = w_bean.geometry(np.array([th_128[64], th_128[65]]), np.zeros(2))
    r_cres = float(0.5 * (g_b["R"][0] + g_b["R"][1]) + 1e-5)
    z_cres = float(0.5 * (g_b["Z"][0] + g_b["Z"][1]))
    g_w128 = w_bean.geometry(th_128, np.zeros_like(th_128))
    w_grid128 = LinearGrid(rho=1.0, theta=128, zeta=1, NFP=1, sym=False)
    p_grid = LinearGrid(rho=1.0, theta=4, zeta=1, NFP=1, sym=False)
    p_data = {
        "R": np.array([r_cres, 3.0, 3.0, 3.0]),
        "Z": np.array([z_cres, 0.0, 0.0, 0.0]),
        "phi": np.zeros(4),
    }
    with pytest.raises(ValueError, match="does not strictly enclose"):
        _check_wall_encloses_plasma(
            p_data, p_data, p_grid, g_w128, g_w128, w_grid128, wall=None
        )

    # Regression: NFP_surf=1 < eq.NFP catches period-2 intersection of n=1 wall
    # Cross-section radius a(phi) = a0 + da * cos(phi): encloses period 0
    # (phi in [0, pi/2), cos(phi) > 0) but shrinks below r_max_qh at phi = pi.
    a0_n1 = 1.15 * r_max_qh
    da_n1 = 0.35 * r_max_qh
    w_n1_bad = FourierWall(
        m=(0, 1, 1, 1),
        n=(0, 0, 1, -1),
        R_cos=(R_c_qh, a0_n1, 0.5 * da_n1, 0.5 * da_n1),
        Z_sin=(0.0, -a0_n1, -0.5 * da_n1, -0.5 * da_n1),
    )
    # Period 0 alone is enclosed:
    w_n1_bad.check_encloses(
        R_qh, np.asarray(g_qh_bnd.nodes[:, 2], dtype=np.float64), Z_qh
    )
    ze_full = 2.0 * np.pi * np.arange(8) / 8
    with pytest.raises(ValueError, match="does not strictly enclose"):
        phi_scaffold(
            eq_qh,
            th_q,
            ze_full,
            NFP_surf=1,
            n_theta_src=9,
            n_zeta_src=8,
            st=4,
            sz=2,
            q=3,
            wall=w_n1_bad,
            wall_n_theta_src=9,
            wall_n_zeta_src=8,
            wall_st=4,
            wall_sz=2,
            wall_q=3,
            verbose=False,
        )


def test_walled_3d_even_wide_and_tall_gauge_conditioning():
    """On a smooth 3-D torus with an even/wide 8x4 grid (64 equations, 90 modes)
    and a tall overdetermined grid, the Fredholm-bordered gauge solver keeps
    ``phi_matrix`` well-conditioned, enforces ``c_{w,(0,0)} = 0``, and matches
    the odd/square 9x7 energy."""
    DoubleFourierSeries = pytest.importorskip("desc.basis").DoubleFourierSeries
    Equilibrium = pytest.importorskip("desc.equilibrium").Equilibrium
    FourierRZToroidalSurface = pytest.importorskip(
        "desc.geometry"
    ).FourierRZToroidalSurface
    Grid = pytest.importorskip("desc.grid").Grid
    Transform = pytest.importorskip("desc.transform").Transform

    from agnimhd.adapters._vacuum.laplace import phi_matrix_pest_walled
    from agnimhd.adapters.desc_vacuum import (
        _boundary_geometry,
        phi_matrix,
        phi_scaffold,
    )

    surf = FourierRZToroidalSurface(
        R_lmn=[10.0, 1.0, 0.05],
        Z_lmn=[-1.0, 0.05],
        modes_R=[[0, 0], [1, 0], [1, 1]],
        modes_Z=[[-1, 0], [-1, 1]],
        NFP=4,
    )
    eq = Equilibrium(surface=surf, L=4, M=4, N=2, NFP=4)
    wall = FourierWall.circular_torus(R0=10.0, a_wall=1.6)

    energies = {}
    for nt, nz in ((8, 4), (9, 7)):
        th = 2.0 * np.pi * np.arange(nt) / nt
        ze = 2.0 * np.pi * np.arange(nz) / (nz * 4)
        T, Z = np.meshgrid(th, ze, indexing="ij")
        pest = np.stack([np.ones(T.size), T.ravel(), Z.ravel()], axis=-1)
        rtz = np.asarray(
            eq.map_coordinates(
                pest,
                inbasis=("rho", "theta_PEST", "zeta"),
                outbasis=("rho", "theta", "zeta"),
                period=(np.inf, 2 * np.pi, np.inf),
                tol=1e-12,
                maxiter=50,
            )
        )
        sc = phi_scaffold(
            eq,
            th,
            ze,
            NFP_surf=4,
            st=6,
            sz=2,
            q=3,
            chunk_size=0,
            wall=wall,
            wall_st=6,
            wall_sz=2,
            wall_q=3,
            verbose=False,
        )
        P = np.asarray(phi_matrix(eq, eq.params_dict, sc, rtz, family=0))
        assert np.isfinite(P).all() and np.linalg.norm(P) < 1e3
        d = eq.compute(["e_theta_PEST", "e_phi|r,v"], grid=Grid(rtz, sort=False))
        dA = (
            np.linalg.norm(np.cross(d["e_theta_PEST"], d["e_phi|r,v"]), axis=-1)
            * (2.0 * np.pi / nt)
            * (2.0 * np.pi / (nz * 4))
        )
        bn = np.cos(2.0 * T.ravel())
        bn = bn - np.sum(dA * bn) / np.sum(dA)
        energies[(nt, nz)] = float(bn @ (dA * (P @ bn)))
    assert energies[(8, 4)] == pytest.approx(energies[(9, 7)], rel=1e-2)

    # Tall/overdetermined: eval grid 9x7 (63 nodes), basis M=3, N=2 (35 modes)
    th = 2.0 * np.pi * np.arange(9) / 9
    ze = 2.0 * np.pi * np.arange(7) / (7 * 4)
    sc = phi_scaffold(
        eq,
        th,
        ze,
        NFP_surf=4,
        st=6,
        sz=2,
        q=3,
        chunk_size=0,
        wall=wall,
        wall_st=6,
        wall_sz=2,
        wall_q=3,
        verbose=False,
    )
    ws = sc.wall
    small_basis = DoubleFourierSeries(M=3, N=2, NFP=4, sym=False)
    t_sp = Transform(
        sc.src_pest_grid,
        small_basis,
        derivs=np.array([[0, 0, 0]]),
        build=True,
        method="direct1",
    )
    t_ep = Transform(
        sc.eval_pest_grid,
        small_basis,
        derivs=np.array([[0, 0, 0]]),
        build=True,
        build_pinv=True,
        method="direct1",
    )
    t_sw = Transform(
        ws.src_grid,
        small_basis,
        derivs=np.array([[0, 0, 0]]),
        build=True,
        method="direct1",
    )
    t_ew = Transform(
        ws.eval_grid,
        small_basis,
        derivs=np.array([[0, 0, 0]]),
        build=True,
        method="direct1",
    )
    rtz_s = np.asarray(
        eq.map_coordinates(
            sc.src_nodes,
            inbasis=("rho", "theta_PEST", "zeta"),
            outbasis=("rho", "theta", "zeta"),
            period=(np.inf, 2 * np.pi, np.inf),
            tol=1e-12,
            maxiter=50,
        )
    )
    sn = np.transpose(rtz_s.reshape(18, 14, 3), (1, 0, 2)).reshape(-1, 3)
    geom = _boundary_geometry(eq, eq.params_dict, sn, False, 18, 14)
    _, P_tall = phi_matrix_pest_walled(
        geom,
        sc.interpolator,
        t_sp,
        t_ep,
        ws.source_data,
        ws.eval_data,
        ws.interpolator,
        t_sw,
        t_ew,
        family=0,
        wall=wall,
    )
    P_tall = np.asarray(P_tall)
    assert np.isfinite(P_tall).all() and np.linalg.norm(P_tall) < 1e3


@pytest.mark.parametrize("family", [0, 1])
def test_walled_3d_far_wall_limit_and_positivity_and_grad(family):
    """On 3D ``AGNI_QH_lowres.h5`` (NFP = 4):
    1. A far wall reproduces no-wall ``phi_matrix``;
    2. A close wall strictly increases vacuum energy;
    3. ``phi_matrix`` with a wall is JIT-compilable and differentiable w.r.t.
       plasma ``params``;
    4. ``from_desc(..., wall=..., coarse=...)`` propagates the wall cleanly."""
    pytest.importorskip("desc")

    from agnimhd import from_desc, load
    from agnimhd.adapters.desc_vacuum import phi_matrix, phi_scaffold

    eq = load(str(QH_DESC_FILE)).eq
    nfp = int(eq.NFP)
    n_theta, n_zeta = 9, 7
    basis = Basis(5, n_theta, n_zeta, mpol=4, ntor=3, free_boundary=True)
    nodes, _ = basis.nodes_and_diffmat(nfp)
    theta, zeta = nodes["theta"], nodes["zeta"]
    T, Z = np.meshgrid(theta, zeta, indexing="ij")
    pest = np.stack([np.ones(T.size), T.ravel(), Z.ravel()], axis=-1)
    rtz = np.asarray(
        eq.map_coordinates(
            pest,
            inbasis=("rho", "theta_PEST", "zeta"),
            outbasis=("rho", "theta", "zeta"),
            period=(np.inf, 2 * np.pi, np.inf),
            tol=1e-12,
            maxiter=50,
        )
    )
    # Find enclosing radius and physical surface area weights dA on AGNI_QH_lowres
    d = eq.compute(
        ["R", "Z", "e_theta_PEST", "e_phi|r,v"],
        grid=pytest.importorskip("desc.grid").Grid(rtz, sort=False),
    )
    R0 = float(0.5 * (np.max(d["R"]) + np.min(d["R"])))
    r_max = float(np.max(np.hypot(np.asarray(d["R"]) - R0, np.asarray(d["Z"]))))
    dA = (
        np.linalg.norm(np.cross(d["e_theta_PEST"], d["e_phi|r,v"]), axis=-1)
        * (2.0 * np.pi / n_theta)
        * (2.0 * np.pi / (n_zeta * nfp))
    )

    kw = dict(st=6, sz=2, q=3, chunk_size=0, verbose=False, stellsym=bool(eq.sym))
    sc_free = phi_scaffold(eq, theta, zeta, NFP_surf=nfp, **kw)
    w_far = FourierWall.circular_torus(R0=R0, a_wall=min(0.8 * R0, 4.0 * r_max))
    w_close = FourierWall.circular_torus(R0=R0, a_wall=1.35 * r_max)
    sc_far = phi_scaffold(
        eq, theta, zeta, NFP_surf=nfp, wall=w_far, wall_st=6, wall_sz=2, wall_q=3, **kw
    )
    sc_close = phi_scaffold(
        eq,
        theta,
        zeta,
        NFP_surf=nfp,
        wall=w_close,
        wall_st=6,
        wall_sz=2,
        wall_q=3,
        **kw,
    )

    P_free = np.asarray(phi_matrix(eq, eq.params_dict, sc_free, rtz, family=family))
    P_far = np.asarray(phi_matrix(eq, eq.params_dict, sc_far, rtz, family=family))
    P_close = np.asarray(phi_matrix(eq, eq.params_dict, sc_close, rtz, family=family))

    assert (family == 0) == np.isrealobj(P_close)
    assert np.isfinite(P_far).all() and np.isfinite(P_close).all()

    # Check physical area-weighted vacuum energy ordering: 0 < W_free < W_far < W_close.
    # Remove the poloidal area-weighted mean on each toroidal slice so the
    # helical surface Jacobian dA does not inject a long-range (m=0, n=family)
    # monopole component (and for family=0, int B_n dA = 0 exactly).
    bn_2d = np.cos(2.0 * T) * (np.exp(1j * family * Z) if family else 1.0)
    dA_2d = dA.reshape(n_theta, n_zeta)
    bn_2d = bn_2d - (
        np.sum(dA_2d * bn_2d, axis=0, keepdims=True)
        / np.sum(dA_2d, axis=0, keepdims=True)
    )
    bn = bn_2d.ravel()
    W_free = float(np.vdot(dA * bn, P_free @ bn).real)
    W_far = float(np.vdot(dA * bn, P_far @ bn).real)
    W_close = float(np.vdot(dA * bn, P_close @ bn).real)
    assert W_close > W_far > W_free > 0.0
    # Far wall (capped at 0.8 * R0) should be within a few percent of no-wall for m=2.
    assert abs(W_far / W_free - 1.0) < 0.05

    # JIT + exact AD vs centered FD + from_desc + AgniStability (family 0 to keep fast)
    if family == 0:
        from agnimhd.adapters.desc_objective import AgniStability

        def f(params):
            return phi_matrix(eq, params, sc_close, rtz, family=0)

        P_jit = np.asarray(jax.jit(f)(eq.params_dict))
        np.testing.assert_allclose(P_jit, P_close, rtol=1e-10, atol=1e-13)

        # Directional derivative vs centered finite differences through plasma params
        rng = np.random.default_rng(7)
        W_mat = rng.standard_normal(P_close.shape)
        params = eq.params_dict
        d_tan = {k: np.zeros_like(v) for k, v in params.items()}
        for k in ("R_lmn", "Z_lmn"):
            d_tan[k] = rng.standard_normal(np.shape(params[k]))
        d_norm = np.sqrt(sum(np.sum(d_tan[k] ** 2) for k in ("R_lmn", "Z_lmn")))
        d_tan = {k: v / d_norm for k, v in d_tan.items()}

        def scalar(p):
            return jax.numpy.sum(W_mat * f(p))

        _, jvp_val = jax.jvp(scalar, (params,), (d_tan,))
        h = 1e-6
        p_plus = {k: v + h * d_tan[k] for k, v in params.items()}
        p_minus = {k: v - h * d_tan[k] for k, v in params.items()}
        fd_val = float(scalar(p_plus) - scalar(p_minus)) / (2.0 * h)
        assert np.isfinite(float(jvp_val)) and abs(float(jvp_val)) > 0.0
        assert float(jvp_val) == pytest.approx(fd_val, rel=1e-4)

        # End-to-end from_desc(..., wall=..., coarse=...) and AgniStability(..., wall=)
        eq_w, dm_w, (eq_cw, _, _) = from_desc(
            eq,
            basis,
            family=0,
            coarse=basis.coarse(),
            wall=w_close,
            phi_st=6,
            phi_sz=2,
            phi_q=3,
            wall_st=6,
            wall_sz=2,
            wall_q=3,
        )
        assert eq_w.free_boundary and eq_cw.free_boundary
        dense = SolverConfig(eigensolver="dense", sigma=1e-2, num_matvecs=80)
        g2_rearr, _, _ = eigenpair(eq_w, dm_w, AssemblyConfig(), dense)
        assert np.isfinite(float(g2_rearr))
        obj = AgniStability(
            eq,
            basis,
            family=0,
            solver=dense,
            free_boundary=True,
            phi_st=6,
            phi_sz=2,
            phi_q=3,
            wall=w_close,
            wall_st=6,
            wall_sz=2,
            wall_q=3,
        )
        obj.build(verbose=0)
        g2_obj = float(obj.compute(eq.params_dict)[0])
        assert g2_obj == pytest.approx(float(g2_rearr), rel=1e-4, abs=1e-7)
        compiled = jax.jit(obj.compute)
        params = eq.params_dict
        k = np.flatnonzero(np.all(eq.R_basis.modes == [0, 0, 0], axis=1))[0]
        bad = dict(params, R_lmn=params["R_lmn"].at[k].add(2 * r_max))
        assert float(compiled(params)[0]) == pytest.approx(g2_obj, abs=1e-7)
        assert np.isnan(float(compiled(bad)[0]))
        assert float(compiled(params)[0]) == pytest.approx(g2_obj, abs=1e-7)
        # Passing wall with free_boundary=False is rejected loudly
        with pytest.raises(ValueError, match="free_boundary=True"):
            from_desc(eq, basis, free_boundary=False, wall=w_close)
        with pytest.raises(ValueError, match="free_boundary=True"):
            AgniStability(eq, basis, free_boundary=False, wall=w_close)
        # Positional argument compatibility: slot 18 stays ``target`` (not ``wall``)
        obj_pos = AgniStability(
            eq,
            basis,
            0,
            None,
            dense,
            None,
            False,
            False,
            None,
            1e-7,
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            0.0,
        )
        assert obj_pos._phi_opts["wall"] is None
        assert obj_pos.target == pytest.approx(0.0)
