"""Tests for :class:`agnimhd.FourierWall` and the two-surface conducting-wall
vacuum response (``phi_matrix_pest_walled``).

Pure geometry tests run without DESC; boundary-integral and equilibrium tests
guard DESC with ``pytest.importorskip``.
"""

import numpy as np
import pytest

from agnimhd import FourierWall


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


def test_fourier_wall_validation_errors():
    """Invalid wall geometries (R <= 0, degenerate, self-intersecting,
    double-wound, incompatible NFP) and non-enclosing points are rejected."""
    with pytest.raises(ValueError, match="R <= 0"):
        FourierWall(m=(0, 1), n=(0, 0), R_cos=(0.1, 0.2), Z_sin=(0.0, 0.2))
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


