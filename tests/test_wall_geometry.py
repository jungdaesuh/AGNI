"""Pure geometry tests for :class:`agnimhd.FourierWall`.

No DESC required. Negative cases cover hidden minima, cusps,
self-intersections, pinches, nonfinite points, and concave-arc clearance.
"""

import numpy as np
import pytest

from agnimhd import FourierWall


def test_wall_orientation_is_poloidal_direction_invariant():
    """Clockwise (DESC) and counter-clockwise (VMEC) orientations share normals."""
    walls = (
        FourierWall.circular_torus(R0=1.0, a_wall=0.2),
        FourierWall(m=(0, 1), n=(0, 0), R_cos=(1.0, 0.2), Z_sin=(0.0, 0.2)),
    )
    th = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    ze = np.zeros_like(th)
    for wall in walls:
        g = wall.geometry(th, ze)
        nv = g["e_theta_PEST x e_phi|r,v"]
        assert nv[0, 0] > 0.0 and abs(nv[0, 2]) < 1e-14
        assert nv[8, 0] < 0.0 and abs(nv[8, 2]) < 1e-14
        dot_out = (g["R"] - 1.0) * nv[:, 0] + g["Z"] * nv[:, 2]
        assert np.all(dot_out > 0.0)


def test_wall_shaped_axisymmetric_and_3d_geometry():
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
    np.testing.assert_allclose(
        g["R"], 2.0 + 0.45 * np.cos(u) + 0.04 * np.cos(2.0 * u), atol=1e-14
    )
    np.testing.assert_allclose(g["Z"], -0.55 * np.sin(u), atol=1e-14)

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


def test_wall_checks_modes_before_coercion():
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
def test_wall_paired_crossings(ripple):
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


def test_wall_rejects_nonpositive_radius_and_hidden_minima():
    """Reject R <= 0, including a minimum hidden between positive samples."""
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


def test_wall_rejects_degenerate_and_self_intersecting_sections():
    """Reject collapsed tangents, cusps, pinches, reversed and double loops."""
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


def test_wall_nfp_and_enclosure_checks():
    """Check NFP divisibility and strict point enclosure, including nonfinite."""
    w3d = FourierWall(
        m=(0, 1, 1), n=(0, 0, 5), R_cos=(1.0, 0.2, 0.01), Z_sin=(0.0, 0.2, 0.01)
    )
    w3d.check_nfp(5)
    with pytest.raises(ValueError, match="not multiples of NFP"):
        w3d.check_nfp(4)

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


def test_wall_rejects_outside_concave_chord_points():
    """Concave-arc chord sagitta must not silently accept outside points."""
    bean_walls = (
        (
            FourierWall(
                m=(0, 1, 2),
                n=(0, 0, 0),
                R_cos=(3.0, 0.5, 0.18),
                Z_sin=(0.0, -0.7, 0.0),
            ),
            0.5,
            0.7,
        ),
        (
            FourierWall(
                m=(0, 1, 2, 1),
                n=(0, 0, 0, 4),
                R_cos=(3.0, 0.5, 0.18, 0.05),
                Z_sin=(0.0, -0.7, 0.0, -0.05),
            ),
            0.55,
            0.75,
        ),
    )
    th_128 = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    k0 = 64  # theta = pi (inboard concave indentation)
    for wall, a, b in bean_walls:
        g = wall.geometry(np.array([th_128[k0], th_128[k0 + 1]]), np.zeros(2))
        r = float(0.5 * (g["R"][0] + g["R"][1]) + 1e-5)
        z = float(0.5 * (g["Z"][0] + g["Z"][1]))
        c = -np.sqrt(1.0 - (z / b) ** 2)
        r_wall = 3.0 + a * c + 0.18 * (2.0 * c * c - 1.0)
        assert r_wall - r > 1e-6
        with pytest.raises(ValueError, match="does not strictly enclose"):
            wall.check_encloses([r], [0.0], [z])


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


def test_circular_wall_aspect_ratio_params():
    """Mean |e_phi|/|e_theta| on a circular torus is R0/a + a/(2 R0)."""
    wall = FourierWall.circular_torus(R0=3.0, a_wall=0.4)
    want = 3.0 / 0.4 + 0.4 / (2.0 * 3.0)
    np.testing.assert_allclose(wall.aspect_ratio_params(), want, atol=1e-14)
