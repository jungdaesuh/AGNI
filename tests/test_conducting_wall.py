"""DESC-dependent tests for the two-surface conducting-wall vacuum response.

Pure FourierWall geometry tests live in a separate module.
"""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agnimhd import (
    AssemblyConfig,
    Basis,
    FourierWall,
    SolverConfig,
    eigenpair,
    from_desc,
    load,
)

pytest.importorskip("desc")

from agnimhd.adapters._vacuum.laplace import (  # noqa: E402
    _check_wall_encloses_plasma,
    _cross_surface_matrix,
    phi_matrix_pest_walled,
)
from agnimhd.adapters.desc_objective import AgniStability  # noqa: E402
from agnimhd.adapters.desc_vacuum import (  # noqa: E402
    _boundary_geometry,
    _phi_chunk_from_budget,
    phi_matrix,
    phi_scaffold,
)

DoubleFourierSeries = pytest.importorskip("desc.basis").DoubleFourierSeries
Equilibrium = pytest.importorskip("desc.equilibrium").Equilibrium
FourierRZToroidalSurface = pytest.importorskip("desc.geometry").FourierRZToroidalSurface
_grid = pytest.importorskip("desc.grid")
Grid, LinearGrid = _grid.Grid, _grid.LinearGrid
desc_singularities = pytest.importorskip("desc.integrals.singularities")
Transform = pytest.importorskip("desc.transform").Transform

DATA = Path(__file__).parent / "data"
QH_DESC_FILE = DATA / "AGNI_QH_lowres.h5"

_SMALL = dict(st=6, sz=2, q=3)
_WALL = dict(wall_st=6, wall_sz=2, wall_q=3)
_RICH = dict(st=9, sz=9, q=6, wall_st=9, wall_sz=9, wall_q=6)
_Z_OPTS = dict(nfp=1, st=4, wall_st=4)
_Z_SRC = dict(n_theta_src=9, n_zeta_src=4)
_Z_WALL = dict(wall_n_theta_src=9, wall_n_zeta_src=4)
_TRANSFORM = dict(derivs=np.array([[0, 0, 0]]), build=True, method="direct1")


def _theta(n):
    """Uniform poloidal angle nodes on one field period."""
    return 2.0 * np.pi * np.arange(n) / n


def _zeta(n, nfp=1):
    """Uniform toroidal angle nodes over one field period."""
    return 2.0 * np.pi * np.arange(n) / (n * nfp)


def _pest_grid(theta, zeta):
    """PEST tensor grid ``(T, Z, points)`` on the outer boundary shell."""
    T, Z = np.meshgrid(theta, zeta, indexing="ij")
    points = np.stack([np.ones(T.size), T.ravel(), Z.ravel()], axis=-1)
    return T, Z, points


def _map_pest(eq, points):
    """Map PEST ``(rho, theta_PEST, zeta)`` points to DESC coordinates."""
    return np.asarray(
        eq.map_coordinates(
            points,
            inbasis=("rho", "theta_PEST", "zeta"),
            outbasis=("rho", "theta", "zeta"),
            period=(np.inf, 2.0 * np.pi, np.inf),
            tol=1e-12,
            maxiter=50,
        )
    )


def _biest_nodes(nodes, n_theta, n_zeta):
    """Reorder rtz nodes into the BIEST angular layout."""
    return np.transpose(
        np.asarray(nodes).reshape(n_theta, n_zeta, 3), (1, 0, 2)
    ).reshape(-1, 3)


def _source_geometry(eq, nodes, n_theta, n_zeta, params=None):
    """Plasma boundary geometry on source nodes in BIEST order."""
    sn = _biest_nodes(nodes, n_theta, n_zeta)
    return _boundary_geometry(
        eq, eq.params_dict if params is None else params, sn, False, n_theta, n_zeta
    )


def _scaffold(eq, theta, zeta, *, wall=None, nfp=None, **kw):
    """Build a small-grid ``phi_scaffold`` with optional wall defaults."""
    opts = dict(_SMALL, verbose=False, NFP_surf=nfp)
    if wall is not None:
        opts.update(_WALL, wall=wall)
    opts.update(kw)
    return phi_scaffold(eq, theta, zeta, **opts)


def _rich_scaffold(eq, wall):
    """Walled 128-period 13-node scaffold for containment checks."""
    opts = dict(_RICH, nfp=128, n_theta_src=26, wall=wall)
    return _scaffold(eq, _theta(13), np.array([0.0]), **opts)


def _phi_num(eq, sc, rtz, family=0):
    """Numeric ``phi_matrix`` on one scaffold."""
    return np.asarray(phi_matrix(eq, eq.params_dict, sc, rtz, family=family))


def _direct(
    geom,
    plasma_sc,
    wall_sc,
    *,
    wall=None,
    source_data=None,
    eval_data=None,
    source_transform=None,
    eval_transform=None,
    family=0,
):
    """Direct ``phi_matrix_pest_walled`` matrix from scaffold data."""
    wsrc_data = wall_sc.source_data if source_data is None else source_data
    weval_data = wall_sc.eval_data if eval_data is None else eval_data
    wsrc_transform = (
        wall_sc.source_transform if source_transform is None else source_transform
    )
    weval_transform = (
        wall_sc.eval_transform if eval_transform is None else eval_transform
    )
    return phi_matrix_pest_walled(
        geom,
        plasma_sc.interpolator,
        plasma_sc.source_transform,
        plasma_sc.eval_transform,
        wsrc_data,
        weval_data,
        wall_sc.interpolator,
        wsrc_transform,
        weval_transform,
        family=family,
        wall=wall,
    )[1]


def _wall_geometry(wall, grid, *, eval_data=False):
    """Wall geometry on a DESC grid, filtered as in ``WallScaffold``."""
    keys = ("R", "Z", "phi", "theta", "zeta") if eval_data else None
    data = wall.geometry(grid.nodes[:, 1], grid.nodes[:, 2])
    return {k: jnp.asarray(v) for k, v in data.items() if keys is None or k in keys}


def _direct_transform(grid, basis, *, pinv=False):
    """DESC direct1 ``Transform`` on one grid."""
    return Transform(grid, basis, build_pinv=pinv, **_TRANSFORM)


def _shifted_wall(R0, a, ripple, shift):
    """Axisymmetric torus plus a shifted ``n = 1`` toroidal ripple."""
    c, s = ripple * np.cos(shift), -ripple * np.sin(shift)
    return FourierWall((0, 1, 0), (0, 0, 1), (R0, a, c), (0.0, -a, 0.0), (0.0, 0.0, s))


def _multibasin_wall(R0):
    """Off-grid wall with a secondary toroidal minimum inside the plasma."""
    s = np.pi / 32.0
    ks, amps = (1, 2, 3), (0.00489, 0.01, -0.0049)
    rc = (R0 + 0.02, 1.03) + tuple(a * np.cos(k * s) for k, a in zip(ks, amps))
    rs = (0.0, 0.0) + tuple(-a * np.sin(k * s) for k, a in zip(ks, amps))
    return FourierWall(
        (0, 1, 0, 0, 0), (0, 0, 1, 2, 3), rc, (0.0, -1.03, 0.0, 0.0, 0.0), rs
    )


def _circular_torus_eq(R0=50.0, a=1.0, NFP=1):
    """Exact large-aspect-ratio circular-cross-section DESC Equilibrium."""
    mr, mz = [[0, 0], [1, 0]], [[-1, 0]]
    surf = FourierRZToroidalSurface(
        R_lmn=[R0, a], Z_lmn=[-a], modes_R=mr, modes_Z=mz, NFP=NFP
    )
    return Equilibrium(surface=surf, L=4, M=4, N=0, NFP=NFP)


@pytest.fixture(scope="module")
def eq20():
    """R0 = 20 circular equilibrium for containment checks."""
    return _circular_torus_eq(R0=20.0, a=1.0, NFP=1)


@pytest.fixture(scope="module")
def eq10():
    """R0 = 10 circular equilibrium for 3-D wall checks."""
    return _circular_torus_eq(R0=10.0, a=1.0, NFP=1)


@pytest.fixture(scope="module")
def walled10(eq10):
    """Validly walled scaffold and source geometry for ``eq10``."""
    wall = FourierWall.circular_torus(R0=10.0, a_wall=1.03)
    sc = _scaffold(eq10, _theta(9), _zeta(4), wall=wall, nfp=1)
    return sc, _source_geometry(eq10, sc.src_nodes, 18, 8)


@pytest.fixture(scope="module")
def z_setup(eq10):
    """Wall-interpolator scaffold and geometry for Z-only tracing."""
    theta, zeta = _theta(9), _zeta(4)
    wall = FourierWall.circular_torus(R0=10.0, a_wall=1.6)
    sc = _scaffold(eq10, theta, zeta, wall=wall, **_Z_OPTS, **_Z_SRC, **_Z_WALL)
    return sc, _source_geometry(eq10, _pest_grid(theta, zeta)[2], 9, 4)


@pytest.fixture(scope="module")
def qh_eq():
    """The low-resolution stellarator-symmetric QH equilibrium."""
    return load(str(QH_DESC_FILE)).eq


@pytest.fixture(scope="module")
def qh_boundary(qh_eq):
    """Boundary samples and enclosing-radius data on the QH 16x8 grid."""
    grid = LinearGrid(rho=1.0, theta=16, zeta=8, NFP=int(qh_eq.NFP), sym=False)
    data = qh_eq.compute(["R", "Z"], grid=grid)
    R, Z = (np.asarray(data[k], dtype=np.float64) for k in ("R", "Z"))
    phi = np.asarray(grid.nodes[:, 2], dtype=np.float64)
    R0 = 0.5 * float(R.min() + R.max())
    r_max = float(np.max(np.hypot(R - R0, Z)))
    return R, Z, phi, R0, r_max


@pytest.fixture(scope="module")
def qh_wall(qh_boundary):
    """Circular wall enclosing the QH equilibrium boundary samples."""
    _, _, _, R0, r_max = qh_boundary
    return FourierWall.circular_torus(R0=R0, a_wall=1.5 * r_max)


@pytest.fixture(scope="module")
def qh_setup(qh_eq):
    """PEST shell data, walls, and scaffolds for 3-D QH wall checks."""
    nfp = int(qh_eq.NFP)
    basis = Basis(5, 9, 7, mpol=4, ntor=3, free_boundary=True)
    nodes = basis.nodes_and_diffmat(nfp)[0]
    theta, zeta = (np.asarray(v) for v in (nodes["theta"], nodes["zeta"]))
    T, Z, pest = _pest_grid(theta, zeta)
    rtz = _map_pest(qh_eq, pest)
    d = qh_eq.compute(
        ["R", "Z", "e_theta_PEST", "e_phi|r,v"], grid=Grid(rtz, sort=False)
    )
    R0 = float(0.5 * (np.max(d["R"]) + np.min(d["R"])))
    r_max = float(np.max(np.hypot(np.asarray(d["R"]) - R0, np.asarray(d["Z"]))))
    dA = (
        np.linalg.norm(np.cross(d["e_theta_PEST"], d["e_phi|r,v"]), axis=-1)
        * (2.0 * np.pi / theta.size)
        * (2.0 * np.pi / (zeta.size * nfp))
    )
    w_far = FourierWall.circular_torus(R0=R0, a_wall=min(0.8 * R0, 4.0 * r_max))
    w_close = FourierWall.circular_torus(R0=R0, a_wall=1.35 * r_max)
    opts = dict(nfp=nfp, stellsym=bool(qh_eq.sym), chunk_size=0)
    return {
        "basis": basis,
        "T": T,
        "Z": Z,
        "rtz": rtz,
        "dA": dA,
        "r_max": r_max,
        "w_far": w_far,
        "w_close": w_close,
        "sc_free": _scaffold(qh_eq, theta, zeta, **opts),
        "sc_far": _scaffold(qh_eq, theta, zeta, wall=w_far, **opts),
        "sc_close": _scaffold(qh_eq, theta, zeta, wall=w_close, **opts),
    }


@pytest.mark.parametrize("n_theta", [17, 16])
@pytest.mark.parametrize("b_over_a", [1.25, 1.5, 3.0])
def test_concentric_torus_matches_cylindrical_wall_factor(n_theta, b_over_a):
    """Large-aspect-ratio circular torus matches the exact cylindrical factor."""
    R0, a = 20.0, 1.0
    eq = _circular_torus_eq(R0=R0, a=a, NFP=1)
    theta = _theta(n_theta)
    zeta = np.array([0.0])
    rtz = np.column_stack([np.ones(n_theta), theta, np.zeros(n_theta)])
    wall = FourierWall.circular_torus(R0=R0, a_wall=b_over_a * a)
    kw = dict(n_theta_src=34, st=11, sz=13, q=10, verbose=False)
    kw["NFP_surf"] = 512 if b_over_a < 1.4 else 256
    wall_kw = dict(wall=wall, wall_n_theta=n_theta, wall_n_zeta=1)
    wall_kw.update(wall_n_theta_src=48, wall_st=15, wall_sz=13, wall_q=10)
    sc_free = phi_scaffold(eq, theta, zeta, **kw)
    sc_wall = phi_scaffold(eq, theta, zeta, **kw, **wall_kw)
    P_free = _phi_num(eq, sc_free, rtz)
    P_wall = _phi_num(eq, sc_wall, rtz)
    assert np.isfinite(P_wall).all() and np.isrealobj(P_wall)

    # Surface area element on the circular torus: dA ~ a * (R0 + a cos theta)
    dA = a * (R0 + a * np.cos(theta)) * (2.0 * np.pi / n_theta)
    H = np.diag(dA) @ P_wall
    H = 0.5 * (H + H.T)
    q_mean = dA / np.linalg.norm(dA)
    proj = np.eye(n_theta) - np.outer(q_mean, q_mean)
    eigs = np.linalg.eigvalsh(proj @ H @ proj)
    assert eigs.min() > -1e-6 * eigs.max()

    for m in (1, 2, 3, 4):
        bn = np.cos(m * theta)
        bn = bn - np.sum(dA * bn) / np.sum(dA)
        W_free = float(bn @ (dA * (P_free @ bn)))
        W_wall = float(bn @ (dA * (P_wall @ bn)))
        ratio_got = W_wall / W_free
        ratio_exact = (1.0 + b_over_a ** (-2 * m)) / (1.0 - b_over_a ** (-2 * m))
        assert ratio_got == pytest.approx(ratio_exact, rel=1.5e-2), (
            f"n_theta={n_theta}, b/a={b_over_a}, m={m}: "
            f"got {ratio_got:.6f}, exact {ratio_exact:.6f}"
        )


def test_cross_surface_smooth_across_voronoi_node_boundary():
    """Inverse-distance dipole subtraction is smooth, exact, and AD-consistent."""
    n_src_t, nfp = 24, 64
    wall = FourierWall.circular_torus(R0=10.0, a_wall=1.2)
    sg = LinearGrid(rho=1.0, theta=n_src_t, zeta=1, NFP=nfp, sym=False)
    data = {
        k: jnp.asarray(v)
        for k, v in wall.geometry(sg.nodes[:, 1], sg.nodes[:, 2]).items()
    }
    pbs = jnp.column_stack([jnp.ones(n_src_t), jnp.sin(jnp.asarray(sg.nodes[:, 1]))])
    th0 = np.pi / n_src_t

    def row(r, z, phi=0.0, family=0):
        ev = {
            "R": jnp.atleast_1d(jnp.asarray(r)),
            "Z": jnp.atleast_1d(jnp.asarray(z)),
            "phi": jnp.atleast_1d(jnp.asarray(phi)),
        }
        return _cross_surface_matrix(
            ev, data, sg, pbs, "dipole", dipole_target=-1.0, family=family
        )[0]

    def eval_op(dth, *, phi=0.0, family=0):
        th = th0 + jnp.asarray(dth)
        return row(10.0 + jnp.cos(th), -jnp.sin(th), phi, family)

    val0 = np.asarray(eval_op(0.0))
    assert val0[0] == pytest.approx(-1.0, abs=1e-13)  # D[1] = -1 exact

    # Near-contact cancellation resistance: D[1] = -1 down to gap = 1e-12.
    for gap in (1e-3, 1e-6, 1e-7, 1e-8, 1e-12):
        val = np.asarray(row(11.2 - gap, 0.0))
        assert val[0] == pytest.approx(-1.0, abs=1e-12), f"gap={gap}: {val[0]}"

    ad_deriv = float(jax.grad(lambda d: eval_op(d)[1])(0.0))
    assert np.isfinite(ad_deriv) and abs(ad_deriv) > 1e-3
    for h in (1e-5, 1e-7, 1e-8):
        jump = float(eval_op(h)[1] - eval_op(-h)[1])
        assert abs(jump) < 10.0 * abs(ad_deriv) * h
        assert jump / (2.0 * h) == pytest.approx(ad_deriv, rel=1e-6)

    phi_f7 = 2.0 * np.pi / nfp

    def eval_f7(dth):
        return eval_op(dth, phi=phi_f7, family=7)[1].real

    ad_f7 = float(jax.grad(eval_f7)(0.0))
    fd_f7 = float(eval_f7(1e-7) - eval_f7(-1e-7)) / 2e-7
    assert fd_f7 == pytest.approx(ad_f7, rel=1e-6)


def test_automatic_wall_support_cache_reused(eq10, monkeypatch):
    """Automatic wall support is chosen once and reused from the shared cache."""
    real_best = desc_singularities.best_params
    real_ratio = FourierWall.aspect_ratio_params
    calls = {"best": 0, "ratio": 0}

    def best_spy(*args, **kwargs):
        calls["best"] += 1
        return real_best(*args, **kwargs)

    def ratio_spy(self, *args, **kwargs):
        calls["ratio"] += 1
        return real_ratio(self, *args, **kwargs)

    monkeypatch.setattr(desc_singularities, "best_params", best_spy)
    monkeypatch.setattr(FourierWall, "aspect_ratio_params", ratio_spy)
    theta, zeta = _theta(9), _zeta(4)
    wall = FourierWall.circular_torus(R0=10.0, a_wall=1.6)
    cache = {}
    kw = dict(NFP_surf=1, wall=wall, cache=cache, verbose=False)
    sc1 = phi_scaffold(eq10, theta, zeta, **kw)
    wall_key = ("wall_support", wall, 18, 8, 1)
    assert calls == {"best": 2, "ratio": 1}
    assert set(cache) == {"support", wall_key}
    assert sc1.support == cache["support"][1]
    assert sc1.wall.support == cache[wall_key]
    expected = real_best(sc1.wall.src_grid, real_ratio(wall, nfp=1))
    assert sc1.wall.support == tuple(int(x) for x in expected)

    sc2 = phi_scaffold(eq10, theta, zeta, **kw)
    assert calls == {"best": 2, "ratio": 1}
    assert sc2.support == sc1.support
    assert sc2.wall.support == sc1.wall.support


def test_phi_scaffold_rejects_inner_and_intersecting_walls(eq20):
    """Inner or intersecting walls are rejected by ``phi_scaffold``."""
    walls = (
        FourierWall.circular_torus(R0=20.0, a_wall=0.8),
        FourierWall.circular_torus(R0=20.7, a_wall=1.3),
    )
    for wall in walls:
        with pytest.raises(ValueError, match="does not strictly enclose"):
            _rich_scaffold(eq20, wall)


def test_plasma_crossing_wall_rejected_eager_and_direct(eq20):
    """Eager and direct BIE calls reject a trial plasma crossing its wall."""
    theta = _theta(13)
    wall = FourierWall.circular_torus(R0=20.0, a_wall=1.25)
    sc = _rich_scaffold(eq20, wall)
    bad_params = {
        k: v.copy() if hasattr(v, "copy") else v for k, v in eq20.params_dict.items()
    }
    bad_params["R_lmn"] = jnp.asarray(bad_params["R_lmn"]).at[1].set(1.4)
    rtz = np.column_stack([np.ones(13), theta, np.zeros(13)])
    with pytest.raises(ValueError, match="does not strictly enclose"):
        phi_matrix(eq20, bad_params, sc, rtz, family=0)
    geom = _source_geometry(eq20, sc.src_nodes, 26, 1, bad_params)
    with pytest.raises(ValueError, match="does not strictly enclose"):
        _direct(geom, sc, sc.wall, wall=None)


@pytest.mark.parametrize("phi_shift", [np.pi / 16.0, np.pi / 32.0])
def test_offgrid_shifted_wall_rejected_by_scaffold(eq10, phi_shift):
    """Shifted 3-D wall intersections between grid slices are rejected."""
    wall = _shifted_wall(10.0, 1.03, 0.0303, phi_shift)
    with pytest.raises(ValueError, match="does not strictly enclose"):
        _scaffold(eq10, _theta(9), _zeta(4), wall=wall, nfp=1)


def test_offgrid_shifted_wall_rejected_direct(walled10):
    """Direct solver rejects shifted crossings natively and interpolated."""
    sc, geom = walled10
    ws = sc.wall
    wall = _shifted_wall(10.0, 1.03, 0.0303, np.pi / 16.0)
    src = _wall_geometry(wall, ws.src_grid)
    ev = _wall_geometry(wall, ws.eval_grid, eval_data=True)
    for wall_arg in (wall, None):
        with pytest.raises(ValueError, match="does not strictly enclose"):
            _direct(geom, sc, ws, wall=wall_arg, source_data=src, eval_data=ev)


def test_multibasin_offgrid_wall_rejected(eq10, walled10):
    """Secondary-minimum off-grid wall crossing is rejected on both paths."""
    wall = _multibasin_wall(10.0)
    with pytest.raises(ValueError, match="does not strictly enclose"):
        _scaffold(eq10, _theta(9), _zeta(4), wall=wall, nfp=1)
    sc, geom = walled10
    ws = sc.wall
    src = _wall_geometry(wall, ws.src_grid)
    ev = _wall_geometry(wall, ws.eval_grid, eval_data=True)
    for wall_arg in (wall, None):
        with pytest.raises(ValueError, match="does not strictly enclose"):
            _direct(geom, sc, ws, wall=wall_arg, source_data=src, eval_data=ev)


def test_near_clearance_wall_accepted(eq10):
    """A wall closer than the polygon sagitta is accepted on all paths."""
    wall = FourierWall.circular_torus(R0=10.0, a_wall=1.0001)
    theta, zeta = _theta(9), _zeta(4)
    sc = _scaffold(eq10, theta, zeta, wall=wall, nfp=1)
    _, _, pest = _pest_grid(theta, zeta)
    P = _phi_num(eq10, sc, pest)
    assert np.isfinite(P).all()
    geom = _source_geometry(eq10, sc.src_nodes, 18, 8)
    for wall_arg in (wall, None):
        P_dir = np.asarray(_direct(geom, sc, sc.wall, wall=wall_arg))
        assert np.isfinite(P_dir).all()


@pytest.mark.parametrize(
    ("key", "bad"),
    [("R", np.nan), ("Z", np.inf), ("phi", np.nan), ("phi", -np.inf)],
)
def test_nonfinite_wall_source_rejected(walled10, key, bad):
    """Nonfinite wall-source coordinates are rejected for both wall modes."""
    sc, geom = walled10
    ws = sc.wall
    for wall_arg in (ws.wall, None):
        bad_src = dict(ws.source_data)
        bad_src[key] = jnp.asarray(bad_src[key]).at[0].set(bad)
        with pytest.raises(ValueError, match="finite"):
            _direct(geom, sc, ws, wall=wall_arg, source_data=bad_src)


def test_jit_only_z_gradient(z_setup):
    """Tracing only Z succeeds under JIT and grad for both wall modes."""
    sc, geom = z_setup
    ws = sc.wall
    for wall_arg in (ws.wall, None):

        def only_z(dz):
            g = dict(geom)
            g["Z"] = geom["Z"] + dz
            return jnp.sum(_direct(g, sc, ws, wall=wall_arg) ** 2)

        compiled = jax.jit(only_z)
        val = float(compiled(0.0))
        assert np.isnan(float(compiled(0.7)))
        assert float(compiled(0.0)) == pytest.approx(val)
        grad = float(jax.grad(only_z)(0.0))
        assert np.isfinite(val) and np.isfinite(grad)


def test_cross_surface_rejects_non_fft_symmetric_grid(z_setup):
    """Symmetric source grids that cannot FFT2 are rejected explicitly."""
    sc, _ = z_setup
    ws = sc.wall
    sym_grid = LinearGrid(rho=1.0, theta=8, zeta=4, NFP=4, sym=True)
    with pytest.raises(ValueError, match="can_fft2"):
        _cross_surface_matrix(
            ws.eval_data, ws.source_data, sym_grid, jnp.ones((1, 1)), "monopole"
        )


def test_walled_solver_rejects_nfp_mismatch(z_setup, qh_eq, qh_wall):
    """Plasma and wall evaluation grids must share NFP."""
    sc_z, geom = z_setup
    theta, zeta = _theta(9), _zeta(4, int(qh_eq.NFP))
    opts = dict(nfp=int(qh_eq.NFP), n_theta_src=9, n_zeta_src=4, st=4)
    opts.update(wall=qh_wall, wall_st=4)
    opts.update(wall_n_theta_src=9, wall_n_zeta_src=4)
    sc_q = _scaffold(qh_eq, theta, zeta, **opts)
    with pytest.raises(ValueError, match="share NFP"):
        _direct(geom, sc_z, sc_q.wall, wall=None)


def test_period_nfp_wall_intersection_rejected(qh_eq, qh_boundary):
    """An n = 1 wall can miss period 0 yet intersect the full equilibrium."""
    R_qh, Z_qh, phi_qh, R_c, r_max = qh_boundary
    a0, da = 1.15 * r_max, 0.35 * r_max
    wall = FourierWall(
        m=(0, 1, 1, 1),
        n=(0, 0, 1, -1),
        R_cos=(R_c, a0, 0.5 * da, 0.5 * da),
        Z_sin=(0.0, -a0, -0.5 * da, -0.5 * da),
    )
    wall.check_encloses(R_qh, phi_qh, Z_qh)
    theta, zeta = _theta(9), _theta(8)
    opts = dict(nfp=1, n_theta_src=9, n_zeta_src=8, st=4, wall_st=4)
    opts.update(wall_n_theta_src=9, wall_n_zeta_src=8)
    with pytest.raises(ValueError, match="does not strictly enclose"):
        _scaffold(qh_eq, theta, zeta, wall=wall, **opts)


def test_chunk_size_zero_disables_chunking(eq10, z_setup):
    """``chunk_size=0`` disables chunking for plasma and wall."""
    sc_z, _ = z_setup
    wall = sc_z.wall.wall
    opts = dict(nfp=None, n_theta_src=9, n_zeta_src=1, chunk_size=0)
    opts.update(wall=wall, st=4, sz=1, wall_st=4, wall_sz=1)
    opts.update(wall_n_theta_src=9, wall_n_zeta_src=1)
    sc = _scaffold(eq10, _theta(9), np.array([0.0]), **opts)
    assert sc.chunk_size is None and sc.wall.chunk_size is None


def test_fine_wall_chunk_budget(qh_eq, qh_wall):
    """Automatic chunking caps at all eval nodes and the wall budget."""
    opts = dict(nfp=int(qh_eq.NFP), n_theta_src=9, n_zeta_src=7, st=4)
    opts.update(chunk_size=None, wall=qh_wall)
    opts.update(wall_n_theta=41, wall_n_zeta=25, wall_n_theta_src=82)
    opts.update(wall_n_zeta_src=50, wall_sz=4, wall_q=4)
    sc = _scaffold(qh_eq, _theta(9), _zeta(7, int(qh_eq.NFP)), **opts)
    want_wall_chunk = _phi_chunk_from_budget(
        41 * 25, 82 * 50, sc.wall.Phi_basis.num_modes
    )
    assert sc.chunk_size == 63
    assert sc.wall.chunk_size == want_wall_chunk < sc.chunk_size


def test_concave_bean_wall_fallback_rejects_sagitta_point():
    """Concave bean indentation rejects a point inside the chord sagitta."""
    wall = FourierWall((0, 1, 2), (0, 0, 0), (3.0, 0.5, 0.18), (0.0, -0.7, 0.0))
    theta = _theta(128)
    g = wall.geometry(np.array([theta[64], theta[65]]), np.zeros(2))
    r = float(0.5 * (g["R"][0] + g["R"][1]) + 1e-5)
    z = float(0.5 * (g["Z"][0] + g["Z"][1]))
    g128 = wall.geometry(theta, np.zeros_like(theta))
    w_grid = LinearGrid(rho=1.0, theta=128, zeta=1, NFP=1, sym=False)
    p_grid = LinearGrid(rho=1.0, theta=4, zeta=1, NFP=1, sym=False)
    p_data = {"R": np.array([r, 3.0, 3.0, 3.0]), "phi": np.zeros(4)}
    p_data["Z"] = np.array([z, 0.0, 0.0, 0.0])
    for wall_arg in (wall, None):
        with pytest.raises(ValueError, match="does not strictly enclose"):
            _check_wall_encloses_plasma(
                p_data, p_data, p_grid, g128, g128, w_grid, wall=wall_arg
            )


def test_walled_3d_even_wide_and_tall_gauge_conditioning():
    """Even/wide and tall 3-D grids keep the Fredholm gauge solver well posed."""
    r, z = [10.0, 1.0, 0.05], [-1.0, 0.05]
    mr, mz = [[0, 0], [1, 0], [1, 1]], [[-1, 0], [-1, 1]]
    surf = FourierRZToroidalSurface(R_lmn=r, Z_lmn=z, modes_R=mr, modes_Z=mz, NFP=4)
    eq = Equilibrium(surface=surf, L=4, M=4, N=2, NFP=4)
    wall = FourierWall.circular_torus(R0=10.0, a_wall=1.6)
    energies = {}
    for nt, nz in ((8, 4), (9, 7)):
        th, ze = _theta(nt), _zeta(nz, 4)
        T, _, pest = _pest_grid(th, ze)
        rtz = _map_pest(eq, pest)
        sc = _scaffold(eq, th, ze, wall=wall, nfp=4, chunk_size=0)
        P = _phi_num(eq, sc, rtz)
        assert np.isfinite(P).all() and np.linalg.norm(P) < 1e3
        d = eq.compute(["e_theta_PEST", "e_phi|r,v"], grid=Grid(rtz, sort=False))
        area = np.linalg.norm(np.cross(d["e_theta_PEST"], d["e_phi|r,v"]), axis=-1)
        dA = area * (2.0 * np.pi / nt) * (2.0 * np.pi / (nz * 4))
        bn = np.cos(2.0 * T.ravel())
        bn -= np.sum(dA * bn) / np.sum(dA)
        energies[(nt, nz)] = float(bn @ (dA * (P @ bn)))
    assert energies[(8, 4)] == pytest.approx(energies[(9, 7)], rel=1e-2)

    # Tall/overdetermined: eval grid 9x7 (63 nodes), basis M=3, N=2 (35 modes)
    th, ze = _theta(9), _zeta(7, 4)
    sc = _scaffold(eq, th, ze, wall=wall, nfp=4, chunk_size=0)
    ws = sc.wall
    small_basis = DoubleFourierSeries(M=3, N=2, NFP=4, sym=False)
    t_sp = _direct_transform(sc.src_pest_grid, small_basis)
    t_ep = _direct_transform(sc.eval_pest_grid, small_basis, pinv=True)
    t_sw = _direct_transform(ws.src_grid, small_basis)
    t_ew = _direct_transform(ws.eval_grid, small_basis)
    geom = _source_geometry(eq, _map_pest(eq, sc.src_nodes), 18, 14)
    P_tall = np.asarray(
        _direct(
            geom,
            replace(sc, source_transform=t_sp, eval_transform=t_ep),
            ws,
            wall=wall,
            source_transform=t_sw,
            eval_transform=t_ew,
        )
    )
    assert np.isfinite(P_tall).all() and np.linalg.norm(P_tall) < 1e3


@pytest.mark.parametrize("family", [0, 1])
def test_walled_3d_far_wall_energy_ordering(family, qh_eq, qh_setup):
    """Far wall approaches no-wall; close wall raises energy and stays real."""
    s = qh_setup
    P_free = _phi_num(qh_eq, s["sc_free"], s["rtz"], family)
    P_far = _phi_num(qh_eq, s["sc_far"], s["rtz"], family)
    P_close = _phi_num(qh_eq, s["sc_close"], s["rtz"], family)
    assert (family == 0) == np.isrealobj(P_close)
    assert np.isfinite(P_far).all() and np.isfinite(P_close).all()

    # Remove the area-weighted mean on each toroidal slice so the helical
    # Jacobian does not inject a long-range (m=0, n=family) monopole.
    T, Z, dA = s["T"], s["Z"], s["dA"]
    bn = np.cos(2.0 * T) * (np.exp(1j * family * Z) if family else 1.0)
    dA_2d = dA.reshape(T.shape)
    norm = np.sum(dA_2d, axis=0, keepdims=True)
    bn -= np.sum(dA_2d * bn, axis=0, keepdims=True) / norm
    bn = bn.ravel()
    W = [float(np.vdot(dA * bn, P @ bn).real) for P in (P_free, P_far, P_close)]
    assert W[2] > W[1] > W[0] > 0.0
    # Far wall (capped at 0.8 * R0) should be within a few percent for m=2.
    assert abs(W[1] / W[0] - 1.0) < 0.05


def test_walled_3d_phi_matrix_jit_and_ad(qh_eq, qh_setup):
    """Walled phi_matrix JIT-matches eager and AD matches finite differences."""
    s = qh_setup
    params = qh_eq.params_dict
    sc, rtz = s["sc_close"], s["rtz"]
    P_close = _phi_num(qh_eq, sc, rtz)

    def f(p):
        return phi_matrix(qh_eq, p, sc, rtz, family=0)

    np.testing.assert_allclose(
        np.asarray(jax.jit(f)(params)), P_close, rtol=1e-10, atol=1e-13
    )
    rng = np.random.default_rng(7)
    W_mat = rng.standard_normal(P_close.shape)
    d_tan = {k: np.zeros_like(v) for k, v in params.items()}
    for k in ("R_lmn", "Z_lmn"):
        d_tan[k] = rng.standard_normal(np.shape(params[k]))
    d_norm = np.sqrt(sum(np.sum(d_tan[k] ** 2) for k in ("R_lmn", "Z_lmn")))
    d_tan = {k: v / d_norm for k, v in d_tan.items()}

    def scalar(p):
        return jnp.sum(W_mat * f(p))

    _, jvp_val = jax.jvp(scalar, (params,), (d_tan,))
    h = 1e-6
    p_plus = {k: v + h * d_tan[k] for k, v in params.items()}
    p_minus = {k: v - h * d_tan[k] for k, v in params.items()}
    fd_val = float(scalar(p_plus) - scalar(p_minus)) / (2.0 * h)
    assert np.isfinite(float(jvp_val)) and abs(float(jvp_val)) > 0.0
    assert float(jvp_val) == pytest.approx(fd_val, rel=1e-4)


def test_walled_3d_from_desc_and_stability(qh_eq, qh_setup):
    """Fine/coarse from_desc and AgniStability propagate the wall."""
    s = qh_setup
    basis, r_max, w_close = s["basis"], s["r_max"], s["w_close"]
    opts = dict(family=0, coarse=basis.coarse(), phi_st=6, phi_sz=2, phi_q=3)
    eq_w, dm_w, (eq_cw, _, _) = from_desc(
        qh_eq, basis, wall=w_close, wall_st=6, wall_sz=2, wall_q=3, **opts
    )
    eq_free, _, (eq_free_c, _, _) = from_desc(qh_eq, basis, **opts)
    assert eq_w.free_boundary and eq_cw.free_boundary
    assert not np.allclose(eq_w.phi_matrix, eq_free.phi_matrix)
    assert not np.allclose(eq_cw.phi_matrix, eq_free_c.phi_matrix)

    dense = SolverConfig(eigensolver="dense", sigma=1e-2, num_matvecs=80)
    g2_rearr, _, _ = eigenpair(eq_w, dm_w, AssemblyConfig(), dense)
    assert np.isfinite(float(g2_rearr))
    obj_opts = dict(solver=dense, free_boundary=True, phi_st=6, phi_sz=2)
    obj_opts.update(phi_q=3, wall=w_close)
    obj_opts.update(wall_st=6, wall_sz=2, wall_q=3)
    obj = AgniStability(qh_eq, basis, family=0, **obj_opts)
    obj.build(verbose=0)
    g2_obj = float(obj.compute(qh_eq.params_dict)[0])
    assert g2_obj == pytest.approx(float(g2_rearr), rel=1e-4, abs=1e-7)
    compiled = jax.jit(obj.compute)
    params = qh_eq.params_dict
    k = np.flatnonzero(np.all(qh_eq.R_basis.modes == [0, 0, 0], axis=1))[0]
    bad = dict(params, R_lmn=params["R_lmn"].at[k].add(2 * r_max))
    assert float(compiled(params)[0]) == pytest.approx(g2_obj, abs=1e-7)
    assert np.isnan(float(compiled(bad)[0]))
    assert float(compiled(params)[0]) == pytest.approx(g2_obj, abs=1e-7)


def test_stability_wall_requires_free_boundary_and_positional_slot(qh_eq):
    """wall needs free_boundary=True and leaves target in positional slot 18."""
    basis = Basis(5, 9, 7, mpol=4, ntor=3, free_boundary=True)
    wall = FourierWall.circular_torus(R0=10.0, a_wall=1.5)
    with pytest.raises(ValueError, match="free_boundary=True"):
        from_desc(qh_eq, basis, free_boundary=False, wall=wall)
    with pytest.raises(ValueError, match="free_boundary=True"):
        AgniStability(qh_eq, basis, free_boundary=False, wall=wall)
    dense = SolverConfig(eigensolver="dense", sigma=1e-2, num_matvecs=80)
    args = [qh_eq, basis, 0, None, dense, None, False, False]
    args += [None, 1e-7, False] + [None] * 7 + [0.0]
    obj_pos = AgniStability(*args)
    assert obj_pos._phi_opts["wall"] is None
    assert obj_pos.target == pytest.approx(0.0)
