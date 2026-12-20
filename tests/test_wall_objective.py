"""Regression tests for walled ``AgniStability`` and its warm start.

A real circular DESC equilibrium inside a close Fourier wall exercises the
compiled free-boundary objective: valid -> invalid -> valid, including a
coarse-only NaN, must leave the warm-start store untouched until the next real
solve. A separate dense solve checks the full objective derivative against
centered finite differences. Needs DESC.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agnimhd import AssemblyConfig, Basis, FourierWall, SolverConfig

pytest.importorskip("desc")
Equilibrium = pytest.importorskip("desc.equilibrium").Equilibrium
FourierRZToroidalSurface = pytest.importorskip("desc.geometry").FourierRZToroidalSurface
PowerSeriesProfile = pytest.importorskip("desc.profiles").PowerSeriesProfile
objectives = pytest.importorskip("desc.objectives")

from agnimhd.adapters import desc_vacuum  # noqa: E402
from agnimhd.adapters.desc_objective import AgniStability  # noqa: E402

R0, A = 20.0, 1.0
WALL_A = 1.25
PHI_WALL = dict(
    phi_st=9,
    phi_sz=9,
    phi_q=6,
    wall_st=9,
    wall_sz=9,
    wall_q=6,
)


def _circular_eq(pressure=None):
    """Cheap real circular DESC equilibrium, R0/a = 20, with iota = 0.4."""
    surf = FourierRZToroidalSurface(
        R_lmn=[R0, A],
        Z_lmn=[-A],
        modes_R=[[0, 0], [1, 0]],
        modes_Z=[[-1, 0]],
        NFP=1,
    )
    return Equilibrium(
        surface=surf,
        L=4,
        M=4,
        N=0,
        NFP=1,
        iota=0.4,
        pressure=pressure,
    )


def _walled_objective(eq, solver, **kwargs):
    """Real walled AgniStability on the requested PEST basis and wall grids."""
    basis = Basis(5, 17, 1, mpol=4, free_boundary=True)
    return AgniStability(
        eq,
        basis,
        assembly=AssemblyConfig(axisym=True, n_mode_axisym=1, gamma=0.0),
        solver=solver,
        free_boundary=True,
        wall=FourierWall.circular_torus(R0, WALL_A),
        **PHI_WALL,
        **kwargs,
    )


def _shift(params, key, idx, delta):
    """A params copy with one entry shifted by ``delta``."""
    out = dict(params)
    arr = np.array(params[key], copy=True)
    arr[idx] += delta
    out[key] = arr
    return out


def _warm_state(warm):
    """Snapshot of the warm-start store's host-side fields and counters."""
    return warm.valid, warm.v.copy(), warm.gamma2, warm.reads, warm.hits


def _assert_warm_unchanged(warm, before):
    """The invalid trial changed none of the warm-start fields or counters."""
    valid, v, gamma2, reads, hits = before
    assert warm.valid == valid
    np.testing.assert_array_equal(warm.v, v)
    assert warm.gamma2 == gamma2
    assert (warm.reads, warm.hits) == (reads, hits)


def test_walled_jd_warm_start_rejects_invalid_trials(monkeypatch):
    """One compiled walled JD callable: physical and coarse-only invalid trials
    leave the warm start untouched; real following solves are hits."""
    eq = _circular_eq()
    solver = SolverConfig(eigensolver="jd", sigma=0.1, num_matvecs=60)
    stability = _walled_objective(eq, solver, warm_start=True)
    stability.build(verbose=0)
    warm = stability._warm
    params = {k: np.asarray(v) for k, v in eq.params_dict.items()}

    r00 = int(np.flatnonzero(np.all(np.asarray(eq.R_basis.modes) == 0, axis=1))[0])
    # R00 = 20.35 puts the outer plasma edge at 21.35, beyond wall 21.25.
    bad_wall = _shift(params, "R_lmn", r00, 0.35)
    z_idx = np.asarray(params["Z_lmn"]).size - 1
    z_bad = float(np.asarray(params["Z_lmn"]).ravel()[z_idx]) + 1e-3
    bad_coarse = _shift(params, "Z_lmn", z_idx, 1e-3)
    real_phi_matrix = desc_vacuum.phi_matrix

    def inject_coarse_nan(eq_, p, scaffold, bnd_rtz, family=0):
        """Real phi_matrix, with NaN only for the sentinel coarse trial."""
        P = real_phi_matrix(eq_, p, scaffold, bnd_rtz, family=family)
        if scaffold is stability._coarse_phi_scaffold:
            hit = jnp.isclose(p["Z_lmn"][z_idx], z_bad, rtol=0.0, atol=1e-9)
            P = jnp.where(hit, jnp.full_like(P, jnp.nan), P)
        return P

    monkeypatch.setattr(desc_vacuum, "phi_matrix", inject_coarse_nan)
    compiled = jax.jit(stability.compute)

    def call(p):
        """Evaluate the compiled objective and wait for its callbacks."""
        out = compiled(p)
        jax.effects_barrier()
        return float(np.asarray(out)[0])

    first = call(params)
    assert np.isfinite(first)
    assert warm.valid and np.isfinite(warm.v).all()
    assert (warm.reads, warm.hits) == (1, 0)
    assert warm.gamma2 == pytest.approx(first, rel=1e-12, abs=1e-15)
    kept = _warm_state(warm)

    assert np.isnan(call(bad_wall))
    _assert_warm_unchanged(warm, kept)

    again = call(params)
    assert again == pytest.approx(first, rel=1e-8, abs=1e-12)
    assert (warm.reads, warm.hits) == (2, 1)
    kept = _warm_state(warm)

    assert np.isnan(call(bad_coarse))
    _assert_warm_unchanged(warm, kept)

    final = call(params)
    assert final == pytest.approx(first, rel=1e-8, abs=1e-12)
    assert (warm.reads, warm.hits) == (3, 2)


@pytest.mark.slow
def test_walled_dense_objective_derivative_matches_centered_fd():
    """A real dense walled objective's full Jacobian matches centered FD on its
    largest components; the eigenvalue is a nonzero, wall-coupled signal."""
    eq = _circular_eq(PowerSeriesProfile([3000.0, -3000.0], modes=[0, 2]))
    solver = SolverConfig(eigensolver="dense", sigma=0.1, num_matvecs=100)
    stability = _walled_objective(eq, solver)
    objective = objectives.ObjectiveFunction((stability,), deriv_mode="blocked")
    objective.build(verbose=0)
    x = objective.x(eq)
    value = float(objective.compute_scaled_error(x)[0])
    jac = np.asarray(objective.jac_scaled_error(x))[0]
    assert np.isfinite(value) and abs(value) > 1e-10
    assert jac.shape == x.shape
    assert np.all(np.isfinite(jac))
    assert np.max(np.abs(jac)) > 1e-10
    h = 1e-6
    for i in np.argsort(-np.abs(jac))[:3]:
        step = np.zeros_like(x)
        step[i] = h
        plus, minus = (
            float(objective.compute_scaled_error(x + s)[0]) for s in (step, -step)
        )
        fd = (plus - minus) / (2.0 * h)
        assert fd == pytest.approx(jac[i], rel=1e-4)
