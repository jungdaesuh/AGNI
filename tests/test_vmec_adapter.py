"""Analytic VMEC++ fixtures and independent coordinate and field checks."""

import dataclasses
import sys

import numpy as np
import pytest
from scipy.io import netcdf_file

from agnimhd import (
    AssemblyConfig,
    Basis,
    EquilibriumData,
    SolverConfig,
    from_vmec,
    growth_rate,
)
from agnimhd.adapters import vmec as _vmec_adapter
from agnimhd.adapters.vmec import (
    _VMEC_MU_0,
    VmecDiagnostics,
    VmecWout,
    VmecWriterCheck,
    _eval_mirrored_radial,
    _evaluate_interior,
    _pack_toroidal_coeffs,
    _regularized_half_to_full_ds,
    load_vmec_wout,
    vmec_diagnostics,
)
from agnimhd.assemble import (
    assemble_dense,
)

try:
    import netCDF4 as _netcdf4
except ImportError:
    _netcdf4 = None

try:
    import h5py as _h5py
except ImportError:
    _h5py = None


def _build_analytic_wout_dict(
    *,
    ns=65,
    nfp=5,
    signgs=-1,
    r0=1.0,
    a0=0.14,
    eps_3d=0.012,
    lam_amp=0.08,
    iota0=0.82,
    iota1=-0.25,
    p0=400.0,
    phi_phys=0.02,
    lasym=0,
    lrfp=0,
    with_lmns_full=True,
    with_curr=True,
    shift_bsubsmns_half=False,
    flip_signgs=False,
    bad_aminor_p=None,
    nonlinear_phi=False,
    zero_phi=False,
):
    """Build an exact analytic 3D stellarator-symmetric VMEC++ ``wout`` dict.

    Satisfies VMEC++'s exact full/half-grid placement:
      - full grid: rmnc, zmns, iotaf, presf, phi, bsubsmns, currumnc,
        currvmnc, lmns_full
      - half grid: lmns, gmnc, bmnc, bsubumnc, bsubvmnc, bsupumnc, bsupvmnc
    """
    h = 1.0 / (ns - 1)
    s_full = np.linspace(0.0, 1.0, ns)
    s_half = (np.arange(1, ns, dtype=np.float64) - 0.5) * h
    rho_full = np.sqrt(s_full)
    rho_half = np.sqrt(s_half)

    # Primary geometry / lambda mode list
    # (mpol = 3, ntor = 1 -> m in 0..2, n in {-nfp, 0, nfp})
    modes = [(0, 0), (0, nfp), (1, 0), (1, nfp), (2, 0), (2, nfp)]
    xm = np.array([m for m, _ in modes], dtype=np.int64)
    xn = np.array([n for _, n in modes], dtype=np.int64)
    mnmax = xm.size

    # Nyquist mode list covering all quadratic products of (m <= 2, |n| <= nfp)
    m_nyq_max = 6
    n_nyq_max = 3
    nyq_modes = [(0, k * nfp) for k in range(0, n_nyq_max + 1)]
    for m in range(1, m_nyq_max + 1):
        for k in range(-n_nyq_max, n_nyq_max + 1):
            nyq_modes.append((m, k * nfp))
    xm_nyq = np.array([m for m, _ in nyq_modes], dtype=np.int64)
    xn_nyq = np.array([n for _, n in nyq_modes], dtype=np.int64)
    mnmax_nyq = xm_nyq.size

    def _geom_coeffs(rho_arr):
        s_arr = rho_arr**2
        rm = np.zeros((rho_arr.size, mnmax), dtype=np.float64)
        zm = np.zeros((rho_arr.size, mnmax), dtype=np.float64)
        lm = np.zeros((rho_arr.size, mnmax), dtype=np.float64)
        # m=0, n=0: major radius with gentle Shafranov shift
        rm[:, 0] = r0 - 0.015 * s_arr
        # m=0, n=nfp: helical magnetic axis excursion (3D when eps_3d != 0)
        rm[:, 1] = 0.5 * eps_3d * (1.0 - 0.1 * s_arr)
        zm[:, 1] = -signgs * 0.5 * eps_3d * (1.0 - 0.1 * s_arr)
        # m=1, n=0: circular cross-section; sign of Z sets handedness = signgs
        rm[:, 2] = a0 * rho_arr
        zm[:, 2] = -signgs * a0 * rho_arr
        # m=1, n=nfp: 3D shaping
        rm[:, 3] = eps_3d * rho_arr
        zm[:, 3] = -signgs * 0.7 * eps_3d * rho_arr
        # m=2, n=0: mild ellipticity/triangularity
        rm[:, 4] = 0.008 * s_arr
        zm[:, 4] = -signgs * 0.006 * s_arr
        # lambda: smooth regular parity (m=1 ~ rho, m=2 ~ s)
        lm[:, 2] = lam_amp * rho_arr
        lm[:, 3] = 0.3 * lam_amp * rho_arr if eps_3d != 0.0 else 0.0
        lm[:, 5] = 0.25 * lam_amp * s_arr if eps_3d != 0.0 else 0.0
        return rm, zm, lm

    rmnc, zmns, lmns_full_arr = _geom_coeffs(rho_full)
    _, _, lmns_h_vals = _geom_coeffs(rho_half)
    lmns = np.zeros((ns, mnmax), dtype=np.float64)
    lmns[1:] = lmns_h_vals

    phi_edge = 0.0 if zero_phi else float(signgs * phi_phys)
    phi = s_full * phi_edge
    if nonlinear_phi:
        phi = (s_full + 0.05 * s_full * (1.0 - s_full)) * phi_edge
    iotaf = iota0 + iota1 * s_full
    iotas = np.zeros(ns, dtype=np.float64)
    iotas[1:] = iota0 + iota1 * s_half
    presf = p0 * (1.0 - s_full) ** 2
    pres = np.zeros(ns, dtype=np.float64)
    pres[1:] = p0 * (1.0 - s_half) ** 2

    # Analytical projection of half-grid (gmnc, bmnc, bsubu, bsubv, bsupu, bsupv)
    # and full-grid bsubsmns onto (xm_nyq, xn_nyq) via oversampled 2D DFT.
    n_u, n_p = 32, 16
    u_g = np.linspace(0.0, 2.0 * np.pi, n_u, endpoint=False)
    p_g = np.linspace(0.0, 2.0 * np.pi / nfp, n_p, endpoint=False)
    U, P = np.meshgrid(u_g, p_g, indexing="ij")
    ang = U[:, :, None] * xm[None, None, :] - P[:, :, None] * xn[None, None, :]
    ca, sa = np.cos(ang), np.sin(ang)
    ang_n = (
        U[:, :, None] * xm_nyq[None, None, :] - P[:, :, None] * xn_nyq[None, None, :]
    )
    cn, sn = np.cos(ang_n), np.sin(ang_n)
    # Orthogonal projection weights for cos/sin harmonics
    # (m=0,n=0 has weight 1, others 2).
    is_dc = (xm_nyq == 0) & (xn_nyq == 0)
    proj_w = np.where(is_dc, 1.0, 2.0) / float(n_u * n_p)

    def _project_cos(field_up):
        return np.einsum("up,upk->k", field_up, cn) * proj_w

    def _project_sin(field_up):
        out = np.einsum("up,upk->k", field_up, sn) * proj_w
        out[is_dc] = 0.0
        return out

    def _eval_geom_at(s_val):
        r_v = np.sqrt(s_val)
        # Analytic coefficients and exact d/ds derivatives
        rm_v, zm_v, lm_v = _geom_coeffs(np.array([r_v]))
        rm_v, zm_v, lm_v = rm_v[0], zm_v[0], lm_v[0]
        # Exact d/ds of each mode
        drm_ds = np.zeros(mnmax, dtype=np.float64)
        dzm_ds = np.zeros(mnmax, dtype=np.float64)
        drm_ds[0] = -0.015
        drm_ds[1] = -0.05 * eps_3d
        dzm_ds[1] = signgs * 0.05 * eps_3d
        drm_ds[2] = a0 / (2.0 * r_v)
        dzm_ds[2] = -signgs * a0 / (2.0 * r_v)
        drm_ds[3] = eps_3d / (2.0 * r_v)
        dzm_ds[3] = -signgs * 0.7 * eps_3d / (2.0 * r_v)
        drm_ds[4] = 0.008
        dzm_ds[4] = -signgs * 0.006

        R = np.sum(rm_v * ca, axis=-1)
        R_s = np.sum(drm_ds * ca, axis=-1)
        R_u = np.sum((-xm * rm_v) * sa, axis=-1)
        R_p = np.sum((xn * rm_v) * sa, axis=-1)
        Z_s = np.sum(dzm_ds * sa, axis=-1)
        Z_u = np.sum((xm * zm_v) * ca, axis=-1)
        Z_p = np.sum((-xn * zm_v) * ca, axis=-1)
        lam_u = np.sum((xm * lm_v) * ca, axis=-1)
        lam_p = np.sum((-xn * lm_v) * ca, axis=-1)

        g_v = R * (R_u * Z_s - R_s * Z_u)
        phips_v = signgs * phi_edge / (2.0 * np.pi)
        io_v = iota0 + iota1 * s_val
        bsupu = phips_v * (io_v - lam_p) / g_v
        bsupv = phips_v * (1.0 + lam_u) / g_v
        g_uu = R_u**2 + Z_u**2
        g_up = R_u * R_p + Z_u * Z_p
        g_pp = R_p**2 + R**2 + Z_p**2
        g_su = R_s * R_u + Z_s * Z_u
        g_sp = R_s * R_p + Z_s * Z_p
        bsubu = g_uu * bsupu + g_up * bsupv
        bsubv = g_up * bsupu + g_pp * bsupv
        bsubs = g_su * bsupu + g_sp * bsupv
        bmod = np.sqrt(bsubu * bsupu + bsubv * bsupv)
        return g_v, bmod, bsubu, bsubv, bsubs, bsupu, bsupv

    gmnc = np.zeros((ns, mnmax_nyq), dtype=np.float64)
    bmnc = np.zeros((ns, mnmax_nyq), dtype=np.float64)
    bsubumnc = np.zeros((ns, mnmax_nyq), dtype=np.float64)
    bsubvmnc = np.zeros((ns, mnmax_nyq), dtype=np.float64)
    bsupumnc = np.zeros((ns, mnmax_nyq), dtype=np.float64)
    bsupvmnc = np.zeros((ns, mnmax_nyq), dtype=np.float64)
    bsubsmns = np.zeros((ns, mnmax_nyq), dtype=np.float64)

    for j in range(1, ns):
        g_v, bmod, bsubu, bsubv, _, bsupu, bsupv = _eval_geom_at(s_half[j - 1])
        gmnc[j] = _project_cos(g_v)
        bmnc[j] = _project_cos(bmod)
        bsubumnc[j] = _project_cos(bsubu)
        bsubvmnc[j] = _project_cos(bsubv)
        bsupumnc[j] = _project_cos(bsupu)
        bsupvmnc[j] = _project_cos(bsupv)

    for j in range(1, ns):
        _, _, _, _, bsubs, _, _ = _eval_geom_at(s_full[j])
        bsubsmns[j] = _project_sin(bsubs)
    bsubsmns[0] = 2.0 * bsubsmns[1] - bsubsmns[2]

    # Build currumnc/currvmnc using VMEC++'s exact regularized interior formula.
    du_ds = _regularized_half_to_full_ds(bsubumnc, xm_nyq, ns)
    dv_ds = _regularized_half_to_full_ds(bsubvmnc, xm_nyq, ns)
    currumnc = np.zeros((ns, mnmax_nyq), dtype=np.float64)
    currvmnc = np.zeros((ns, mnmax_nyq), dtype=np.float64)
    currumnc[1:-1] = (-xn_nyq[None, :] * bsubsmns[1:-1] - dv_ds) / _VMEC_MU_0
    currvmnc[1:-1] = (-xm_nyq[None, :] * bsubsmns[1:-1] + du_ds) / _VMEC_MU_0
    for curr in (currumnc, currvmnc):
        curr[0] = np.where(xm_nyq <= 1, 2.0 * curr[1] - curr[2], 0.0)
        curr[-1] = 2.0 * curr[-2] - curr[-3]

    if shift_bsubsmns_half:
        # Deliberate mutation: misplace bsubsmns onto half-grid average.
        bs_shifted = bsubsmns.copy()
        bs_shifted[1:-1] = 0.5 * (bsubsmns[1:-1] + bsubsmns[2:])
        bsubsmns = bs_shifted

    c00 = int(np.flatnonzero(is_dc)[0])
    ctor = float(signgs * 2.0 * np.pi * np.trapezoid(currvmnc[:, c00], s_full))
    aminor = float(a0 if bad_aminor_p is None else bad_aminor_p)

    out = {
        "version_": np.array(8.52, dtype=np.float64),
        "ns": np.array(ns, dtype=np.int32),
        "mpol": np.array(3, dtype=np.int32),
        "ntor": np.array(1 if eps_3d != 0.0 else 0, dtype=np.int32),
        "nfp": np.array(nfp, dtype=np.int32),
        "signgs": np.array(-signgs if flip_signgs else signgs, dtype=np.int32),
        "lasym__logical__": np.array(lasym, dtype=np.int32),
        "lrfp__logical__": np.array(lrfp, dtype=np.int32),
        "lfreeb__logical__": np.array(1, dtype=np.int32),
        "ier_flag": np.array(0, dtype=np.int32),
        "Aminor_p": np.array(aminor, dtype=np.float64),
        "Rmajor_p": np.array(r0, dtype=np.float64),
        "volume_p": np.array(2.0 * np.pi**2 * r0 * a0**2, dtype=np.float64),
        "ctor": np.array(ctor, dtype=np.float64),
        "xm": xm.astype(np.float64),
        "xn": xn.astype(np.float64),
        "xm_nyq": xm_nyq.astype(np.float64),
        "xn_nyq": xn_nyq.astype(np.float64),
        "phi": phi,
        "iotaf": iotaf,
        "iotas": iotas,
        "presf": presf,
        "pres": pres,
        "rmnc": rmnc,
        "zmns": zmns,
        "lmns": lmns,
        "gmnc": gmnc,
        "bmnc": bmnc,
        "bsubumnc": bsubumnc,
        "bsubvmnc": bsubvmnc,
        "bsubsmns": bsubsmns,
        "bsupumnc": bsupumnc,
        "bsupvmnc": bsupvmnc,
    }
    if with_lmns_full:
        out["lmns_full"] = lmns_full_arr
    if with_curr:
        out["currumnc"] = currumnc
        out["currvmnc"] = currvmnc
    return out


def _write_netcdf3_wout(path, variables):
    """Write a ``variables`` dict as a valid NetCDF3 classic VMEC ``wout`` file."""
    ns = int(variables["rmnc"].shape[0])
    mn = int(variables["xm"].size)
    mn_nyq = int(variables["xm_nyq"].size)
    with netcdf_file(str(path), "w") as f:
        f.createDimension("radius", ns)
        f.createDimension("mn_mode", mn)
        f.createDimension("mn_mode_nyq", mn_nyq)
        for name, arr in variables.items():
            a = np.asarray(arr)
            if a.ndim == 0:
                v = f.createVariable(name, a.dtype.char, ())
                v[...] = a.item()
            elif a.ndim == 1:
                if a.size == ns and name not in ("xm", "xn", "xm_nyq", "xn_nyq"):
                    dims = ("radius",)
                elif a.size == mn and name in ("xm", "xn"):
                    dims = ("mn_mode",)
                else:
                    dims = ("mn_mode_nyq",)
                v = f.createVariable(name, a.dtype.char, dims)
                v[:] = a
            elif a.ndim == 2:
                dims = (
                    ("radius", "mn_mode")
                    if a.shape[1] == mn
                    else ("radius", "mn_mode_nyq")
                )
                v = f.createVariable(name, a.dtype.char, dims)
                v[:] = a
            else:
                raise ValueError(f"unexpected ndim {a.ndim} for {name}")
    return path


@pytest.mark.parametrize("signgs", [-1, 1], ids=["signgs_neg", "signgs_pos"])
def test_analytic_3d_wout_independent_oracles(tmp_path, signgs):
    """Verify metric, Jacobian derivatives, (B.grad)grad(rho), B, J, a, I_p."""
    wout_path = _write_netcdf3_wout(
        tmp_path / f"wout_analytic_{signgs}.nc",
        _build_analytic_wout_dict(
            ns=65, nfp=5, signgs=signgs, eps_3d=0.012, lam_amp=0.08
        ),
    )
    wout = load_vmec_wout(wout_path, verify_writer_grid=True)
    assert isinstance(wout, VmecWout)
    assert isinstance(wout.writer_check, VmecWriterCheck)
    assert wout.writer_check.verified
    assert wout.writer_check.curru_rel_l2 < 1e-12
    assert wout.writer_check.currv_rel_l2 < 1e-12
    assert wout.writer_check.has_lmns_full
    assert wout.writer_check.lmns_full_edge_max_abs < 1e-5
    assert not wout.is_axisymmetric
    assert wout.signgs == signgs

    basis = Basis(8, 13, 8, radial="zernike", mpol=3, ntor=2)
    free = Basis(8, 13, 8, radial="zernike", mpol=3, ntor=2, free_boundary=True)
    with pytest.raises(ValueError, match="fixed-boundary"):
        from_vmec(wout, free, family=1)
    with pytest.raises(ValueError, match="fixed-boundary"):
        from_vmec(wout, basis, family=1, coarse=free.coarse())
    eq, dm, coarse = from_vmec(
        wout, basis, family=1, coarse=basis.coarse(), direct_current=True
    )
    eq.validate()
    assert eq.J_sup_rho is not None and eq.J_sup_theta is not None
    eq_c, _, _ = coarse
    assert eq_c.J_sup_rho is not None and eq_c.J_sup_theta is not None

    # Default direct_current=False omits standalone J_sup_rho / J_sup_theta
    # (matching from_desc).
    eq_default, _ = from_vmec(wout, basis, family=1)
    assert eq_default.J_sup_rho is None and eq_default.J_sup_theta is None

    # Check det(g_ab) == sqrtg^2 and positive-definiteness of g_ab at every node.
    g_mat = np.stack(
        [
            np.stack([eq.g_rr, eq.g_rv, eq.g_rp], axis=-1),
            np.stack([eq.g_rv, eq.g_vv, eq.g_vp], axis=-1),
            np.stack([eq.g_rp, eq.g_vp, eq.g_pp], axis=-1),
        ],
        axis=-2,
    )
    det_g = np.linalg.det(np.asarray(g_mat))
    sqrtg = np.asarray(eq.sqrtg)
    np.testing.assert_allclose(det_g, sqrtg**2, rtol=1e-12, atol=1e-15)
    assert np.all(np.linalg.eigvalsh(np.asarray(g_mat)) > 0.0)

    # Check g^{rr} == (g_inv)[0, 0] independently from matrix inversion.
    g_inv_00 = np.linalg.inv(np.asarray(g_mat))[:, 0, 0]
    np.testing.assert_allclose(np.asarray(eq.g_sup_rr), g_inv_00, rtol=1e-12)

    # Independent central finite-difference oracle for sqrtg_r, sqrtg_v, sqrtg_p
    # AND Cartesian finite-difference oracle for (B . grad) grad(rho).
    r_s = np.array([0.25, 0.55, 0.85])
    t_s = np.array([0.1, 1.3, 2.7, 4.9])
    p_s = np.array([0.05, 0.31, 0.72])
    eq0, _ = _evaluate_interior(wout, r_s, t_s, p_s, direct_current=True)
    eps = 1e-6
    eq_rp, _ = _evaluate_interior(wout, r_s + eps, t_s, p_s, compute_diagnostics=False)
    eq_rm, _ = _evaluate_interior(wout, r_s - eps, t_s, p_s, compute_diagnostics=False)
    eq_vp, _ = _evaluate_interior(wout, r_s, t_s + eps, p_s, compute_diagnostics=False)
    eq_vm, _ = _evaluate_interior(wout, r_s, t_s - eps, p_s, compute_diagnostics=False)
    eq_pp, _ = _evaluate_interior(wout, r_s, t_s, p_s + eps, compute_diagnostics=False)
    eq_pm, _ = _evaluate_interior(wout, r_s, t_s, p_s - eps, compute_diagnostics=False)

    sg_r_fd = (np.asarray(eq_rp.sqrtg) - np.asarray(eq_rm.sqrtg)) / (2.0 * eps)
    sg_v_fd = (np.asarray(eq_vp.sqrtg) - np.asarray(eq_vm.sqrtg)) / (2.0 * eps)
    sg_p_fd = (np.asarray(eq_pp.sqrtg) - np.asarray(eq_pm.sqrtg)) / (2.0 * eps)
    np.testing.assert_allclose(np.asarray(eq0.sqrtg_r), sg_r_fd, rtol=1e-8, atol=1e-11)
    np.testing.assert_allclose(np.asarray(eq0.sqrtg_v), sg_v_fd, rtol=1e-8, atol=1e-11)
    np.testing.assert_allclose(np.asarray(eq0.sqrtg_p), sg_p_fd, rtol=1e-8, atol=1e-11)

    # Check (B.grad) grad(rho) at rho=1 via Cartesian central differences of grad(rho)
    # Evaluate the analytic fixture directly, independent of the adapter's
    # harmonic packing, radial interpolation and Newton inversion.
    def normal(theta, phi):
        v, p = np.meshgrid(theta, phi, indexing="ij")
        target = signgs * v.ravel()
        p = p.ravel()
        u = target
        lam = wout.lmns_full[-1]
        m, n = wout.xm, wout.xn
        for _ in range(24):
            u = target - np.sin(np.outer(u, m) - np.outer(p, n)) @ lam
        phase = np.outer(u, m) - np.outer(p, n)
        sn, cs = np.sin(phase), np.cos(phase)
        np.testing.assert_allclose(u + sn @ lam, target, rtol=0, atol=2e-14)
        r, z = wout.rmnc[-1], wout.zmns[-1]
        eu = np.column_stack((-sn @ (m * r), np.zeros_like(p), cs @ (m * z)))
        ep = np.column_stack((sn @ (n * r), cs @ r, -cs @ (n * z)))
        return signgs * np.cross(eu, ep) / (1.0 + cs @ (m * lam))[:, None], p

    def _rpz_to_xyz(vec, phi_arr):
        cp, sp_ = np.cos(phi_arr), np.sin(phi_arr)
        return np.column_stack(
            [
                vec[:, 0] * cp - vec[:, 1] * sp_,
                vec[:, 0] * sp_ + vec[:, 1] * cp,
                vec[:, 2],
            ]
        )

    def _xyz_to_rpz(vec, phi_arr):
        cp, sp_ = np.cos(phi_arr), np.sin(phi_arr)
        return np.column_stack(
            [
                vec[:, 0] * cp + vec[:, 1] * sp_,
                -vec[:, 0] * sp_ + vec[:, 1] * cp,
                vec[:, 2],
            ]
        )

    r1 = np.array([0.4, 0.7, 1.0])
    eq_b0, _ = _evaluate_interior(wout, r1, t_s, p_s, compute_diagnostics=False)
    eq_bvp, _ = _evaluate_interior(wout, r1, t_s + eps, p_s, compute_diagnostics=False)
    eq_bvm, _ = _evaluate_interior(wout, r1, t_s - eps, p_s, compute_diagnostics=False)
    eq_bpp, _ = _evaluate_interior(wout, r1, t_s, p_s + eps, compute_diagnostics=False)
    eq_bpm, _ = _evaluate_interior(wout, r1, t_s, p_s - eps, compute_diagnostics=False)

    n_sh = t_s.size * p_s.size

    def grad_rho(theta, phi, data):
        area, p = normal(theta, phi)
        return _rpz_to_xyz(area / np.asarray(data.sqrtg)[-n_sh:, None], p)

    gr_vp = grad_rho(t_s + eps, p_s, eq_bvp)
    gr_vm = grad_rho(t_s - eps, p_s, eq_bvm)
    gr_pp = grad_rho(t_s, p_s + eps, eq_bpp)
    gr_pm = grad_rho(t_s, p_s - eps, eq_bpm)

    dgr_dv_xyz = (gr_vp - gr_vm) / (2.0 * eps)
    dgr_dp_xyz = (gr_pp - gr_pm) / (2.0 * eps)
    Bp_1 = np.asarray(eq_b0.psi_r)[-n_sh:] / np.asarray(eq_b0.sqrtg)[-n_sh:]
    Bv_1 = np.asarray(eq_b0.iota)[-n_sh:] * Bp_1
    bgg_fd_rpz = _xyz_to_rpz(
        Bv_1[:, None] * dgr_dv_xyz + Bp_1[:, None] * dgr_dp_xyz, np.tile(p_s, t_s.size)
    )
    np.testing.assert_allclose(
        np.asarray(eq_b0.B_dot_grad_grad_rho)[-n_sh:], bgg_fd_rpz, rtol=1e-7, atol=1e-9
    )

    # Check diagnostics consistency and save/load round-trip.
    diag = vmec_diagnostics(wout, basis)
    assert isinstance(diag, VmecDiagnostics)
    assert diag.writer_verified and diag.ier_flag == 0
    assert diag.g_geom_vs_gmnc_rel_l2 < 1e-4
    assert diag.b_reconstructed_rel_l2 < 1e-4
    assert diag.j2_interior_rel_l2 < 1e-3
    rho = float(basis.nodes_and_diffmat(wout.nfp, family=0)[0]["rho"][-1])
    assert diag.outer_node_rho == pytest.approx(rho)
    assert rho < 1 and diag.edge_presf_pa == 0
    # The fixture has p = 400 (1 - rho**2)**2 and zero gradient at rho = 1.
    grad_rho = np.sqrt(np.asarray(eq.reshape(eq.g_sup_rr))[-1])
    expected = 1600 * rho * (1 - rho**2) * grad_rho.mean()
    assert diag.force_balance_outer_node_mean_gradp == pytest.approx(expected)
    edge = vmec_diagnostics(wout, free)
    assert edge.outer_node_rho == pytest.approx(1.0)
    assert edge.force_balance_outer_node_mean_gradp == pytest.approx(0.0, abs=1e-9)
    assert diag.max_newton_residual <= 1e-13
    assert diag.min_chart_jacobian > 0.2
    assert diag.ip_integrated_a == pytest.approx(wout.ctor, rel=1e-12)

    # Verify .npz save/reload preserves all fields including J_sup_rho / J_sup_theta.
    saved = eq.save(tmp_path / f"eq_{signgs}.npz")
    reloaded = EquilibriumData.load(saved)
    np.testing.assert_allclose(
        np.asarray(reloaded.sqrtg), np.asarray(eq.sqrtg), rtol=0, atol=0
    )
    np.testing.assert_allclose(
        np.asarray(reloaded.J_sup_rho), np.asarray(eq.J_sup_rho), rtol=0, atol=0
    )
    np.testing.assert_allclose(
        np.asarray(reloaded.J_sup_theta), np.asarray(eq.J_sup_theta), rtol=0, atol=0
    )

    # Fixed-boundary AGNI assembly & eigensolve succeed for both formulations.
    small_basis = Basis(4, 7, 4, radial="zernike", mpol=2, ntor=1)
    eq_s, dm_s = from_vmec(wout, small_basis, family=1, direct_current=True)
    for formulation, gamma_ad in (("rearranged", 5.0 / 3.0), ("direct_bfkk", 0.0)):
        cfg_s = AssemblyConfig(gamma=gamma_ad, formulation=formulation)
        A = np.asarray(assemble_dense(eq_s, dm_s, cfg_s)["A"])
        assert np.all(np.isfinite(A))
        scale_a = max(float(np.max(np.abs(A))), 1.0)
        np.testing.assert_allclose(A, A.conj().T, rtol=0.0, atol=1e-10 * scale_a)
        w_eig = np.linalg.eigvalsh(0.5 * (A + A.conj().T))
        g2_exact = float(-w_eig[0])
        assert np.isfinite(g2_exact)
        if formulation == "direct_bfkk":
            sigma_safe = max(1.5 * abs(g2_exact), 1e-2)
            g2 = float(
                growth_rate(
                    eq_s,
                    dm_s,
                    cfg_s,
                    SolverConfig(eigensolver="eigsh", sigma=sigma_safe),
                )
            )
            assert g2 == pytest.approx(g2_exact, rel=1e-5, abs=1e-7)


def test_malformed_wout_errors(tmp_path, monkeypatch):
    """Reject malformed, non-NetCDF and missing files."""
    base = _build_analytic_wout_dict(ns=21, nfp=5, signgs=-1)
    no_status = dict(base)
    no_status.pop("ier_flag")
    path = _write_netcdf3_wout(tmp_path / "unknown_status.nc", no_status)
    assert load_vmec_wout(path).ier_flag is None

    missing = dict(base)
    missing.pop("presf")
    p_missing = _write_netcdf3_wout(tmp_path / "missing_var.nc", missing)
    with pytest.raises(ValueError, match="missing required variable.*presf"):
        load_vmec_wout(p_missing, verify_writer_grid=False)

    bad_shape = dict(base)
    bad_shape["rmnc"] = np.zeros((base["rmnc"].shape[0], base["xm_nyq"].size))
    p_shape = _write_netcdf3_wout(tmp_path / "bad_shape.nc", bad_shape)
    with pytest.raises(ValueError, match="rmnc must have shape"):
        load_vmec_wout(p_shape, verify_writer_grid=False)

    nonfinite = dict(base)
    iotaf = base["iotaf"].copy()
    iotaf[3] = np.nan
    nonfinite["iotaf"] = iotaf
    p_nonfinite = _write_netcdf3_wout(tmp_path / "nonfinite.nc", nonfinite)
    with pytest.raises(ValueError, match="iotaf contains non-finite"):
        load_vmec_wout(p_nonfinite, verify_writer_grid=False)

    bad_xm = dict(base)
    xm = base["xm"].copy()
    xm[0] = -1
    bad_xm["xm"] = xm
    p_xm = _write_netcdf3_wout(tmp_path / "bad_xm.nc", bad_xm)
    with pytest.raises(ValueError, match="non-negative"):
        load_vmec_wout(p_xm, verify_writer_grid=False)

    bad_xn = dict(base)
    xn = base["xn"].copy()
    xn[1] += 1
    bad_xn["xn"] = xn
    p_xn = _write_netcdf3_wout(tmp_path / "bad_xn.nc", bad_xn)
    with pytest.raises(ValueError, match="multiples of nfp"):
        load_vmec_wout(p_xn, verify_writer_grid=False)

    with pytest.raises(FileNotFoundError, match="not found"):
        load_vmec_wout(tmp_path / "missing.nc")
    garbage = tmp_path / "garbage.nc"
    garbage.write_bytes(b"not a netcdf file")
    with pytest.raises(ValueError, match="not a recognized"):
        load_vmec_wout(garbage)

    p_h5 = tmp_path / "wout_no_reader.h5"
    p_h5.write_bytes(b"\x89HDF\r\n\x1a\n")
    monkeypatch.setitem(sys.modules, "netCDF4", None)
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError, match="requires netCDF4 or h5py"):
        load_vmec_wout(p_h5)


def test_h5py_reader_when_netcdf4_absent(tmp_path, monkeypatch):
    """Optional h5py reader loads HDF5 wout data when netCDF4 is unavailable."""
    if _h5py is None:
        pytest.skip("h5py not installed")
    raw = _build_analytic_wout_dict(ns=21, nfp=5, signgs=-1)
    p_h5 = tmp_path / "wout_h5.h5"
    with _h5py.File(str(p_h5), "w") as f:
        for name, arr in raw.items():
            f.create_dataset(name, data=np.asarray(arr))
    reference = load_vmec_wout(_write_netcdf3_wout(tmp_path / "reference.nc", raw))
    monkeypatch.setitem(sys.modules, "netCDF4", None)
    wout = load_vmec_wout(p_h5)
    np.testing.assert_allclose(wout.rmnc, reference.rmnc, rtol=0, atol=0)
    assert wout.writer_check.verified
    assert wout.a_area == pytest.approx(reference.a_area, rel=1e-14)


def test_inv_sqrt_radial_near_axis_scaling_per_m():
    """inv_sqrt applies 1/rho to m=1, O(1) to m in (0,2), vanishes for m>=3."""
    ns = 101
    rho_full = np.sqrt(np.linspace(0.0, 1.0, ns))
    modes_m = np.array([0, 1, 2, 3, 4, 5, 6], dtype=np.int64)

    arr = np.zeros((ns, modes_m.size), dtype=np.float64)
    r_pos = rho_full[1:]
    # Exact polar near-axis behaviors for radial-derivative fields (B_s, curru):
    # m=0: O(1) even; m=1: O(1/rho) odd; m=2: O(1) even;
    # m>=3: O(rho^{m-2}) with (-1)^m parity.
    arr[1:, 0] = 1.7 - 0.4 * r_pos**2
    arr[1:, 1] = 0.8 / r_pos + 0.3 * r_pos
    arr[1:, 2] = -0.6 + 0.5 * r_pos**2
    arr[1:, 3] = 1.2 * r_pos - 0.3 * r_pos**3
    arr[1:, 4] = 0.9 * r_pos**2 - 0.2 * r_pos**4
    arr[1:, 5] = -0.7 * r_pos**3
    arr[1:, 6] = 0.4 * r_pos**4
    # Poison j=0 with VMEC++-style linear-in-s extrapolation
    # (2*arr[1] - arr[2]) to confirm
    # it never leaks into m=0,1,2 or prevents m>=3 from vanishing at rho=0.
    arr[0, :] = 2.0 * arr[1, :] - arr[2, :]

    r_eval = np.array([1e-4, 3e-3, 2e-2, 0.05, 0.25, 0.8], dtype=np.float64)
    val, d1, d2 = _eval_mirrored_radial(
        arr, modes_m, rho_full, "full", "inv_sqrt", r_eval
    )

    # Exact cubic-spline polynomial reproduction for m=0, 1, 2, 3:
    np.testing.assert_allclose(val[:, 0], 1.7 - 0.4 * r_eval**2, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(d1[:, 0], -0.8 * r_eval, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(
        d2[:, 0], np.full_like(r_eval, -0.8), rtol=1e-9, atol=1e-10
    )

    np.testing.assert_allclose(val[:, 1], 0.8 / r_eval + 0.3 * r_eval, rtol=1e-11)
    np.testing.assert_allclose(d1[:, 1], -0.8 / (r_eval**2) + 0.3, rtol=1e-10)
    np.testing.assert_allclose(d2[:, 1], 1.6 / (r_eval**3), rtol=1e-9)

    np.testing.assert_allclose(
        val[:, 2], -0.6 + 0.5 * r_eval**2, rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(d1[:, 2], 1.0 * r_eval, rtol=1e-10, atol=1e-11)

    np.testing.assert_allclose(
        val[:, 3], 1.2 * r_eval - 0.3 * r_eval**3, rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(d1[:, 3], 1.2 - 0.9 * r_eval**2, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(d2[:, 3], -1.8 * r_eval, rtol=1e-9, atol=1e-10)

    # m=4, 5, 6 must vanish smoothly as rho -> 0
    # (no 1/rho blowup and no O(1) axis offset).
    # Degree-4 terms on rho_full[1]=0.1 have O(rho_1^4) ~ 1e-6
    # cubic-spline truncation error;
    # degree-3 odd m=5 (-0.7 * r^3) is reproduced exactly by the mirrored cubic spline.
    np.testing.assert_allclose(
        val[:, 4], 0.9 * r_eval**2 - 0.2 * r_eval**4, rtol=3e-3, atol=1e-10
    )
    np.testing.assert_allclose(val[:, 5], -0.7 * r_eval**3, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(val[:, 6], 0.4 * r_eval**4, rtol=1e-3, atol=5e-6)
    for col in (3, 4, 5):
        assert abs(val[0, col]) < abs(val[1, col]) < abs(val[2, col]) < abs(val[3, col])
        assert abs(val[0, col]) < 5e-3 * abs(val[3, col])
    assert abs(val[0, 6]) < 1e-8 < abs(val[4, 6])

    with pytest.raises(ValueError, match="non-negative"):
        _eval_mirrored_radial(
            arr, np.array([-1, 0, 1, 2, 3, 4, 5]), rho_full, "full", "inv_sqrt", r_eval
        )


def test_half_grid_regular_axis_zero_knot_and_bsubu_m0():
    """Half-grid regular spline inserts (rho=0, y=0) for m>=1 or m=0 if zero_axis_m0."""
    ns = 101
    h = 1.0 / (ns - 1)
    rho_half = np.sqrt((np.arange(1, ns, dtype=np.float64) - 0.5) * h)
    modes_m = np.array([0, 1, 2, 3, 4], dtype=np.int64)

    arr = np.zeros((ns, modes_m.size), dtype=np.float64)
    arr[1:, 0] = 2.5 - 0.6 * rho_half**2
    arr[1:, 1] = 1.3 * rho_half - 0.4 * rho_half**3
    arr[1:, 2] = 0.7 * rho_half**2
    arr[1:, 3] = -0.5 * rho_half**3
    arr[1:, 4] = 0.8 * rho_half**4

    r_eval = np.array([0.0, 1e-4, 3e-3, 2e-2, 0.25, 0.8], dtype=np.float64)
    val, d1, d2 = _eval_mirrored_radial(
        arr, modes_m, rho_half, "half", "regular", r_eval
    )

    # m=0 preserves nonzero physical axis value when zero_axis_m0=False.
    np.testing.assert_allclose(val[:, 0], 2.5 - 0.6 * r_eval**2, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(d1[:, 0], -1.2 * r_eval, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(
        d2[:, 0], np.full_like(r_eval, -1.2), rtol=1e-9, atol=1e-10
    )

    # m=1, 2, 3 vanish identically at rho=0 and reproduce low-degree polar polynomials.
    assert np.all(val[0, 1:] == 0.0)
    np.testing.assert_allclose(
        val[:, 1], 1.3 * r_eval - 0.4 * r_eval**3, rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(val[:, 2], 0.7 * r_eval**2, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(d1[:, 2], 1.4 * r_eval, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(val[:, 3], -0.5 * r_eval**3, rtol=1e-11, atol=1e-12)
    # m=4 vanishes at rho=0 with zero slope (no nonzero O(1) axis offset).
    assert val[0, 4] == 0.0
    assert abs(d1[0, 4]) < 1e-14
    assert abs(val[1, 4]) < 1e-8 < abs(val[4, 4])

    # zero_axis_m0=True (B_u): m=0 vanishes identically at rho=0 as O(rho^2).
    arr_bu = arr.copy()
    arr_bu[1:, 0] = 0.9 * rho_half**2
    val_bu, d1_bu, d2_bu = _eval_mirrored_radial(
        arr_bu, modes_m, rho_half, "half", "regular", r_eval, zero_axis_m0=True
    )
    assert np.all(val_bu[0, :] == 0.0)
    np.testing.assert_allclose(val_bu[:, 0], 0.9 * r_eval**2, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(d1_bu[:, 0], 1.8 * r_eval, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(
        d2_bu[:, 0], np.full_like(r_eval, 1.8), rtol=1e-9, atol=1e-10
    )

    # zero_axis_m0=True on inv_sqrt must fail loudly.
    rho_full = np.sqrt(np.linspace(0.0, 1.0, ns))
    with pytest.raises(ValueError, match="zero_axis_m0"):
        _eval_mirrored_radial(
            arr_bu, modes_m, rho_full, "full", "inv_sqrt", r_eval[1:], zero_axis_m0=True
        )


def test_axisymmetric_wout_flag_and_3d_detection(tmp_path):
    """VmecWout.is_axisymmetric distinguishes strictly axisymmetric vs 3D wouts."""
    p_ax = _write_netcdf3_wout(
        tmp_path / "wout_ax.nc",
        _build_analytic_wout_dict(ns=33, nfp=1, signgs=-1, eps_3d=0.0, lam_amp=0.05),
    )
    p_3d = _write_netcdf3_wout(
        tmp_path / "wout_3d.nc",
        _build_analytic_wout_dict(ns=33, nfp=5, signgs=-1, eps_3d=1e-4, lam_amp=0.05),
    )
    assert load_vmec_wout(p_ax).is_axisymmetric is True
    assert load_vmec_wout(p_3d).is_axisymmetric is False


# Deliberate-input validation checks.


def test_mutation_half_grid_bsubsmns_fails_loudly(tmp_path):
    """Deliberate half-grid average shift of bsubsmns triggers loud ValueError."""
    p_bad = _write_netcdf3_wout(
        tmp_path / "wout_shifted_bs.nc",
        _build_analytic_wout_dict(ns=49, nfp=5, signgs=-1, shift_bsubsmns_half=True),
    )
    with pytest.raises(ValueError, match="writer-grid self-check failed"):
        load_vmec_wout(p_bad, verify_writer_grid=True)


def test_mutation_flipped_signgs_fails_loudly(tmp_path):
    """Flipping signgs contradicts gmnc and fails loudly."""
    p_bad = _write_netcdf3_wout(
        tmp_path / "wout_flipped_signgs.nc",
        _build_analytic_wout_dict(ns=33, nfp=5, signgs=-1, flip_signgs=True),
    )
    with pytest.raises(ValueError, match="signgs=.*contradicts gmnc"):
        load_vmec_wout(p_bad, verify_writer_grid=True)


def test_mutation_wrong_minor_radius_ignored_and_eigenvalue_sensitive(tmp_path):
    """Adapter uses area-based a, and 3.76% wrong a moves B_N and gamma^2."""
    p_corr = _write_netcdf3_wout(
        tmp_path / "wout_bad_aminor.nc",
        _build_analytic_wout_dict(
            ns=49, nfp=1, signgs=-1, r0=1.0, a0=0.14, eps_3d=0.0, bad_aminor_p=0.999
        ),
    )
    wout = load_vmec_wout(p_corr)
    assert wout.aminor_p == pytest.approx(0.999)
    # Exact area for R = R0 + a0 cos u + 0.008 cos 2u, Z = a0 sin u + 0.006 sin 2u:
    # A = pi * (a0^2 + 2 * 0.008 * 0.006) => a = sqrt(a0^2 + 9.6e-5).
    a_exact = float(np.sqrt(0.14**2 + 2.0 * 0.008 * 0.006))
    assert wout.a_area == pytest.approx(a_exact, rel=1e-7)

    basis = Basis(6, 16, 1, radial="zernike", mpol=3, penalty=1.0)
    eq, dm = from_vmec(wout, basis)
    assert float(eq.a) == pytest.approx(a_exact, rel=1e-7)
    cfg = AssemblyConfig(axisym=True, n_mode_axisym=1)
    sol = SolverConfig(eigensolver="dense")
    g_good = float(growth_rate(eq, dm, cfg, sol))
    g_bad_a = float(growth_rate(eq.replace(a=float(eq.a) * 1.0376), dm, cfg, sol))
    assert abs(g_bad_a - g_good) / max(abs(g_good), 1e-12) > 1e-3


def test_mutation_missing_2rho_factor_breaks_jacobian_and_pressure_gradient(tmp_path):
    """Dropping the 2*rho chain-rule factor violates det(g) and p_r = 2*rho*dp/ds."""
    p_ok = _write_netcdf3_wout(
        tmp_path / "wout_2rho.nc",
        _build_analytic_wout_dict(ns=49, nfp=5, signgs=-1, p0=500.0),
    )
    wout = load_vmec_wout(p_ok)
    basis = Basis(8, 12, 6, radial="zernike", mpol=2, ntor=1)
    eq, _ = from_vmec(wout, basis)
    rho = np.asarray(basis.nodes_and_diffmat(wout.nfp)[0]["rho"])
    # For p(s) = p0*(1-s)^2, dp/ds = -2 p0 (1-s) and
    # p_r = 2 rho dp/ds = -4 p0 rho (1 - rho^2).
    p_r_cube = np.asarray(eq.reshape(eq.p_r))
    exact_pr = -4.0 * 500.0 * rho * (1.0 - rho**2)
    wrong_pr_no_2rho = -2.0 * 500.0 * (1.0 - rho**2)
    np.testing.assert_allclose(p_r_cube[:, 0, 0], exact_pr, rtol=1e-7)
    # Missing 2*rho gives >50% error across the radial profile.
    rel_missing = np.linalg.norm(wrong_pr_no_2rho - exact_pr) / np.linalg.norm(exact_pr)
    assert rel_missing > 0.5


def test_mutation_chart_fold_fails_loudly(tmp_path):
    """A folded lambda chart (1 + d(lambda)/du <= 0) is rejected loudly."""
    p_fold = _write_netcdf3_wout(
        tmp_path / "wout_fold.nc",
        _build_analytic_wout_dict(ns=33, nfp=5, signgs=-1, lam_amp=1.35),
    )
    wout = load_vmec_wout(p_fold)
    basis = Basis(6, 12, 6, radial="zernike", mpol=2, ntor=1)
    with pytest.raises(ValueError, match="chart"):
        from_vmec(wout, basis)


@pytest.mark.parametrize(
    "mut_kw, match",
    [
        ({"lasym": 1}, "lasym=1"),
        ({"lrfp": 1}, "lrfp=1"),
        ({"with_curr": False}, "currumnc and currvmnc are required"),
        ({"nonlinear_phi": True}, "not linear in s"),
        ({"zero_phi": True}, "finite and nonzero"),
    ],
)
def test_validation_rejects_unsupported_wouts(tmp_path, mut_kw, match):
    """Unsupported symmetry, coordinate, current, or flux maps raise ValueError."""
    p_bad = _write_netcdf3_wout(
        tmp_path / f"wout_bad_{next(iter(mut_kw))}.nc",
        _build_analytic_wout_dict(ns=25, nfp=5, signgs=-1, **mut_kw),
    )
    with pytest.raises(ValueError, match=match):
        load_vmec_wout(p_bad, verify_writer_grid=True)


def test_validation_rejects_invalid_scalars_nan_and_density_flag(tmp_path):
    """Invalid scalars (ns, nfp, signgs, NaN) and density=True fail loudly."""
    base = _build_analytic_wout_dict(ns=17, nfp=3, signgs=-1)

    for field, bad_val, exc in [
        ("ns", np.array(4, dtype=np.int32), ValueError),
        ("nfp", np.array(0, dtype=np.int32), ValueError),
        ("signgs", np.array(0, dtype=np.int32), ValueError),
    ]:
        bad = dict(base)
        bad[field] = bad_val
        p_b = _write_netcdf3_wout(tmp_path / f"bad_{field}.nc", bad)
        with pytest.raises(exc, match=field):
            load_vmec_wout(p_b, verify_writer_grid=False)

    bad_nan = dict(base)
    rm_bad = base["rmnc"].copy()
    rm_bad[5, 0] = np.nan
    bad_nan["rmnc"] = rm_bad
    p_nan = _write_netcdf3_wout(tmp_path / "bad_nan.nc", bad_nan)
    with pytest.raises(ValueError, match="rmnc.*non-finite"):
        load_vmec_wout(p_nan, verify_writer_grid=False)

    p_ok = _write_netcdf3_wout(tmp_path / "ok.nc", base)
    basis = Basis(6, 9, 6, radial="zernike", mpol=2, ntor=1)
    with pytest.raises(ValueError, match="mass-density"):
        from_vmec(p_ok, basis, density=True)


def test_netcdf4_hdf5_reader_matches_netcdf3(tmp_path):
    """With netCDF4 installed, NetCDF4/HDF5 wouts match NetCDF3 loading."""
    if _netcdf4 is None:
        pytest.skip("netCDF4 not installed")
    raw = _build_analytic_wout_dict(ns=25, nfp=5, signgs=-1)
    p3 = _write_netcdf3_wout(tmp_path / "wout_nc3.nc", raw)
    p4 = tmp_path / "wout_nc4.nc"
    ns, mn, mn_nyq = (
        int(raw["rmnc"].shape[0]),
        int(raw["xm"].size),
        int(raw["xm_nyq"].size),
    )
    with _netcdf4.Dataset(str(p4), "w", format="NETCDF4") as f:
        f.createDimension("radius", ns)
        f.createDimension("mn_mode", mn)
        f.createDimension("mn_mode_nyq", mn_nyq)
        for name, arr in raw.items():
            a = np.asarray(arr)
            if a.ndim == 0:
                v = f.createVariable(name, a.dtype, ())
                v[...] = a
            elif a.ndim == 1:
                if a.size == ns and name not in ("xm", "xn", "xm_nyq", "xn_nyq"):
                    dims = ("radius",)
                elif a.size == mn and name in ("xm", "xn"):
                    dims = ("mn_mode",)
                else:
                    dims = ("mn_mode_nyq",)
                v = f.createVariable(name, a.dtype, dims)
                v[:] = a
            else:
                dims = (
                    ("radius", "mn_mode")
                    if a.shape[1] == mn
                    else ("radius", "mn_mode_nyq")
                )
                v = f.createVariable(name, a.dtype, dims)
                v[:] = a
    w3 = load_vmec_wout(p3)
    w4 = load_vmec_wout(p4)
    assert w3.a_area == pytest.approx(w4.a_area, rel=1e-14)
    np.testing.assert_allclose(w3.rmnc, w4.rmnc, rtol=0, atol=0)
    assert w4.writer_check.verified


def test_3d_one_plane_collapse_rejected_in_fixed_coarse_and_diagnostics(tmp_path):
    """3D wouts reject n_zeta==1 in from_vmec and diagnostics."""
    p_3d = _write_netcdf3_wout(
        tmp_path / "wout_3d_guard.nc",
        _build_analytic_wout_dict(ns=25, nfp=5, signgs=-1, eps_3d=0.012),
    )
    p_ax = _write_netcdf3_wout(
        tmp_path / "wout_ax_guard.nc",
        _build_analytic_wout_dict(ns=25, nfp=5, signgs=-1, eps_3d=0.0),
    )
    w_3d = load_vmec_wout(p_3d, verify_writer_grid=True)
    w_ax = load_vmec_wout(p_ax, verify_writer_grid=True)
    assert not w_3d.is_axisymmetric and w_ax.is_axisymmetric

    b_1p = Basis(6, 11, 1, radial="zernike", mpol=4)
    b_3d = Basis(6, 11, 6, radial="zernike", mpol=4, ntor=2)
    b_coarse_1p = Basis(6, 9, 1, radial="zernike", mpol=4)

    with pytest.raises(ValueError, match="basis.n_zeta == 1.*nonzero 3D"):
        from_vmec(w_3d, b_1p, family=0)
    with pytest.raises(ValueError, match="basis.n_zeta == 1.*nonzero 3D"):
        vmec_diagnostics(w_3d, b_1p)
    with pytest.raises(ValueError, match="coarse.n_zeta == 1.*nonzero 3D"):
        from_vmec(w_3d, b_3d, family=0, coarse=b_coarse_1p)

    # Strictly axisymmetric equilibrium still works on n_zeta == 1
    # (fine, coarse, diagnostics).
    eq_ax, _, coarse_ax = from_vmec(w_ax, b_1p, family=0, coarse=b_coarse_1p)
    assert eq_ax.n_zeta == 1 and coarse_ax[0].n_zeta == 1
    assert vmec_diagnostics(w_ax, b_1p).is_axisymmetric is True


def test_preloaded_wout_stricter_tol_and_mode_index_validation(tmp_path):
    """Stricter writer_grid_tol re-verifies preloaded wouts; bad modes rejected."""
    # (1) Preloaded VmecWout verified at loose tolerance must be re-checked
    # at stricter tolerance.
    p_shift = _write_netcdf3_wout(
        tmp_path / "wout_shift.nc",
        _build_analytic_wout_dict(ns=25, nfp=5, signgs=-1, shift_bsubsmns_half=True),
    )
    w_loose = load_vmec_wout(p_shift, verify_writer_grid=True, writer_grid_tol=1.0)
    assert (
        w_loose.writer_check.verified is True and w_loose.writer_check.tolerance == 1.0
    )
    with pytest.raises(ValueError, match="writer-grid self-check failed"):
        load_vmec_wout(w_loose, verify_writer_grid=True, writer_grid_tol=1e-8)

    p_clean = _write_netcdf3_wout(
        tmp_path / "wout_clean.nc",
        _build_analytic_wout_dict(ns=25, nfp=5, signgs=-1),
    )
    w_clean_loose = load_vmec_wout(
        p_clean, verify_writer_grid=True, writer_grid_tol=1.0
    )
    w_clean_strict = load_vmec_wout(
        w_clean_loose, verify_writer_grid=True, writer_grid_tol=1e-10
    )
    assert w_clean_strict.writer_check.verified is True
    assert w_clean_strict.writer_check.tolerance == pytest.approx(1e-10)

    for bad_tol, exc in (
        (-1e-8, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (True, TypeError),
    ):
        with pytest.raises(exc):
            load_vmec_wout(
                w_clean_strict, verify_writer_grid=True, writer_grid_tol=bad_tol
            )

    # (2) Non-integer, non-finite, out-of-range, and duplicate mode indices fail.
    base = _build_analytic_wout_dict(ns=21, nfp=5, signgs=-1)
    for key, idx, bad_val, match in [
        ("xm", 2, 1.4, "exact integer"),
        ("xn", 1, 5.25, "exact integer"),
        ("xm_nyq", 1, np.nan, "non-finite"),
        ("xn_nyq", 1, np.inf, "non-finite"),
        ("xm", 1, 1e20, "exact integer range"),
    ]:
        mut = dict(base)
        arr = base[key].copy()
        arr[idx] = bad_val
        mut[key] = arr
        p_m = _write_netcdf3_wout(tmp_path / f"bad_{key}_{idx}.nc", mut)
        with pytest.raises(ValueError, match=match):
            load_vmec_wout(p_m, verify_writer_grid=False)

    # Duplicate (m, n) pair in (xm, xn) and in (xm_nyq, xn_nyq)
    for k_m, k_n in (("xm", "xn"), ("xm_nyq", "xn_nyq")):
        mut = dict(base)
        xm_d = base[k_m].copy()
        xn_d = base[k_n].copy()
        xm_d[1] = xm_d[0]
        xn_d[1] = xn_d[0]
        mut[k_m] = xm_d
        mut[k_n] = xn_d
        p_d = _write_netcdf3_wout(tmp_path / f"dup_{k_m}.nc", mut)
        with pytest.raises(ValueError, match="duplicate"):
            load_vmec_wout(p_d, verify_writer_grid=False)

    # Direct _pack_toroidal_coeffs guards
    c2 = np.array([[1.0, 2.0]])
    with pytest.raises(ValueError, match="duplicate"):
        _pack_toroidal_coeffs(
            c2, np.array([1, 1]), np.array([0, 0]), "cos", np.array([0.0])
        )
    with pytest.raises(ValueError, match="exact integer"):
        _pack_toroidal_coeffs(
            c2, np.array([0.0, 1.5]), np.array([0.0, 0.0]), "cos", np.array([0.0])
        )
    with pytest.raises(ValueError, match="non-finite"):
        _pack_toroidal_coeffs(
            c2, np.array([0.0, np.nan]), np.array([0.0, 0.0]), "cos", np.array([0.0])
        )
    with pytest.raises(TypeError, match="bool"):
        _pack_toroidal_coeffs(
            c2, np.array([False, True]), np.array([0, 0]), "cos", np.array([0.0])
        )


def test_missing_currents_require_explicit_opt_out(tmp_path):
    """Reconstruct from B only by request, and preserve the unverified status."""
    raw = _build_analytic_wout_dict(ns=33, with_curr=False, with_lmns_full=False)
    for name in ("ctor", "iotas", "pres", "lfreeb__logical__"):
        raw.pop(name)
    raw["nfp"] = np.float64(5)
    path = _write_netcdf3_wout(tmp_path / "partial.nc", raw)
    w = load_vmec_wout(path, verify_writer_grid=False)
    assert w.ctor is None and w.iotas is None and w.pres is None
    assert not w.writer_check.to_dict()["verified"]
    basis = Basis(6, 11, 5, mpol=4)
    with pytest.raises(ValueError, match="currumnc and currvmnc"):
        from_vmec(w, basis)
    eq, _ = from_vmec(w, basis, direct_current=True, verify_writer_grid=False)
    assert np.isfinite(eq.J_sup_theta).all()
    diagnostics = vmec_diagnostics(w, basis, verify_writer_grid=False).to_dict()
    assert not diagnostics["writer_verified"]
    assert diagnostics["j2_rel_l2"] == 0
    assert np.isfinite(diagnostics["ip_integrated_a"])


@pytest.mark.parametrize("negative", [-1e-5, -5.0])
def test_writer_warnings_preserve_pressure(tmp_path, caplog, negative):
    """Log non-convergence and negative pressure without modifying the data."""
    raw = _build_analytic_wout_dict(ns=17)
    raw["ier_flag"] = np.int32(3)
    raw["presf"][-1] = negative
    path = _write_netcdf3_wout(tmp_path / "pressure.nc", raw)
    with caplog.at_level("INFO"):
        w = load_vmec_wout(path)
    assert w.ier_flag == 3 and w.presf[-1] == negative
    assert "ier_flag=3" in caplog.text and "negative presf" in caplog.text


@pytest.mark.parametrize(
    "name, value",
    [("lasym", 0.5), ("nfp", 4.5), ("xm", 1e6), ("xn", 1e6), ("xn_nyq", -1e6)],
)
def test_invalid_writer_metadata(tmp_path, name, value, monkeypatch):
    """Do not truncate a fractional flag or expand an impossible Fourier grid."""
    monkeypatch.setattr(
        _vmec_adapter,
        "_compute_area_minor_radius",
        lambda *args: pytest.fail("invalid modes reached quadrature"),
    )
    raw = _build_analytic_wout_dict(ns=17)
    if name in ("xm", "xn", "xn_nyq"):
        raw[name][-1] = value
    elif name == "lasym":
        raw["lasym__logical__"] = np.float64(value)
    else:
        raw[name] = np.float64(value)
    path = _write_netcdf3_wout(tmp_path / "invalid.nc", raw)
    with pytest.raises(ValueError, match="logical scalar|integer|mode table"):
        load_vmec_wout(path)


@pytest.mark.parametrize("name", ["xn", "xn_nyq"])
def test_extreme_toroidal_mode_index(monkeypatch, name):
    """Both int64 endpoints fail before any mode-sized allocation."""
    raw = _build_analytic_wout_dict(ns=9, nfp=1)
    raw[name] = raw[name].astype(np.int64)
    monkeypatch.setattr(_vmec_adapter, "_read_raw_wout", lambda path: raw)
    for value in (np.iinfo(np.int64).min, np.iinfo(np.int64).max):
        raw[name][-1] = value
        with pytest.raises(ValueError, match="Toroidal mode index"):
            load_vmec_wout("unused.nc")


@pytest.mark.parametrize("key", ["currumnc", "currvmnc"])
def test_writer_check_enforces_current_endpoints(tmp_path, key):
    """Both ends affect interpolation even when the interior curl is correct."""
    for row, m in ((-1, 0), (0, 1), (0, 2)):
        raw = _build_analytic_wout_dict(ns=17)
        mode = np.flatnonzero((raw["xm_nyq"] == m) & (raw["xn_nyq"] == 0))[0]
        raw[key][row, mode] += 1e5
        path = _write_netcdf3_wout(tmp_path / "endpoint.nc", raw)
        with pytest.raises(ValueError, match="writer-grid self-check failed"):
            load_vmec_wout(path)
        wout = load_vmec_wout(path, verify_writer_grid=False)
        assert not wout.writer_check.verified
        error = getattr(wout.writer_check, key[:-3] + "_max_abs")
        assert error == pytest.approx(1e5)


@pytest.mark.parametrize("signgs", [-1, 1])
def test_hidden_surface_fold_and_nearby_positive_chart(tmp_path, signgs):
    """At the last node the derivative is k * (cos(u) - 0.1)**2 + minimum."""
    basis = Basis(6, 11, 1, mpol=4)
    a = float(basis.nodes_and_diffmat(1)[0]["rho"][-1])
    for minimum in (-0.002, 0.002):
        raw = _build_analytic_wout_dict(ns=17, nfp=1, signgs=signgs, eps_3d=0.0)
        k = (1 - minimum) / 0.51
        # Modes 2 and 4 are the (1, 0) and (2, 0) sine harmonics.
        for coeff, s in (
            (raw["lmns"][1:], (np.arange(1, 17) - 0.5) / 16),
            (raw["lmns_full"], np.arange(17) / 16),
        ):
            coeff[:] = 0
            coeff[:, 2] = -0.2 * k * np.sqrt(s) / a
            coeff[:, 4] = 0.25 * k * s / a**2
        path = _write_netcdf3_wout(tmp_path / "chart.nc", raw)
        if minimum < 0:
            with pytest.raises(ValueError, match="chart"):
                from_vmec(path, basis)
        else:
            assert vmec_diagnostics(path, basis).min_chart_jacobian > 0


def test_3d_current_on_circular_surfaces(tmp_path):
    """A curl-consistent 3D field can have axisymmetric R, Z and lambda."""
    raw = _build_analytic_wout_dict(ns=17, nfp=1, eps_3d=0.0)
    raw["ntor"] = np.int32(1)
    i = np.flatnonzero((raw["xm_nyq"] == 0) & (raw["xn_nyq"] == 1))[0]
    raw["bsubumnc"][1:, i] += 0.01 * (np.arange(1, 17) - 0.5) / 16
    raw["currvmnc"][:, i] += 0.01 / _VMEC_MU_0
    wout = load_vmec_wout(_write_netcdf3_wout(tmp_path / "flux3d.nc", raw))
    fine = Basis(6, 11, 5, mpol=4, ntor=1)
    one = fine.coarse(n_zeta=1)
    eq, _ = from_vmec(wout, fine, direct_current=True)
    assert np.ptp(eq.reshape(eq.J_sup_zeta), axis=-1).max() > 0
    with pytest.raises(ValueError, match="basis.n_zeta == 1"):
        from_vmec(wout, one)
    with pytest.raises(ValueError, match="coarse.n_zeta == 1"):
        from_vmec(wout, fine, coarse=one)
    with pytest.raises(ValueError, match="nonzero 3D"):
        vmec_diagnostics(wout, one)


def test_coarse_basis_must_match_non_angular_settings(tmp_path):
    """The coarse operator and equilibrium must share the same radial nodes."""
    raw = _build_analytic_wout_dict(ns=17)
    path = _write_netcdf3_wout(tmp_path / "coarse.nc", raw)
    fine = Basis(6, 11, 5, mpol=3, ntor=1)
    coarse = fine.coarse(9, 3)
    with pytest.raises(ValueError, match="coarse"):
        from_vmec(path, fine, coarse=dataclasses.replace(coarse, radial="lobatto"))
    _, _, (eq, _, _) = from_vmec(path, fine, coarse=coarse)
    assert eq.resolution == (6, 9, 3)


def test_preloaded_copy_rechecks_live_arrays(tmp_path):
    """A copied check cannot vouch for different arrays."""
    raw = _build_analytic_wout_dict(ns=17)
    wout = load_vmec_wout(_write_netcdf3_wout(tmp_path / "copy.nc", raw))
    stale = dataclasses.replace(wout, currvmnc=2 * wout.currvmnc)
    basis = Basis(6, 9, 5, mpol=3, ntor=1)
    with pytest.raises(ValueError, match="writer-grid self-check failed"):
        from_vmec(stale, basis)
    diag = vmec_diagnostics(stale, basis, verify_writer_grid=False)
    assert not diag.writer_verified
    assert diag.writer_currv_rel_l2 == pytest.approx(0.5)
    with pytest.raises(ValueError, match="currvmnc must have shape"):
        load_vmec_wout(dataclasses.replace(wout, currvmnc=wout.currvmnc[:, :1]))
    assert load_vmec_wout(wout).writer_check.verified


def test_axisymmetric_curl_roundoff_and_zero_edge(tmp_path):
    """Differentiation amplifies tiny Fourier residuals in a weak current."""
    ns = 101
    raw = _build_analytic_wout_dict(ns=ns, nfp=1, eps_3d=0.0)
    nz = np.flatnonzero((raw["xm_nyq"] == 0) & (raw["xn_nyq"] == 1))[0]
    for key in ("bsubsmns", "bsubumnc", "bsubvmnc", "currumnc", "currvmnc"):
        raw[key][:] = 0
    b = raw["bsubvmnc"][1:]
    b[:, 0] = 1 + 0.01 * (np.arange(ns - 1) + 0.5) / (ns - 1)
    b[:, nz] = 0.01 * np.finfo(float).eps * (-1.0) ** np.arange(ns - 1)
    j = raw["currumnc"]
    j[1:-1] = -np.diff(b, axis=0) * (ns - 1) / _VMEC_MU_0
    j[0] = 2 * j[1] - j[2]
    j[-1] = 2 * j[-2] - j[-3]
    path = _write_netcdf3_wout(tmp_path / "roundoff.nc", raw)
    w = load_vmec_wout(path)
    assert w.is_axisymmetric
    one = Basis(6, 11, 1, mpol=4)
    from_vmec(w, one, direct_current=True)
    partial = dataclasses.replace(w, currvmnc=None)
    assert not vmec_diagnostics(partial, one, verify_writer_grid=False).writer_verified
    from_vmec(partial, one, direct_current=True, verify_writer_grid=False)

    # A small residual in one Fourier mode cannot explain another mode.
    other = np.flatnonzero((raw["xm_nyq"] == 0) & (raw["xn_nyq"] == 2))[0]
    spurious = j.copy()
    spurious[:, nz] = 0
    spurious[:, other] = 1e-10 * np.max(np.abs(j))
    noisy = w.bsubvmnc.copy()
    noisy[1:, nz] = 1e-14
    mixed = dataclasses.replace(w, bsubvmnc=noisy, currumnc=spurious)
    with pytest.raises(ValueError, match="nonzero 3D"):
        from_vmec(mixed, one, direct_current=True)
    with pytest.raises(ValueError, match="nonzero 3D"):
        from_vmec(
            dataclasses.replace(mixed, currvmnc=None), one, verify_writer_grid=False
        )

    # Dropping a weak component's entire edge row must still fail.
    raw["bsubumnc"][1:, 0] = 0.008 * _VMEC_MU_0 * (np.arange(ns - 1) + 0.5) / (ns - 1)
    for value in (0.008, 0.0):
        raw["currvmnc"][:-1, 0] = value
        with pytest.raises(ValueError, match="writer-grid self-check"):
            load_vmec_wout(_write_netcdf3_wout(tmp_path / "zero.nc", raw))


def test_zero_current_cancellation(tmp_path):
    """Exact dyadic data can leave a residual when divided by rounded 1/49."""
    raw = _build_analytic_wout_dict(ns=50, nfp=1, eps_3d=0.0)
    for key in ("bsubsmns", "bsubumnc", "bsubvmnc", "currumnc", "currvmnc"):
        raw[key][:] = 0
    i = np.flatnonzero((raw["xm_nyq"] == 2) & (raw["xn_nyq"] == 0))[0]
    raw["bsubvmnc"][1:, 0] = 1
    raw["bsubumnc"][1:, i] = (np.arange(49) + 0.5) / 1024
    raw["bsubsmns"][1:-1, i] = 49 / 2048
    w = load_vmec_wout(_write_netcdf3_wout(tmp_path / "vacuum.nc", raw))
    assert w.writer_check.verified
    changed = w.bsubsmns.copy()
    changed[3, i] += 0.004 * _VMEC_MU_0
    with pytest.raises(ValueError, match="writer-grid self-check"):
        load_vmec_wout(dataclasses.replace(w, bsubsmns=changed))
