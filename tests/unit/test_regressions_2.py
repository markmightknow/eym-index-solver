"""Tests that keep repaired errors from coming back: zeros on grid points, the precision of vacua, constrained
continuation, non-diagonal kinetic matrices, graded meshes, and the generic search.
"""

import numpy as np
import pytest

from eym_index_solver import (Model, State, System, from_matrices, graded_mesh, kink_profile, phase_turns,
    refine_near, restrict, su2_model, sun_principal, uniform_mesh, zero_positions)
from eym_index_solver import search as cs
from eym_index_solver import spectra as sp
from eym_index_solver.bordered import Constrained, weight_functional
from eym_index_solver.lie import complexify, vacua


def _gl(n, i, j):
    e = np.zeros((n, n), complex)
    e[i, j] = 1.0
    return e


def _su4_22_model():
    L0 = np.diag([1.0, -1.0, 1.0, -1.0]).astype(complex)
    E = [_gl(4, 0, 1), _gl(4, 0, 3), _gl(4, 2, 1), _gl(4, 2, 3)]
    return from_matrices(L0, E, 0.5, residual=True)


def _sp4_22_model():
    L0 = np.diag([1.0, 1.0, -1.0, -1.0]).astype(complex)
    E = [_gl(4, 0, 2), _gl(4, 1, 3), (_gl(4, 0, 3) + _gl(4, 1, 2)) / np.sqrt(2.0)]
    return from_matrices(L0, E, 0.5, vac=np.array([1.0, 1.0, 0.0]), residual=True)


def _complex_su2_model():
    L0 = np.diag([1.0, -1.0]).astype(complex)
    return from_matrices(L0, complexify([_gl(2, 0, 1)]), 1.0, residual=True)


@pytest.fixture(scope="module")
def bm1():
    mesh = uniform_mesh(-14.0, 20.0, 0.5, 8)
    sy = System(su2_model(), mesh)
    st, ok, _ = sy.ef_search(sy.make_state(kink_profile(mesh.xi, [0.3])[:, None]), 1)
    assert ok
    st, ok2 = sy.newton(st)
    assert ok2
    return mesh, sy, st


def test_zero_positions_on_grid_point_and_zero_field():
    """Zeros sitting directly on a grid point (with or without rounding noise) are counted
    once without raising ValueError; a touch without sign change and an identically zero field give []."""
    for mesh in (uniform_mesh(-4.0, 4.0, 0.5, 6), graded_mesh([-20.0, -1.0, 1.0, 20.0], [4.0, 0.1, 4.0], 6)):
        for eps in (0.0, 1e-16, -1e-16):
            zp = zero_positions(mesh, mesh.xi + eps)
            assert len(zp) == 1 and abs(zp[0] + eps) < 1e-13
        assert zero_positions(mesh, mesh.xi ** 2) == []
        assert zero_positions(mesh, np.zeros(mesh.n)) == []


def test_vacua_orbit_precision_and_named_model_error():
    """Continuous-orbit vacua reach machine precision after the rcond=1e-6
    polish step; unsupported named models raise ValueError; count=0 returns an empty array."""
    M = _su4_22_model()
    V = vacua(M, count=5)
    assert len(V) == 5
    assert max(float(M.pot(v)[0]) for v in V) < 1e-28
    assert max(float(np.max(np.abs(v.reshape(2, 2) @ v.reshape(2, 2).T - np.eye(2)))) for v in V) < 1e-14
    rep = {}
    empty = vacua(M, count=0, report=rep)
    assert empty.shape == (0, 4) and rep == {'hits': [], 'starts': 0}
    for named in (su2_model(), sun_principal(3)):
        with pytest.raises(ValueError, match="quadratic map"):
            vacua(named)


def test_constrained_follow_ds_max(bm1):
    """R1: `Constrained.follow(..., ds_max=...)` caps the arclength step size."""
    mesh, sy, st = bm1
    _, vec = sy.spectrum(st, k=1, vectors=True)
    v = vec[:, 2:, 0]
    v = v / np.sqrt(np.sum(weight_functional(sy, st, v) * v))
    con = Constrained(sy, st, weight_functional(sy, st, v))
    pts = con.scan([0.05, 0.10], v)
    free_pts, _ = con.follow(pts[0], pts[1], nmax=10)
    cap = 0.15
    cap_pts, why = con.follow(pts[0], pts[1], nmax=10, ds_max=cap)
    assert why == 'steps' and len(cap_pts) == 10
    def max_step(seq):
        full = [pts[1]] + seq
        return max(float(np.sqrt(np.sum((b[0].w - a[0].w) ** 2) + (b[2][0] - a[2][0]) ** 2))
                   for a, b in zip(full[:-1], full[1:]))
    assert max_step(free_pts) > 0.30 and max_step(cap_pts) <= cap + 5e-3
    with pytest.raises(ValueError, match="ds_max"):
        con.follow(pts[0], pts[1], ds_max=0.0)


def test_crossing_endpoint_check_independent_of_xtol(bm1):
    """At loose xtol, input endpoints are checked against rounding only (not against 100 * xtol *
    max(|ca|, |cb|)), so an opposite-sign bracket is refined and a same-sign bracket raises ValueError."""
    mesh, sy, st = bm1
    _, vec = sy.spectrum(st, k=1, vectors=True)
    v = vec[:, 2:, 0]
    v = v / np.sqrt(np.sum(weight_functional(sy, st, v) * v))
    con = Constrained(sy, st, weight_functional(sy, st, v))
    pa = con.scan([1e-4], v)[0]
    pb_opp = con.scan([-0.2, -0.4], v)[-1]
    pb_same = con.scan([0.2, 0.4], v)[-1]
    assert pa[1][0] * pb_opp[1][0] < 0 and pa[1][0] * pb_same[1][0] > 0
    s, c, a = con.crossing(pa, pb_opp, xtol=1e-5)
    assert abs(a[0]) < 1e-6 and abs(c[0]) < 1e-5                      # refined well past pa at a = 1e-4
    with pytest.raises(ValueError):
        con.crossing(pa, pb_same, xtol=1e-5)                          # same sign: must not return pa


def test_coupling_and_block_with_nondiagonal_G_and_symmetry(bm1):
    """With a non-diagonal kinetic matrix G on a symmetric model, both the node-0 penalty and the
    complement terms respect G, so `coupling(..., pin=True)` and `block(..., pin=True)` stay exact on G-orthogonal
    splits (sheared complex SU(2) and sheared Sp(4) [2,2])."""
    mesh, s_su2, st0 = bm1
    # 1. Sheared complex SU(2) (node-0 pin)
    c2 = _complex_su2_model()
    F2 = np.array([[1.0, 0.5], [0.25, 1.0]])
    sc2 = restrict(c2, F2)
    sy_c = System(sc2, mesh)
    d = np.linalg.solve(F2, np.array([1.0, 0.0]))
    st_c = sy_c.make_state(st0.w * d[None, :], st0.phi)
    Tc = sp.complement(d[:, None], np.asarray(sc2.kin(d)[0]))
    assert sp.coupling(sy_c, st_c, Tc, pin=True) < 1e-10
    assert sy_c.index(st_c) == 2 and sp.block(sy_c, st_c, Tc, pin=True).negatives() == 1
    assert sp.block(sy_c, st_c, d[:, None], pin=True).negatives() == 1

    # 2. Sheared Sp(4) [2,2] (complement pin)
    sp4 = _sp4_22_model()
    F3 = np.array([[1.0, 0.3, 0.4], [0.2, 1.0, 0.3], [0.1, 0.2, 1.0]])
    ssp4 = restrict(sp4, F3)
    sy_p = System(ssp4, mesh)
    L04 = np.diag([1.0, 1.0, -1.0, -1.0]).astype(complex)
    s12 = System(from_matrices(L04, [_gl(4, 0, 2), _gl(4, 1, 3)], 0.5, vac=np.array([1.0, 1.0])), mesh)
    half = np.pi / np.sqrt(3.0)
    st12, ok12, _ = s12.ef_search(
        s12.make_state(np.stack([kink_profile(mesh.xi, [0.3]), kink_profile(mesh.xi, [0.3 - half, 0.3 + half])], 1)), 3)
    assert ok12
    E_face = np.linalg.solve(F3, np.eye(3)[:, :2])
    st_p = sy_p.make_state(st12.w @ E_face.T, st12.phi)
    Tp = sp.complement(E_face, np.asarray(ssp4.kin(ssp4.vac)[0]))
    assert sp.coupling(sy_p, st_p, Tp, pin=True) < 1e-8
    out = sp.split(sy_p, st_p, {'trans': Tp}, pin=True)
    assert out['coupling'] < 1e-8 and out['trans'] == 1
    assert sy_p.index(st_p) == 4
    assert sp.block(sy_p, st_p, E_face, pin=True).negatives() == sp.block(sy_p, st_p, E_face, pin=False).negatives() == 3


def test_warn_centre_plateau_radius_and_conjugate_points_and_constrained_index():
    """R1 & R2: `_warn_centre` fires in `conjugate_points` and `Constrained.index` on a too-deep mesh,
    and is not suppressed when `phi[0]` itself blows up while the first-unit plateau radius stays below 1e-6."""
    mesh = uniform_mesh(-36.0, 16.0, 0.5, 8)
    sy = System(su2_model(), mesh)
    with pytest.warns(RuntimeWarning, match="too deep"):
        st, ok = sy.newton(sy.make_state(kink_profile(mesh.xi, [0.0])[:, None]))
    assert ok
    with pytest.warns(RuntimeWarning, match="too deep"):
        sy.conjugate_points(st)
    con = Constrained(sy, st, np.zeros((0, mesh.n, 1)))
    with pytest.warns(RuntimeWarning, match="too deep"):
        con.index(st)
    # artificial blow-up at node 0 only: exp(-36) * (1e6)^2 > 1e-6, yet plateau min(phi) keeps r << 1e-6
    blown_phi = st.phi.copy()
    blown_phi[0] = 1e6
    blown = State(blown_phi, st.chi, st.w)
    with pytest.warns(RuntimeWarning, match="too deep"):
        sy._warn_centre(blown)


def test_phase_turns_on_graded_mesh():
    """F8: `phase_turns` respects element edges on graded meshes instead of uniform linspace."""
    m = graded_mesh([-40.0, -1.0, 1.0, 40.0], [4.0, 0.05, 4.0], p=8)
    ph = np.pi * (1.0 + np.tanh(m.xi / 0.08))
    turns, low = phase_turns(m, np.cos(ph), np.sin(ph))
    assert abs(turns - 2.0) < 1e-3 and abs(low - 1.0) < 1e-3
    turns2, low2 = phase_turns(m, -np.tanh(m.xi / 0.03), 0.0655 / np.cosh(np.clip(m.xi / 0.03, -500.0, 500.0)))
    assert abs(turns2 - 1.0) < 1e-2 and abs(low2 - 0.0655) < 5e-3


def test_graded_mesh_and_refine_near_validation():
    """F6 & F7: `graded_mesh` requires >= 2 breaks and never drops tiny subintervals;
    `refine_near` rejects non-integer or non-positive factors."""
    with pytest.raises(ValueError):
        graded_mesh([0.0], [])
    tiny = graded_mesh([0.0, 1e-10, 1.0], [1.0, 1.0], p=6)
    assert tiny.nel == 2 and abs(tiny.edges[1] - 1e-10) < 1e-20
    m0 = uniform_mesh(-4.0, 4.0, 1.0, 6)
    for bad in (0, -2, 1.5, False):
        with pytest.raises(ValueError):
            refine_near(m0, 0.0, factor=bad, half=1.0)
    assert refine_near(m0, 0.0, factor=1, half=1.0).nel == m0.nel


def test_chain_spec_start_and_off_vacuum_and_find_min_mass():
    """F4 & F5: `chain_spec(..., start=...)` works without TypeError; `off_vacuum` and
    `polish` clamp tiny negative rounding of V; `find` and `merge_records` enforce `min_mass` and reject NaN."""
    def custom_start(rng, xi, label, model, seed):
        return kink_profile(xi, [0.0])[:, None]
    spec = cs.chain_spec(su2_model, start=custom_start)
    assert spec.start is custom_start

    base = su2_model()
    neg = Model("tiny negative V", base.g, lambda w: (base.pot(w)[0] - 1e-17, base.pot(w)[1], base.pot(w)[2]), base.vac)
    ov = cs.off_vacuum(neg, base.vac)
    assert isinstance(ov, float) and ov == 0.0
    m_pol = uniform_mesh(-12.0, 14.0, 0.8, 5)
    sy_neg = System(neg, m_pol)
    st_neg, ok = sy_neg.newton(sy_neg.make_state(kink_profile(m_pol.xi, [0.3])[:, None]))
    assert ok and cs.polish(neg, st_neg, m_pol) is not None

    # find rejects the M ~ 0 vacuum when min_mass > 0; merge_records rejects NaN
    spec_mm = cs.chain_spec(su2_model, min_mass=1e-3)
    assert cs.find(spec_mm, (0,), 0, seeds=range(1)) is None
    db = []
    cs.merge_records(db, [dict(M=np.nan, residual=1e-12, index=1), dict(M=0.8, residual=np.nan, index=1)], spec_mm)
    assert db == []


def test_generic_record_nmin_consistent_across_meshes():
    """Part 4, `generic_record` refines `Nmin` and `vmax` over the element polynomials
    so `generic_same` agrees across polished meshes with different element widths."""
    recs = []
    for h in (0.5, 0.6):
        m = uniform_mesh(-14.0, 20.0, h, 7)
        sy = System(su2_model(), m)
        st, ok, _ = sy.ef_search(sy.make_state(kink_profile(m.xi, [0.3])[:, None]), 1)
        assert ok
        recs.append(cs.generic_record(su2_model(), sy, st))
    assert abs(recs[0]['Nmin'] - recs[1]['Nmin']) < 1e-7
    assert abs(recs[0]['vmax'] - recs[1]['vmax']) < 1e-10
    assert cs.generic_same(recs[0], recs[1])


def test_run_step_lifted_record_and_modes_below_minus_three(monkeypatch):
    """F2 & F3: `run_step` recomputes the lifted index so stepping along mode j >= face_index +
    extra_modes succeeds on a `lift_record` state, and adapts sigma below -3 so modes below -3 are not missed."""
    # lift SU(2) n=2 (face index 2) into SU(3) (embedded index 3) with extra_modes=0, step along j=2 >= 2 + 0
    m2 = uniform_mesh(-14.0, 22.0, 0.5, 7)
    s2 = System(su2_model(), m2)
    half = np.pi / np.sqrt(3.0)
    st2, ok, _ = s2.ef_search(s2.make_state(kink_profile(m2.xi, [-half + 0.3, half + 0.3])[:, None]), 2)
    assert ok
    rec2 = cs.generic_record(su2_model(), s2, st2)
    lifted = cs.lift_record(rec2, np.ones((2, 1)))
    assert lifted['index'] == 2                                       # still the face index
    spec3 = cs.chain_spec(sun_principal, (3,), extra_modes=0, maxit=40)
    got = cs.run_step((spec3, lifted, 2, 1, 3, 0.25))
    assert got is not None and got['index'] == 3 and got['residual'] < 1e-8

    # SU(5) (4, 0, 0, 0) has lowest two eigenvalues -4.55 and -3.25 (< -3.0); run_step adapts sigma below -4.55
    m5 = uniform_mesh(-14.0, 22.0, 0.5, 6)
    s5 = System(sun_principal(5), m5)
    w5 = np.ones((m5.n, 4))
    w5[:, 0] = kink_profile(m5.xi, [-3.0, -1.0, 1.0, 3.0])
    st5, ok5, _ = s5.ef_search(s5.make_state(w5), 4, maxit=80, sigma=-8.0)
    assert ok5
    lam_true = s5.spectrum(st5, k=4, sigma=-10.0)
    assert lam_true[0] < -4.0 and s5.index(st5, shift=-3.0) >= 2
    rec5 = cs.generic_record(sun_principal(5), s5, st5)
    # verify run_step lowers sigma below lam_true[0] and steps cleanly along j=0
    sigmas = []
    orig_spectrum = System.spectrum
    def record_spectrum(self, *args, **kwargs):
        sigmas.append(kwargs.get('sigma', -3.0))
        return orig_spectrum(self, *args, **kwargs)
    monkeypatch.setattr(System, 'spectrum', record_spectrum)
    spec5 = cs.chain_spec(sun_principal, (5,), extra_modes=1, maxit=50)
    stepped = cs.run_step((spec5, rec5, 0, 1, 4, 0.2))
    assert stepped is not None and stepped['index'] == 4 and stepped['residual'] < 1e-8
    assert sigmas and sigmas[0] < lam_true[0]
