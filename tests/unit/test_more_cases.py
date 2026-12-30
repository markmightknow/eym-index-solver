"""More unit tests of `eym_index_solver`.

  1. `continuation.locate_null` and `continuation.switch_branch` (plus `resolve_jumps` and `index_changes`) on the
     SU(3) and SU(4) coupling-homotopy pitchfork bifurcations.
  2. `lie.principal` tested directly against independent, self-contained explicit NumPy matrix realizations of Types
     B_2, B_3, C_2, C_3, D_4, and G_2 (verifying bilinear-form invariance, Cartan/Serre commutation relations, 14D
     closure for G_2, Casimir/sl(2) triple, V/dV/ddV/g agreement, 2 V(0) = 1, and solver-level G_2 soliton agreement).
  3. `crosscheck` functions: direct positive and negative control tests of `crosscheck.collocation.integrate`,
     `newton_match`, and `check_sun`.
  4. End-to-end SU(4) principal masses computed from scratch against Kleihaus, Kunz, Sood & Wirschins,
     Phys. Rev. D 58 (1998) 084006, Tables III-V, and independently confirmed with `crosscheck.collocation.collocate_sun`.
"""
from pathlib import Path

import numpy as np
import pytest

from crosscheck.collocation import check_sun, collocate_sun, integrate, newton_match, sun_rhs
from eym_index_solver import (Branch, State, System, check_model, from_matrices, index_changes, kink_profile,
    locate_null, principal, resolve_jumps, schwarzschild, simple_root_gram, su2_model, sun_principal, switch_branch,
    uniform_mesh, zeros)

ROOT = Path(__file__).resolve().parents[2]


# -------------------------------------------------------------------------------- 1. locate_null & switch_branch
def test_locate_null_and_switch_branch_su3_pitchfork():
    """On the diagonal embedded BM branch (w_1 = w_2) of `sun_principal(3, s)`, the spin-2 antisymmetric mode crosses
    zero in a pitchfork at s* = (L_1(1) - 2) / 4 ~= 0.0629725 (index 2 -> 1).  `locate_null` pinpoints s* and the odd
    null vector; `switch_branch` steps onto the symmetry-broken branch (w_1 != w_2), which continues to the known
    asymmetric SU(3) (1, 1) soliton at s = 1 (M ~= 0.84768808, index 2)."""
    mesh = uniform_mesh(-10.0, 14.0, 0.5, 6)
    sy0 = System(sun_principal(3, 0.0), mesh)
    st0, ok0 = sy0.newton(sy0.make_state(np.repeat(kink_profile(mesh.xi, [0.3])[:, None], 2, axis=1)))
    assert ok0 and sy0.index(st0) == 2

    br = Branch(lambda s: sun_principal(3, s), mesh, st0.w, 0.0)
    assert br.run(0.2, ds=0.04, ds_max=0.06)
    changes = index_changes(br)
    assert len(changes) == 1
    i = changes[0]
    assert br.pts[i]['index'] == 2 and br.pts[i + 1]['index'] == 1

    odd = 0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]])
    loc = locate_null(br, i, odd, tol=1e-7)
    assert loc is not None
    lam_star, st_star, v_null, sy_star = loc
    assert abs(lam_star - 0.0629725) < 2e-6
    assert sy_star.residual(st_star) < 1e-11
    assert np.max(np.abs(st_star.w[:, 0] - st_star.w[:, 1])) < 1e-11
    # Confirm the located null eigenvalue is near zero and the returned vector is purely odd:
    eigs = sy_star.spectrum(st_star, k=4)
    assert np.min(np.abs(eigs)) < 1e-5
    assert np.linalg.norm(v_null) > 1e-6 and np.linalg.norm(v_null - v_null @ odd.T) < 1e-12 * np.linalg.norm(v_null)

    # Compare raw predictor residual against the switched branch point:
    v_unit = v_null / np.sqrt(br.dot(v_null, 0.0, v_null, 0.0))
    eps = 0.05
    raw_res = sy_star.residual(sy_star.make_state(st_star.w + eps * v_unit))

    nb = switch_branch(br, i, odd, eps=eps)
    assert nb is not None and len(nb.pts) == 2
    p1 = nb.pts[-1]
    s1 = System(sun_principal(3, p1['lam']), mesh)
    st1 = State(p1['phi'], p1['chi'], p1['w'])
    sw_res = s1.residual(st1)
    assert sw_res < 1e-11 and sw_res < 1e-6 * raw_res
    assert p1['index'] == 2 and np.max(np.abs(p1['w'][:, 0] - p1['w'][:, 1])) > 0.05

    # Continue the bifurcated branch to s = 1 and verify the asymmetric SU(3) (1, 1) soliton:
    assert nb.run(1.0, ds=0.05, ds_max=0.15)
    pf = nb.pts[-1]
    assert abs(pf['lam'] - 1.0) < 1e-12 and pf['index'] == 2
    assert abs(pf['M'] - 0.84768808) < 1e-6 and np.max(np.abs(pf['w'][:, 0] - pf['w'][:, 1])) > 0.5


def test_resolve_jumps_locate_null_and_switch_branch_su4_111():
    """On the embedded (1, 1, 1) branch of `sun_principal(4, s)`, a coarse step from s = 0 to s = 0.12 skips both the
    transcritical point (s ~= 0.02519, index 3 -> 2) and the pitchfork (s ~= 0.06297, index 2 -> 1).  `resolve_jumps`
    splits the index-2 jump into two single-index jumps; `locate_null` and `switch_branch` step off the pitchfork onto
    the mirror-broken branch, which continues to the KKSW (1998) asymmetric (1, 1, 1) soliton M * sqrt(10) ~= 2.6734."""
    mesh = uniform_mesh(-10.0, 14.0, 0.5, 6)
    sy0 = System(sun_principal(4, 0.0), mesh)
    st0, ok0 = sy0.newton(sy0.make_state(np.repeat(kink_profile(mesh.xi, [0.3])[:, None], 3, axis=1)))
    assert ok0 and sy0.index(st0) == 3

    br = Branch(lambda s: sun_principal(4, s), mesh, st0.w, 0.0)
    assert br.run(0.15, ds=0.12, ds_max=0.15)
    assert any(abs(a['index'] - b['index']) >= 2 for a, b in zip(br.pts[:-1], br.pts[1:]))

    resolve_jumps(br)
    assert all(abs(a['index'] - b['index']) <= 1 for a, b in zip(br.pts[:-1], br.pts[1:]))
    changes = index_changes(br)
    assert len(changes) == 2

    i_pf = next(i for i in changes if br.pts[i]['index'] == 2 and br.pts[i + 1]['index'] == 1)
    odd = 0.5 * np.array([[1.0, 0.0, -1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 1.0]])
    loc = locate_null(br, i_pf, odd, tol=1e-6)
    assert loc is not None
    lam_star, st_star, v_null, sy_star = loc
    assert abs(lam_star - 0.0629725) < 5e-6 and sy_star.residual(st_star) < 1e-11
    assert np.min(np.abs(sy_star.spectrum(st_star, k=4))) < 1e-4

    nb = switch_branch(br, i_pf, odd, eps=0.05)
    assert nb is not None and len(nb.pts) == 2
    p1 = nb.pts[-1]
    assert np.max(np.abs(p1['w'][:, 0] - p1['w'][:, 2])) > 0.05
    s1 = System(sun_principal(4, p1['lam']), mesh)
    assert s1.residual(State(p1['phi'], p1['chi'], p1['w'])) < 1e-11

    assert nb.run(1.0, ds=0.05, ds_max=0.15)
    pf = nb.pts[-1]
    assert abs(pf['lam'] - 1.0) < 1e-12 and pf['index'] == 2
    assert tuple(zeros(pf['w'][:, j]) for j in range(3)) == (1, 1, 1)
    # Kleihaus, Kunz, Sood & Wirschins (1998) Table IV lists 2.6734 for this asymmetric (1, 1, 1) branch:
    assert abs(pf['M'] * sun_principal(4).mass_unit - 2.6734) < 5e-4


# ------------------------------------------------------- 2. lie.principal vs explicit B, C, D, G_2 matrices
def _e(n, i, j):
    M = np.zeros((n, n), complex)
    M[i, j] = 1.0
    return M


def _comm(A, B):
    return A @ B - B @ A


def _explicit_B(rank):
    """Defining (2r+1)x(2r+1) matrix realization of so(2r+1) preserving anti-diagonal J_ij = delta_{i+j, 2r}."""
    n = 2 * rank + 1
    J = np.fliplr(np.eye(n))
    H = [_e(n, i, i) - _e(n, n - 1 - i, n - 1 - i) for i in range(rank)]
    E = [_e(n, i, i + 1) - _e(n, n - 2 - i, n - 1 - i) for i in range(rank - 1)]
    E.append(_e(n, rank - 1, rank) - _e(n, rank, rank + 1))
    return H, E, J, np.sqrt(2.0)


def _explicit_C(rank):
    """Defining (2r)x(2r) matrix realization of sp(2r) preserving symplectic form Omega = [[0, J_r], [-J_r, 0]]."""
    n = 2 * rank
    Jr = np.fliplr(np.eye(rank))
    Omega = np.block([[np.zeros((rank, rank)), Jr], [-Jr, np.zeros((rank, rank))]])
    H = [_e(n, i, i) - _e(n, n - 1 - i, n - 1 - i) for i in range(rank)]
    E = [_e(n, i, i + 1) - _e(n, n - 2 - i, n - 1 - i) for i in range(rank - 1)]
    E.append(_e(n, rank - 1, rank))
    return H, E, Omega, 1.0


def _explicit_D(rank):
    """Defining (2r)x(2r) matrix realization of so(2r) preserving anti-diagonal J_ij = delta_{i+j, 2r-1}."""
    n = 2 * rank
    J = np.fliplr(np.eye(n))
    H = [_e(n, i, i) - _e(n, n - 1 - i, n - 1 - i) for i in range(rank)]
    E = [_e(n, i, i + 1) - _e(n, n - 2 - i, n - 1 - i) for i in range(rank - 1)]
    E.append(_e(n, rank - 2, rank) - _e(n, rank - 1, rank + 1))
    return H, E, J, np.sqrt(2.0)


def _explicit_G2():
    """7x7 realization of G_2 inside so(7) preserving anti-diagonal J_7, ordered long simple root first to match
    `simple_root_gram('G', 2)`."""
    s2 = np.sqrt(2.0)
    J = np.fliplr(np.eye(7))
    H1 = np.diag([1.0, -1.0, 2.0, 0.0, -2.0, 1.0, -1.0]).astype(complex)
    H2 = np.diag([0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0]).astype(complex)
    # Long simple root vector (length^2 ratio 3:1 relative to E_short under the trace form):
    E_long = np.zeros((7, 7), complex)
    E_long[1, 2] = 1.0
    E_long[4, 5] = -1.0
    # Short simple root vector:
    E_short = np.zeros((7, 7), complex)
    E_short[0, 1] = 1.0
    E_short[2, 3] = -s2
    E_short[3, 4] = s2
    E_short[5, 6] = -1.0
    return [H1, H2], [E_long, E_short], J, 1.0


def _lie_span_dim(generators):
    """Real dimension of the complex Lie subalgebra generated by `generators` (as a complex vector space)."""
    basis = []
    vecs = np.zeros((0, generators[0].size), complex)

    def try_add(X):
        nonlocal vecs
        v = X.ravel()
        nrm = float(np.linalg.norm(v))
        if nrm < 1e-12:
            return False
        if len(basis) == 0:
            basis.append(X / nrm)
            vecs = (v / nrm)[None, :]
            return True
        proj = vecs.conj() @ v
        rem = v - proj @ vecs
        rn = float(np.linalg.norm(rem))
        if rn > 1e-10 * nrm:
            basis.append((rem / rn).reshape(X.shape))
            vecs = np.vstack([vecs, rem / rn])
            return True
        return False

    for g in generators:
        try_add(g)
    idx = 0
    while idx < len(basis):
        A = basis[idx]
        for B in list(basis):
            try_add(_comm(A, B))
        idx += 1
    return len(basis)


@pytest.mark.parametrize(
    "kind,rank,builder",
    [
        ("B", 2, lambda: _explicit_B(2)),
        ("B", 3, lambda: _explicit_B(3)),
        ("C", 2, lambda: _explicit_C(2)),
        ("C", 3, lambda: _explicit_C(3)),
        ("D", 4, lambda: _explicit_D(4)),
        ("G", 2, _explicit_G2),
    ],
)
def test_principal_against_explicit_matrices_B_C_D_G2(kind, rank, builder):
    """Verify `lie.principal(simple_root_gram(kind, rank))` against independent explicit matrix realizations for Types
    B, C, D, and G_2: bilinear-form invariance, Cartan/Serre commutation relations, principal sl(2) triple, potential
    V / dV / ddV, kinetic weights G, 2 V(0) = 1 normalization, and documented `mass_unit` ratios."""
    H, E, form, expected_unit_ratio = builder()
    r = len(H)
    assert r == rank

    # 1. Verify defining bilinear-form invariance X^T form + form X == 0 for every generator
    for X in H + E:
        assert np.max(np.abs(X.T @ form + form @ X)) < 1e-14

    # 2. Extract simple roots alpha_a(H_b) from [H_b, E_a] = alpha_a(H_b) E_a and verify Cartan & orthogonality
    roots = np.zeros((r, r))
    for a, ea in enumerate(E):
        pos = np.unravel_index(np.argmax(np.abs(ea)), ea.shape)
        for b, hb in enumerate(H):
            c = _comm(hb, ea)
            val = (c[pos] / ea[pos]).real
            assert np.max(np.abs(c - val * ea)) < 1e-13
            roots[a, b] = val
    for a in range(r):
        for b in range(r):
            if a != b:
                assert np.max(np.abs(_comm(E[a], E[b].conj().T))) < 1e-13

    K = np.array([[np.trace(hi @ hj).real for hj in H] for hi in H])
    G_mat = roots @ np.linalg.inv(K) @ roots.T
    A_mat = 2.0 * G_mat / np.diag(G_mat)[None, :]
    GS = simple_root_gram(kind, rank)
    A_ref = 2.0 * GS / np.diag(GS)[None, :]
    assert np.max(np.abs(A_mat - A_ref)) < 1e-13

    # Extra certification for G_2: verify exact Serre relations and 14-dimensional Lie algebra closure!
    if kind == "G":
        E_long, E_short = E
        # ad(E_long)^2(E_short) = 0, ad(E_short)^3(E_long) != 0, ad(E_short)^4(E_long) = 0
        assert np.max(np.abs(_comm(E_long, _comm(E_long, E_short)))) < 1e-13
        ad3 = _comm(E_short, _comm(E_short, _comm(E_short, E_long)))
        assert np.max(np.abs(ad3)) > 1.0 and np.max(np.abs(_comm(E_short, ad3))) < 1e-13
        assert _lie_span_dim(H + E + [e.conj().T for e in E]) == 14

    # 3. Principal sl(2) triple: [Lambda_0, E_a] = 2 E_a and sum_a lam_a [E_a, E_a^H] = Lambda_0
    c_L0 = np.linalg.solve(roots, 2.0 * np.ones(r))
    L0 = sum(ci * hi for ci, hi in zip(c_L0, H))
    for ea in E:
        assert np.max(np.abs(_comm(L0, ea) - 2.0 * ea)) < 1e-13
    H_cols = np.array([_comm(ea, ea.conj().T).real.ravel() for ea in E]).T
    lam = np.linalg.lstsq(H_cols, L0.real.ravel(), rcond=None)[0]
    assert np.max(np.abs(H_cols @ lam - L0.real.ravel())) < 1e-13 and np.all(lam > 0)
    Lp0 = sum(np.sqrt(la) * ea for la, ea in zip(lam, E))
    assert np.max(np.abs(_comm(Lp0, Lp0.conj().T) - L0)) < 1e-13

    # 4. Exact agreement between `from_matrices` and `principal(GS)` on V, dV, ddV, G, vacuum, 2V(0)=1, and mass_unit
    M = from_matrices(L0, E, 1.0, scale=np.sqrt(lam), residual=True)
    P = principal(GS)
    assert M.J is None and M.kin is None
    assert abs(2.0 * M.pot(np.zeros(r))[0] - 1.0) < 1e-14 and abs(2.0 * P.pot(np.zeros(r))[0] - 1.0) < 1e-14
    assert float(M.pot(M.vac)[0]) < 1e-28 and float(P.pot(P.vac)[0]) < 1e-28
    assert np.max(np.abs(M.g - P.g)) < 1e-14
    assert abs(M.mass_unit / P.mass_unit - expected_unit_ratio) < 1e-13

    rng = np.random.default_rng(100 + rank + ord(kind))
    W = rng.uniform(-1.4, 1.4, (40, r))
    for x, y in zip(M.pot(W), P.pot(W)):
        assert np.max(np.abs(x - y)) < 1e-12
    assert max(check_model(M).values()) < 1e-8 and max(check_model(P).values()) < 1e-8

    # 5. Solver-level confirmation on G_2: identical soliton mass and index from both constructors
    if kind == "G":
        mesh = uniform_mesh(-10.0, 14.0, 0.5, 6)
        w0 = np.stack([kink_profile(mesh.xi, [0.3]), np.ones(mesh.n)], axis=1)
        sP, sM = System(P, mesh), System(M, mesh)
        stP, okP, _ = sP.ef_search(sP.make_state(w0), 1)
        stM, okM = sM.newton(sM.make_state(stP.w, stP.phi))
        assert okP and okM and sP.index(stP) == sM.index(stM) == 1
        assert abs(sP.mass(stP) - sM.mass(stM)) < 1e-12


# -------------------------------------------------------------------------------- 3. crosscheck functions
def test_crosscheck_integrate_and_newton_match():
    """Direct positive and negative control tests of `crosscheck.collocation.integrate` and `newton_match`."""
    # Positive control 1: harmonic oscillator (y_0' = y_1, y_1' = -y_0, dummy m' = 0 keeping 1 - 2m/e^t == 1)
    def harm(t, y):
        return np.array([y[1], -y[0], 0.0])

    y_end = integrate(harm, 0.0, 1.5, np.array([1.0, 0.0, 0.0]), tol=1e-12)
    assert np.max(np.abs(y_end - np.array([np.cos(1.5), -np.sin(1.5), 0.0]))) < 1e-11
    sol = integrate(harm, 0.0, 1.5, np.array([1.0, 0.0, 0.0]), tol=1e-12, dense=True)
    ts = np.linspace(0.0, 1.5, 11)
    assert np.max(np.abs(sol.sol(ts)[0] - np.cos(ts))) < 1e-11

    # Negative controls for `integrate`: blow-up (|y| >= 50), horizon (1 - 2m/r < 1e-9), and max_calls exceeded
    with pytest.raises(FloatingPointError):
        integrate(lambda t, y: np.array([10.0 * y[0], 0.0, 0.0]), 0.0, 2.0, np.array([1.0, 0.0, 0.0]))
    with pytest.raises(FloatingPointError):
        integrate(harm, 0.0, 1.0, np.array([1.0, 0.0, 0.5]))  # 1 - 2*(0.5)/e^0 == 0 < 1e-9
    with pytest.raises(FloatingPointError):
        integrate(harm, 0.0, 10.0, np.array([1.0, 0.0, 0.0]), max_calls=5)

    # Positive control for `newton_match`: coupled nonlinear root requiring damped Newton steps
    def res_good(q):
        return np.array([q[0] ** 2 + q[1] - 3.0, np.exp(q[1] - 2.0) - q[0], q[2] ** 3 - q[0] * q[1] + 1.0])

    q_sol, mis = newton_match(res_good, np.array([4.0, -1.0, 3.0]))
    assert mis < 1e-10 and np.max(np.abs(q_sol - np.array([1.0, 2.0, 1.0]))) < 1e-10

    # Negative control for `newton_match`: strictly inconsistent residual with no root must report large mismatch
    _, mis_bad = newton_match(lambda q: np.array([q[0] ** 2 + 1.0, q[1] ** 2 + 2.0]), np.array([0.5, 0.5]))
    assert mis_bad >= 1.0


def test_crosscheck_check_sun_positive_and_negative_controls():
    """Direct tests of `crosscheck.collocation.check_sun` (two-sided shooting) on SU(2), SU(3), and SU(4), plus a
    negative control where boundary conditions are violated."""
    mesh = uniform_mesh(-14.0, 22.0, 0.5, 8)
    specs = [
        (2, su2_model(), lambda xi: kink_profile(xi, [0.3])[:, None], 0.828646982, 2e-9, [1.0]),
        (3, sun_principal(3), lambda xi: np.stack([kink_profile(xi, [0.3]), np.ones_like(xi)], 1), 1.307781423, 2e-8, [1.0, 2.0]),
        (4, sun_principal(4), lambda xi: np.stack([kink_profile(xi, [0.3]), np.ones_like(xi), np.ones_like(xi)], 1), 1.723995125, 2e-8, [1.0, 2.0, 3.0]),
    ]
    saved_su2 = None
    for N, model, start_fn, ref_mass, mass_tol, exp_k in specs:
        sy = System(model, mesh)
        st, ok, _ = sy.ef_search(sy.make_state(start_fn(mesh.xi)), 1)
        assert ok
        r, _, _ = schwarzschild(mesh, st)
        x = r * model.mass_unit
        sel = np.concatenate([[True], np.diff(x) > 0]) & (x > 1e-4)
        M_fe = sy.mass(st) * model.mass_unit
        M_sh, mis, data = check_sun(N, x[sel], st.w[sel], M_fe)
        assert mis < 1e-9 and abs(M_sh - M_fe) < 1e-8 and abs(M_sh - ref_mass) < mass_tol
        assert np.allclose(data['exponents'], exp_k, atol=1e-12)
        if N == 2:
            saved_su2 = (x[sel], st.w[sel], M_fe)

    # Negative controls:
    # (a) Shooting from r0 with a horizon-violating mass M = 5 leaves the allowed region (1 - 2m/r < 1e-9):
    x2, u2, _ = saved_su2
    rhs2, _, _, _ = sun_rhs(2)
    with pytest.raises(FloatingPointError):
        integrate(rhs2, np.log(1e-2), np.log(1.3), np.array([-0.1, -0.2, 5.0]))
    # (b) Feeding a non-solution 0-node bump with bogus mass M = 0.5 (no nontrivial 0-node BM soliton exists) cannot
    # match the n = 1 soliton mass with a small mismatch (either mismatch stays large or shooting collapses to vacuum):
    u_bump = (1.0 - 0.5 * np.exp(-np.log(x2) ** 2))[:, None]
    M_bad, mis_bad, _ = check_sun(2, x2, u_bump, 0.5)
    assert mis_bad > 1e-2 or abs(M_bad) < 1e-6


# ------------------------------------ 4. End-to-end SU(4) masses against Kleihaus, Kunz, Sood & Wirschins (1998)
def test_su4_principal_masses_against_kleihaus_et_al():
    """End-to-end verification of `sun_principal(4)` masses solved from scratch against Kleihaus, Kunz, Sood &
    Wirschins, Phys. Rev. D 58 (1998) 084006, Tables III-IV (M_KKSW = sqrt(10) * M), with independent collocation
    confirmation (`crosscheck.collocation.collocate_sun`) on representative classes.

    Note on (1, 0, 1) symmetric (index 1): both FEM and independent Schwarzschild collocation give M = 2.2909735
    (agreement < 1e-8), while KKSW (1998) Table III printed 2.29105 (difference 7.65e-5, within 1e-4).
    """
    mesh = uniform_mesh(-14.0, 22.0, 0.5, 8)
    model = sun_principal(4)
    sy = System(model, mesh)
    q = model.mass_unit  # sqrt(10)
    assert abs(q - np.sqrt(10.0)) < 1e-14

    # (node_class, target_index, KKSW_1998_mass, tol_vs_paper, kink_centres, run_collocation)
    benchmarks = [
        ((1, 0, 0), 1, 1.72400, 1e-5, ([0.3], [], []), False),
        ((0, 1, 0), 1, 2.01903, 1e-5, ([], [0.3], []), True),
        ((1, 1, 0), 2, 2.44237, 1e-5, ([0.3], [-0.3], []), False),
        ((1, 0, 1), 1, 2.29105, 1e-4, ([0.3], [], [0.3]), True),
        ((1, 0, 1), 2, 2.32822, 1e-5, ([-1.0], [], [1.0]), False),
        ((2, 0, 0), 2, 2.21466, 1e-5, ([-1.5, 2.1], [], []), False),
        ((0, 2, 0), 2, 2.57219, 1e-5, ([], [-1.5, 2.1], []), False),
        ((1, 1, 1), 1, 2.6204, 2e-5, ([0.3], [0.3], [0.3]), False),
    ]

    for want_nodes, target_idx, kk_mass, paper_tol, centres, do_colloc in benchmarks:
        w0 = np.stack([kink_profile(mesh.xi, c) for c in centres], axis=1)
        st, ok, _ = sy.ef_search(sy.make_state(w0), target_idx)
        assert ok, f"ef_search failed on {want_nodes} index {target_idx}"
        assert tuple(zeros(st.w[:, j]) for j in range(3)) == want_nodes
        assert sy.index(st) == target_idx and sy.residual(st) < 1e-10
        M_kk = sy.mass(st) * q
        assert abs(M_kk - kk_mass) < paper_tol, (want_nodes, target_idx, M_kk, kk_mass)
        if do_colloc:
            r, Nr, _ = schwarzschild(mesh, st)
            x = r * q
            sel = np.concatenate([[True], np.diff(x) > 0]) & (x > 1e-4)
            M_col, res, _, _ = collocate_sun(4, x[sel], st.w[sel], Nr[sel])
            assert M_col is not None and res < 1e-7
            assert abs(M_kk - M_col) < 1e-7, (want_nodes, M_kk, M_col)
