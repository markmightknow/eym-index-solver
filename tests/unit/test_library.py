"""Unit tests of the generic parts: models from Lie data, faces, meshes, the inertia sweep, throats,
continuation to a target and the catalogue format.  About half a minute.
"""
import ast
from pathlib import Path

import numpy as np
import pytest

from crosscheck.dense import inertia_dense
from eym_index_solver import (InconsistentSliceWarning, Model, System, check_model, follow, from_matrices,
    kink_profile, mesh_for, principal, refine, simple_root_gram, su2_model, sun_principal, uniform_mesh, widen)
from eym_index_solver import (catalogue)
from eym_index_solver import zeros
from eym_index_solver.halfwaves import throat, throat_modes

ROOT = Path(__file__).resolve().parents[2]
rng = np.random.default_rng(7)


def same_model(a, b, m, tol=1e-13):
    W = rng.uniform(-1.5, 1.5, (60, m))
    pa, pb = a.pot(W), b.pot(W)
    return max(float(np.max(np.abs(x - y))) for x, y in zip(pa, pb)) < tol and np.allclose(a.g, b.g, rtol=0, atol=1e-15)


# ------------------------------------------------------------------------------------------------------------ models


@pytest.mark.parametrize("N", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("s", [1.0, 0.3, 0.0])
def test_principal_from_gram_is_sun_principal(N, s):
    P, S = principal(simple_root_gram('A', N - 1), s), sun_principal(N, s)
    assert same_model(P, S, N - 1) and abs(P.mass_unit - S.mass_unit) < 1e-14


@pytest.mark.parametrize("kind,rank", [('B', 2), ('B', 3), ('C', 3), ('D', 4), ('G', 2), ('F', 4), ('E', 6)])
def test_principal_models_of_other_algebras(kind, rank):
    c = check_model(principal(simple_root_gram(kind, rank)))
    assert c['dV'] < 1e-8 and c['normalisation'] < 1e-14 and c['vacuum'] < 1e-14, c


def test_root_systems_from_the_tables():
    """The Cartan matrices A_ij = 2 (a_i, a_j) / (a_j, a_j) of B3, C3, F4 and G2 (long root
    first) typed from the standard tables, the determinants, and q^2 = h dim / 6 for the simply-laced algebras (long
    roots of length^2 2).  A wrong edge, or B3 in place of C3, fails here; so do ranks that are no root system."""
    def cartan(G):
        return 2.0 * G / np.diagonal(G)[None, :]
    tables = {('B', 3): [[2, -1, 0], [-1, 2, -2], [0, -1, 2]], ('C', 3): [[2, -1, 0], [-1, 2, -1], [0, -2, 2]],
              ('G', 2): [[2, -3], [-1, 2]], ('F', 4): [[2, -1, 0, 0], [-1, 2, -2, 0], [0, -1, 2, -1], [0, 0, -1, 2]],
              ('D', 4): [[2, -1, 0, 0], [-1, 2, -1, -1], [0, -1, 2, 0], [0, -1, 0, 2]]}
    for (kind, rank), A in tables.items():
        assert np.array_equal(cartan(simple_root_gram(kind, rank)), np.array(A, float)), (kind, rank)
    dets = {('A', 4): 5, ('B', 4): 2, ('C', 4): 2, ('D', 5): 4, ('E', 6): 3, ('E', 7): 2, ('E', 8): 1, ('F', 4): 1, ('G', 2): 1}
    for (kind, rank), d in dets.items():
        A = cartan(simple_root_gram(kind, rank))
        assert np.max(np.abs(A - np.round(A))) < 1e-14 and abs(np.linalg.det(A) - d) < 1e-9, (kind, rank)
    coxeter = [('A', n, n + 1, n * (n + 2)) for n in range(1, 7)] + [('D', n, 2 * n - 2, n * (2 * n - 1)) for n in range(4, 8)]
    coxeter += [('E', 6, 12, 78), ('E', 7, 18, 133), ('E', 8, 30, 248)]
    for kind, rank, h, dim in coxeter:
        assert abs(principal(simple_root_gram(kind, rank)).info['q2'] - h * dim / 6.0) < 1e-9, (kind, rank)
    for kind, rank in (('B', 1), ('C', 1), ('D', 1), ('D', 2), ('A', 0), ('E', 5), ('F', 3), ('G', 3), ('X', 2)):
        with pytest.raises(ValueError):
            simple_root_gram(kind, rank)
    with pytest.raises(ValueError, match="positive definite"):
        principal(np.array([[2.0, 0.0], [0.0, -1.0]]))
    with pytest.raises(ValueError, match="mu_a"):
        principal(np.array([[1.0, 1.2], [1.2, 2.0]]))                  # positive definite, mu_2 < 0


def test_sum_of_squares_takes_the_symmetric_part():
    """With a Q that is not symmetric the derivatives are those of V all the same."""
    from eym_index_solver import sum_of_squares
    r = np.random.default_rng(4)
    Q, a, w = r.normal(size=(2, 3, 3)), r.normal(size=2), r.normal(size=3)
    pot = sum_of_squares(Q, a, 0.3)
    assert abs(pot(w)[0] - 0.3 * sum((a[j] - w @ Q[j] @ w) ** 2 for j in range(2))) < 1e-13
    c = check_model(Model("not symmetric", np.ones(3), pot, np.zeros(3)))
    assert c['dV'] < 1e-8 and c['ddV'] < 1e-8


def _gl(n, i, j):
    E = np.zeros((n, n), complex)
    E[i, j] = 1.0
    return E


def test_from_matrices_inputs():
    """Z is tested, dependent generators are refused, the two vacuum messages differ, and
    info['vacuum'] says how the vacuum was got."""
    L0 = np.diag([2.0, 0.0, -2.0]).astype(complex)
    e1, e2 = _gl(3, 0, 1), _gl(3, 1, 2)
    M = from_matrices(L0, [e1, e2], 1.0)
    assert M.info['vacuum'] == 'searched' and from_matrices(L0, [e1, e2], 1.0, vac=M.vac).info['vacuum'] == 'given'
    with pytest.raises(ValueError, match="the given vac is not a vacuum"):
        from_matrices(L0, [e1, e2], 1.0, vac=1.1 * M.vac)
    with pytest.raises(ValueError, match="smallest V reached was 1.25e-01"):      # min V = 1/8 by hand: no vacuum
        from_matrices(np.diag([2 / 3, 2 / 3, -4 / 3]).astype(complex), [_gl(3, 0, 2), _gl(3, 1, 2)], 1.0)
    with pytest.raises(ValueError, match="linearly dependent"):
        from_matrices(L0, [e1, e2, e1 + e2], 1.0)
    with pytest.raises(ValueError, match="not anti-Hermitian"):
        from_matrices(L0, [e1, e2], 1.0, Z=[L0])
    with pytest.raises(ValueError, match="does not commute"):
        from_matrices(L0, [e1, e2], 1.0, Z=[e1 - e1.conj().T])
    with pytest.raises(ValueError, match="scale has 3 entries"):
        from_matrices(L0, [e1, e2], 1.0, scale=[1.0, 2.0, 3.0])
    Mk = from_matrices(L0, [e1 + 0.3 * e2, 0.5 * e1 + e2], 0.7, scale=[1.3, 0.6])   # not orthogonal: the kin branch
    Gk = 0.7 * np.array([[1.09, 0.8], [0.8, 1.25]]) * np.outer([1.3, 0.6], [1.3, 0.6]) / (0.5 * 0.7 * 8.0)
    assert Mk.kin is not None and np.max(np.abs(Mk.kin(Mk.vac)[0] - Gk)) < 1e-14 and max(check_model(Mk).values()) < 1e-8
    Zd = np.diag([1j, -2j, 1j])                                        # a phase of both fields: no generator on real w
    assert from_matrices(L0, [e1, e2], 1.0, Z=[Zd]).J is None
    Mc = from_matrices(L0, [e1, e2, 1j * e1, 1j * e2], 1.0, Z=[Zd])    # on the complex fields it is a rotation
    assert Mc.J is not None and check_model(Mc)['symmetry'] < 1e-12


def test_from_matrices_sun_principal():
    """SU(N), Lambda_0 = diag(N-1, N-3, ..., 1-N), fields on the simple root vectors E_{j,j+1} (unit-origin scale)."""
    for N in (2, 3, 4):
        L0 = np.diag(np.arange(N - 1, -N, -2)).astype(complex)
        gam = np.array([j * (N - j) for j in range(1, N)], float)
        M = from_matrices(L0, [_gl(N, j, j + 1) for j in range(N - 1)], 1.0, scale=np.sqrt(gam), residual=True)
        S = sun_principal(N)
        W = rng.uniform(-1.5, 1.5, (60, N - 1))
        assert np.max(np.abs(M.pot(W)[0] - S.pot(W)[0])) < 1e-13 and np.allclose(M.g, S.g, atol=1e-15)
        assert abs(M.mass_unit - S.mass_unit) < 1e-13 and M.J is None


def test_from_matrices_finds_the_symmetry_and_complex_fields():
    """SU(2) with one complex field: an O(2) symmetry rotates (Re w, Im w), and V depends on |w| only."""
    from eym_index_solver.lie import complexify
    M = from_matrices(np.diag([1.0, -1.0]).astype(complex), complexify([_gl(2, 0, 1)]), 1.0, residual=True)
    assert np.shape(M.J) == (2, 2) and abs(M.J[0, 1] + M.J[1, 0]) < 1e-14 and abs(M.J[0, 1]) > 0.5
    W = rng.uniform(-1.5, 1.5, (40, 2))
    r = np.linalg.norm(W, axis=1)
    assert np.max(np.abs(M.pot(W)[0] - su2_model().pot(r[:, None])[0])) < 1e-13


def test_slice_defect_and_the_warning():
    """SU(4) with Lambda_0 = diag(2, 0, -2, 0), V_2 spanned by E_12, E_14, E_23, E_43.  The real slice of all four is a
    consistent truncation; without one generator it is not, and a generator of weight 4 is not in V_2."""
    from eym_index_solver.lie import slice_defect
    from eym_index_solver.model import InconsistentSliceWarning
    L0 = np.diag([2.0, 0.0, -2.0, 0.0]).astype(complex)
    full = [_gl(4, 0, 1), _gl(4, 0, 3), _gl(4, 1, 2), _gl(4, 3, 2)]
    assert max(slice_defect(L0, full).values()) < 1e-13
    assert slice_defect(L0, full[:3])['gradient'] > 0.1 and slice_defect(L0, full[:3])['weight'] == 0.0
    assert abs(slice_defect(L0, full + [_gl(4, 0, 2)])['weight'] - 2.0) < 1e-14
    M = from_matrices(L0, full, 0.25)
    assert check_model(M)['slice'] < 1e-13 and M.info['slice_defect']['gradient'] < 1e-13
    with pytest.warns(InconsistentSliceWarning):
        bad = from_matrices(L0, full[:3], 0.25)
    assert check_model(bad)['slice'] > 0.1
    with pytest.raises(ValueError):
        from_matrices(L0, full[:3], 0.25, slice_check="raise")
    assert from_matrices(L0, full[:3], 0.25, slice_check="off").info['slice_defect'] is None


def test_vacuum_search_when_all_ones_is_not_a_vacuum():
    """SU(4) [2,2]: Lambda_0 = diag(1, -1, 1, -1), V_2 spanned by E_12, E_14, E_32, E_34.  Lambda_+ is a 2 x 2 block M
    and the vacua are the orthogonal M, so all ones (a block of rank 1) is not one, and Gauss-Newton from it stalls."""
    from eym_index_solver.lie import vacua
    L0 = np.diag([1.0, -1.0, 1.0, -1.0]).astype(complex)
    E = [_gl(4, 0, 1), _gl(4, 0, 3), _gl(4, 2, 1), _gl(4, 2, 3)]
    M = from_matrices(L0, E, 0.5, residual=True)
    c = check_model(M)
    assert c['vacuum'] < 1e-14 and c['slice'] < 1e-13 and c['normalisation'] < 1e-14 and c['symmetry'] < 1e-12, c
    block = M.vac.reshape(2, 2)
    assert np.max(np.abs(block @ block.T - np.eye(2))) < 1e-12 and M.pot(np.ones(4))[0] > 0.1
    V = vacua(M, count=5)
    assert len(V) == 5 and max(float(M.pot(v)[0]) for v in V) < 1e-20
    assert all(np.max(np.abs(v.reshape(2, 2) @ v.reshape(2, 2).T - np.eye(2))) < 1e-12 for v in V)
    with pytest.raises(ValueError, match="no zero of V"):          # one field of SU(3) [3]: no regular origin on it
        from_matrices(np.diag([2.0, 0.0, -2.0]).astype(complex), [_gl(3, 0, 1)], 1.0, slice_check="off")


def test_mesh_helpers():
    """Graded meshes, refinement near a point, and transfer between meshes."""
    from eym_index_solver import graded_mesh, refine_near, transfer
    m = graded_mesh([-14.0, -2.0, 3.0, 22.0], [1.0, 0.25, 1.0], 6)
    assert m.nel == 12 + 20 + 19 and m.edges[0] == -14.0 and m.edges[-1] == 22.0
    assert abs(m.h.min() - 0.25) < 1e-14 and abs(m.h.max() - 1.0) < 1e-14 and m.p == 6
    with pytest.raises(ValueError):
        graded_mesh([0.0, 1.0], [0.5, 0.5])
    m0 = uniform_mesh(-12.0, 14.0, 0.5, 6)
    m1 = refine_near(m0, 0.3, factor=4, half=1.0)
    assert m1.nel == m0.nel + 3 * 5 and set(np.round(m0.edges, 12)) <= set(np.round(m1.edges, 12))
    f = np.stack([np.sin(m0.xi), np.cos(m0.xi)], 1)
    x = np.linspace(-12.0, 14.0, 999)
    assert np.max(np.abs(m1.interp(transfer(m0, f, m1), x) - m0.interp(f, x))) < 1e-13       # exact on a refinement


def test_observables_reproduce_the_stored_values_of_track_04():
    """N_min and the origin coefficient of the first two Bartnik-McKinnon solutions, against the values printed by track
    04's regenerate_mass_tables.py (its type-1 states are these solutions): N_min 2.42384e-01 and 3.50591e-02,
    c = -0.453716273 and -0.651725526.  Also the zero positions and the turns of a complex field."""
    from eym_index_solver import n_min, origin_coefficients, phase_turns, schwarzschild, zero_positions, zeros
    half = 2.0 * np.pi / np.sqrt(3.0)
    for n, (N_ref, c_ref) in {1: (2.42384e-01, -0.453716273), 2: (3.50591e-02, -0.651725526)}.items():
        mesh = mesh_for(n, half)
        sy = System(su2_model(), mesh)
        st, ok, _ = sy.ef_search(sy.make_state(kink_profile(mesh.xi, (np.arange(n) - 0.5 * (n - 1)) * half + 0.3)[:, None]), n)
        assert ok
        v, x = n_min(mesh, st, where=True)
        assert abs(v / N_ref - 1.0) < 3e-6 and v == n_min(mesh, st) and mesh.edges[0] < x < mesh.edges[-1]
        assert v <= np.min(schwarzschild(mesh, st)[1]) + 1e-12
        c = origin_coefficients(mesh, st, [1.0])
        assert c.shape == (1,) and abs(c[0] - c_ref) < 2e-9
        assert abs(origin_coefficients(mesh, st, [1.0], window=(1e-2, 1e-1), terms=5)[0] - c[0]) < 1e-9
        zp = zero_positions(mesh, st.w[:, 0])
        assert len(zp) == n == zeros(st.w[:, 0]) and np.max(np.abs(mesh.interp(st.w[:, 0], zp))) < 1e-12
    with pytest.raises(ValueError):
        origin_coefficients(mesh, st, [1.0], window=(1e-30, 1e-29))
    m = uniform_mesh(-10.0, 10.0, 0.5, 6)                         # a complex field that passes its zero by: one half turn
    turns, low = phase_turns(m, np.tanh(m.xi), 0.1 / np.cosh(m.xi))
    assert abs(abs(turns) - 1.0) < 1e-5 and abs(low - 0.1) < 1e-6   # the ends are 0.1 / cosh(10) off the real axis
    turns, low = phase_turns(m, 1.0 + 0.0 * m.xi, 0.3 * np.tanh(m.xi))
    assert abs(turns - 2.0 * np.arctan(0.3) / np.pi) < 1e-6


def test_origin_coefficients_with_an_even_spin():
    """In SU(3) the fields hold l = 1, which starts with r^2, and l = 2, which starts with
    r^3.  The r^2 terms are those of l = 1, so the two fields have the same coefficient, whatever the solution is
    (-0.537655 for one with a zero in each field; a fit in r^2 alone gave -0.538799 and -0.536511).  The same for the
    three fields of an SU(4) solution that is not symmetric under the mirror."""
    from eym_index_solver import origin_coefficients
    mesh = uniform_mesh(-14.0, 20.0, 0.5, 8)
    for N, starts, index, nodes in ((3, ([-0.8], [0.9]), 2, [1, 1]), (4, ([0.3], [0.3], []), 2, [1, 1, 0])):
        sy = System(sun_principal(N), mesh)
        st, ok, _ = sy.ef_search(sy.make_state(np.stack([kink_profile(mesh.xi, c) for c in starts], 1)), index)
        vac = np.round(st.w[0])
        x = np.linspace(-9.0, 1.0, 4001)
        r = np.exp(x) * mesh.interp(st.phi, x) ** 2
        at = int(np.argmin(np.abs(r - 0.05)))
        dev = (mesh.interp(st.w, x[[at]])[0] * vac - 1.0) / r[at] ** 2      # c_a + (r^3 term) r + ...
        assert ok and np.all(np.abs(vac) == 1.0) and np.ptp(dev) > 5e-3     # l = 2 is there
        c = origin_coefficients(mesh, st, vac) * vac
        assert np.ptp(c) < 1e-8 and abs(np.mean(dev) - c[0]) < 0.05
        assert np.max(np.abs(origin_coefficients(mesh, st, vac, window=(3e-3, 2e-2)) * vac - c)) < 1e-6
        assert [zeros(st.w[:, a]) for a in range(N - 1)] == nodes and (N == 4 or abs(c[0] + 0.537655) < 1e-6)
    # what the inner end of this short mesh costs: SU(2), n = 2, known value 0.6517255256 (BFM)
    sy = System(su2_model(), mesh)
    st, ok, _ = sy.ef_search(sy.make_state(kink_profile(mesh.xi, [-1.5, 2.1])[:, None]), 2)
    assert ok and abs(abs(origin_coefficients(mesh, st, np.round(st.w[0]))[0]) - 0.6517255256) < 5e-7


def test_transverse_blocks_of_embedded_su2():
    """Spin-l counts of the first two Bartnik-McKinnon solutions against known values
    (nu_l = [1, 1, 0, 0, 0] and [2, 2, 1, 1, 1] for l = 0..4), and the same counts from the model: embedded in SU(3) and
    SU(4), the block transverse to u_1 = ... = u_{N-1} is decoupled to rounding, its negative count is nu_2 + ... +
    nu_{N-1}, the index is the SU(2) index plus that count, and its lowest eigenvalue is an eigenvalue of the full system."""
    from eym_index_solver import State, spectra as sp
    E = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    T = sp.complement(E, np.array([0.5, 2.0, 1.0]))
    G = np.diag([0.5, 2.0, 1.0])
    assert T.shape == (3, 1) and np.max(np.abs(E.T @ G @ T)) < 1e-14 and abs((T.T @ G @ T).item() - 1.0) < 1e-14
    half = 2.0 * np.pi / np.sqrt(3.0)
    for n, nu in {1: [1, 1, 0, 0, 0], 2: [2, 2, 1, 1, 1]}.items():
        mesh = mesh_for(n, half)
        sy = System(su2_model(), mesh)
        st, ok, _ = sy.ef_search(sy.make_state(kink_profile(mesh.xi, (np.arange(n) - 0.5 * (n - 1)) * half + 0.3)[:, None]), n)
        assert ok and [sp.spin_l_negatives(mesh, st, l) for l in range(5)] == nu
        assert sp.spin_l_negatives(mesh, st, L=6.0) == nu[2]
        for N in (3, 4):
            big = sun_principal(N)
            sN = System(big, mesh)
            stN = State(st.phi, st.chi, np.repeat(st.w, N - 1, axis=1))
            T = sp.complement(np.ones((N - 1, 1)), big.g)
            blk = sp.block(sN, stN, T)
            assert sp.coupling(sN, stN, T) < 1e-11
            assert blk.negatives() == sum(nu[2:N]) and sN.index(stN) == n + blk.negatives()
            lam = blk.spectrum(1)
            full = sN.spectrum(stN, k=n + sum(nu[2:N]) + 3, sigma=-8.0)
            assert all(np.min(np.abs(full - x)) < 1e-7 for x in lam)
            assert blk.negatives(shift=float(lam[0]) + 1e-6) == 1 and blk.negatives(shift=float(lam[0]) - 1e-6) == 0
            out = sp.split(sN, stN, dict(transverse=T, inside=np.ones((N - 1, 1)) / np.sqrt(np.sum(big.g))))
            assert out['transverse'] == blk.negatives()
            assert out['coupling'] > 1e-3                         # the direction of w itself moves the metric


def test_constrained_system_on_su2():
    """The first Bartnik-McKinnon solution with its negative mode held by a multiplier: the constrained index is 0 and
    the lowest constrained eigenvalue is the second eigenvalue of the solution; along the scan the slope (dM/da)/a tends
    to the eigenvalue; arclength continuation passes the fold in the amplitude."""
    from eym_index_solver.bordered import Constrained, gauge_functionals, weight_functional
    mesh = uniform_mesh(-14.0, 22.0, 0.5, 8)
    sy = System(su2_model(), mesh)
    st, ok, _ = sy.ef_search(sy.make_state(kink_profile(mesh.xi, [0.3])[:, None]), 1)
    lam, vec = sy.spectrum(st, k=3, vectors=True)
    v = vec[:, 2:, 0]
    norm = np.sqrt(np.sum(weight_functional(sy, st, v) * v))
    v = v / norm
    b = weight_functional(sy, st, v)
    assert ok and abs(np.sum(b * v) - 1.0) < 1e-12 and gauge_functionals(sy, st).shape == (0, mesh.n, 1)
    con = Constrained(sy, st, b)
    assert sy.index(st) == 1 and con.index(st) == 0 and Constrained(sy, st, np.zeros((0, mesh.n, 1))).index(st) == 1
    assert abs(con.spectrum(st, k=2, sigma=-0.5)[0] - lam[1]) < 1e-8
    assert con.index(st, lam[1] + 1e-6) == 1 and con.index(st, lam[1] - 1e-6) == 0
    slopes = []
    for sign in (1.0, -1.0):
        pts = con.scan([sign * 0.01, sign * 0.02], v)
        assert len(pts) == 2
        s1, c1, a1 = pts[0]
        assert abs(con.amplitudes(s1)[0] - sign * 0.01) < 1e-12 and con.residual(s1, c1) < 1e-10
        assert sy.mass(s1) < sy.mass(st)                           # the mass falls on both sides of a negative mode
        slopes.append(-2.0 * c1[0] / a1[0])
    assert abs(0.5 * sum(slopes) / lam[0] - 1.0) < 2e-3            # the odd term cancels between the two sides
    pts = con.scan([0.05, 0.1], v)
    more, why = con.follow(pts[0], pts[1], nmax=12)
    amps = [float(a[0]) for _, _, a in more]
    assert why == 'steps' and len(more) == 12 and max(amps) > 0.45 and amps[-1] < max(amps) - 0.1   # a fold in a
    assert all(con.residual(s, c) < 1e-9 and abs(con.amplitudes(s)[0] - a[0]) < 1e-10 for s, c, a in more)
    stopped, why = con.follow(pts[0], pts[1], nmax=12, stop=lambda s, c, a: a[0] > 0.2)
    assert why == 'stopped' and stopped[-1][2][0] > 0.2 and len(stopped) < 12


def test_crossing_with_a_fold_of_the_amplitude_between_the_points():
    """A known answer: with the functional cos t b_1 + sin t b_2 of the two lowest modes of
    the first Bartnik-McKinnon solution the path goes through the solution, where the multiplier vanishes, and for
    tan(t)^2 = -lambda_2 / lambda_1 the amplitude has its fold exactly there.  `crossing` finds the solution from points
    on both sides, near and far, with the fold there, close by or absent.  (Solving at the amplitude of the chord point
    it returned a point at a distance of 0.03 to 0.15 from it, without a warning.)"""
    from eym_index_solver.bordered import Constrained, weight_functional
    mesh = uniform_mesh(-14.0, 20.0, 0.5, 8)
    sy = System(su2_model(), mesh)
    st, ok, _ = sy.ef_search(sy.make_state(kink_profile(mesh.xi, [0.3])[:, None]), 1)
    st, ok2 = sy.newton(st)
    lam, vec = sy.spectrum(st, k=2, vectors=True)
    v = [vec[:, 2:, j] / np.sqrt(np.sum(weight_functional(sy, st, vec[:, 2:, j]) * vec[:, 2:, j])) for j in range(2)]
    b = [weight_functional(sy, st, x) for x in v]
    fold = float(np.arctan(np.sqrt(-lam[1] / lam[0])))
    assert ok and ok2 and lam[0] < 0 < lam[1] and abs(fold - 0.982683) < 1e-4
    zero = (st, np.zeros(1), np.zeros(1))
    for angle in (fold, fold + 0.01, 0.0):
        con = Constrained(sy, st, np.cos(angle) * b[0] + np.sin(angle) * b[1])
        tan = np.cos(angle) / lam[0] * v[0] + np.sin(angle) / lam[1] * v[1]                  # the path near the solution
        ta = float(np.sum(con.b[0] * tan))
        length = np.sqrt(np.sum(tan ** 2) + ta ** 2)
        tan, ta, sides = tan / length, ta / length, []
        for ds in (-0.1, 0.1):
            w = st.w + ds * tan
            s, c, a, good, _ = con.arc_step(sy.make_state(w, st.phi), np.zeros(1), np.array([ds * ta]), 0, tan, ta, w, ds * ta)
            more, _ = con.follow(zero, (s, c, a), nmax=4)
            assert good and len(more) == 4
            sides.append([(s, c, a)] + more)
        for i, j in ((0, 0), (3, 1)):
            pa, pb = sides[0][i], sides[1][j]
            assert pa[1][0] * pb[1][0] < 0 and max(np.max(np.abs(p[0].w - st.w)) for p in (pa, pb)) > 0.01
            s, c, a = con.crossing(pa, pb)
            assert np.max(np.abs(s.w - st.w)) < 1e-9 and abs(c[0]) < 1e-11 and abs(a[0]) < 1e-9, (angle, i, j)
            assert sy.residual(s) < 1e-9
    with pytest.raises(ValueError):
        con.crossing(sides[0][0], sides[0][1])                    # the multiplier has one sign at the two points

    # an end point that is itself a solution: the sign of its multiplier is rounding, and the point is the answer
    known, other = sy.newton(st)[0], sides[1][1]
    for rounding in (1e-14, -1e-14, 0.0):
        end = (known, np.array([rounding]), con.amplitudes(known))
        for two in ((end, other), (other, end)):
            s, c, a = con.crossing(*two)
            assert np.array_equal(s.w, known.w) and c[0] == rounding and abs(a[0]) < 1e-9

    # two functionals, the second one free and the first held at an amplitude that no solution has: the point where the
    # second multiplier vanishes is the one that the first functional alone gives at this amplitude, with the same c[0]
    alone, both = Constrained(sy, st, b[0]), Constrained(sy, st, np.array([b[0], b[1]]))
    known, c_known, done, _ = alone.solve(st, np.zeros(1), np.array([0.05]))
    at = both.amplitudes(known)
    ends = [both.solve(known, np.array([c_known[0], 0.0]), at + np.array([0.0, d])) for d in (-0.03, 0.04)]
    assert done and all(e[2] for e in ends) and abs(c_known[0]) > 1e-4
    s, c, a = both.crossing(*[(e[0], e[1], at + np.array([0.0, d])) for e, d in zip(ends, (-0.03, 0.04))], free=1)
    assert np.max(np.abs(s.w - known.w)) < 1e-9 and abs(c[1]) < 1e-11 and abs(c[0] - c_known[0]) < 1e-9

    def two_pieces(s, c, a, *rest):
        """In place of `arc_step`: always the multiplier of the nearer end, as if no piece of the path joined them."""
        near = pa if abs(a[0] - pa[2][0]) < abs(a[0] - pb[2][0]) else pb
        return s, near[1], a, True, 1
    con.arc_step = two_pieces
    with pytest.raises(RuntimeError, match="jumps"):
        con.crossing(pa, pb)


def test_mass_defect_for_su2_and_for_a_throat_of_su3():
    """limit - M from its own equation.  SU(2): 1 - M_n for n = 1, 2, 3 against the tower of the solver article
    (article/data/bm_tower_n200.json: 0.17135301786850454, 0.028654505680673875, 0.004683527815165551, from the SU(2)
    function, which leaves out a term of relative size 1e-10 at the outer end) and against the subtraction, which is still
    exact to 1e-12 there.  SU(3), node classes (1,0) and (2,0): the throat is u = (0, 1/sqrt 2) with limit mass
    sqrt(3)/2, not w = 0, and the function agrees with the subtraction."""
    from eym_index_solver import limit_mass, mass_defect
    half = 2.0 * np.pi / np.sqrt(3.0)
    su2 = su2_model()
    assert abs(limit_mass(su2) - 1.0) < 1e-15
    for n, ref in {1: 0.17135301786850454, 2: 0.028654505680673875, 3: 0.004683527815165551}.items():
        mesh = mesh_for(n, half)
        sy = System(su2, mesh)
        st, ok, _ = sy.ef_search(sy.make_state(kink_profile(mesh.xi, (np.arange(n) - 0.5 * (n - 1)) * half + 0.3)[:, None]), n)
        d = mass_defect(su2, mesh, st)
        assert ok and abs(d / ref - 1.0) < 1e-9 and abs(d - (1.0 - sy.mass(st))) < 1e-12
        assert abs(mass_defect(su2, mesh, st, su2.vac) + sy.mass(st)) < 1e-9        # at a vacuum the limit mass is 0
    su3 = sun_principal(3)
    s3 = System(su3, mesh)                                        # the last solution embedded in SU(3): throat w = 0
    st3, ok3 = s3.newton(s3.make_state(np.repeat(st.w, 2, axis=1), st.phi))
    assert ok3 and abs(mass_defect(su3, mesh, st3) - d) < 1e-12
    u0, om, two_v = throat([0], su3)
    assert np.allclose(u0, [0.0, np.sqrt(0.5)]) and abs(limit_mass(su3, u0) - np.sqrt(0.75)) < 1e-14
    for n in (1, 2):
        mesh = mesh_for(n, float(np.pi / om[0]))
        sy = System(su3, mesh)
        c = (np.arange(n) - 0.5 * (n - 1)) * float(np.pi / om[0]) + 0.3
        st, ok, _ = sy.ef_search(sy.make_state(np.stack([kink_profile(mesh.xi, c), np.ones(mesh.n)], 1)), n)
        assert ok and (zeros(st.w[:, 0]), zeros(st.w[:, 1])) == (n, 0)
        d = mass_defect(su3, mesh, st, u0)
        assert d > 0 and abs(d - (np.sqrt(0.75) - sy.mass(st))) < 1e-12
    with pytest.raises(ValueError):
        mass_defect(su3, mesh, st, np.array([0.3, 0.9]))          # not a critical point of V


# ------------------------------------------------------------------------------------------------------------ numerics
def test_mesh_refine_and_widen():
    m = uniform_mesh(-4.0, 6.0, 0.5, 5)
    r = refine(m)
    f = np.sin(m.xi)
    assert r.nel == 2 * m.nel and np.max(np.abs(m.interp(f, r.xi) - np.sin(r.xi))) < 1e-4
    assert np.array_equal(r.edges[::2], m.edges) and np.allclose(r.edges[1::2], 0.5 * (m.edges[:-1] + m.edges[1:]), atol=1e-15)
    w, g = widen(m, np.column_stack([f, np.cos(m.xi)]), a=-6.2, b=7.0)
    assert w.edges[0] <= -6.2 and w.edges[-1] >= 7.0 and np.allclose(np.diff(w.edges), 0.5)
    inside = (w.xi >= m.edges[0]) & (w.xi <= m.edges[-1])
    assert np.allclose(g[w.xi < -4.0, 0], np.sin(-4.0)) and np.max(np.abs(g[inside, 1] - np.cos(m.xi))) < 1e-12


def test_mesh_for():
    """[-L, L] in whole elements, L at least tail + n half_wave / 2 and less than h / 2 more; for su2_model the
    half-wave pi / omega of its throat is 2 pi / sqrt 3."""
    half = np.pi / throat([0], su2_model())[1][0]
    assert abs(half - 2.0 * np.pi / np.sqrt(3.0)) < 1e-14
    for n, tail, h, p in ((0, 22.0, 0.5, 10), (1, 22.0, 0.5, 10), (7, 10.0, 0.25, 6), (200, 22.0, 0.5, 10)):
        m = mesh_for(n, half, tail, h, p)
        L = tail + 0.5 * half * n
        assert m.p == p and np.allclose(np.diff(m.edges), h) and m.edges[0] == -m.edges[-1]
        assert L <= m.edges[-1] < L + 0.5 * h


def _bm1():
    sy = System(su2_model(), uniform_mesh(-10.0, 14.0, 0.5, 6))
    st, ok = sy.newton(sy.make_state(kink_profile(sy.mesh.xi, [0.0])[:, None]))
    assert ok
    return sy, st


def test_sweep_against_dense_ldl():
    sy, st = _bm1()
    _, _, He = sy.grad_hess(st)
    s = sy.scaling(st)
    neg, part = sy.negative_count(He, s, partial=True)
    K = np.zeros((sy.N, sy.N))
    np.add.at(K, (sy.I, sy.Jc), sy.scaled(He, s))
    assert neg == inertia_dense(K)[0]
    assert neg - sy.mesh.n == 1 == sy.index(st)


def test_throat_matches_the_principal_formula():
    """The generic throat (Newton on dV) against the closed form x_j = 1 (j in Z), (C x)_j = 0 (j not in Z); the
    frequency is NaN for the fields outside Z."""
    for N, Z in ((3, [0]), (4, [0]), (4, [1]), (4, [0, 2]), (5, [1, 2])):
        model = sun_principal(N)
        q2, gam = model.info['q2'], model.g * model.info['q2']
        C = np.diag(gam ** 2)
        for a in range(N - 2):
            C[a, a + 1] = C[a + 1, a] = -0.5 * gam[a] * gam[a + 1]
        Y = [j for j in range(N - 1) if j not in Z]
        x = np.ones(N - 1)
        x[Y] = np.linalg.solve(C[np.ix_(Y, Y)], -C[np.ix_(Y, Z)] @ np.ones(len(Z)))
        kap = (C @ x) / gam
        u0, om, v2 = throat(Z, model)
        assert np.max(np.abs(u0 - np.sqrt(np.maximum(1 - x, 0)))) < 1e-13
        assert np.all(kap[Z] > 0.25) and np.max(np.abs(om[Z] - np.sqrt(kap[Z] - 0.25))) < 1e-12
        assert np.all(np.isnan(om[Y])) and abs(v2 - x @ C @ x / q2) < 1e-13
        c, kappa, modes, v2m = throat_modes(Z, model)
        assert np.allclose(np.sort(kappa), np.sort(kap[Z]), atol=1e-12) and abs(v2m - v2) < 1e-14


def test_follow_the_coupling_homotopy():
    """The embedded Bartnik-McKinnon solution of SU(3) exists for every coupling s: followed from s = 1 to s = 0 it
    arrives, with the BM mass all the way (sun_principal keeps it a solution)."""
    mesh = uniform_mesh(-8.0, 12.0, 0.7, 6)
    sy = System(sun_principal(3), mesh)
    st, ok = sy.newton(sy.make_state(np.repeat(kink_profile(mesh.xi, [0.3])[:, None], 2, 1)))
    assert ok
    br, fate, end = follow(lambda s: sun_principal(3, s), mesh, st.w, 1.0, 0.0, ds=0.1, ds_max=0.4)
    assert fate == 'reached' and abs(br.pts[-1]['lam']) < 1e-12
    assert max(abs(q['M'] - br.pts[0]['M']) for q in br.pts) < 1e-9


def test_follow_returns_at_a_fold_and_ends_where_the_family_ends():
    """The asymmetric (1,1) solution of SU(3), index 2, followed in the coupling from s = 1
    towards 0 turns at a fold and comes back to s = 1 as its mirror image: fate 'returned'.  The same on a family that
    raises outside [0, 1]: the branch ends at s = 1 itself.  A family that ends on the way raises its own error."""
    mesh = uniform_mesh(-10.0, 14.0, 0.5, 6)
    sy = System(sun_principal(3), mesh)
    st, ok, _ = sy.ef_search(sy.make_state(np.stack([kink_profile(mesh.xi, [-1.0]), kink_profile(mesh.xi, [1.0])], 1)), 2)
    assert ok and sy.index(st) == 2 and np.max(np.abs(st.w[:, 0] - st.w[:, 1])) > 0.1

    def inside(lo):
        def family(s):
            if not lo <= s <= 1.0:
                raise ValueError(f"coupling {s} outside [{lo}, 1]")
            return sun_principal(3, s)
        return family

    br, fate, end = follow(lambda s: sun_principal(3, s), mesh, st.w, 1.0, 0.0)
    turn = min(q['lam'] for q in br.pts)
    assert fate == 'returned' and 0.0 < turn < 0.5 and max(q['lam'] for q in br.pts) > 1.0
    assert np.max(np.abs(end.w - st.w[:, ::-1])) < 1e-7 and abs(sy.mass(end) - sy.mass(st)) < 1e-10
    br2, fate2, end2 = follow(inside(0.0), mesh, st.w, 1.0, 0.0)
    assert fate2 == 'returned' and br2.pts[-1]['lam'] == 1.0 and max(q['lam'] for q in br2.pts) == 1.0
    assert abs(min(q['lam'] for q in br2.pts) - turn) < 1e-6 and np.max(np.abs(end2.w - st.w[:, ::-1])) < 1e-7
    with pytest.raises(ValueError, match="outside"):                   # the family ends at 0.5, before the fold
        follow(inside(0.5), mesh, st.w, 1.0, 0.0)
    s5 = System(sun_principal(3, 0.5), mesh)                           # to the end of the interval: 'reached'
    bm, okb = s5.newton(s5.make_state(np.repeat(kink_profile(mesh.xi, [0.3])[:, None], 2, 1)))
    br3, fate3, end3 = follow(inside(0.0), mesh, bm.w, 0.5, 1.0, ds=0.1, ds_max=0.4)
    assert okb and fate3 == 'reached' and br3.pts[-1]['lam'] == 1.0 and sy.residual(end3) < 1e-10
    r3 = follow(lambda s: sun_principal(3, s), mesh, st.w, 1.0, 0.0, nmax=3)
    r4 = follow(lambda s: sun_principal(3, s), mesh, st.w, 1.0, 0.0, ds=1e-6, ds_min=1e-5)
    assert r3[1] == 'stopped' and r3[2] is None and r4[1] == 'stopped' and r4[2] is None


def test_catalogue_round_trip(tmp_path):
    """Two SU(3) solutions come back exactly (mass, index, fields, edges); stems with a dot, the
    loaded document as a header, NumPy numbers in the records."""
    mesh = uniform_mesh(-10.0, 14.0, 0.5, 6)
    model = sun_principal(3)
    sy = System(model, mesh)
    sols, fields = [], {}
    for i, c in enumerate(([0.3], [0.0])):
        st, ok, _ = sy.ef_search(sy.make_state(np.stack([kink_profile(mesh.xi, c), np.ones_like(mesh.xi)], 1)), 1)
        sols.append(dict(id=i, M=sy.mass(st), index=sy.index(st), nodes=np.int64(zeros(st.w[:, 0]))))
        fields[i] = (mesh, st)
    catalogue.write(tmp_path / "cat", dict(model="SU(3)", fields=["u1", "u2"]), sols, fields)
    doc, z = catalogue.load(tmp_path / "cat")
    assert doc['format'] == catalogue.FORMAT and doc['model'] == "SU(3)" and doc['fields'] == ["u1", "u2"]
    for d in doc['solutions']:
        mesh2, st2 = catalogue.state(z, d['id'])
        s2 = System(model, mesh2)
        assert s2.mass(st2) == d['M'] and s2.index(st2) == d['index'] == 1 and d['nodes'] == 1
        assert np.array_equal(st2.w, fields[d['id']][1].w) and np.array_equal(mesh2.edges, mesh.edges)
    catalogue.write(tmp_path / "run.v1", dict(model="A"), sols[:1], {0: fields[0]})
    catalogue.write(tmp_path / "run.v2", dict(model="B"), sols[:1], {0: fields[0]})
    assert sorted(q.name for q in tmp_path.iterdir() if q.name.startswith("run")) == [
        "run.v1.json", "run.v1_fields.npz", "run.v2.json", "run.v2_fields.npz"]
    assert catalogue.load(tmp_path / "run.v1")[0]['model'] == "A" and catalogue.load(tmp_path / "run.v2")[0]['model'] == "B"
    catalogue.write(tmp_path / "again", doc, doc['solutions'], fields)             # the loaded document as the header
    assert catalogue.load(tmp_path / "again")[0] == doc


def _package_modules():
    return {f.stem for f in (ROOT / "eym_index_solver").glob("*.py")} - {"__init__"}


def _article_use(folder):
    """{module: names} of eym_index_solver that the scripts under `folder` import, or reach through a module alias."""
    import eym_index_solver as pkg
    modules, use = _package_modules(), {}
    for f in sorted(folder.rglob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        alias, whole = {}, set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    parts = a.name.split(".")
                    if parts[0] != "eym_index_solver":
                        continue
                    assert len(parts) == 1 or (len(parts) == 2 and a.asname), (f.name, a.name)
                    if len(parts) == 2:
                        alias[a.asname] = parts[1]
                    else:                                       # import eym_index_solver
                        whole.add(a.asname or a.name)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                parts = node.module.split(".")
                if parts[0] != "eym_index_solver":
                    continue
                for a in node.names:
                    if len(parts) == 2:
                        use.setdefault(parts[1], set()).add(a.name)
                    elif a.name in modules:                     # from eym_index_solver import search as cs
                        alias[a.asname or a.name] = a.name
                    else:                                       # a name that the package re-exports
                        use.setdefault(getattr(pkg, a.name).__module__.split(".")[-1], set()).add(a.name)
        for m in alias.values():
            use.setdefault(m, set())
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)):
                continue
            if node.value.id in alias:
                use[alias[node.value.id]].add(node.attr)
            elif node.value.id in whole and not node.attr.startswith("__"):     # eym_index_solver.name
                home = node.attr if node.attr in modules else getattr(pkg, node.attr).__module__.split(".")[-1]
                use.setdefault(home, set()).update(set() if node.attr in modules else {node.attr})
    return use
