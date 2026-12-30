"""The pin of a continuous symmetry (pin.py): the penalty at node 0 and its complement.  About ten seconds.

The models are the real slices of Sp(2n) [2^n] and SO(2n) [2^n], built from explicit matrices: Lambda_+ = [[0, B], [0, 0]]
in n x n blocks with B real symmetric (Sp) or antisymmetric (SO), Lambda_0 = diag(1, -1), so that P is proportional to
|1 - B B^T|^2 and so(n) acts by conjugation.  In Sp the vacuum B = 1 is fixed by every generator; in SO(8) the vacuum, a
complex structure, is fixed by four of the six.  A solution with one block changed (the SU(2) solution in that block,
mass M_SU(2) / sqrt(n) or / sqrt(n / 2)) is moved by generators that fix the vacuum: the case that the penalty at node 0
does not hold.  The Sp solution with every block changed, B = w 1, is fixed by every generator: near it the symmetry
directions are not null vectors, and they must not be pinned.
"""
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from eym_index_solver import (Model, State, System, from_matrices, kink_profile, su2_model, uniform_mesh, zeros)
from eym_index_solver import landscape, pin

ROOT = Path(__file__).resolve().parents[2]
MESH = (-10.0, 14.0, 0.5, 6)


def block_model(kind, n, diagonal=False):
    """Sp(2n) [2^n] ('sp': B symmetric, vacuum 1) or SO(2n) [2^n] ('so': B antisymmetric, vacuum a complex structure).
    `diagonal` (for 'sp'): only the diagonal entries of B, which are n SU(2) fields with a common metric."""
    sign = 1.0 if kind == 'sp' else -1.0
    Bs, vac = [], []
    if kind == 'sp':
        for i in range(n):
            B = np.zeros((n, n)); B[i, i] = 1.0
            Bs.append(B); vac.append(1.0)
    for i in range(0 if diagonal else n):
        for j in range(i + 1, n):
            B = np.zeros((n, n)); B[i, j], B[j, i] = np.sqrt(0.5), sign * np.sqrt(0.5)
            Bs.append(B)
            vac.append(np.sqrt(2.0) if kind == 'so' and j == i + 1 and i % 2 == 0 else 0.0)
    E = []
    for B in Bs:
        X = np.zeros((2 * n, 2 * n), complex)
        X[:n, n:] = B
        E.append(X)
    L0 = np.diag(np.concatenate([np.ones(n), -np.ones(n)])).astype(complex)
    return from_matrices(L0, E, 1.0, name=f"{kind}({2 * n}) [2^{n}]", vac=np.array(vac), residual=not diagonal)


CASES = {'sp4': ('sp', 2, 1, 0, 1), 'sp6': ('sp', 3, 3, 0, 2), 'so8': ('so', 4, 6, 2, 2)}   # kind, n, generators, held, left


def one_block_start(model, sy, centres=(0.0,)):
    """The vacuum with the first non-zero field replaced by a profile with sign changes at `centres`."""
    w = np.tile(model.vac, (sy.mesh.n, 1)).astype(float)
    a = int(np.flatnonzero(model.vac)[0])
    w[:, a] = model.vac[a] * kink_profile(sy.mesh.xi, list(centres))
    return sy.make_state(w)


def su2_mass(nodes):
    sy = System(su2_model(), uniform_mesh(*MESH))
    c = (np.arange(nodes) - 0.5 * (nodes - 1)) * 3.6
    st, ok, _ = sy.ef_search(sy.make_state(kink_profile(sy.mesh.xi, c)[:, None]), nodes)
    assert ok
    return sy.mass(st)


def rotations(model, count, seed=1):
    J = pin.generators(model)
    rng = np.random.default_rng(seed)
    return [expm(np.tensordot(rng.normal(size=len(J)), J, 1)) for _ in range(count)]


# ------------------------------------------------------------------------------------------------------ the selection
def so3_model():
    L = np.zeros((3, 3, 3))
    for i, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
        L[i, a, b], L[i, b, a] = -1.0, 1.0
    return Model("so(3) on R^3", np.ones(3), None, np.array([0.0, 0.0, 1.0]), J=L)


def values_on_null(model, w, comp, ref, stiffness):
    """The matrix of condition (ii): the terms of the pin (rows of the penalty at node 0, then the complement) applied
    to a basis of the symmetry directions of w.  Returns (matrix, number of directions)."""
    Y = pin.directions(model, w, np.ones_like(w))
    rows = [np.einsum('kab,b->ka', pin.generators(model), ref) @ Y[0]] if stiffness > 0 else []
    rows += [(comp.rows[r] @ Y[comp.nodes[r]])[None] for r in range(len(comp))]
    return np.concatenate(rows, axis=0), Y.shape[2]


def test_selection_meets_the_two_conditions():
    """A curve in R^3 under so(3): every value has a stabiliser, the curve has none.  Node 0 holds two directions and the
    complement adds one term; without a penalty at node 0 the complement needs three terms, on more than one node."""
    model, rng = so3_model(), np.random.default_rng(3)
    x = np.linspace(0.0, 1.0, 40)[:, None]
    w = np.array([0.0, 0.0, 1.0]) + x * rng.normal(size=3) + x ** 2 * rng.normal(size=3)
    scale = np.ones_like(w)
    comp = pin.complement(model, w, scale, w[0], 10.0)
    assert comp.report['moving'] == 3 and len(comp.report['held']) == 2 and len(comp) == 1 and comp.nodes[0] > 0
    B, d = values_on_null(model, w, comp, w[0], 10.0)
    assert d == 3 and np.linalg.matrix_rank(B, tol=1e-8) == 3              # (ii); two rows of rank 2 and one term: (i)
    free = pin.complement(model, w, scale, None, 0.0)
    assert len(free) == 3 and len(set(free.nodes.tolist())) >= 2
    tri = np.array([[free.rows[r] @ free.null[free.nodes[r], :, c] for c in range(3)] for r in range(3)])
    assert np.max(np.abs(np.triu(tri, 1))) < 1e-12 and np.max(np.abs(np.diag(tri) - 1.0)) < 1e-12
    assert min(free.report['pivots']) ** 2 > 1.0 / (w.size + 1)             # no pivot is small
    lumps = np.einsum('nar,nas->rs', free.null, free.null)                  # the directions are orthonormal
    assert np.max(np.abs(lumps - np.eye(3))) < 1e-12
    # with another scaling the terms sit elsewhere, and the conditions hold all the same
    scale2 = np.exp(-3.0 * x) * np.ones(3)
    other = pin.complement(model, w, scale2, None, 0.0)
    tri2 = np.array([[other.rows[r] @ other.null[other.nodes[r], :, c] for c in range(3)] for r in range(3)])
    assert len(other) == 3 and np.max(np.abs(np.triu(tri2, 1))) < 1e-10 and np.max(np.abs(np.diag(tri2) - 1.0)) < 1e-10


def test_selection_leaves_invariant_states_alone():
    """A state on the axis of a rotation has two symmetry directions; a part that leaves the axis counts only above
    pin.MOVE_TOL, relative.  A model without constant generators has no complement."""
    model = so3_model()
    f = np.linspace(1.0, -1.0, 30)[:, None]
    axis = f * np.array([0.0, 0.0, 1.0])
    scale = np.ones_like(axis)
    comp = pin.complement(model, axis, scale, axis[0], 10.0)
    assert comp.report['moving'] == 2 and len(comp.report['held']) == 2 and len(comp) == 0
    middle = pin.complement(model, axis, scale, np.zeros(3), 10.0)          # a reference that the generators fix
    assert middle.report['moving'] == 2 and len(middle) == 2
    bend = np.sin(np.pi * np.linspace(0.0, 1.0, 30))[:, None] * np.array([1.0, 0.0, 0.0])
    assert pin.complement(model, axis + 1e-11 * bend, scale, axis[0], 10.0).report['moving'] == 2
    off = pin.complement(model, axis + 1e-5 * bend, scale, axis[0], 10.0)
    assert off.report['moving'] == 3 and len(off) == 1
    assert pin.directions(model, np.zeros((5, 3)), np.ones((5, 3))).shape == (5, 3, 0)
    called = Model("callable J", np.ones(3), None, np.array([0.0, 0.0, 1.0]), J=lambda v: pin.generators(model) @ v)
    assert pin.generators(called) is None and pin.directions(called, axis, scale) is None
    assert len(pin.complement(called, axis + bend, scale, axis[0], 10.0)) == 0
    assert pin.tangents(called, axis).shape == pin.tangents(model, axis).shape == (30, 3, 3)
    assert pin.tangents(su2_model(), f) is None and landscape.tangents is pin.tangents


def test_null_part_keeps_the_directions_with_a_small_residual():
    """Three orthonormal directions that are eigenvectors of the matrix with eigenvalues 1e-6, 0.2 and 3, unit weights:
    the residuals are these values; one direction is null to pin.NULL_TOL, two to pin.SEARCH_TOL.  A combination of the
    null direction with another one is not null."""
    rng = np.random.default_rng(7)
    Q, _ = np.linalg.qr(rng.normal(size=(30, 3)))
    Y, lam = Q.reshape(10, 3, 3), np.array([1e-6, 0.2, 3.0])

    def action(Z):
        return Q @ (lam[:, None] * (Q.T @ Z.reshape(30, -1)))
    Y0, res = pin.null_part(Y, action, np.ones(10))
    assert Y0.shape == (10, 3, 1) and np.allclose(res, lam, rtol=1e-9)
    assert abs(abs(Y0.reshape(30) @ Q[:, 0]) - 1.0) < 1e-12
    assert pin.null_part(Y, action, np.ones(10), null_tol=pin.SEARCH_TOL)[0].shape == (10, 3, 2)
    mixed = (Q[:, :1] + 0.1 * Q[:, 1:2]) / np.sqrt(1.01)
    assert pin.null_part(mixed.reshape(10, 3, 1), action, np.ones(10))[0].shape == (10, 3, 0)
    assert pin.null_part(Y[:, :, :0], action, np.ones(10))[0].shape == (10, 3, 0)
    assert 0.0 < pin.NULL_TOL < pin.SEARCH_TOL


# ------------------------------------------------------------------------------------------------- the solver with it
@pytest.fixture(scope="module")
def solved():
    """For each case: the model, the system and the one-block solution (found with the complement)."""
    out = {}
    for name, (kind, n, k, held, left) in CASES.items():
        model = block_model(kind, n)
        sy = System(model, uniform_mesh(*MESH))
        st, ok = sy.newton(one_block_start(model, sy))
        assert ok, name
        out[name] = (model, sy, st)
    return out


def test_models_and_their_symmetries(solved):
    bm1 = su2_mass(1)
    for name, (kind, n, k, held, left) in CASES.items():
        model, sy, st = solved[name]
        J = pin.generators(model)
        fixing = len(J) - np.linalg.matrix_rank(np.einsum('kab,b->ka', J, model.vac), tol=1e-10)
        assert len(J) == k and fixing == k - held
        blocks = n if kind == 'sp' else n // 2
        assert abs(sy.mass(st) * np.sqrt(blocks) - bm1) < 1e-8 and sy.residual(st) < 1e-10


def test_penalty_at_node_0_alone_leaves_null_vectors(solved):
    """The defect that the complement removes: with the penalty at node 0 alone the solution has null vectors (the
    generators that fix the vacuum and move the solution), and Newton does not accept the solution it has reached."""
    for name, (kind, n, k, held, left) in CASES.items():
        model, _, st = solved[name]
        sy = System(model, uniform_mesh(*MESH))
        sy.complement = False
        lam = sy.spectrum(st, k=6, sigma=-6.0)
        assert int(np.sum(np.abs(lam) < 1e-6)) == left, name
        assert sy.residual(st) < 1e-10 and not sy.newton(st)[1], name


@pytest.mark.parametrize("name", list(CASES))
def test_complement_gives_the_index_and_the_spectrum(solved, name):
    kind, n, k, held, left = CASES[name]
    model, sy, st = solved[name]
    rep = sy.pin_report(st)
    assert rep['generators'] == k and rep['moving'] == held + left
    assert len(rep['held']) == held and len(rep['left']) == left == len(rep['nodes']) == len(sy.pin_complement(st))
    assert all(x > 1e-4 for x in rep['held']) and all(x < 1e-12 for x in rep['left'])
    assert all(-1.0 < x < 3.0 for x in rep['xi'])                          # where the solution leaves the vacuum
    assert sy.index(st) == 1
    # the spectrum: no null vector, and the other eigenvalues are those of the matrix without any complement term
    lam = sy.spectrum(st, k=6, sigma=-6.0)
    sy.complement = False
    raw = sy.spectrum(st, k=6 + left, sigma=-6.0)
    sy.complement = True
    assert np.min(np.abs(lam)) > 1e-3 and int(np.sum(lam < 0)) == 1
    assert np.max(np.abs(lam - raw[np.abs(raw) > 1e-6][:6])) < 1e-8
    # the eigenvalues without any pin: the directions that node 0 holds are gone too, with the small eigenvalues that
    # the penalty gives them (0.21 on this mesh, 0.0045 with the inner end at -14), and the others move little
    free = sy.spectrum(st, k=4, sigma=-6.0, remove_symmetry=True)
    gauge = (lam > 0) & (lam < 0.3)
    assert int(np.sum(gauge)) == held and int(np.sum(free < 0)) == 1 and np.min(np.abs(free)) > 0.3
    assert np.max(np.abs(lam[~gauge][:4] - free)) < (0.03 if held else 1e-8)
    deep = System(model, uniform_mesh(-14.0, 14.0, 0.5, 6))
    st2, ok2 = deep.newton(one_block_start(model, deep))
    lam2, free2 = deep.spectrum(st2, k=6, sigma=-6.0), deep.spectrum(st2, k=4, sigma=-6.0, remove_symmetry=True)
    assert ok2 and deep.index(st2) == 1 and int(np.sum((lam2 > 0) & (lam2 < 0.01))) == held and np.min(np.abs(free2)) > 0.3
    if not held:                                                           # no mode at the inner end: the same spectrum
        assert np.max(np.abs(free2 - free)) < 1e-6
    # every copy of the solution under the symmetry has the same index, the same mass and no residual
    for R in rotations(model, 6):
        other = System(model, uniform_mesh(*MESH))
        copy = other.make_state(st.w @ R.T, st.phi)
        assert other.index(copy) == 1 and other.residual(copy) < 1e-10 and abs(other.mass(copy) - sy.mass(st)) < 1e-12
        turned, ok = other.newton(copy)
        assert ok and np.max(np.abs(turned.w - copy.w)) < 1e-8


@pytest.mark.parametrize("name", list(CASES))
def test_index_against_dense_eigenvalues(name):
    """The index and the number of symmetry directions against the eigenvalues of the dense matrix without any pin:
    as many null eigenvalues as directions that move the state, and (negative eigenvalues) - (nodes) = index.  The
    solution with two sign changes in one block has index 2, and one of its null vectors vanishes at both ends."""
    kind, n, k, held, left = CASES[name]
    model = block_model(kind, n)
    sy = System(model, uniform_mesh(-10.0, 14.0, 1.0, 6))
    for nodes, centres in ((1, (0.0,)), (2, (-1.8, 1.8))):
        st, ok, _ = sy.ef_search(one_block_start(model, sy, centres), nodes)
        assert ok and sy.index(st) == nodes, (name, nodes)
        moving = sy.pin_report(st)['moving']
        keep = sy.ref
        sy.clear_pin()
        _, _, He = sy.grad_hess(st)
        sy.pin_at(keep)
        K = np.zeros((sy.N, sy.N))
        np.add.at(K, (sy.I, sy.Jc), sy.scaled(He, sy.scaling(st)))
        ev = np.linalg.eigvalsh(K)
        null = np.abs(ev) < 1e-8 * np.max(np.abs(ev))
        assert int(np.sum(null)) == moving == held + left, (name, nodes)
        assert int(np.sum(ev[~null] < 0)) - sy.mesh.n == nodes, (name, nodes)
        points = sy.conjugate_points(st)                                    # those of the SU(2) solution in the block
        assert len(points) == nodes and points == sorted(points) and points[-1] < 5.0, (name, nodes, points)


def test_eigenvector_following_with_the_complement():
    """From a start that the symmetry has turned, with a part off the block: the search reaches the solution, counts
    its index and raises no warning (the division by a null eigenvalue is gone)."""
    model = block_model('so', 4)
    bm1 = su2_mass(1)
    rng = np.random.default_rng(5)
    for R in rotations(model, 3, seed=2):
        sy = System(model, uniform_mesh(*MESH))
        start = one_block_start(model, sy, (0.4,)).w
        start = (start + 0.05 * np.exp(-sy.mesh.xi[:, None] ** 2) * rng.normal(size=model.m)) @ R.T
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            st, ok, _ = sy.ef_search(sy.make_state(start), 1, maxit=120)
        assert ok and sy.index(st) == 1 and abs(sy.mass(st) * np.sqrt(2.0) - bm1) < 1e-8


def test_gauge_slice_of_a_state_fixed_by_a_combination_of_generators(solved):
    """The Sp(6) solution with one block changed is fixed by one rotation.  Turned by a general rotation it is fixed by a
    combination of the three generators, each of which moves it: two independent slice functionals, not three, and the
    constrained system of the true slice (no pin) is solvable."""
    from eym_index_solver.bordered import Constrained, gauge_functionals
    model, sy, st = solved['sp6']
    assert gauge_functionals(sy, st).shape == (2, sy.mesh.n, model.m)
    R = rotations(model, 1, seed=4)[0]
    other = System(model, uniform_mesh(*MESH))
    turned = other.make_state(st.w @ R.T, st.phi)
    J = pin.generators(model)
    assert min(np.max(np.abs(turned.w @ Jk.T)) for Jk in J) > 1e-3 and len(J) == 3
    slice_ = gauge_functionals(other, turned)
    assert slice_.shape == (2, other.mesh.n, model.m)
    other.clear_pin()
    con = Constrained(other, turned, slice_)
    new, c, ok, its = con.solve(turned, np.zeros(2), np.zeros(2))
    assert ok and its <= 3 and np.max(np.abs(c)) < 1e-9 and np.max(np.abs(new.w - turned.w)) < 1e-8
    assert con.index(new, shift=-1e-6) == 1                                # no pin: count below a small shift


# ------------------------------------------------------------------------------ only null directions are pinned
def test_a_direction_is_pinned_only_where_it_is_a_null_vector(solved):
    """Off a solution the symmetry directions are not null vectors: their residual grows with the distance.  Within
    pin.NULL_TOL the direction keeps its term; beyond, `index`, `spectrum` and Newton leave it alone, and eigenvector
    following, which asks with pin.SEARCH_TOL, still pins it."""
    model, sy, st = solved['sp4']
    bump = np.exp(-sy.mesh.xi[:, None] ** 2 / 4.0) * np.array([0.3, -1.0, 0.7])
    seen = []
    for eps in (0.0, 1e-7, 1e-2):
        near = sy.make_state(st.w + eps * bump, st.phi)
        rep = sy.pin_report(near)
        assert rep['moving'] == 1 and len(rep['left']) == 1 and len(rep['residuals']) == 1
        seen.append((rep['residuals'][0], len(rep['nodes'])))
    assert seen[0][0] < 1e-10 and seen[1][0] < 1e-4 and pin.NULL_TOL < seen[2][0] < pin.SEARCH_TOL
    assert [terms for _, terms in seen] == [1, 1, 0]
    far = sy.make_state(st.w + 1e-2 * bump, st.phi)
    H_exact, H_search = sy.grad_hess(far)[2], sy.grad_hess(far, null_tol=pin.SEARCH_TOL)[2]
    sy.complement = False
    H_none = sy.grad_hess(far)[2]
    sy.complement = True
    assert np.array_equal(H_exact, H_none) and not np.array_equal(H_search, H_none)
    back, ok = sy.newton(far)                                              # Newton: free at first, pinned at the end
    assert ok and sy.residual(back) < 1e-10 and abs(sy.mass(back) - sy.mass(st)) < 1e-10 and sy.index(back) == 1
    sy.set_pin(st)


def test_symmetry_null_vectors(solved):
    """The null vectors of the symmetry at a solution: as many as directions that move it, null for the matrix without
    a pin; none at an invariant solution; None for a model without generators."""
    model, sy, st = solved['so8']
    N = sy.symmetry_null_vectors(st)
    assert N.shape == (sy.mesh.n, model.m, 4)
    keep = sy.ref
    sy.clear_pin()
    He = sy.grad_hess(st)[2]
    sy.pin_at(keep)
    s = sy.scaling(st)
    K = np.zeros((sy.N, sy.N))
    np.add.at(K, (sy.I, sy.Jc), sy.scaled(He, s))
    full = np.zeros((sy.mesh.n, sy.nv, 4))
    full[:, 2:, :] = N
    V = full.reshape(sy.N, 4) / s[:, None]
    assert np.max(np.abs(K @ V)) < 1e-9 and np.linalg.matrix_rank(V, tol=1e-8) == 4
    su2 = System(su2_model(), uniform_mesh(*MESH))
    assert su2.symmetry_null_vectors(su2.make_state(kink_profile(su2.mesh.xi, [0.0])[:, None])) is None


@pytest.mark.parametrize("name", ['sp4', 'sp6'])
def test_invariant_solution_keeps_its_index_nearby(name):
    """The SU(2) solution in every block of Sp(2n), B = w 1, is fixed by every rotation.  Its index is n (n + 1) / 2: the
    SU(2) mode and the traceless symmetric B, which break the symmetry (eigenvalue -0.0969).  A state near it is moved by
    the rotations, but those directions are not null vectors of the Hessian (residual about 1): they get no term, the
    index is that of the solution, Newton returns to it, and eigenvector following reaches it for its index.  With a
    term on every direction that moves the state, the count 1e-6 off the solution was 2 for Sp(4) and 3 for Sp(6), and
    the search did not arrive."""
    kind, n, k, held, left = CASES[name]
    model = block_model(kind, n)
    sy = System(model, uniform_mesh(*MESH))
    w = np.tile(model.vac, (sy.mesh.n, 1)).astype(float)
    w[:, :n] *= kink_profile(sy.mesh.xi, [0.0])[:, None]
    st, ok = sy.newton(sy.make_state(w))
    index = n * (n + 1) // 2
    assert ok and abs(sy.mass(st) - su2_mass(1)) < 1e-8 and sy.index(st) == index
    assert sy.pin_report(st)['moving'] == 0 and sy.symmetry_null_vectors(st).shape[2] == 0
    lam = sy.spectrum(st, k=index + 1, sigma=-6.0)
    assert np.max(np.abs(lam[1:index] + 0.0969)) < 1e-3 and lam[index] > 1.0
    assert np.max(np.abs(sy.spectrum(st, k=index + 1, sigma=-6.0, remove_symmetry=True) - lam)) < 1e-9
    rng = np.random.default_rng(1)
    bump = np.exp(-sy.mesh.xi[:, None] ** 2 / 4.0) * rng.normal(size=model.m)
    for eps in (1e-6, 1e-3, 3e-2):
        near = sy.make_state(st.w + eps * bump, st.phi)
        sy.set_pin(near)
        rep = sy.pin_report(near)
        assert rep['moving'] == k and min(rep['residuals']) > pin.SEARCH_TOL and not rep['nodes'], (name, eps)
        assert sy.index(near) == index, (name, eps)
        back, ok = sy.newton(near)
        assert ok and np.max(np.abs(back.w - st.w)) < 1e-10, (name, eps)
    start = w + 0.15 * np.exp(-sy.mesh.xi[:, None] ** 2 / 4.0) * rng.normal(size=model.m)
    got, ok, _ = sy.ef_search(sy.make_state(start), index, maxit=80)
    assert ok and sy.index(got) == index and abs(sy.mass(got) - sy.mass(st)) < 1e-9


# ------------------------------------------------------------------------------------------------ counts below a shift
def test_counts_below_a_shift_leave_the_complement_out():
    """The number of eigenvalues below a shift, for a solution whose Hessian carries a complement term: Sp(4) [2,2] with
    B = diag(w1, w2), 2 and 4 sign changes, index 8.  Known answer: the eigenvalues with the null vector projected out.
    The term belongs to the count at shift 0 only.  With it in the shifted matrix, `System.index`,
    `System.conjugate_points`, `Constrained.index` and `Block.negatives` gave 5 for 6 at the three shifts written out
    below."""
    from eym_index_solver.bordered import Constrained, weight_functional
    from eym_index_solver.spectra import block, gauge_modes, split
    mesh = uniform_mesh(-14.0, 18.0, 0.5, 8)
    two = System(block_model('sp', 2, diagonal=True), mesh)
    start = [kink_profile(mesh.xi, list((np.arange(k) - 0.5 * (k - 1)) * 3.63)) for k in (2, 4)]
    st2, ok, _ = two.ef_search(two.make_state(np.column_stack(start)), 6)
    assert ok and [zeros(st2.w[:, a]) for a in range(2)] == [2, 4]
    model = block_model('sp', 2)
    sy = System(model, mesh)
    st = State(st2.phi, st2.chi, np.column_stack([st2.w, np.zeros(mesh.n)]))
    sy.set_pin(st)
    assert sy.residual(st) < 1e-10 and len(sy.pin_complement(st)) == 1 and sy.index(st) == 8
    lam, vec = sy.spectrum(st, k=10, sigma=-8.0, vectors=True, remove_symmetry=True)
    assert int(np.sum(lam < 0)) == 8 and sy.symmetry_null_vectors(st).shape[2] == 1
    off = np.array([[0.0], [0.0], [1.0]])                                  # the field off the diagonal: the rotation
    blk = block(sy, st, off)
    side = block(sy, st, off, pin=False).spectrum(None, remove=gauge_modes(model, st.w, off))
    free = Constrained(sy, st, np.zeros((0, mesh.n, 3)))
    one = Constrained(sy, st, weight_functional(sy, st, vec[:, 2:, 0]))     # orthogonal to the lowest eigenvector
    assert blk.negatives() == int(np.sum(side < 0)) and free.index(st) == 8 and one.index(st) == 7
    neg = lam[lam < 0]
    middles = [0.5 * (a + b) for a, b in zip(neg[:-1], neg[1:]) if b - a > 1e-3]
    assert len(middles) >= 6
    for s in [1.1 * neg[0], -0.859, -0.832, -0.679, -1e-6] + middles:
        want = int(np.sum(lam < s))
        assert np.min(np.abs(lam - s)) > 1e-7
        assert sy.index(st, shift=s) == free.index(st, shift=s) == len(sy.conjugate_points(st, shift=s)) == want, s
        assert one.index(st, shift=s) == max(want - 1, 0), s
        assert blk.negatives(shift=s) == split(sy, st, {'off': off}, shift=s)['off'] == int(np.sum(side < s)), s
    # above 0 the null vector is an eigenvalue below the shift: `index` counts it, `spectrum` leaves it out
    s = 0.5 * (lam[8] + lam[9])
    assert lam[8] > 1e-3 and sy.index(st, shift=s) == 9 + 1
    assert sy.complement and sy.ref is not None                            # nothing in the setting of the system has changed


def test_constrained_spectrum_leaves_the_complement_out():
    """The spectrum on the tangent space of the constraints, for the solution of the test above.  Known
    answer: with no functional the eigenvalues of `System.spectrum`, with the lowest eigenvector as functional those
    after the first; the symmetry direction that nothing holds stays as an eigenvalue 0.  With the complement term in the
    matrix the eigenvalues were wrong, and disagreed with `Constrained.index`."""
    from eym_index_solver.bordered import Constrained, weight_functional
    mesh = uniform_mesh(-14.0, 18.0, 0.5, 8)
    two = System(block_model('sp', 2, diagonal=True), mesh)
    start = [kink_profile(mesh.xi, list((np.arange(k) - 0.5 * (k - 1)) * 3.63)) for k in (2, 4)]
    st2, ok, _ = two.ef_search(two.make_state(np.column_stack(start)), 6)
    sy = System(block_model('sp', 2), mesh)
    st = State(st2.phi, st2.chi, np.column_stack([st2.w, np.zeros(mesh.n)]))
    sy.set_pin(st)
    lam, vec = sy.spectrum(st, k=10, sigma=-8.0, vectors=True, remove_symmetry=True)
    assert ok and len(sy.pin_complement(st)) == 1 and int(np.sum(lam < 0)) == 8
    free = Constrained(sy, st, np.zeros((0, mesh.n, 3)))
    one = Constrained(sy, st, weight_functional(sy, st, vec[:, 2:, 0]))
    for con, first in ((free, 0), (one, 1)):
        got = con.spectrum(st, k=10 - first, sigma=-8.0)
        want = np.sort(np.append(lam[first:9], 0.0))
        assert np.max(np.abs(got - want)) < 1e-6, (first, got, want)
        for s in (-1.0, -0.832, -0.1, -1e-3):
            assert np.min(np.abs(got - s)) > 1e-7 and int(np.sum(got < s)) == con.index(st, shift=s), (first, s)
    assert sy.complement and sy.ref is not None                            # the setting of the system is as before


def test_counts_below_a_shift_keep_the_penalty_at_node_0(solved):
    """Just above 0 a count holds the index and the null vectors that the penalty at node 0 leaves, but not those that it
    holds (two and two for SO(8) [2^4]); the matrix without any pin counts them all."""
    for name, (_, _, _, held, left) in CASES.items():
        model, sy, st = solved[name]
        sy.set_pin(st)
        index = sy.index(st)
        assert sy.index(st, shift=1e-6) == index + left and sy.index(st, shift=-1e-6) == index, name
        plain = sy._plain_hessian(st) - 0.5e-6 * sy.mass_elements(st)
        assert sy.negative_count(plain, sy.scaling(st)) - sy.mesh.n == index + left + held, name


# ---------------------------------------------------------------------------------- what the complement does not touch


def test_complement_enters_the_hessian_only(solved):
    """S and the gradient do not see the complement; pin = 0 and a cleared pin switch it off."""
    model, sy, st = solved['so8']
    rng = np.random.default_rng(11)
    moved = sy.make_state(st.w + 1e-7 * rng.normal(size=st.w.shape) * np.exp(-sy.mesh.xi[:, None] ** 2), st.phi)
    assert sy.residual(moved) > 1e-9                                       # not a solution: the gradient is there to compare
    S1, G1, H1 = sy.grad_hess(moved)
    sy.complement = False
    S0, G0, H0 = sy.grad_hess(moved)
    sy.complement = True
    assert S1 == S0 and np.array_equal(G1, G0) and not np.array_equal(H1, H0)
    diff = (H1 - H0).reshape(sy.mesh.nel, -1)
    assert np.all(np.linalg.eigvalsh(H1 - H0) > -1e-9) and 1 <= int(np.sum(np.any(diff != 0.0, axis=1))) <= 2
    none = System(model, uniform_mesh(*MESH), pin=0.0)
    none.set_pin(moved)
    plain = System(model, uniform_mesh(*MESH))
    assert plain.ref is None and np.array_equal(none.grad_hess(moved)[2], plain.grad_hess(moved)[2])
    assert sy.ref is not None
    keep = sy.ref
    sy.clear_pin()
    assert np.array_equal(sy.grad_hess(moved)[2], plain.grad_hess(moved)[2])
    sy.pin_at(keep)
    called = Model(model.name, model.g, model.pot, model.vac, J=lambda v: pin.generators(model) @ v, kin=model.kin)
    with pytest.raises(ValueError, match="constant generators"):
        System(called, uniform_mesh(*MESH)).spectrum(st, remove_symmetry=True)
