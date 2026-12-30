"""Tests that keep repaired errors from coming back: the signed count, the coupling of transverse blocks, the sample of
vacua, and the warning about the inner end of the mesh.
"""
import warnings

import numpy as np
import pytest

from eym_index_solver import (Model, State, System, from_matrices, kink_profile, restrict, so5_model, su2_model,
    sun_principal, uniform_mesh)
from eym_index_solver import search as cs
from eym_index_solver import spectra as sp
from eym_index_solver.lie import vacua


def _gl(n, i, j):
    e = np.zeros((n, n), complex)
    e[i, j] = 1.0
    return e


# ------------------------------------------------------------------------------------------------- the signed count
@pytest.fixture(scope="module")
def so5_quarter():
    """The records of the (1, 0) and (0, 1) solutions of SO(5) at coupling 1/4, a model without the mirror symmetry."""
    sy = System(so5_model(0.25), uniform_mesh(-14.0, 22.0, 0.5, 7))
    one, kink = np.ones(sy.mesh.n), kink_profile(sy.mesh.xi, [0.0])
    out = []
    for fields in ([kink, one], [one, kink]):
        st, ok, _ = sy.ef_search(sy.make_state(np.stack(fields, 1)), 1)
        assert ok
        out.append(dict(cs.record(sy.model, sy, st), hits=1))
    return out


def test_signed_count_without_the_mirror(so5_quarter):
    """Without the mirror symmetry (1, 0) and (0, 1) are two classes.  The alarm used to add
    them: it reported a missing solution when both were there, and none when one was missing."""
    a, b = so5_quarter
    assert a['mirror'] is False and b['mirror'] is False                      # `record` asks the model
    assert (a['nodes'], b['nodes'], a['index'], b['index']) == ((1, 0), (0, 1), 1, 1)
    assert abs(a['M'] - 0.414323) < 1e-6 and abs(b['M'] - 0.717629) < 1e-6

    def alarm(db):
        lines = []
        cs.table(db, [(1, 0), (0, 1)], log=lines.append)
        return [('MISSING' in s) for s in lines if 'signed count' in s], sum('M=' in s for s in lines)
    both, half = [a, b], [b]
    assert [cs.signed_count(both, n) for n in ((1, 0), (0, 1))] == [-1, -1] and alarm(both) == ([False, False], 2)
    assert [cs.signed_count(half, n) for n in ((1, 0), (0, 1))] == [0, -1] and alarm(half) == ([True, False], 1)


def test_signed_count_with_the_mirror():
    """With the symmetry nothing has changed: the reversed class is the same class, and an asymmetric solution of a class
    that is its own image counts twice.  Records without the key are taken to have the symmetry."""
    db = [dict(nodes=(2, 1), index=3, asym=0.4), dict(nodes=(1, 2), index=2, asym=0.4),
          dict(nodes=(1, 1), index=2, asym=0.0), dict(nodes=(1, 1), index=1, asym=0.3)]
    for recs in (db, [dict(d, mirror=True) for d in db]):
        assert cs.signed_count(recs, (2, 1)) == cs.signed_count(recs, (1, 2)) == 0
        assert cs.signed_count(recs, (1, 1)) == 1 - 2
    for recs, flag in (([dict(d, mirror=False) for d in db], True), (db, False)):
        assert [cs.signed_count(recs, n, flag) for n in ((2, 1), (1, 2), (1, 1))] == [-1, 1, 0]


# ---------------------------------------------------------------------------------------- earlier repairs without a test


def _flat_model():
    """One field with 2V = (1 - w^2)^2 and a kinetic coefficient of 3: kappa = 1/3 * 1/2 < 1/4 at w = 0."""
    base = su2_model()
    return Model("one heavy field", 6.0 * base.g, base.pot, base.vac)


# ------------------------------------------------------------------------------- transverse blocks and their coupling


def test_coupling_where_the_kinetic_matrix_is_not_diagonal():
    """The embedded SU(2) solution with two zeros in SU(3): the split is exact, in the usual
    fields and in two fields that mix in the kinetic matrix.  There the coupling used to be reported as 5.5."""
    mesh = uniform_mesh(-14.0, 22.0, 0.5, 8)                                  # rounding: 1e-10 here, 2e-5 from -26
    s2 = System(su2_model(), mesh)
    half = np.pi / np.sqrt(3.0)
    st, ok, _ = s2.ef_search(s2.make_state(kink_profile(mesh.xi, [0.3 - half, 0.3 + half])[:, None]), 2)
    assert ok
    big = sun_principal(3)
    F = np.array([[1.0, 0.5], [0.25, 1.0]])
    mixed = restrict(big, F)
    q = np.linalg.solve(F, np.ones(2))
    for model, d in ((big, np.ones(2)), (mixed, q)):
        G = np.diag(model.g) if model.kin is None else np.asarray(model.kin(d)[0])
        sy, T = System(model, mesh), sp.complement(d[:, None], G)
        lifted = State(st.phi, st.chi, st.w * d[None, :])
        assert sp.coupling(sy, lifted, T) < 1e-8
        assert sp.block(sy, lifted, T).negatives() == 1 and sy.index(lifted) == 3
        assert sp.coupling(sy, lifted, np.array([[1.0], [0.2]])) > 1e-2        # a direction that does not split off


# ------------------------------------------------------------------------------------------------- vacua and faces
def test_vacua_is_a_sample_and_says_so():
    """Principal SU(4) has the 8 vacua (+-1, +-1, +-1) and SU(6) has 32.  count=None returns
    all that were found, and the numbers of hits add up to the starts that reached a vacuum."""
    def model(N):
        L0 = np.diag([N - 1.0 - 2 * i for i in range(N)]).astype(complex)
        return from_matrices(L0, [np.sqrt((i + 1) * (N - 1 - i)) * _gl(N, i, i + 1) for i in range(N - 1)], 1.0,
                             vac=np.ones(N - 1))
    report = {}
    V = vacua(model(4), count=None, report=report)
    assert len(V) == 8 == len({tuple(np.sign(v)) for v in V}) and np.allclose(np.abs(V), 1.0, atol=1e-10)
    assert len(report['hits']) == 8 and min(report['hits']) >= 1 and 40 < sum(report['hits']) <= report['starts'] == 65
    six = model(6)
    assert len(vacua(six)) == 8                                               # the default count, as before
    some, more = {}, {}
    few, many = vacua(six, count=None, report=some), vacua(six, count=None, starts=600, report=more)
    assert 20 <= len(few) <= len(many) <= 32 and len(many) >= 31
    assert min(some['hits']) == 1                                             # the sign that some may be missing


# ------------------------------------------------------------------------------------------- the inner end of the mesh
def test_warning_when_the_inner_end_is_too_deep():
    """The SU(2) solution with one node has index 1.  From xi = -36 Newton
    converges and the mass is right, but the index comes out as 2: both say so now.  From -24, on a shallow mesh, and at
    a state that is no solution there is no warning."""
    def solve(a, b=16.0):
        mesh = uniform_mesh(a, b, 0.5, 8)
        sy = System(su2_model(), mesh)
        return sy, sy.newton(sy.make_state(kink_profile(mesh.xi, [0.0])[:, None]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for a in (-2.0, -8.0, -24.0):
            sy, (st, ok) = solve(a)
            assert ok and sy.index(st) == 1
        assert sy.centre_slope(st) < 1e-9
    with pytest.warns(RuntimeWarning, match="too deep"):
        sy, (st, ok) = solve(-36.0)
    assert ok and abs(sy.mass(st) - 0.8286469821) < 1e-9 and sy.centre_slope(st) > 0.1
    with pytest.warns(RuntimeWarning, match="too deep"):
        assert sy.index(st) != 1                                              # if this fails, the limit can be moved
