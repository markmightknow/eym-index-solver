"""Search for all solitons of a model in given node classes, with a signed-count alarm for missing ones.

Method
======
A node class is the tuple of node numbers (n_1, ..., n_m).  In principal SU(N) and in SO(5) every field obeys a linear
second-order equation (A w_a')' = q_a w_a with q_a regular, so zeros of w_a are simple and cannot be created or lost in
a continuous family of solutions unless w_a vanishes identically.  The class is therefore a deformation invariant.

Stage 1 (multi-start): products of tanh kinks with random positions and widths, sent to index k for k = 1 .. sum(n) by
    eigenvector following (System.ef_search).
Stage 2 (landscape): from every solution of index i step off along +/- each of its lowest i + 1 eigenvectors and search
    for index i - 1, i, i + 1.  This is the downward and upward search of the solution-landscape method.
Stage 3 (polish): fine mesh, a domain that follows the solution, Newton, exact index.
Alarm: in each class, sum of (-1)^index over all solutions (mirror images counted) should be (-1)^sum(n), the value for
    the single solution of the model without direct Yang-Mills coupling.  A wrong sum proves nothing, but it says that
    the list is incomplete or that the deformation to the uncoupled model is not compact.

Records are plain dictionaries: nodes, M (normalised), index, asymmetry, w on the polished mesh, residual.

"""
from __future__ import annotations

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import time
from dataclasses import dataclass
from functools import partial

import numpy as np

from .mesh import Mesh, uniform_mesh
from .observables import _element_grid, kink_profile, n_min, schwarzschild, zeros
from .system import State, System

COARSE = dict(a=-11.0, h=0.8, p=5)
FINE = dict(h=0.5, p=7)


def outer_edge(nodes, rate=1.9, base=13.0):
    """Right end of the domain: the outermost scale grows by at most about exp(rate) per node."""
    return base + rate * max(sum(nodes) if sum(nodes) < 4 else max(nodes) + 2, 1)


def inner_edge(nodes, rate=1.6):
    """Left end of the coarse domain: the core moves inwards (in isotropic radius) with every node."""
    return COARSE['a'] - rate * max(0, max(nodes) - 2)


def coarse_system(model, nodes):
    """The System of `model` on the coarse uniform mesh for the node class `nodes`: from `inner_edge` to `outer_edge`,
    rounded up to whole elements of width 0.8, degree 5."""
    a, b = inner_edge(nodes), outer_edge(nodes)
    b = a + COARSE['h'] * np.ceil((b - a) / COARSE['h'])
    return System(model, uniform_mesh(a, b, COARSE['h'], COARSE['p']))


def random_start(rng, xi, nodes):
    """A random start profile on the points xi, shape (len(xi), len(nodes)): field a is 1 if nodes[a] = 0, else a
    `kink_profile` with nodes[a] sign changes at random places and width."""
    w = np.ones((len(xi), len(nodes)))
    spread = rng.uniform(0.8, 3.6)
    for a, n in enumerate(nodes):
        if n:
            c = np.cumsum(rng.uniform(0.6, 1.4, size=n)) * spread
            w[:, a] = kink_profile(xi, c - c.mean() + rng.uniform(-1.0, 1.5), width=rng.uniform(0.3, 0.8))
    return w


def mirror_symmetric(model, points=6, tol=1e-10):
    """Whether the model has the mirror symmetry w_a -> w_{m+1-a} (the order of the fields reversed): the kinetic
    matrix and V are unchanged by it, V at `points` random points.  The principal SU(N) models have it; so5_model(alpha)
    has it only for alpha = 1/2."""
    rng = np.random.default_rng(0)
    W = rng.uniform(-1.3, 1.3, (points, model.m))
    if model.kin is None:
        g = np.asarray(model.g, float)
        if np.max(np.abs(g - g[::-1])) > tol * np.max(np.abs(g)):
            return False
    else:
        G, Gr = model.kin(W)[0], model.kin(W[:, ::-1])[0]
        if np.max(np.abs(G - Gr[:, ::-1, ::-1])) > tol * np.max(np.abs(G)):
            return False
    V, Vr = model.pot(W)[0], model.pot(W[:, ::-1])[0]
    return bool(np.max(np.abs(V - Vr)) <= tol * max(1.0, float(np.max(np.abs(V)))))


def polish(model, st, mesh, tail=2e-6, off=None):
    """Transfer to the fine mesh; extend the domain at both ends until the fields are within `tail` of a vacuum there
    (the mass error is of second order in the tail); Newton.

    `off(w)` measures how far the field values w (shape (m,)) are from the vacuum set.  The default is | |w| - 1 | for a
    model without a continuous symmetry whose vacuum is at |w_a| = 1 (the Abelian models in their unit-size fields, the
    measure of the article's runs), and sqrt(V), which is `off_vacuum`, for every other model."""
    a, b = mesh.edges[0], mesh.edges[-1]

    if off is None:
        unit = model.J is None and bool(np.all(np.abs(np.abs(np.asarray(model.vac, float)) - 1.0) < 1e-12))

        def off(w):
            return float(np.max(np.abs(np.abs(w) - 1.0))) if unit else float(max(0.0, float(model.pot(w)[0]))) ** 0.5
    for _ in range(5):
        fine = uniform_mesh(a, a + FINE['h'] * np.ceil((b - a) / FINE['h']), FINE['h'], FINE['p'])
        sy = System(model, fine)
        new, ok = sy.newton(sy.make_state(mesh.interp(st.w, fine.xi)), tol=1e-10)
        if not ok:
            return None
        mesh, st = fine, new
        ea, eb = off(st.w[0]), off(st.w[-1])
        if ea < tail and eb < tail:
            break
        if ea >= tail:
            a -= 1.0 + 0.5 * np.log(ea / tail)
        if eb >= tail:
            b += 1.0 + np.log(eb / tail)
    return sy, st


def record(model, sy, st):
    """The record of a solution.  'mirror' says whether the model has the mirror symmetry (`mirror_symmetric`): `same`
    and `canonical` use the mirror image only then."""
    w = st.w
    nodes = tuple(zeros(w[:, a]) for a in range(model.m))
    r, N, lapse = schwarzschild(sy.mesh, st)
    return dict(nodes=nodes, M=sy.mass(st), index=sy.index(st), residual=sy.residual(st),
                asym=float(np.max(np.abs(w - w[:, ::-1]))), Nmin=float(np.min(N)), lapse0=float(lapse[0]),
                edges=sy.mesh.edges.copy(), p=sy.mesh.p, w=w.copy(), phi=st.phi.copy(), chi=st.chi.copy(),
                mirror=mirror_symmetric(model))


def same(a, b):
    """Same solution, up to the mirror w_a -> w_{m+1-a} where the model has it (records without the key 'mirror' are
    taken to have it, as all records were before the key existed)."""
    mirror = a.get('mirror', True) and b.get('mirror', True)
    return (abs(a['M'] - b['M']) < 2e-7 and a['index'] == b['index'] and abs(a['asym'] - b['asym']) < 1e-3
            and (a['nodes'] == b['nodes'] or (mirror and a['nodes'] == b['nodes'][::-1])))


def canonical(rec):
    """Choose the mirror image with the lexicographically larger node tuple (then the larger mid-value of w_1).  A
    record of a model without the mirror symmetry ('mirror' False) is returned as it is."""
    if not rec.get('mirror', True):
        return rec
    n = rec['nodes']
    flip = n < n[::-1]
    if n == n[::-1] and rec['asym'] > 1e-6:
        d = rec['w'][:, 0] - rec['w'][:, -1]
        flip = d[np.argmax(np.abs(d))] < 0
    if flip:
        rec = dict(rec, nodes=n[::-1], w=rec['w'][:, ::-1].copy())
    return rec


# Work functions; the model is rebuilt in each worker from (factory, args).

def _multistart(job):
    factory, args, nodes, k, seed = job
    model = factory(*args)
    sy = coarse_system(model, nodes)
    rng = np.random.default_rng([seed, k] + list(nodes))
    try:
        st, ok, _ = sy.ef_search(sy.make_state(random_start(rng, sy.mesh.xi, nodes)), k, maxit=45, tol=1e-9)
        if not ok:
            return None
        out = polish(model, st, sy.mesh)
        return None if out is None else canonical(record(model, *out))
    except Exception:
        return None


def _landscape(job):
    factory, args, rec, j, sgn, k, size = job
    model = factory(*args)
    mesh = Mesh(rec['edges'], rec['p'])
    sy0 = System(model, mesh)
    st0 = State(rec['phi'], rec['chi'], rec['w'])
    try:
        lam, vec = sy0.spectrum(st0, k=rec['index'] + 2, vectors=True)
        v = vec[:, 2:, j]
        w = rec['w'] + sgn * size * v / np.max(np.abs(v))
        cs = coarse_system(model, rec['nodes'])
        st, ok, _ = cs.ef_search(cs.make_state(mesh.interp(w, cs.mesh.xi)), k, maxit=45, tol=1e-9)
        if not ok:
            return None
        out = polish(model, st, cs.mesh)
        return None if out is None else canonical(record(model, *out))
    except Exception:
        return None


def merge(db, recs):
    """Append to `db` the records in `recs` that are not None, have residual <= 1e-6 and are not `same` as an entry
    (else that entry's 'hits' rises by one); returns the new records."""
    new = []
    for r in recs:
        if r is None or r['residual'] > 1e-6:
            continue
        for d in db:
            if same(d, r):
                d['hits'] += 1
                break
        else:
            r = dict(r, hits=1)
            db.append(r)
            new.append(r)
    return new


def _in_class(d, nodes, mirror=True):
    """Whether the record d belongs to the node class `nodes`: the reversed class is the same class only where the model
    has the mirror symmetry (the key 'mirror' of the record, True if it is missing)."""
    return d['nodes'] == nodes or (mirror and d.get('mirror', True) and d['nodes'] == nodes[::-1])


def signed_count(db, nodes, mirror=True):
    """Sum of (-1)^index over the solutions of one node class; the alarm of the module docstring compares it with
    (-1)^sum(nodes).

    Where the model has the mirror symmetry, `nodes` and the reversed tuple are one class: the solutions of both are
    added, and in a class that is its own mirror image an asymmetric solution counts twice, for itself and for its
    image.  Without the mirror symmetry they are two classes, and every solution counts once in its own.  Which of the
    two holds is read from each record ('mirror', written by `record`; a record without the key is taken to have the
    symmetry).  mirror=False treats every record as one of a model without it."""
    tot = 0
    for d in db:
        if _in_class(d, nodes, mirror):
            twice = mirror and d.get('mirror', True) and nodes == nodes[::-1] and d['asym'] > 1e-6
            tot += (2 if twice else 1) * (-1) ** d['index']
    return tot


def catalogue(pool, factory, args, classes, seeds=12, rounds=3, kmin=None, log=print):
    """Search the node classes `classes` of the model `factory(*args)` in a process pool: `seeds` multi-start searches
    per class and target index, then up to `rounds` rounds of landscape searches from the new solutions; returns the
    list of records."""
    t0 = time.time()
    db = []
    jobs = []
    for n in classes:
        s = sum(n)
        lo = max(1, s - 3) if kmin is None else kmin
        for k in range(lo, s + 1):
            jobs += [(factory, args, n, k, sd) for sd in range(seeds)]
    res = pool.map(_multistart, jobs, chunksize=1)
    merge(db, res)
    log(f"  multi-start: {len(jobs)} runs, {sum(r is not None for r in res)} converged, {len(db)} solutions, {time.time()-t0:.0f}s")
    front = list(db)
    keep = set(classes) | {n[::-1] for n in classes}
    for rd in range(rounds):
        jobs = []
        for r in front:
            if r['nodes'] not in keep:
                continue
            for j in range(r['index'] + 1):
                for sgn in (1, -1):
                    for k in {max(r['index'] - 1, 1), r['index'] + 1}:
                        for size in (0.3,):
                            jobs.append((factory, args, r, j, sgn, k, size))
        if not jobs:
            break
        res = pool.map(_landscape, jobs, chunksize=1)
        front = merge(db, res)
        log(f"  landscape round {rd+1}: {len(jobs)} runs, {len(front)} new, {len(db)} in all, {time.time()-t0:.0f}s")
    return db


def table(db, classes, unit=1.0, log=print):
    """Print the solutions of each class of `classes`, with its signed count (`signed_count`) and the alarm."""
    for n in classes:
        rows = sorted([d for d in db if _in_class(d, n)], key=lambda d: d['M'])
        sc = signed_count(db, n)
        want = (-1) ** sum(n)
        log(f"{n}  signed count {sc:+d} (expected {want:+d}) {'ok' if sc == want else '<-- MISSING?'}")
        for d in rows:
            log(f"     M={d['M']*unit:.8f}  M/Mmax={d['M']:.8f} index {d['index']}  asym {d['asym']:.3f}  Nmin {d['Nmin']:.2e}  hits {d['hits']}  res {d['residual']:.0e}")


# ---------------------------------------------------------------------------------------------------------------------
# Searches for any model.  What depends on the model is collected in a SearchSpec; the drivers below know nothing of
# gauge groups, node numbers or mirror images.  The functions above (the Abelian search of principal SU(N)) are
# kept as they are, and `abelian_spec` expresses them as a spec that gives the same records.

def off_vacuum(model, w):
    """sqrt(V(w)): how far the field values w (shape (m,)) are from the vacuum set, for any model."""
    return float(max(0.0, float(model.pot(np.asarray(w, float))[0]))) ** 0.5


def chain_start(rng, xi, label, model, seed, vacua=None):
    """A random start that passes through a chain of vacua: label = (i_0, ..., i_K) are indices into `vacua` (an array
    (k, m); default the vacuum of the model and its negative), i_0 at the origin and i_K at infinity, joined by K tanh
    steps with random centres and widths.  For one field with vacua (1, -1) the label (0, 1, 0) is a start with two
    sign changes."""
    V = np.stack([model.vac, -np.asarray(model.vac)]) if vacua is None else np.asarray(vacua, float)
    path = V[list(label)]
    K = len(label) - 1
    w = np.tile(path[0], (len(xi), 1)).astype(float)
    if K:
        c = np.cumsum(rng.uniform(0.6, 1.4, size=K)) * rng.uniform(0.8, 3.6)
        c = c - c.mean() + rng.uniform(-1.0, 1.5)
        for j in range(K):
            width = rng.uniform(0.3, 0.8)
            w += 0.5 * (1.0 + np.tanh((xi - c[j]) / (2.0 * width)))[:, None] * (path[j + 1] - path[j])
    return w


def chain_system(model, label):
    """The coarse system for a chain of K = len(label) - 1 steps: the domain of a node class with K nodes."""
    return coarse_system(model, (len(label) - 1,))


def _max_potential(model, mesh, w):
    """Largest value of V(w(xi)) on the mesh, found on a fine per-element grid and refined around its maximum."""
    x = _element_grid(mesh, 40)
    V = model.pot(mesh.interp(w, x))[0]
    j = int(np.argmax(V))
    a, b = x[max(j - 1, 0)], x[min(j + 1, len(x) - 1)]
    g = (np.sqrt(5.0) - 1.0) / 2.0
    for _ in range(60):
        c, d = b - g * (b - a), a + g * (b - a)
        vc = float(model.pot(mesh.interp(w, np.array([c])))[0][0])
        vd = float(model.pot(mesh.interp(w, np.array([d])))[0][0])
        if vc > vd:
            b = d
        else:
            a = c
    xm = 0.5 * (a + b)
    vm = float(model.pot(mesh.interp(w, np.array([xm])))[0][0])
    return max(vm, float(V[j]))


def generic_record(model, sy, st):
    """A record that does not depend on the kind of model: mass, index, residual, the least N (from `observables.n_min`),
    the lapse at the origin, the largest V along the solution (refined over element polynomials), the field values at
    both ends and the sign changes of each field.  The first five and `vmax` are invariant under every symmetry of the
    model; `nodes` is not (a continuous symmetry mixes the fields)."""
    r, _, lapse = schwarzschild(sy.mesh, st)
    return dict(nodes=tuple(zeros(st.w[:, a]) for a in range(model.m)), M=sy.mass(st), index=sy.index(st),
                residual=sy.residual(st), Nmin=n_min(sy.mesh, st), lapse0=float(lapse[0]),
                vmax=_max_potential(model, sy.mesh, st.w),
                ends=(st.w[0].copy(), st.w[-1].copy()), edges=sy.mesh.edges.copy(), p=sy.mesh.p, w=st.w.copy(),
                phi=st.phi.copy(), chi=st.chi.copy())


def generic_same(a, b):
    """Same solution up to the symmetries of the model: equal index, and mass, least N, central lapse and largest V
    equal to the accuracy of a polished solution."""
    return (a['index'] == b['index'] and abs(a['M'] - b['M']) < 2e-7 and abs(a['vmax'] - b['vmax']) < 1e-5
            and abs(a['Nmin'] - b['Nmin']) < 1e-5 and abs(a['lapse0'] - b['lapse0']) < 1e-5 * max(1.0, abs(a['lapse0'])))


def _record_system(model, rec):
    """The coarse system on the domain of a record (used for the steps off a solution)."""
    a = rec['edges'][0]
    return System(model, uniform_mesh(a, a + COARSE['h'] * np.ceil((rec['edges'][-1] - a) / COARSE['h']), COARSE['h'],
                                      COARSE['p']))


def _nodes_system(model, rec):
    return coarse_system(model, rec['nodes'])


def node_class_indices(label):
    """Target indices of a node class with s nodes in all: s - 3, ..., s, at least 1."""
    s = sum(label)
    return range(max(1, s - 3), s + 1)


def chain_indices(label):
    """Target indices of a chain of K = len(label) - 1 steps: K - 3, ..., K, at least 1."""
    s = len(label) - 1
    return range(max(1, s - 3), s + 1)


def _int_key(label):
    """The integers of a label (a tuple of integers, possibly nested), for the seed of the random generator."""
    out = []
    for x in (label if isinstance(label, (tuple, list)) else (label,)):
        out += _int_key(x) if isinstance(x, (tuple, list)) else [int(x)]
    return out


@dataclass
class SearchSpec:
    """What a search needs to know about a model besides the Model itself.  Every field is a module-level function (or
    a functools.partial of one), so that a spec can be sent to the worker processes of a pool.

        factory, args   the model is factory(*args), rebuilt in each worker
        start           start(rng, xi, label, model, seed) -> w of shape (n, m): a random start for the class `label`
        system          system(model, label) -> System on the coarse mesh of that class
        record          record(model, sy, st) -> dict with M, index, residual, nodes, edges, p, w, phi, chi and whatever
                        `same` compares
        same            same(a, b) -> bool: two records describe one solution (up to the symmetries of the model)
        canonical       canonical(record) -> record: the representative among the images under a discrete symmetry;
                        None for no choice
        accept          accept(record, label) -> bool: keep a result of a start for `label`; None keeps all
        off             off(model, w) -> the distance of field values from the vacuum set, for the domain of the polished
                        solution; None for the default of `polish`
        step_system     step_system(model, record) -> System on which a step off a solution is searched
        in_scope        in_scope(record, labels) -> bool: a new solution is stepped off again; None for all
        indices         indices(label) -> the target indices of the multi-start runs of a class
        extra_modes     eigenvectors computed beyond the index for the steps (2)
        maxit           iterations of eigenvector following (45)
        min_mass        lighter records are dropped (the vacuum itself); 0 keeps all
    """
    factory: object
    args: tuple = ()
    start: object = chain_start
    system: object = chain_system
    record: object = generic_record
    same: object = generic_same
    canonical: object = None
    accept: object = None
    off: object = off_vacuum
    step_system: object = _record_system
    in_scope: object = None
    indices: object = chain_indices
    extra_modes: int = 2
    maxit: int = 45
    min_mass: float = 1e-6


def _abelian_start(rng, xi, label, model, seed):
    return random_start(rng, xi, label)


def _abelian_in_scope(rec, labels):
    return rec['nodes'] in set(labels) | {tuple(n)[::-1] for n in labels}


def abelian_spec(factory, args=()):
    """The search of principal SU(N) and SO(5) in unit-origin fields: node classes as labels, the mirror
    w_a -> w_{m+1-a} as the discrete symmetry.  `search` with this spec gives the records of `catalogue`."""
    return SearchSpec(factory, tuple(args), start=_abelian_start, system=coarse_system, record=record, same=same,
                      canonical=canonical, off=None, step_system=_nodes_system, in_scope=_abelian_in_scope,
                      indices=node_class_indices, min_mass=0.0)


def chain_spec(factory, args=(), vacua=None, **changes):
    """A search for any model, with starts through chains of vacua (`chain_start`; `vacua` is an array (k, m), default
    the vacuum of the model and its negative; `lie.vacua` samples the vacua of a model built from Lie data, and a vacuum
    that the sample misses is in no chain) and records that use only quantities invariant under the symmetries of the
    model."""
    start = chain_start if vacua is None else partial(chain_start, vacua=np.asarray(vacua, float))
    changes.setdefault('start', start)
    return SearchSpec(factory, tuple(args), **changes)


def run_start(job):
    """One multi-start run, job = (spec, label, k, seed): a random start for `label`, eigenvector following to index k,
    polish, record.  Returns the record, or None if it did not converge or was not accepted."""
    spec, label, k, seed = job
    model = spec.factory(*spec.args)
    sy = spec.system(model, label)
    rng = np.random.default_rng([seed, k] + _int_key(label))
    try:
        st, ok, _ = sy.ef_search(sy.make_state(spec.start(rng, sy.mesh.xi, label, model, seed)), k, maxit=spec.maxit,
                                 tol=1e-9)
        if not ok:
            return None
        out = polish(model, st, sy.mesh, off=None if spec.off is None else partial(spec.off, model))
        if out is None:
            return None
        rec = spec.record(model, *out)
        rec = rec if spec.canonical is None else spec.canonical(rec)
        return rec if spec.accept is None or spec.accept(rec, label) else None
    except Exception:
        return None


def run_step(job):
    """One step off a solution, job = (spec, record, j, sign, k, size): move by `size` along its j-th eigenvector and
    search for index k.  Returns the record of the solution reached, or None.

    The index of the starting state in the model of `spec` and a shift `sigma` below its lowest eigenvalue are computed
    on the fly, so a record lifted from a face (`lift_record`) and solutions with unstable modes below -3 are handled
    without missing eigenvectors."""
    spec, rec, j, sgn, k, size = job
    model = spec.factory(*spec.args)
    mesh = Mesh(rec['edges'], rec['p'])
    sy0 = System(model, mesh)
    st0 = State(rec['phi'], rec['chi'], rec['w'])
    try:
        sy0.set_pin(st0)
        idx0 = sy0.index(st0)
        sigma = -3.0
        while sy0.index(st0, shift=sigma) > 0 and sigma > -1e6:
            sigma *= 2.0
        need = min(max(rec['index'], idx0, j + 1) + spec.extra_modes, sy0.N - 2 * mesh.n)
        lam, vec = sy0.spectrum(st0, k=need, sigma=sigma, vectors=True)
        v = vec[:, 2:, j]
        w = rec['w'] + sgn * size * v / np.max(np.abs(v))
        cs = spec.step_system(model, rec)
        ef_kwargs = dict(maxit=spec.maxit, tol=1e-9)
        if sigma < -4.0:
            ef_kwargs['sigma'] = sigma
        st, ok, _ = cs.ef_search(cs.make_state(mesh.interp(w, cs.mesh.xi)), k, **ef_kwargs)
        if not ok:
            return None
        out = polish(model, st, cs.mesh, off=None if spec.off is None else partial(spec.off, model))
        if out is None:
            return None
        rec = spec.record(model, *out)
        return rec if spec.canonical is None else spec.canonical(rec)
    except Exception:
        return None


def merge_records(db, recs, spec):
    """Add the records that are new under `spec.same` to the list `db` (each gets `hits`); returns the new ones."""
    new = []
    for r in recs:
        if r is None or not (r['residual'] <= 1e-6 and r['M'] >= spec.min_mass):
            continue
        for d in db:
            if spec.same(d, r):
                d['hits'] += 1
                break
        else:
            r = dict(r, hits=1)
            db.append(r)
            new.append(r)
    return new


def search(pool, spec, labels, indices=None, seeds=12, rounds=3, sizes=(0.3,), log=print):
    """Search the classes `labels` of the model of `spec` in a process pool (any object with `map(function, jobs,
    chunksize)`): `seeds` multi-start runs per class and target index (`indices(label)`, default `spec.indices`), then
    up to `rounds` rounds of steps off the new solutions, along +/- each of their lowest index + 1 eigenvectors,
    towards index - 1 and index + 1.  Returns the list of records."""
    t0 = time.time()
    db = []
    indices = spec.indices if indices is None else indices
    jobs = [(spec, n, k, sd) for n in labels for k in indices(n) for sd in range(seeds)]
    res = pool.map(run_start, jobs, chunksize=1)
    merge_records(db, res, spec)
    log(f"  multi-start: {len(jobs)} runs, {sum(r is not None for r in res)} converged, {len(db)} solutions, {time.time()-t0:.0f}s")
    front = list(db)
    for rd in range(rounds):
        jobs = []
        for r in front:
            if spec.in_scope is not None and not spec.in_scope(r, labels):
                continue
            for j in range(r['index'] + 1):
                for sgn in (1, -1):
                    for k in {max(r['index'] - 1, 1), r['index'] + 1}:
                        for size in sizes:
                            jobs.append((spec, r, j, sgn, k, size))
        if not jobs:
            break
        res = pool.map(run_step, jobs, chunksize=1)
        front = merge_records(db, res, spec)
        log(f"  step round {rd+1}: {len(jobs)} runs, {len(front)} new, {len(db)} in all, {time.time()-t0:.0f}s")
    return db


def find(spec, label, k, seeds=range(4)):
    """The first accepted record of index k (with residual <= 1e-6 and M >= spec.min_mass) among the multi-start runs
    for `label` with the given seeds, run in this process; None if no run gives one.  With an `accept` test of the spec
    (node numbers, a symmetry, an index) this is the loop "start, follow to the index, polish, test" that finds one
    named solution."""
    for seed in seeds:
        rec = run_start((spec, label, k, seed))
        if rec is not None and rec['index'] == k and rec['residual'] <= 1e-6 and rec['M'] >= spec.min_mass:
            return rec
    return None


def lift_record(rec, E):
    """A record of a solution on the face w = E q as a record of the bigger model (fields, and nothing recomputed):
    `run_step` with the spec of the bigger model recomputes the lifted index and steps off the face along any transverse
    eigenvector."""
    return dict(rec, w=np.asarray(rec['w'], float) @ np.asarray(E, float).T)


class SerialPool:
    """A stand-in for a process pool that runs the jobs in this process, in order."""

    def map(self, function, jobs, chunksize=1):
        """The list of function(job) for every job; `chunksize` is accepted and ignored."""
        return [function(job) for job in jobs]
