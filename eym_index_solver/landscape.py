"""Landscape bookkeeping on top of the shared solver: downward and upward searches, recorded as a graph.

Nodes      Solutions on one common mesh (one System), each with mass M, index, residual, the state and a fingerprint.
Fingerprint  V(w) and the kinetic density g(w', w') at the quadrature points.  Both are invariant under the gauge group
           and under every symmetry of the model that preserves g and V, so the graph lives on the orbit space: w and -w
           in SU(2), or a solution and its constant rotations and discrete images, are one node.  Two solutions are one
           node if |dM| < mass_tol (1e-8), the indices agree and the fingerprints agree to fp_tol (1e-5, maximum norm).
Directions The eigenvectors of the lowest eigenvalues, without the pinned gauge modes.  A gauge mode is an eigenvector
           whose w-part is a constant rotation sum_k c_k J_k w to 10 % (weighted least squares).
Edges      From a node of index i: +/- each of its i unstable directions with target i - 1 (downward), and +/- each of its
           n_up softest stable directions with target i + 1 (upward), at each step size (the step is size * v / max|v|),
           by System.ef_search followed by Newton.  Targets above max_index are skipped.  Every search is one edge
           record: parent, kind, j, sign, size, target, converged, iterations, seconds, child (a node id or None).
Rounds     Breadth first from the seeds, until a round finds no new node or the round limit is reached.
Artefacts  A converged state is a node only if V(w) at both end nodes of the mesh is below end_tol (1e-12).  Otherwise the
           edge records the child 'artefact': a kink caught at an end of the finite domain (in SU(2) such a state has a
           mass of order e^-30).  Also, the centre must be regular: max |d ln phi / d xi| over the mesh nodes in
           [xi_min, xi_min + 1] below centre_tol (1e-2); otherwise 'artefact'.  This rejects a state with w = 1 and a
           Schwarzschild-type throat in phi, phi = 1 + c / rho with c = 8.4e-12, which the truncated inner end allows.  The
           end node alone does not show the throat, since the natural boundary condition holds the slope near 0 there
           (5e-4 at the end node, 0.76 over the first unit).
Pool       The searches of one round can run in a process pool.  Each search rebuilds its System from `spec` =
           (model factory, its arguments, uniform_mesh arguments), so a search does not depend on which process runs it
           or in which order; the results are merged serially in the order of the jobs.  Without a pool the same
           function runs in-process, with the same results.

An edge records that a Newton-type search started near the parent converged to the child.  It is NOT a heteroclinic
connection of the mass flow.  The graph is a record of the searches: for completeness checks and for reproducing a
catalogue.

Limits.
  * The orbit space is the quotient by every symmetry of (g, V), not only by the gauge group of the slice.  A
    solution and its mirror image are then one node, so node counts are not counts of critical points on the quotient
    by the gauge group; do not use them in Morse inequalities or signed counts.
  * The centre test.  The centre slope that the test sees on genuine states is numerical, not the regular-centre value
    O(e^{2 xi}), and it grows like e^{-2 xi_min}.  On SU(2), uniform_mesh(x0, 30, 0.5, 8), the vacuum reached by descent
    has 3.4e-4 at x0 = -30 and 6.5e-3 at x0 = -32; by the same law it would pass 1e-2 near x0 = -32.2, and BM_1 near
    -33.3.  So the test is safe for inner ends down to about -30; deeper inner ends need another throat signature.
  * Upward directions.  Most of the n_up softest stable directions are modes of the outer end of the
    box and put very little into the core, so upward searches along them start from the parent itself.
  * A search that raises is stored as converged False, iterations 0, like a search that did nothing.
"""
from __future__ import annotations

import json
import time

import numpy as np

from .mesh import uniform_mesh
from .pin import tangents                                          # the symmetry directions J_k w
from .system import State, System


def _search_job(job):
    """One search: (spec, w, phi, target, maxit) -> dict.  Module level, so that a process pool can run it."""
    (factory, args, mesh_args), w, phi, k, maxit = job
    t0 = time.time()
    sy = System(factory(*args), uniform_mesh(*mesh_args))
    try:
        st, ok, its = sy.ef_search(sy.make_state(w, phi), k, maxit=maxit)
        if ok:
            st, ok = sy.newton(st)
    except (ValueError, np.linalg.LinAlgError, RuntimeError):
        return dict(ok=False, its=0, seconds=round(time.time() - t0, 2))
    res = dict(ok=bool(ok), its=int(its), seconds=round(time.time() - t0, 2))
    if ok:
        res.update(phi=st.phi, chi=st.chi, w=st.w)
    return res


def _weights(sy, st):
    """Weights A g of the eigenproblem delta^2 M v = lambda A g v at the nodes (g = 1 for a variable kinetic matrix)."""
    A = np.exp(-sy.mesh.xi) * st.chi / st.phi ** 3
    g = np.asarray(sy.model.g, float) if sy.model.kin is None else np.ones(sy.model.m)
    if g.ndim == 2:
        g = np.diag(g)
    return A[:, None] * g[None, :]


def vertical_fraction(sy, st, vw):
    """Relative weighted least-squares residual of vw (n, m) against the constant rotations of st; 1 without symmetry."""
    T = tangents(sy.model, st.w)
    if T is None:
        return 1.0
    wt = np.sqrt(_weights(sy, st))
    Amat = (T * wt[:, None, :]).transpose(0, 2, 1).reshape(-1, T.shape[1])
    b = (vw * wt).reshape(-1)
    c, *_ = np.linalg.lstsq(Amat, b, rcond=None)
    return float(np.linalg.norm(b - Amat @ c) / max(np.linalg.norm(b), 1e-300))


def fingerprint(sy, st):
    """V(w) and the kinetic density at the quadrature points, as one flat array."""
    f, d = sy.mesh.at_q(st.w)
    V = sy.model.pot(f)[0]
    if sy.model.kin is None:
        g = np.asarray(sy.model.g, float)
        K = np.sum(g * d ** 2, axis=-1) if g.ndim == 1 else np.einsum('...a,ab,...b->...', d, g, d)
    else:
        K = np.einsum('...a,...ab,...b->...', d, sy.model.kin(f)[0], d)
    return np.concatenate([np.ravel(V), np.ravel(K)])


class Landscape:
    """Graph of the solutions of one model on one uniform mesh, found by downward and upward eigenvector-following
    searches: System `sy`, `nodes`, search `edges`. spec = (factory, args, uniform_mesh args)."""
    def __init__(self, spec, max_index=3, sizes=(0.15, 0.4), n_up=2, mass_tol=1e-8, fp_tol=1e-5, end_tol=1e-12,
                 centre_tol=1e-2, centre_band=1.0, sigma=-6.0, maxit=200, pool=None, log=print):
        """spec = (model factory, factory arguments, uniform_mesh arguments); pool: a multiprocessing pool or None."""
        self.spec = (spec[0], tuple(spec[1]), tuple(spec[2]))
        self.sy = System(spec[0](*spec[1]), uniform_mesh(*spec[2]))
        self.max_index, self.sizes, self.n_up = max_index, tuple(sizes), n_up
        self.mass_tol, self.fp_tol, self.end_tol, self.sigma, self.maxit = mass_tol, fp_tol, end_tol, sigma, maxit
        self.centre_tol, self.centre_band, self.pool, self.log = centre_tol, centre_band, pool, log
        self.nodes: list[dict] = []
        self.edges: list[dict] = []

    def at_ends(self, st):
        """V(w) at the two end nodes of the mesh."""
        V = self.sy.model.pot(st.w[[0, -1]])[0]
        return float(V[0]), float(V[1])

    def centre_slope(self, st):
        """max |d ln phi / d xi| over the mesh nodes in [xi_min, xi_min + centre_band] (about 0 for a regular centre)."""
        m = self.sy.mesh
        x = m.xi[m.xi <= m.xi[0] + self.centre_band]
        return float(np.max(np.abs(m.interp(st.phi, x, derivative=True) / m.interp(st.phi, x))))

    def is_artefact(self, st):
        """True if V(w) at either end node is at least `end_tol` or `centre_slope(st)` is at least `centre_tol`;
        `merge` records such a state as 'artefact', not as a node."""
        return max(self.at_ends(st)) >= self.end_tol or self.centre_slope(st) >= self.centre_tol

    # ----------------------------------------------------------------------------------------------------------------
    def describe(self, st):
        """Pin the System at `st` and return dict(M, index, residual, fp): the mass, index, residual and
        `fingerprint` of the state."""
        sy = self.sy
        sy.set_pin(st)
        return dict(M=float(sy.mass(st)), index=int(sy.index(st)), residual=float(sy.residual(st)),
                    fp=fingerprint(sy, st))

    def find(self, d):
        """The first node with the index of `d` (from `describe`), mass within `mass_tol` and fingerprint within
        `fp_tol` (maximum norm); None if there is none."""
        for nd in self.nodes:
            if (nd['index'] == d['index'] and abs(nd['M'] - d['M']) < self.mass_tol
                    and float(np.max(np.abs(nd['fp'] - d['fp']))) < self.fp_tol):
                return nd
        return None

    def add(self, st, source):
        """Add a converged state; returns (node id, is_new)."""
        d = self.describe(st)
        nd = self.find(d)
        if nd is not None:
            nd['hits'] += 1
            return nd['id'], False
        nd = dict(id=len(self.nodes), hits=1, source=source, state=st.copy(), **d)
        self.nodes.append(nd)
        return nd['id'], True

    # ----------------------------------------------------------------------------------------------------------------
    def directions(self, nd):
        """(unstable, stable, gauge) at the node `nd`: lists of (eigenvalue, w-part) of its unstable directions and of
        its n_up softest stable ones, without gauge modes, and the number of gauge modes left out; len(unstable) should
        be the index."""
        sy, st, i = self.sy, nd['state'], nd['index']
        sy.set_pin(st)
        T = tangents(sy.model, st.w)
        ng = 0 if T is None else T.shape[1]
        lam, vec = sy.spectrum(st, k=i + self.n_up + ng + 2, sigma=self.sigma, vectors=True)
        unstable, stable, gauge = [], [], 0
        for t in np.argsort(lam):
            vw = vec[:, 2:, t]
            if ng and vertical_fraction(sy, st, vw) < 0.1:
                gauge += 1
                continue
            (unstable if lam[t] < 0 else stable).append((float(lam[t]), vw))
        return unstable, stable[:self.n_up], gauge

    def search_from(self, nid):
        """The search jobs from one node (start state and target index for each direction, sign and size)."""
        nd = self.nodes[nid]
        i = nd['index']
        unstable, stable, gauge = self.directions(nd)
        if len(unstable) != i:
            self.log(f"   node {nid}: {len(unstable)} unstable directions found for index {i}")
        dirs = []
        if i - 1 >= 0:
            dirs += [('down', j, v, i - 1) for j, (_, v) in enumerate(unstable)]
        if i + 1 <= self.max_index:
            dirs += [('up', j, v, i + 1) for j, (_, v) in enumerate(stable)]
        return [dict(parent=nid, kind=kind, j=j, sign=sgn, size=size, target=k,
                     w=nd['state'].w + sgn * size * v / np.max(np.abs(v)), phi=nd['state'].phi)
                for kind, j, v, k in dirs for sgn in (1, -1) for size in self.sizes]

    def merge(self, job, res):
        """Record one search as an edge; returns the child id if it is a new node, else None."""
        child, new = None, None
        if res['ok']:
            st = State(res['phi'], res['chi'], res['w'])
            if self.is_artefact(st):
                child = 'artefact'
            else:
                child, is_new = self.add(st, source=f"{job['kind']} from {job['parent']}, j {job['j']}, "
                                                    f"sign {job['sign']:+d}, size {job['size']}")
                new = child if is_new else None
        self.edges.append(dict({k: job[k] for k in ('parent', 'kind', 'j', 'sign', 'size', 'target')},
                               ok=res['ok'], its=res['its'], seconds=res['seconds'], child=child))
        return new

    def run(self, seeds, rounds=4):
        """Add the seeds as nodes, then search from the new nodes round by round until a round finds no new node or
        `rounds` rounds have run; returns self.

        seeds: list of (name, state) on the mesh of self.sy (Newton is applied first)."""
        front = []
        for name, st in seeds:
            st, ok = self.sy.newton(st)
            if not ok:
                self.log(f"   seed {name}: Newton failed")
                continue
            nid, is_new = self.add(st, source=f"seed {name}")
            if is_new:
                front.append(nid)
        for rd in range(rounds):
            t0 = time.time()
            jobs = [job for nid in front for job in self.search_from(nid)]
            args = [(self.spec, job['w'], job['phi'], job['target'], self.maxit) for job in jobs]
            results = self.pool.map(_search_job, args, chunksize=1) if self.pool is not None else map(_search_job, args)
            nxt = []
            for job, res in zip(jobs, results):
                c = self.merge(job, res)
                if c is not None:
                    nxt.append(c)
            self.log(f"   round {rd + 1}: searched {len(front)} nodes, {len(nxt)} new, {len(self.nodes)} nodes, "
                     f"{len(self.edges)} edges, {time.time() - t0:.0f} s")
            if not nxt:
                break
            front = nxt
        return self

    # ----------------------------------------------------------------------------------------------------------------
    def graph(self):
        """Nodes (without states and fingerprints) and edges, as plain data."""
        keep = ('id', 'M', 'index', 'residual', 'hits', 'source', 'label')
        return dict(nodes=[{k: nd[k] for k in keep if k in nd} for nd in self.nodes], edges=[dict(e) for e in self.edges])

    def save(self, path):
        """Write `graph()` to `path` as JSON (indent 1, UTF-8, LF line ends)."""
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(self.graph(), fh, indent=1)

    def summary(self):
        """Text lines: per node, the children found downward and upward, with counts and the number of searches."""
        lines = []
        for nd in sorted(self.nodes, key=lambda n: (n['index'], n['M'])):
            row = f"   [{nd['id']:2d}] i {nd['index']}  M {nd['M']:.10f}  {nd.get('label', ''):14s}"
            for kind in ('down', 'up'):
                es = [e for e in self.edges if e['parent'] == nd['id'] and e['kind'] == kind]
                if not es:
                    continue
                cnt: dict = {}
                for e in es:
                    cnt[e['child']] = cnt.get(e['child'], 0) + 1
                parts = ", ".join(f"{'none' if c is None else c}: {n}" for c, n in
                                  sorted(cnt.items(), key=lambda x: (0, x[0], '') if isinstance(x[0], int) else (1, 0, str(x[0]))))
                row += f"  {kind} {len(es)} -> {parts}"
            lines.append(row)
        return lines
