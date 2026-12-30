"""The pin: how the zero modes of a continuous symmetry are removed from the Hessian, for any model.

The problem.  A model may have a continuous symmetry w -> exp(theta J) w with constant generators J_1, ..., J_k
(`Model.J`).  The discrete action is invariant under it, so at a critical point every direction

        n_xi = (J_xi w_j) at every node j,   J_xi = sum_i xi_i J_i     (the metric does not move)

is an exact null vector of the Hessian H.  The directions that do not vanish span a space N of dimension
d = k - dim(stabiliser of the state).  A singular H spoils three things: the Newton step; the inertia count, where
rounding decides the sign of a null pivot, so that the index comes out too high or too low; and eigenvector following,
which divides by the eigenvalues.

The pin.  A positive semidefinite term P = sum_r c_r t_r t_r^T is added to H, each t_r a vector at one node, so that
the matrix stays banded.  Write B for the map v -> (t_r . v at the node of r).  If

    (i)  there are exactly d terms, and
    (ii) B is one-to-one on N (the d x d matrix of the values t_r . n_a on a basis n_a of N is invertible),

then H + P is non-singular for every positive stiffness and has as many negative eigenvalues as H:

    (H + P) v = 0   =>   n^T P v = 0 for all n in N   =>   B v = 0, by (i) and (ii)   =>   H v = 0   =>   v in N
                    =>   v = 0, by (ii);

and the count cannot change on the way to stiffness 0+, where the d null eigenvalues move to the positive side at first
order.  So such a pin adds nothing to the index.  Fewer terms leave null vectors.  More terms, or terms on directions
that are not null, can remove negative directions and understate the index.

The argument is about the eigenvalue 0 and does not carry over to the number of eigenvalues below another number s: the
directions are not null vectors of H - (s / 2) M, and a term moves the eigenvalues that its vector t_r reads.  So the
counts below a shift are taken without the complement terms (`System.index`, `System.conjugate_points`,
`spectra.Block.negatives`, `bordered.Constrained.index`).  They do not need them, because the shift separates the null
eigenvalues from the threshold.

The two parts of the pin.

  * The penalty at node 0, as in every version of the solver: (c / 2) |T (w_0 - ref)|^2 with T the rows J_i ref, ref
    the value of w at node 0 when the pin was set (`System.set_pin`, `System.pin_at`) and c = `System.pin`.  It is a
    functional: it enters S, the gradient and the Hessian, and it selects one point of the orbit, T (w_0 - ref) = 0.
    It holds the generators that move the value at node 0.  At a regular origin that value is the vacuum, so it holds
    nothing of the stabiliser of the vacuum, however far those generators move the solution elsewhere: in SO(8) [2^4]
    four of the six generators fix the vacuum, and a solution that two of them move kept two null vectors.

  * The complement (this module): one term for every null direction that the penalty at node 0 does not hold, placed
    at the node and in the field direction where that direction is largest.  It is chosen for the state at which the
    Hessian is assembled and enters the Hessian only.  It adds nothing to S or to the gradient, so the residual stays
    that of the equations and a converged state solves them.  (A penalty with a fixed reference at an interior node
    would not do: it can be met only by turning the state, and where the iteration has reached an invariant state it
    cannot be met at all, so Newton would converge to a state that does not solve the equations.)

Which symmetry directions are null.  Only at a solution is every direction that moves the state a null vector.  At any
state H n_xi = -J_xi^T G (the gradient G turned by the generator), so the residual of n_xi as a null vector is the size
of the gradient against the size of the orbit, and two kinds of states have symmetry directions that are not null:

  * a state far from every solution; and
  * a state near a solution that the generator fixes.  With delta the part of the state off the invariant solution,
    n_xi = J_xi delta is an ordinary direction of the Hessian of that solution, however small delta is, with the
    eigenvalues that its symmetry-breaking perturbations have.  A term on it is a term on a direction that is not null:
    the SU(2) solution in both blocks of Sp(4) [2,2] has index 3 (eigenvalues -0.9557, -0.0969, -0.0969) and was counted
    with index 2 at a distance of 1e-6, the same solution of Sp(6) [2,2,2] with 3 instead of 6, and eigenvector
    following did not arrive at either.

So a direction gets a term only if it is a null vector of the Hessian: its residual

        r(n) = |K n| / |M n|,    K = 2 H without any pin (the matrix of `System.spectrum`),  M the lumped weight,

both in the scaled variables, is below a tolerance.  In the scaled variables the weight A g of the eigenvalue problem is
1 at the nodes, so M is the diagonal of the nodal weights int B_i dxi, and r is in the units of the eigenvalues of
`System.spectrum`: r(n) = |lambda| for an eigenvector.  On a space of directions the residuals are the square roots of
the eigenvalues of (K Y)^T (K Y) against (M Y)^T (M Y), and the null part is spanned by the eigenvectors below the
tolerance (`null_part`).  Measured: 1e-13 to 1e-12 at a converged solution (up to 1e-7 where the inner end is deep);
6 to 16 times `System.residual` on the way to a solution that the symmetry moves for the Sp models (0.1 to 0.5 at a
residual of 0.02 to 0.05, 1.3e-5 at 1e-6), and 28 to 62 times for SU(4) [2,2]; 1.09 at every distance from 1e-6 to 3e-2 off the invariant solutions of Sp(4) and Sp(6); 0.7 to 80 in searches
that approach them.

  * NULL_TOL, for `System.index`, `spectrum`, `conjugate_points` and Newton.  A Newton iteration is free until the
    direction has become null and is pinned from there on.  Before that the small eigenvalue does no harm: the gradient
    is orthogonal to the orbit (G . J_xi w = 0 exactly, for the discrete functional), so the step has no large part
    along it; the harm of the singular matrix is at rounding level, in the last steps, where the pin is on.
  * SEARCH_TOL, for eigenvector following on its way (`System.ef_search`): a heuristic.  Unpinned, a nearly null
    direction takes a place among the lowest eigenvectors, and the floor on small eigenvalues turns its small gradient
    component into a long step along the orbit, which uses up the trust region (the solution with two sign changes in
    one block of Sp(4), coarse mesh: 9 iterations with the direction pinned, not there after 200 without).  The state
    that a search returns is always checked with NULL_TOL: Newton, then the index.

Choosing the complement (`complement`), in the scaled variables of `System.scaling`, in which the matrix is of order
one:

    1. Moving directions.  The singular values of xi -> (J_xi w_j)_j, with every generator scaled to unit Frobenius
       norm and the nodes weighted by g, are compared with the size of w: a direction counts as moving the state when
       it turns it by more than MOVE_TOL, relative.  The others belong to the stabiliser of the state: their
       directions vanish to rounding.
    2. A basis n_1, ..., n_d of the moving directions that is orthonormal in the scaled variables.
    3. What node 0 holds.  The penalty at node 0 gives the quadratic form c |T n(node 0)|^2 on them.  Its eigenvalues
       are the first-order values of the pinned eigenvalues (Rayleigh quotients in the scaled variables).  A direction
       with a value of HOLD_MIN or more is held; the eigenvectors below span what node 0 leaves.
    4. The null part of what node 0 leaves (`null_part`, with the tolerance of the caller): N_c, of dimension d_c.
    5. One term for each direction of N_c, by pivoting: among all nodes take the one where the remaining directions
       have the largest singular value sigma, with singular vectors u (fields) and v (directions); add the term
       (STRENGTH / 2) (u . v_scaled(node) / sigma)^2, which reads the amplitude of v; remove v from the remaining
       directions; repeat.  The matrix of (ii) is then triangular with unit diagonal on N_c, and every sigma^2 is at
       least 1 / (number of nodes times fields), so no pivot is small.

To first order the complement gives its directions the matrix STRENGTH L^T L with L unit triangular (the matrix of (ii)),
on every mesh; for one direction that is the eigenvalue STRENGTH, and for several the eigenvalues lie on both sides of it.
The penalty at node 0 is left as it is; its strength falls like exp(xi_min) with the inner end
of the mesh, and
where it falls below HOLD_MIN the complement takes the direction over.  Where node 0 holds every direction no residual
is computed and the Hessian has no further term.

`System.spectrum` does not use the complement terms: it removes the complement directions exactly, by restricting to
their weight-orthogonal complement, which leaves every other eigenvalue as it is (a penalty at an interior node would
move them).  `System.conjugate_points` uses them (at shift 0).  The positions that it lists for a symmetry direction depend
on them and on the penalty; the number does not.

Limits.
  * Constant generators only.  For a callable `Model.J` (a symmetry pulled back to a curved chart) the callable returns
    the rows of the penalty at node 0, which need not be the tangent vectors, so no complement is built and a
    direction that fixes the value at node 0 stays unpinned.
  * A symmetry direction with a residual between NULL_TOL and the size of the eigenvalues is neither null nor clearly
    not: its eigenvalue is counted with its sign.  This is the case at a state that is not a solution (whose index is
    then that of the matrix as it is), and within NULL_TOL of a bifurcation that breaks the symmetry, where the count
    is undecided by as many as there are such directions.  A state that is invariant up to a relative MOVE_TOL has no
    symmetry directions at all.
  * SEARCH_TOL is a heuristic of the search.  An invariant solution is approached with its directions pinned, and may
    then be missed, when the part of the state off it lies along symmetry-breaking perturbations with eigenvalues
    below SEARCH_TOL (the -0.0969 pair of the Sp solutions is such a pair; a general start has other parts, residual
    1.09, and arrives).
  * The penalty at node 0 keeps all its rows at every state: those below HOLD_MIN (an over-pinning that moves an
    eigenvalue by about HOLD_MIN or less: an estimate, not a bound) and those of directions that are not null.  Its strength on a direction is
    c |J_xi ref|^2 times the share of the direction at node 0, so it vanishes with the square of the distance from a
    state that the generator fixes, and no solution with J_xi ref != 0 is invariant: only states far from every
    solution are concerned.

    tangents      the symmetry directions J_i w at every node
    generators    the constant generators of a model as an array (k, m, m)
    directions    a basis of the symmetry directions that move a state (steps 1 and 2)
    null_part     the part of a space of directions that is null for the Hessian (step 4)
    complement    the complement terms and directions for a state (steps 3 to 5)
    Complement    their container
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MOVE_TOL = 1e-8        # a symmetry direction moves the state when it turns it by more than this, relative to |w|
HOLD_MIN = 1e-9        # smallest strength (scaled Rayleigh quotient) with which the penalty at node 0 holds a direction
NULL_TOL = 1e-3        # a symmetry direction is a null vector of the Hessian when its residual is below this
SEARCH_TOL = 0.5       # the residual below which eigenvector following pins a direction on its way (a heuristic)
STRENGTH = 1.0         # first-order eigenvalue that a single complement term gives its direction, in the scaled variables


def generators(model):
    """The constant generators of the model's symmetry as an array (k, m, m); None for a model without a symmetry or
    with a callable `J`."""
    J = model.J
    if J is None or callable(J):
        return None
    return np.asarray(J, float).reshape(-1, model.m, model.m)


def tangents(model, w):
    """The symmetry directions J_k w at every node of the nodal fields w, shape (n, k, m); None for a model without
    symmetry.  For a callable `J` the rows J(w_j) are returned as they are (for a pulled-back model they are the rows
    of the penalty at node 0, not tangent vectors: see the module docstring)."""
    J = model.J
    if J is None:
        return None
    if callable(J):
        return np.array([np.atleast_2d(J(wi)) for wi in w])
    return np.einsum('kab,nb->nka', generators(model), w)


@dataclass
class Complement:
    """The complement of the pin for one state: `rows[r]` at node `nodes[r]` gives the term
    (STRENGTH / 2) (rows[r] . v(nodes[r]))^2 for a field perturbation v, and `null[:, :, r]` is the symmetry direction
    that term r holds (shape (n, m, r), in the fields' units; the directions are orthonormal in the scaled variables).
    Term r reads 1 on direction r and 0 on the directions after it.

    `report`: 'generators' k; 'moving' d, the dimension of the space of symmetry directions of the state; 'held', the
    strengths of the directions that the penalty at node 0 holds; 'left', the strengths below HOLD_MIN; 'residuals',
    those of the directions that node 0 leaves as null vectors of the Hessian, ascending (empty if no Hessian was
    given); 'nodes' and 'pivots' (the sigma of each term)."""
    nodes: np.ndarray
    rows: np.ndarray
    null: np.ndarray
    report: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.nodes)


def directions(model, w, scale, move_tol=None):
    """A basis of the symmetry directions that move the nodal fields w (shape (n, m)), orthonormal in the scaled
    variables: an array (n, m, d) of scaled field directions (multiply by `scale` for the fields' units), d = 0 for
    an invariant state.  None for a model without constant generators.  Steps 1 and 2 of the module docstring.

    scale       the scaling of the fields, shape (n, m): field = scale * scaled field (`System.scaling`)"""
    w = np.asarray(w, float)
    n, m = w.shape
    J = generators(model)
    if J is None:
        return None
    size = np.sqrt(np.sum(J * J, axis=(1, 2)))
    if not np.any(size > 0):
        return np.zeros((n, m, 0))
    T = np.einsum('kab,nb->nka', J[size > 0] / size[size > 0][:, None, None], w)        # (n, k, m), unit generators
    g = np.abs(np.asarray(model.g, float))
    # 1. the directions that move the state
    _, sv, Vh = np.linalg.svd((T * np.sqrt(g)).transpose(0, 2, 1).reshape(n * m, -1), full_matrices=False)
    move_tol = MOVE_TOL if move_tol is None else move_tol
    C = Vh[sv > move_tol * np.sqrt(np.sum(g * w * w))].T                               # (k, d)
    d = C.shape[1]
    if d == 0:
        return np.zeros((n, m, 0))
    # 2. a basis of their null vectors, orthonormal in the scaled variables
    scale = np.asarray(scale, float).reshape(n, m)
    Q, _, _ = np.linalg.svd((np.einsum('nka,kd->nad', T, C) / scale[:, :, None]).reshape(n * m, d), full_matrices=False)
    return Q.reshape(n, m, d)


def null_part(Y, action, weight, null_tol=None):
    """The part of the span of the scaled directions Y (shape (n, m, d), orthonormal) that is null for the Hessian to
    within `null_tol`: step 4 of the module docstring.  Returns (Y0, residuals): Y0 of shape (n, m, d0), orthonormal
    in the scaled variables, and the d residuals in ascending order, the first d0 of them below `null_tol`.

    action      action(Y) -> the scaled matrix K = 2 H applied to the directions, shape (rows, d)
    weight      the nodal weights of the lumped scaled weight matrix, shape (n,)"""
    n, m, d = Y.shape
    if d == 0:
        return Y, np.zeros(0)
    R = np.asarray(action(Y), float).reshape(-1, d)
    W = (np.asarray(weight, float)[:, None, None] * Y).reshape(n * m, d)
    L = np.linalg.cholesky(W.T @ W)                                 # |K Y c| / |weight Y c| over the combinations c
    Li = np.linalg.inv(L)
    val, C = np.linalg.eigh(Li @ (R.T @ R) @ Li.T)
    res = np.sqrt(np.maximum(val, 0.0))
    C0 = (Li.T @ C)[:, res < (NULL_TOL if null_tol is None else null_tol)]
    if C0.shape[1] == 0:
        return np.zeros((n, m, 0)), res
    Q, _, _ = np.linalg.svd((Y @ C0).reshape(n * m, -1), full_matrices=False)
    return Q.reshape(n, m, -1), res


def _node0_rows(model, ref):
    """Covariant rows of the node-0 penalty at `ref`: (G(ref) / det(G(ref))^(1/m)) applied to each tangent J_k ref,
    shape (r, m), so that the penalty respects the kinetic metric G (leaving G-orthogonal splits uncoupled) while
    reducing identically to J_k ref whenever G is isotropic."""
    ref = np.asarray(ref, float)
    if not callable(model.J) and np.asarray(model.J).ndim == 2:
        T = (np.asarray(model.J, float) @ ref)[None, :]
    else:
        T = np.atleast_2d(np.asarray(model.J(ref) if callable(model.J) else (np.asarray(model.J, float) @ ref), float))
    if model.kin is not None:
        G0 = np.asarray(model.kin(ref)[0], float)
        _, logdet = np.linalg.slogdet(G0)
        return T @ (G0 * np.exp(-logdet / len(G0)))
    g = np.asarray(model.g, float)
    return T * (g * np.exp(-float(np.mean(np.log(g)))))[None, :]


def complement(model, w, scale, ref, stiffness, action=None, weight=None, move_tol=None, hold_min=None,
               null_tol=None):
    """The complement of the pin for the nodal fields w (shape (n, m)): see the module docstring.

    scale       the scaling of the fields, shape (n, m): field = scale * scaled field (`System.scaling`)
    ref         the reference of the penalty at node 0, shape (m,); None if there is no such penalty
    stiffness   the stiffness c of the penalty at node 0 (`System.pin`)
    action      action(Y) -> the scaled matrix K = 2 H (without any pin) applied to scaled field directions Y of
                shape (n, m, d), as an array (rows, d); with it and `weight`, only the directions that are null to
                within `null_tol` get a term (`null_part`).  None: w is taken to be a critical point, at which every
                symmetry direction is null
    weight      the nodal weights of the lumped scaled weight matrix, shape (n,)

    Returns a `Complement`; it is empty for a model without constant generators, and where node 0 holds everything."""
    w = np.asarray(w, float)
    n, m = w.shape
    J = generators(model)
    report = dict(generators=0 if J is None else len(J), moving=0, held=[], left=[], residuals=[], nodes=[], pivots=[])
    empty = Complement(np.zeros(0, int), np.zeros((0, m)), np.zeros((n, m, 0)), report)
    if J is None:
        return empty
    scale = np.asarray(scale, float).reshape(n, m)
    Y = directions(model, w, scale, move_tol)
    d = Y.shape[2]
    report['moving'] = d
    if d == 0:
        return empty
    # 3. what the penalty at node 0 holds
    if ref is None or not stiffness > 0:
        rho, Z = np.zeros(d), np.eye(d)
    else:
        F0 = _node0_rows(model, ref) @ (scale[0][:, None] * Y[0])                      # (k, d): covariant T n(node 0)
        rho, Z = np.linalg.eigh(stiffness * F0.T @ F0)
    left = rho < (HOLD_MIN if hold_min is None else hold_min)
    report['held'] = [float(x) for x in rho[~left]]
    report['left'] = [float(x) for x in rho[left]]
    if not np.any(left):
        return empty
    Yc = Y @ Z[:, left]                                                                # (n, m, d_c)
    # 4. of these, the directions that are null vectors of the Hessian
    if action is not None:
        Yc, res = null_part(Yc, action, weight, null_tol)
        report['residuals'] = [float(x) for x in res]
        if Yc.shape[2] == 0:
            return empty
    # 5. one term for each of them, by pivoting over the nodes (in the local kinetic metric so G-orthogonal splits stay
    # uncoupled: for diagonal G the correlation matrix is the identity and the Cholesky factor C is omitted)
    C_all = None
    if model.kin is not None:
        Gk = np.asarray(model.kin(w)[0], float)
        d_inv = 1.0 / np.sqrt(np.maximum(np.diagonal(Gk, axis1=-2, axis2=-1), 1e-12))
        Ghat = d_inv[:, :, None] * Gk * d_inv[:, None, :]
        C_all = np.linalg.cholesky(0.5 * (Ghat + np.transpose(Ghat, (0, 2, 1))))
    basis = np.eye(Yc.shape[2])                                                        # the directions still free
    nodes, rows, pivots, taken = [], [], [], []
    for _ in range(Yc.shape[2]):
        Mj = Yc @ basis
        Mt = Mj if C_all is None else np.einsum('nji,njk->nik', C_all, Mj)
        j = int(np.argmax(np.linalg.norm(Mt, ord=2, axis=(1, 2))))
        u, sg, vh = np.linalg.svd(Mt[j])
        nodes.append(j)
        pivots.append(float(sg[0]))
        cov = u[:, 0] if C_all is None else C_all[j] @ u[:, 0]
        rows.append(cov / (sg[0] * scale[j]))
        taken.append(basis @ vh[0])                                                    # v: the direction this term reads
        basis = basis @ vh[1:].T                                                       # remove v, keep the rest
    report['nodes'], report['pivots'] = nodes, pivots
    return Complement(np.array(nodes, int), np.array(rows), scale[:, :, None] * (Yc @ np.array(taken).T), report)
