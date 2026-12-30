"""The inertia of a symmetric matrix assembled from element blocks, by a block LDL^T sweep.

Continuous elements of degree p with nv unknowns per node share one node (nv unknowns) between neighbours, so the
assembled matrix is block tridiagonal in those shared nodes.  The sweep eliminates, element by element, the p nodes that
the next element does not touch; the Schur complement on the shared node is carried forward.  By Sylvester's law of
inertia the number of negative eigenvalues of the assembled matrix is the sum of the negative counts of the eliminated
blocks plus that of the last carry.  It costs O(nel (p nv)^3), uses no eigenvalue iteration and no tolerance, and cannot
miss a mode.

The partial counts after each element are the negative counts of the matrix restricted to the nodes before the right
edge of that element, that is, with the right end held fixed (checked against dense LDL^T of the restricted matrices).
For one self-adjoint block (a Sturm-Liouville form) they do not decrease, and a rise in element e places a conjugate
point in element e (`jumps`).

The matrix of `System` is not such a block: it holds the two metric unknowns, and every node the sweep has passed adds
one negative direction from the metric part, so the raw count after element e is p (e + 1) plus the count that matters
(e from 0).  `jumps` takes that offset as an argument, and `System.conjugate_points` passes it.
"""
from __future__ import annotations

import numpy as np


def sweep(K, nv, p, partial=False):
    """(negative count, smallest |pivot eigenvalue| / largest in any block) of the matrix assembled from K[e] (shape
    (nel, (p + 1) nv, (p + 1) nv), already scaled); with `partial`, also the count after each element."""
    nb = p * nv
    neg, carry, worst, part = 0, np.zeros((nv, nv)), np.inf, []
    for e in range(K.shape[0]):
        Kaa = K[e, :nb, :nb].copy()
        Kaa[:nv, :nv] += carry
        Kab, Kbb = K[e, :nb, nb:], K[e, nb:, nb:]
        ev = np.linalg.eigvalsh(Kaa)
        neg += int(np.sum(ev < 0))
        worst = min(worst, float(np.min(np.abs(ev)) / np.max(np.abs(ev))))
        carry = Kbb - Kab.T @ np.linalg.solve(Kaa, Kab)
        if partial:
            part.append(neg)
    ev = np.linalg.eigvalsh(0.5 * (carry + carry.T))
    neg += int(np.sum(ev < 0))
    if partial:
        return neg, worst, np.array(part)
    return neg, worst


def jumps(edges, part, offset=0):
    """The right edge of every element in which the partial count rises, once per unit of rise.

    `part` are the partial counts of `sweep`; `offset` is subtracted once per element before the rises are read (count
    after element e, from 0, minus offset (e + 1)).  For a single self-adjoint block the offset is 0.  For the counts of
    `System.negative_count(partial=True)` it is the degree p of the mesh (the metric part: see the module docstring);
    `System.conjugate_points` does that.  Without the offset those counts rise by p or more in every element, and the
    result is not a list of conjugate points."""
    part = np.asarray(part) - offset * np.arange(1, len(part) + 1)
    prev = np.concatenate([[0], part[:-1]])
    return [float(edges[e + 1]) for e in range(len(part)) for _ in range(int(part[e] - prev[e]))]
