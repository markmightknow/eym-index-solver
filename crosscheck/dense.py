"""The inertia of a symmetric matrix by a dense LDL^T factorisation (scipy.linalg.ldl: LAPACK ?sytrf, Bunch-Kaufman
pivoting), independent of the element-by-element sweep of eym_index_solver.inertia.
"""
import numpy as np
from scipy.linalg import eigvalsh, ldl


def inertia_dense(A):
    """(negative, zero, positive) of a dense symmetric A from its Bunch-Kaufman factorisation, with the smallest
    |eigenvalue| of the 1x1 and 2x2 pivot blocks relative to the largest."""
    _, d, _ = ldl(A, lower=True, hermitian=True)
    neg = pos = zer = 0
    mags = []
    i, n = 0, d.shape[0]
    while i < n:
        if i + 1 < n and d[i + 1, i] != 0.0:
            ev = eigvalsh(d[i:i + 2, i:i + 2])
            i += 2
        else:
            ev = np.array([d[i, i]])
            i += 1
        for e in ev:
            mags.append(abs(e))
            if e < 0:
                neg += 1
            elif e > 0:
                pos += 1
            else:
                zer += 1
    mags = np.array(mags)
    return neg, zer, pos, float(mags.min() / mags.max())
