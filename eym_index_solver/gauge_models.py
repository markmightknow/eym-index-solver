"""Named models with explicit formulas, each normalised so that 2 V(0) = 1.

    su2_model                 SU(2) [2]: Bartnik-McKinnon
    sun_principal(N, s)       principal (Abelian) SU(N) in the unit-origin fields u_j = w_j / sqrt(j (N - j)), with the
                              coupling homotopy s (s = 1 is SU(N); s = 0 decouples the fields except through gravity)
    so5_model(alpha)          SO(5) [3,1,1]: two SU(2) fields coupled only through gravity

The same models (and any other) can be built from Lie data with `lie.from_matrices`; the unit tests compare the two.
"""
from __future__ import annotations

import numpy as np

from .model import Model, _quadratic_in_x


def su2_model():
    """The SU(2) model 'SU(2) [2]': one field with g = 1, V = (1 - w^2)^2 / 2 (so 2 V(0) = 1), vacuum w = 1 and no
    symmetry generator."""
    g = np.array([1.0])

    def pot(w):
        u = w[..., 0]
        x = 1.0 - u * u
        return 0.5 * x * x, (-2.0 * u * x)[..., None], (-2.0 + 6.0 * u * u)[..., None, None]
    return Model("SU(2) [2]", g, pot, np.array([1.0]))


def sun_principal(N, coupling=1.0):
    """Principal SU(N) in unit-origin fields u_1..u_{N-1}.

    Kleihaus-Kunz-Sood-Wirschins (1998), eq. (27):  mu' = N sum gamma_j u_j'^2 + (1/(4 x^2)) sum f_j^2,
    gamma_j = j (N - j), f_j = gamma_j u_j^2 - gamma_{j-1} u_{j-1}^2 + 2j - N - 1.  With x_j = 1 - u_j^2 this is
    V = (1/2) x^T C x, C_jj = gamma_j^2, C_{j,j+1} = -(1/2) gamma_j gamma_{j+1}.

    `coupling` = s gives C(s) = s C + (1 - s) diag(gamma).  s = 1 is SU(N).  At s = 0 the model is N - 1 gravitating SU(2)
    fields with weights gamma_j that feel each other only through the metric (for N = 3 the "SO(5)" model).  The row sums
    of C are gamma_j (the second difference of j (N - j) is -2), so they do not depend on s: the embedded Bartnik-McKinnon
    solutions u_1 = ... = u_{N-1}, the vacua and the limiting charge are the same for all s.  (Multiplying only the
    off-diagonal entries by s would NOT give this model at s = 0: it changes the force on each field as well.)
    """
    j = np.arange(1, N)
    gam = (j * (N - j)).astype(float)
    C = np.diag(gam ** 2)
    for a in range(N - 2):
        C[a, a + 1] = C[a + 1, a] = -0.5 * gam[a] * gam[a + 1]
    C = coupling * C + (1.0 - coupling) * np.diag(gam)
    q2 = N * (N * N - 1) / 6.0                  # 2 V(0) = sum of gamma_j = squared charge of the limiting solution
    return Model(f"SU({N}) principal" + ("" if coupling == 1.0 else f", coupling {coupling:g}"),
                 gam / q2, _quadratic_in_x(C / q2), np.ones(N - 1), mass_unit=float(np.sqrt(q2)),
                 info=dict(N=N, coupling=coupling, q2=q2))


def so5_model(alpha=0.5):
    """Non-Abelian SO(5) [3,1,1]: two SU(2) fields coupled only through gravity."""
    g = np.array([alpha, 1.0 - alpha])
    return Model("SO(5) [3,1,1]", g, _quadratic_in_x(np.diag(g)), np.ones(2))
