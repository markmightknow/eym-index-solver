# Concepts

## The equations

The metric is static and spherically symmetric. With the areal radius \(r\),

\[
ds^2 = -N S^2\, dt^2 + \frac{dr^2}{N} + r^2 d\Omega^2, \qquad N = 1 - \frac{2 m(r)}{r},
\]

and the mass is \(M = m(\infty)\). The gauge field is purely magnetic and enters through real functions \(w = (w_1, \dots, w_m)\). In \(\xi = \ln\rho\), with \(\rho\) the isotropic radius, a model is given by one density,

\[
W = \sum_{a,b} G_{ab}(w)\, \frac{dw_a}{d\xi}\frac{dw_b}{d\xi} + V(w).
\]

`Model.g` holds a constant diagonal \(G\); `Model.kin` a matrix that depends on the fields. `Model.pot` returns \(V\) with its first and second derivatives. For SU(2), \(G = 1\) and \(V = \tfrac12 (1 - w^2)^2\).

The solver works in isotropic coordinates, with spatial metric \(\phi^4 (d\rho^2 + \rho^2 d\Omega^2)\) and lapse \(\chi/\phi\). A `State` holds the three nodal arrays `phi`, `chi` and `w`. `schwarzschild(mesh, st)` converts a state to \(r\), \(N\) and the lapse.

## What is solved

All equations follow from one functional

\[
\mathcal S[\phi, \chi, w] = \int \Bigl( -e^{\xi} \phi' \chi' + \tfrac12 e^{-\xi} \chi\, \phi^{-3}\, W \Bigr) d\xi \;+\; \text{boundary term}.
\]

Varying \(\chi\) gives the constraint that determines the metric from the fields, and on this constraint \(2\mathcal S = M\). Solutions are therefore the stationary points of the mass. The functional itself is discretised, by finite elements of high degree, so the discrete equations are exactly the gradient of a discrete functional and the Newton matrix is exactly symmetric.

## The Morse index

The index of a solution is the number of negative eigenvalues of the second variation of the mass, taken with the constraint solved. The eigenvalues are those of

\[
\delta^2 M\, v = \lambda\, A\, G\, v, \qquad A = e^{-\xi} \chi\, \phi^{-3} .
\]

The index is found without computing them. With \(n\) nodes, the \(2n\) metric unknowns contribute exactly \(n\) negative directions to the Newton matrix, whatever the solution. So

\[
\text{index} = (\text{negative eigenvalues of the Newton matrix}) - n ,
\]

and a block factorisation counts the first number by the signs of its pivots (Sylvester's law of inertia).

**What is counted.** The perturbations are changes of the fields \(w\) of the model, with the metric following. This has three consequences.

- A larger model that contains the same solution can have a larger index. The first SU(2) solution has index 1 in SU(2) and index 4 in the model of [`own_model.py`](examples.md#a-model-from-lie-data).
- Perturbations that leave the static, purely magnetic ansatz are not counted. For the SU(2) solutions there are further unstable modes of this kind (often called sphaleronic).
- Directions along a continuous symmetry of the model are not counted: they leave the mass unchanged. The solver removes them by itself ([`pin`](api/pin.md)).

**The signed count.** Where the numbers of zeros of a class cannot change under deformation, as in principal SU(N), the sum of \((-1)^{\text{index}}\) over the solutions of the class should be \((-1)^{n_1 + \dots + n_m}\). A wrong sum shows that a solution is missing. A right sum proves nothing: two missing solutions can cancel.

## Units

Every model is normalised so that \(2V(0) = 1\). Then the length unit is such that the extremal Reissner-Nordström solution with \(w = 0\) has mass 1, and the masses of the solutions with many zeros tend to 1. This makes models comparable.

`Model.mass_unit` converts to the units of the literature: multiply masses and radii by it. For principal SU(N) it is \(\sqrt{N(N^2-1)/6}\), that is 1, 2 and \(\sqrt{10}\) for N = 2, 3 and 4.

The fields of `sun_principal` are scaled to \(u_j = 1\) at the origin. The usual fields are \(w_j = \sqrt{j(N-j)}\, u_j\).

!!! note "Reading the article beside the code"
    The article writes the density as \(\tfrac12 \sum g_{ab} w_a' w_b' + P(w)\). The library leaves out the factor one half. So the article's \(g_{aa}\) is twice the library's `g[a]`, and \(P\) is the library's \(V\).

## Meshes

A mesh divides \(\xi = \ln\rho\) into elements, each with Gauss-Lobatto nodes of degree p. `uniform_mesh(a, b, h, p)` is enough for most purposes, with h = 0.5 and p = 8. `graded_mesh` and `refine_near` put small elements where they are needed, and `mesh_for` fits the mesh to the number of zeros. Beyond the outer end the exterior is an exact Schwarzschild metric.
