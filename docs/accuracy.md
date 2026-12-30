# Accuracy and limits

## What has been checked

- **Against the literature.** The masses are compared with published ones:
    - *SU(2):* the first Bartnik-McKinnon solutions.
    - *SU(3):* all 14 solutions in Table 1 of H. P. Künzle, *Commun. Math. Phys.* **162** (1994) 371-397, with up to seven zeros in each field. The masses agree to the five printed decimals. The one exception is the last digit for the SU(2) solution with five zeros, where the table has 0.99987 and the solver gives 0.9998755.
    - *SU(4):* eight solutions tabulated by B. Kleihaus, J. Kunz, A. Sood and M. Wirschins, *Phys. Rev. D* **58** (1998) 084006. Seven masses agree to the printed digits. For the solution with one zero in the first and third fields and \(u_1 = u_3\), their Table III has 2.29105. The solver and the independent program below both give 2.29097.
- **Against independent programs.** The folder `crosscheck` solves the equations by collocation, in other variables and without any code of the library. In the example [`su3_search.py`](examples.md#searching-a-node-class) the masses agree to about \(10^{-11}\).
- **The index.** The count is compared with the eigenvalues from a separate iterative solver, and with a dense factorisation.
- **The model builder.** Potentials from Lie data are compared with explicit formulas, and with matrix representations of several groups.

These checks are part of the tests, and run on every change.

## What the code does not give

- **No proof.** The index is exact for the discrete problem. There are no interval bounds on the discretisation error, so nothing here proves that a solution exists or that the exact solution has this index. Repeat a delicate case on a second mesh.
- **No certificate of completeness.** A search finds what it finds. The signed count can show that a solution is missing, never that none is.
- **Eigenvalues near zero.** If an eigenvalue is zero up to rounding, for example at a bifurcation, its sign is undecided and so is the index. `spectrum` shows it.
- **Very deep meshes.** With an inner end far below \(\xi = -20\) the equations at the centre are lost in rounding error. The solver warns, and the index is then not reliable.

## Typical accuracy

With the mesh of the guide (h = 0.5, degree 8) the masses are right to about \(10^{-10}\). The difference 1 − M of a solution with many zeros is much smaller than that; use `mass_defect`, which keeps its relative accuracy.
