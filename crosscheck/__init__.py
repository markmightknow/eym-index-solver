"""Independent algorithms used only to check eym_index_solver: by the e2e tests and by the article's accuracy
scripts.  Nothing here imports eym_index_solver.

    collocation   the equations of Kleihaus, Kunz, Sood and Wirschins (1998) in Schwarzschild coordinates, solved by
                  collocation (scipy solve_bvp) and by two-sided shooting
    dense         the inertia of an assembled matrix by a dense LDL^T factorisation (LAPACK, Bunch-Kaufman pivoting)
"""
