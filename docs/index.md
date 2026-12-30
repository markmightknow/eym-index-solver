# eym-index-solver

A Python library that computes particle-like solutions of the Einstein Yang-Mills equations and their exact Morse index.

The solutions are static, spherically symmetric and asymptotically flat. The best known are the SU(2) solutions of Bartnik and McKinnon; larger gauge groups have several fields and many more solutions. All of them are saddles of the mass. The **Morse index** of a solution is the number of independent directions in which the mass decreases, and the library is built around it: you ask for a solution with a given index, and every solution comes with an index that is counted exactly for the discrete problem.

![Two solutions of SU(3): the gauge fields above, the metric functions below](images/su3_solutions.png)

*Two solutions of SU(3), drawn by [`examples/plot_solutions.py`](examples.md#drawing-solutions).*

## Where to go

| If you want to | Read |
|---|---|
| install it and compute a first solution | [Getting started](getting-started.md) |
| know the equations, the units and what the index counts | [Concepts](concepts.md) |
| see whole problems solved in a page of code | [Examples](examples.md) |
| look up a function | [API](api/index.md) |
| know how far to trust a result | [Accuracy and limits](accuracy.md) |
