# Examples

Five scripts in the folder `examples/` of the repository. Run them from the repository after installing the library, for example `python examples/su2_tower.py`.

## A tower with many zeros

`su2_tower.py` builds the SU(2) solutions with 1 to 12 zeros, each from the one before by cutting in one more half-wave. It prints the index, the mass, and 1 − M, which is computed as an integral and so stays accurate when M can no longer be told from 1.

```python
--8<-- "examples/su2_tower.py"
```

Output:

```text
--8<-- "su2_tower.txt"
```

## Searching a node class

`su3_search.py` looks for all solutions of SU(3) in three classes, applies the signed count, and repeats every mass with an independent program.

```python
--8<-- "examples/su3_search.py"
```

Output, without the two progress lines:

```text
--8<-- "su3_search.txt"
```

## A model from Lie data

`own_model.py` sets up a model with four fields and a continuous family of vacua, and computes the index of an embedded SU(2) solution in it.

```python
--8<-- "examples/own_model.py"
```

Output:

```text
--8<-- "own_model.txt"
```

## Following a branch

`coupling_branch.py` follows a solution in a coupling, finds where its index changes, and steps onto the branch that is born there.

```python
--8<-- "examples/coupling_branch.py"
```

Output:

```text
--8<-- "coupling_branch.txt"
```

## Drawing solutions

`plot_solutions.py` made the figure on the [first page](index.md).

```python
--8<-- "examples/plot_solutions.py"
```
