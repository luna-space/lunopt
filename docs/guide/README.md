# The LUNOPT guide

LUNOPT solves smooth nonlinear programmes

```
min f( x )   subject to   c_L ≤ c( x ) ≤ c_U,   x_L ≤ x ≤ x_U
```

by a sparse SQP (sequential quadratic programming) method, from C++ (header-only, C++23 on Eigen 5) or Python (`pip
install lunopt`). It was written for trajectory optimisation: collocation and multiple shooting problems of up to some
10⁴ unknowns, whose Jacobians and Hessians are sparse.

Every snippet in this guide is a region of a program in [examples/](../../examples), which the tests build, run and
check; `tools/check_docs.py` keeps the quoted code equal to those programs.

| Page | What it covers |
|---|---|
| [Getting started](getting-started.md) | Installing; a first problem in C++ and Python; reading the result and the log |
| [Describing a problem](problems.md) | Unknowns, bounds and scales; equations and inequalities; derivatives by hand or by automatic differentiation; matrices; refusing a point |
| [Choosing the Hessian](hessians.md) | Exact, by differences, by quasi-Newton updates (rank-one, BFGS, limited-memory BFGS); what `auto` picks |
| [Solving: options, results and the log](solving.md) | Tolerances and limits, warm starts, time limits and the feasibility fallback, threads; the result and why a solve stopped |
| [Optimal control](optimal-control.md) | A collocation problem assembled by hand with its sparse derivatives, solved cold and warm |
| [When a solve fails](diagnosis.md) | Infeasible problems, stalls and the diagnosis report |
| [Sensitivity](sensitivity.md) | An optimum's derivatives with respect to the problem's parameters |
| [pygmo](pygmo.md) | LUNOPT as a pygmo algorithm |
| [Reference](reference.md) | Every option, every field of the result, the stop reasons and the log's columns, in both languages |

The algorithm itself, with the equations the code cites, is [docs/algorithm.md](../algorithm.md); its measurements
against IPOPT on CUTEst's problems are [docs/benchmarks.md](../benchmarks.md).
