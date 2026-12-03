# Reference

The C++ API is header-only, in the namespace `lunopt`; the Python package's names are `lunopt.<name>`. Every function
that can fail returns `std::expected< T, lunopt::Error >` in C++ (`Error` has a `component` and a `message`) and
raises `lunopt.Error` in Python.

| C++ header | Contents |
|---|---|
| `lunopt/sparse.hpp` | `SparseProblem`, `SparseEvaluation`, `LowRank` |
| `lunopt/sparse_sqp.hpp` | `minimise_sparse` |
| `lunopt/sqp.hpp` | `SqpOptions`, `SqpResult`, `SqpStop`, `SqpIteration`, `SqpCounters`, `stop_name`, `sqp_heading`, `sqp_line`; the dense SQP `minimise` |
| `lunopt/dense.hpp` | `Variable`, `Constraint`, `DenseProblem` |
| `lunopt/ad.hpp` | `sparse_by_ad`, `objective_by_ad`, the dual numbers' `Duals` |
| `lunopt/dual.hpp` | `Dual< T >`: lunad's `lunad::Dual< T, lunad::Dynamic >` (any number of columns), and lunad's functions |
| `lunopt/differences.hpp` | `with_hessian_by_differences`, `hessian_pattern`, `group_columns`, `DifferenceOptions` |
| `lunopt/quasi_newton.hpp` | `with_hessian_by_updates`, `QuasiNewtonOptions`, `QuasiNewtonUpdate`, `QuasiNewtonStart`, `QuasiNewtonCounts` |
| `lunopt/sqp_diagnosis.hpp` | `diagnose`, `describe`, `SqpDiagnosis` |
| `lunopt/sensitivity.hpp` | `sensitivity`, `partials_by_differences`, `ParameterPartials`, `Sensitivity`, `SensitivityOptions` |
| `lunopt/derivative_check.hpp` | `check_derivatives` (a dense problem's Jacobian against differences) |

| Python | |
|---|---|
| `Problem` | a problem of Python functions |
| `minimise( problem, x0, **options )` | the solve; a `Result` |
| `diagnose( problem, result, count=10 )` | a `Diagnosis`; `str()` of it is the report |
| `sensitivity( problem_at, q, result, ... )` | a `Sensitivity` |
| `sqp( ... )` | the pygmo algorithm |
| `PointRefused` | the exception a function raises to refuse a point |
| `heading()` | the log's heading; `str( iteration )` is its line |

## Problem

**C++** `SparseProblem`: `variables` (`Variable`: `name`, `scale` 1, `lower` −∞, `upper` +∞), `constraints`
(`Constraint`: `name`, `target` 0, `tolerance` 10⁻⁹), and the functions

| Member | Signature | Returns |
|---|---|---|
| `objective` | `( z )` | `ObjectiveValue{ f, gradient }` |
| `values` | `( z )` | g, m values |
| `derivatives` | `( z )` | `SparseEvaluation{ g, jacobian }`, the Jacobian m × n |
| `hessian` | `( z, σ, y )` | the Hessian of `σ f + yᵀ g`, n × n, its lower triangle read |
| `objective_value` (optional) | `( z )` | f alone, for the trial points |
| `low_rank` (optional) | `( z, σ, y )` | `LowRank{ u, c }`: W = hessian + u c uᵀ |
| `weights` (optional) | | `HessianWeights::Step` (the QP's multipliers) or `LeastSquares`: what y the Hessian is asked with |

**Python** `Problem` fields:

| Field | Default | |
|---|---|---|
| `objective( x )`, `gradient( x )` | | f, and its n values |
| `constraints( x )`, `jacobian( x )` | none | c( x ), m values, and dc / dx (m × n) |
| `hessian( x, sigma, y )` | none | the Hessian of `sigma f + yᵀ c` (n × n, its lower triangle read) |
| `hessian_pattern` | none | the places the Hessian may be non-zero (a matrix, its values unread, or `( rows, columns )`), for the differences |
| `lower`, `upper` | free | the unknowns' bounds |
| `constraint_lower`, `constraint_upper` | 0, 0 | c's bounds: equal for an equation; ±inf for one side |
| `tolerance` | 10⁻⁹ | a constraint is met within this of its bounds (one value, or one a constraint) |
| `scale` | 1 | the unknowns' scales (one value, or one an unknown) |
| `names`, `constraint_names` | `x[i]`, `c[i]` | for the diagnosis and the sensitivity |

A matrix is a scipy.sparse matrix, a dense array or triplets `( rows, columns, entries )` (repeated places summed).

## Options

| C++ `SqpOptions` / Python keyword | Default | |
|---|---|---|
| `max_iterations` | 200 | the iterations' limit ([Solving](solving.md#limits)) |
| `optimality` | 10⁻⁶ | the convergence test's relative stationarity |
| `step_tolerance` | 10⁻⁹ | a step this short, in the unknowns' scales, is no step |
| `objective_scale` | 0 | the objective is divided by it (0: its size at the start) |
| `scale_large_starts` | 10⁵ | an unknown at scale 1 starting at least this large takes its size as its scale (inf: never) |
| `negligible` | 0 | a met point is done when its step's predicted gain is below this share of the objective (0: off) |
| `warm` | false | the start is a neighbouring problem's answer: the trust region open, the start's Hessian kept |
| `max_halvings` | 30 | the line search's halvings of a step |
| `fallback` | true | the feasibility fallback for a solve that does not converge |
| `max_seconds` | ∞ | the time limit |
| `threads` | 1 | the supernodal factor's threads (0: the machine's) |
| `kkt_factor` / `factor` | `Auto` / `"auto"` | `Supernodal`, `Simplicial`, or `Auto` (supernodal from 20 000 rows) |
| `progress` | none | called with each iteration (Python: `True` prints the log) |

Python's `minimise` also takes `method` (`"auto"`, `"exact"`, `"differences"`, `"quasi-newton"`, `"bfgs"`), `central`
(True: central differences), `quasi_newton_update` (`"sr1"`, `"bfgs"`, `"lbfgs"`; none: `"lbfgs"` under `"auto"`,
`"sr1"` otherwise), `quasi_newton_memory` (6) and `quasi_newton_start` (`"zero"`, `"differences"`); see
[Choosing the Hessian](hessians.md). In C++ these are `DifferenceOptions` (`central` true, `relative_step`,
`central_step`) and `QuasiNewtonOptions` (`start` `Zero`, `update` `SymmetricRankOne`, `memory` 6, `dense_limit` 1000
for `DampedBfgs`, `largest` 200: the rank-one updates' largest dense element, `skip` 10⁻⁸: their skipping rule).

## The result

| C++ `SqpResult` | Python `Result` | |
|---|---|---|
| `z` | `x` | the answer (C++: in the solver's unknowns, slacks included; Python: the problem's unknowns) |
| `f` | `f` | the objective |
| `g`, `residual` | `c` | the constraints' values (C++: and `g − target`) |
| `multipliers` | `multipliers` | y, with the Lagrangian `f + yᵀ c` |
| `converged`, `met` | `converged`, `met` | the convergence test passed; every constraint within its tolerance |
| `stop` (`stop_name`) | `stop` | why the solve ended ([Solving](solving.md#why-a-solve-stopped)) |
| `iterations`, `evaluations` | `iterations`, `evaluations` | the iterations (the restoration's and the fallback's included) and the evaluations of the values |
| `stationarity` | `stationarity` | the last iteration's relative stationarity |
| `history` | `history` | the log's iterations (`SqpIteration` / `Iteration`) |
| `counters` | `counters` | the solver's work (below) |
| `within_bounds` | | every unknown within its bounds |
| | `method`, `quasi_newton_update` | the Hessian's method and update used |
| | `hessian_groups`, `widened` | the differences' groups; whether the derived pattern was widened |
| | `updates`, `skipped` | the quasi-Newton updates made and skipped |
| | `solver` | the C++ result, in the solver's unknowns |

`counters`: `jacobians`, `hessians`, `factors` and `factor_seconds` (the KKT system's factors and their time),
`inertia` (factors that needed an inertia correction), `interior` (the bounds' interior point's QP steps),
`corrections`, `projections` (second-order corrections and projections tried, `corrected` and `projected` those
taken), `regularised` (trust region raises), `restorations` and `restoration_iterations`, `fallbacks` and
`fallback_iterations`.

## The log

One line an iteration (`sqp_line`, Python's `str( iteration )`), after `sqp_heading()`:

| Column | `SqpIteration` / `Iteration` field | |
|---|---|---|
| `iter` | `iteration` | the iteration |
| `objective` | `objective` | f at the iteration's point |
| `infeasible` | `infeasibility` | the largest constraint violation over its tolerance: 1 or less is met |
| `stationary` | `stationarity` | the larger of the convergence test's relative stationarity and its complementarity in the same units: at most `optimality` where the test holds but for the constraints |
| `step` | `step` | the step's largest component, in the unknowns' scales |
| `alpha` | `alpha` | the share of the step taken (0: the last line, converged or stopped), then `f` or `h`: the filter took it for the objective or for the violation |
| `regularised` | `regularisation` | the step's regularisation, the inertia correction's or the trust region's |
| `H` | `hessian` | `*`: the Hessian evaluated anew at the point reached |
| `evals` | `evaluations` | the evaluations so far |
| `time` | `seconds` | the seconds since the solve began |
| `restoration`, `fallback` | `restoration`, `fallback` | the feasibility restoration's and the fallback's iterations |
