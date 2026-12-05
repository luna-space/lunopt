# Changelog

Every version of LUNOPT, the newest first. The equations are those of [docs/algorithm.md](docs/algorithm.md). The
versions up to 0.13.0 were internal, before LUNOPT was published under the Mozilla Public License 2.0; they are listed
for the record. The figures are problems solved on two sets of CUTEst problems: T0, 115 small ones (IPOPT 3.13.3
solves 113), and T1, 797 of up to about 10^4 unknowns (IPOPT 678).

## 0.24.0 (2026-12-05)

The KKT system's factor and solves on threads faster where its tree is large or a chain; the solver's arithmetic
unchanged: the same results to the bit for any number of threads. T0 113 in the same iterations; T1 665 and T1c
37.7 as 0.23.0's, their runs on one thread a problem.

- The constraints' factors applied at a solve's start (`rescale`) in a time linear in the Jacobian's entries: Eigen's
  product of an expression's diagonal and a sparse matrix evaluated the expression again for every column, a cost of
  rows times columns (3.8 s on a problem of 1.6·10^5 equations). The same results to the bit.
- The supernodal factor's solve hands its leaf subtrees to the threads in chunks (about eight a thread) and runs the
  tasks above them on a graph of their own where they are large, else in order on the calling thread, where it handed
  every task through the workers' lock: a solve's work at a supernode is a few hundred entries, about the cost of the
  handover. On a KKT system of 3.3·10^5 rows and 1.3·10^5 supernodes a solve took 9.2 ms in place of 15 ms, and the
  iterations' solves less than half their time. `SparseLdlt::solve_chunks`, `::solve_top_on_graph`.
- A task that is its parent task's only child is merged with it, so that a chain of supernodes (an optimal control
  problem's tree) is one task: on a chain of 4·10^5 rows the factor took 92 ms and the solve 137 ms on 14 threads
  against 22 ms and 10 ms on one; now as on one. The same results to the bit for any number of threads.

## 0.23.0 (2026-12-03)

Two defects found on a multiple shooting problem of 129 segments solved with the limited-memory BFGS (969 unknowns,
907 equations, the Jacobian's singular values down to 5·10^-4), which stalled a few tolerances from its constraints.
T0 solves the same problems in the same iterations (113) and T1c scores the same (37.7); T1 solves 665 as before:
POWELLSQ gained, and FERRISDC, which ends within an iteration of the 300 s limit, on the other side of it in the
release's record (solved, 666, in the run before it on the same code).

- **The KKT system's second regularisation beside a large diagonal Hessian** (7): beside a positive diagonal W (a
  limited-memory quasi-Newton's sparse part with its low-rank part's diagonal, a separable objective's) `δ_c` is
  `10^-8` over the least of its entries where that is above 1. With `δ_c` the same beside any W, the step left in its
  linearised constraints every direction whose eigenvalue of `Ĵ H⁻¹ Ĵᵀ` it outweighed, and iterative refinement no
  longer took it out: a convex QP of 201 unknowns with a Hessian of 10^8 (a chain of 200 steps; `tests/test_sqp.cpp`)
  ended unconverged after 210 iterations and now takes one; on the multiple shooting problem a quasi-Newton W of 20
  left half of the smooth part of the defects in every step. A W with entries off its diagonal is as before, and so
  is the regularisation of a trust region (11), under which the constraints' directions of small singular values stay
  damped with the step.
- **The limited-memory BFGS's pairs on the least-squares multipliers** (Q5): the weights of the Lagrangian's
  gradient's change are `min ‖ ∇f̂ + Ĵᵀ λ ‖` at the new point, not the QP's multipliers, which carry the QP's
  regularisation and the point's violation over the Jacobian's small singular values. The pairs kept those, γ grew
  with them and the next QP's multipliers with γ: on the multiple shooting problem γ went from 20 to 10^10 in twelve
  iterations and the steps to the constraints' alone. A problem says which weights its Hessian is asked with
  (`SparseProblem::weights`, `HessianWeights::Step` by default, `LeastSquares`), and `with_hessian_by_updates` sets it
  for `QuasiNewtonUpdate::LimitedBfgs`. On CUTEst with those updates the same numbers of problems are solved (T0 105,
  T1c 30; a few lost and as many gained), T0's in 38 % fewer iterations, T1c's in 2 % more. A solve may end at
  another local optimum than before: pygmo's Luksan and Vlček problem of 50 unknowns by `auto`, at 6.2325 where it
  ended at 0. The dense damped BFGS and the rank-one updates keep the step's multipliers (no gain measured).
- **The pygmo algorithm passes every option of `lunopt.minimise`**: `lunopt.sqp( ..., negligible=1e-6,
  max_seconds=600 )` and the others (`step_tolerance`, `objective_scale`, `scale_large_starts`, `warm`,
  `max_halvings`, `fallback`, `threads`, `factor`, `quasi_newton_start`); it took four before. A launcher's ascent
  through pygmo, whose propagated values scatter by 3·10^-7 of the objective, never passed `optimality` and ended
  each solve with a line search that found no step, half its time after the optimum was found; with `negligible`
  1e-6 it ends at iteration 9.

## 0.22.0 (2026-12-02)

The dual numbers are lunad's, and the documentation site. The solver is unchanged: T0, T1 and T1c solve the same
problems (113, 665, 37.7), T0's in the same iterations.

- **The dual numbers are lunad's** ([lunad](https://github.com/luna-space/lunad), Luna Space's automatic
  differentiation, MPL-2.0): `lunopt::Dual< T >` is `lunad::Dual< T, lunad::Dynamic >`, and the functions on duals
  (`sqrt`, `sin`, `atan2`, `pow`, `sinh`, ...) lunad's, found as before by argument-dependent lookup. The same values
  and derivatives, to the bit, but `atan2`'s derivatives (lunad's formula, which differs in the last bits) and `abs`
  at −0 (+0 now). `Derivatives< T >` and the concept `ConstantFor` are gone: lunad's `DynamicStorage< T >` and
  `ConstantOf`. CMake fetches lunad 0.2.0's release, pinned by its hash, where the project has no
  `lunad::lunad` target (`LUNOPT_FETCH_LUNAD`), and the installed package finds an installed lunad 0.2. The Python package does not use it.
- **The documentation site**, [lunopt.readthedocs.io](https://lunopt.readthedocs.io): the guide, the algorithm, the
  benchmarks and this changelog as Sphinx builds them from the repository's Markdown (MyST, the Furo theme), and the
  Python API from its docstrings (`.readthedocs.yaml`, `docs/conf.py`). `tools/check.sh site` builds it into
  `build/site`, every warning an error, as the CI does; the package's documentation link points to it.

## 0.21.0 (2026-12-01)

Infeasible problems end as infeasible, and sooner; the log's stationarity column counts the complementarity; the
guide. T0, T1 and T1c solve the same problems.

- **Infeasible problems end as infeasible** (16): a futile cycle is one where the iterations stall again at a
  violation no lower than the last restoration left them (they gave back what it gained, as an infeasible problem's
  iterations do, trading the violation for the objective), and the restoration ends no more than a tenth below the last
  one's violation, nor a tenfold below the stall's. At the second futile cycle in a row the solve stops `Infeasible`,
  at the restoration's answer. On x₀ + x₁ = 3 and x₀ x₁ = 4 (no real solution) the restorations and the iterations
  cycled five times, and the solve ended `Stalled` after 281 iterations at ( 1.76, 1.76 ); it now ends `Infeasible`
  after 53 at ( 1.95, 2.05 ) (IPOPT: ( 2, 2 )).
- **The feasibility search** (19) ends without a feasible point where five accepted iterations in a row lower its
  objective by less than 10⁻¹⁰ of it: at a stationary point of its least squares that did not meet the constraints it
  spent its whole budget (at least 100 iterations) on steps below its objective's rounding. With the futile cycle, T0,
  T1 and T1c solve the same problems (113, 665, 37.7), T0's in the same iterations; T1's failures end with the same answers in fewer iterations: the 16 stalled
  ones in 25 872 for 36 013, FLOSP2TH (infeasible) in 337 for 3152, FREURONE in 75 for 3031.
- **The log's `stationary` column**: the larger of the convergence test's (17) stationarity and its complementarity,
  the latter in the former's units, so that it reads at most `optimality` where the test holds but for the
  constraints. It read 0 throughout on a problem whose every unknown has two finite bounds, where the test counts every
  residual in the complementarity. The result's `stationarity` is the test's stationarity, as before.
- **The guide** ([docs/guide](docs/guide/README.md)): installing, describing a problem, choosing the Hessian, solving
  (options, results, the log, why a solve stopped), optimal control, diagnosis, sensitivity, pygmo, and a reference of
  every option and result field. Its code is eleven programs in [examples/](examples), in C++ and Python, which the
  tests build, run and check; `tools/check_docs.py` (in the gate and the CI) keeps the quoted code equal to them.
- **No leak report at Python's exit**: a script that kept its pygmo algorithm at module level printed nanobind's
  "leaked instances" list when the interpreter ended (pygmo frees the algorithm, and the result it holds, after
  LUNOPT's module); the module no longer reports them.

## 0.20.0 (2026-11-30)

The limited-memory BFGS, now Python's default for problems with a gradient and no Hessian, and Hessians with a
low-rank part. The C++ solves unchanged.

- **Python's `method="auto"`** (`lunopt.minimise`, the pygmo algorithm): the exact Hessian where the problem gives one,
  the Hessian by differences where it gives the Hessian's pattern alone (`hessian_pattern`; pygmo's
  `hessians_sparsity`), else the limited-memory BFGS below (until now the differences, a gradient and a Jacobian a
  group of unknowns at every iteration). `quasi_newton_update` is `None` by default: `"lbfgs"` where `"auto"` takes the
  quasi-Newton Hessian, `"sr1"` for `method="quasi-newton"` as before; the result's `quasi_newton_update` says which.

- **The limited-memory BFGS** (Q5) (`QuasiNewtonUpdate::LimitedBfgs`, `QuasiNewtonOptions::memory`, 6 pairs by default;
  Python's `minimise( method="quasi-newton", quasi_newton_update="lbfgs", quasi_newton_memory= )`, the pygmo algorithm's
  options, the benchmarks' `--hessian updates-lbfgs`): (Q4)'s damped updates from the last steps alone, on the scaled
  identity γ = ‖ y ‖ / ‖ s ‖, in Byrd, Nocedal and Schnabel's compact form: no dense matrix and no size limit, one
  gradient an iteration. On the 150-day low-thrust transfer of 0.19.0, with the engine off in eclipses: 85 iterations,
  90 gradients and 24 s against IPOPT's limited-memory BFGS's 181, 366 and 95 s, the same optimum (the Hessian by
  differences had run for half an hour to an hour); without eclipses 85 iterations and 22 s, where the dense BFGS took 447
  and 116 s and IPOPT 135 and 52 s. On a single and a multiple shooting problem 13 and 31 iterations (the dense BFGS 22
  and 51; the rank-one updates 10 and 11). T1c with it at every size: 30.0 of 44 (the rank-one updates 31.1, the dense
  BFGS 6.0, CUTEst's exact Hessian 37.7); of the control problems it solves READING7, which the exact Hessian does not,
  and HVYCRASH, DTOC1NA, DTOC1NB, READING6 and SREADIN3, which the rank-one updates do not; of the MPC QPs, whose exact
  Hessian is constant, none.
- **A low-rank part of the Hessian** (section 1, (Q5)): a problem may give `SparseProblem::low_rank`, W = hessian + u c
  uᵀ; the KKT system (7) is factored with the sparse part alone and solved by the Sherman–Morrison–Woodbury formula, its
  inertia by Haynsworth's formula on the small capacitance matrix, so that the inertia correction (8) works as for any
  W. The sensitivity refuses it (it needs the Hessian itself).

## 0.19.0 (2026-11-30)

A positive definite quasi-Newton Hessian, and trial points that cost no gradient. The default solves unchanged: T0
113, T1 665, T1c 37.7.

- **The damped BFGS update** (Q4) (`QuasiNewtonUpdate::DampedBfgs` in `quasi_newton.hpp`; Python's `minimise(
  method="quasi-newton", quasi_newton_update="bfgs" )`, the pygmo algorithm's `quasi_newton_update`, the benchmarks'
  `--hessian updates-bfgs`): the whole Lagrangian's Hessian as one dense matrix, by the BFGS formula with Powell's
  damping on the change of the Lagrangian's gradient, in the unknowns' scales, from Shanno and Phua's scaled identity:
  positive definite, so that the inertia correction never shifts it, at one gradient an iteration. For problems of up to
  `dense_limit` (1000, the dense block's factor costing their cube) unknowns whose Hessian, exact or by differences, is
  so indefinite that the shifts make the steps short. On a 150-day low-thrust transfer of 254 unknowns through pygmo,
  whose gradient costs three times its values (with the engine off in eclipses, its Hessian by differences had needed
  shifts of 10^4 to 10^8 and was still infeasible after 30 minutes): no shift at any iteration, and IPOPT's
  limited-memory BFGS answer to ten digits in 447 iterations (IPOPT 135). On small shooting problems the symmetric
  rank-one updates (Q1) stay the better (a third to two thirds of the propagations). T1c with it: 6.0 of 44, its
  problems of up to 270 unknowns; the larger ones (1000 to 6000 unknowns) are beyond it, 18 s an iteration at 1000.
- **The objective's value alone** (section 1): a problem may give `SparseProblem::objective_value`, f without its
  gradient; the trial points of the line search, its corrections and projections then take it, and the gradient comes
  with the Jacobian at the points accepted. Python's problems always do (their `objective` and `gradient` are separate
  functions), and so pygmo's, whose gradient is one call for the objective and every constraint: on that transfer a
  refused trial point had cost a whole gradient, 320 of 786. Every answer the same to the bit.

## 0.18.1 (2026-11-29)

- **The feasibility search's report** (19): its iterations gave 0 as their violation (the search has no constraints
  of its own: the violation is its objective); they now give ‖ ( g − t ) / τ ‖₂, the root of twice that objective, an
  upper bound of the largest residual over its tolerance that the other iterations give. Every answer the same.

## 0.18.0 (2026-11-29)

The KKT system's factor on threads: LUNOPT's own supernodal LDL^T. T0 113, T1 665, T1c 37.7, T2 105; every run of T0
and T1c that ends before the time limit the same to the iteration as 0.17.0's.

- **The supernodal factor** (7) (`sparse_ldlt.hpp`; Eigen remains the only dependency): multifrontal, without pivoting as
  before, on Eigen's approximate minimum degree ordering, the fronts of independent subtrees and the solves on threads,
  the same answer to the bit for any number of threads. The options `threads` (1 by default; 0: the machine's) and
  `kkt_factor`: `Auto` (the default) takes it for KKT systems of at least 20 000 rows and Eigen's `SimplicialLDLT`
  below, `Supernodal` and `Simplicial` either alone. On a KKT system of 75 088 rows from an optimal control problem with
  23 000 box-bounded unknowns, Eigen's factor took 47 ms, this one 22 ms on one thread and 4 ms on 13; its solve 2.3 ms
  against 6 ms; the whole solve 492 s with Eigen's factor (65 iterations), 115 s on 13 threads and 308 s on one (53
  iterations, the same on any threads; the same optimum to 7·10^-10: that problem's iterations move with the rounding,
  29 to 65 in the builds measured). On small systems Eigen's is as fast or
  faster (the supernodal one's fronts there are a few columns wide), so `Auto` leaves them to it: T0, T1c and all of T1
  and T2 but the systems past 20 000 rows (the restoration's of SVANBERG and NUFFIELD, the slack forms of Lukšan and
  Vlček's largest problems with inequalities) run as before. Python's `minimise( threads=, factor= )`; the benchmarks'
  driver and runner take `--factor` and `--threads`.
- **The analysis kept across a solve's systems**: a KKT matrix whose pattern lies within one analysed is padded with
  explicit zeros to it, and a new analysis covers the union with the last one (a problem that leaves out the entries
  that are zero at its point moved the pattern at almost every iteration).

## 0.17.0 (2026-11-29)

A feasible point found from starts on degenerate bounds, and the KKT factor for large systems. T0 113, T1 664, T1c 37.7,
T2 105; every run of T0 the same to the iteration as 0.16.0's but those the first change gains.

- **The feasibility search from the start pushed off its bounds** (19): where the iterations met no feasible point, the
  fallback's search starts from the start pushed inside its bounds by IPOPT's rule (10^-2 of the bound's size, or of
  the range where that is less), then, where that finds none, from the start as given. On a bound where the
  constraints' derivatives vanish, the start is a stationary point of the violation that the search's Gauss-Newton
  steps cannot leave: CUTEst's LOOTSMA (a square on its bound 0) and FLETCHER (every derivative of its equation zero
  at the start) ended `Infeasible`, and are now solved. The start as given stays the second try: from the pushed one
  alone, TENBARS3's search crawled. T1 664 (none lost but FERRISDC, which ends at the time limit either way), T0, T1c
  and T2 as before.

- **The KKT factor with 64-bit indices** (7): Eigen's minimum degree ordering sums a column's row indices for its hash
  in the matrix's index type, which overflowed a 32-bit int at a column of a few thousand entries in a system of some
  10^5 rows: undefined behaviour, and a crash at 6·10^5 rows (a collocation of 3·10^5 unknowns whose shared unknowns
  reach thousands of rows). The matrix and its factor take 64-bit indices; where the 32-bit sum did not overflow (every
  benchmark problem), the ordering and the factor are the same to the bit.

## 0.16.0 (2026-11-28)

Feasible answers: a time limit answered by the best feasible point met, and the unknowns of large starts scaled by
their size. On T1 752 of 797 runs end at a feasible point (0.15.0: 727; IPOPT 3.13.3 726). T0 113, T1 663, T1c 37.7, T2
105 (docs/benchmarks.md).

- **A time limit** (the option `max_seconds`, none by default; the sparse SQP): the iterations end at the first one
  begun after it, the restoration's and the fallback's with them, and the answer is the best feasible point met where
  the last point does not meet the constraints or is worse; the stop `time`. A solve cut short from outside returns
  nothing. On the benchmarks, with the limit of 300 s as LUNOPT's own: of T1's 33 runs it ends, 23 answer with a
  feasible point (none before); T1's feasible answers 751 of 797 (728 before; IPOPT 3.13.3 726), T1c's control
  problems 42 of 43 (READING7, READING8), its MPC QPs 42 of 45. Solved as before: T0 113, T1 662, T1c 37.7, T2 105.

- **Unknowns of large starts scaled by their size** (2): an unknown left at scale 1 whose start is at least 10^5 in size
  takes that size as its scale (the option `scale_large_starts`; infinity: never). Unscaled, the static
  regularisation (7) held such an unknown to a few units an iteration where the objective is linear along it (CUTEst's
  HYDROELS, 4 % short of its optimum after 3000 iterations; now within 2·10^-9 of IPOPT's objective in one). Smaller
  sizes and a given scale are left alone, and a problem without such an unknown is solved as before. T0 113 (HS54,
  HS85, HS109), T1 662 (HS54, HS109, SMMPSF; none lost), T1c and T2 as before.

## 0.15.0 (2026-11-28)

Inequalities and bounds: the convergence test's complementarity, the KKT system's regularisation at degenerate active
sets, the fallback's best point. On CUTEst's problems with inequalities (T1) 279 of 340 solved (0.14.1: 242; IPOPT
3.13.3 303), with equations and bounds alone 380 of 457 (0.14.1: 369; IPOPT 375). T0 110, T1 659, T1c 37.7, T2 105
(docs/benchmarks.md).

- **The convergence test checks the complementarity** (17): each bound multiplier times its unknown's distance from
  the bound it names, within the stationarity's tolerance relative to the gradient's size or below a floor. The
  stationarity alone took points for converged where the QP's answer held bounds the point was not on yet. T1 623 (12
  gained, none lost), T0, T1c, T2 as before.
- **The KKT system's second block's regularisation scaled to the multipliers** (7) once a step has left its
  linearised constraints unmet: degenerate active sets with large multipliers no longer keep linear constraints 1e-6
  off (CUTEst's model predictive control QPs: 26 of 45 solved, 9 before). T1 641, T1c 35.6, T2 100, T0 as before.
- **The fallback answers with the best feasible point met** also where the iterations' own answer meets the constraints
  but a point they met before was better (a lower objective, or as low and more stationary); the best feasible point is
  chosen by the same rule. T1 647, T2 103, T0, T1c as before.
- **The complementarity with the bounds' multipliers the point implies** (17), not the QP's: each residual of the
  stationarity a finite bound can hold is that bound's multiplier, and a slack's row carries its inequality's, so that a
  multiplier left on an inactive inequality counts (CUTEst's MPC and LEUVEN QPs and HS72 were taken for converged with
  the verdict's complementarity at 10^-4 to 6). Its floor 10^-9 where the unknown is on its bound, relative to the
  objective's size where it is not. T0 110, T1 655, T1c 36.7 (31 of the 45 MPC QPs; ROCKET solved), T2 104; the
  control problems in 38 % fewer iterations.
- The second block's regularisation (7) at 10^-8 where a failed QP left multipliers that are not finite: their NaN
  size had left no factor of any inertia, and the solve ended with an error. T1 659 (HVYCRASH, MESH, VANDERM1 and 2),
  T1c 37.7, T2 105.

## 0.14.1 (2026-11-27)

The first release on PyPI, 0.14.0's code: 0.14.0's wheels were built but not published, their tests asking for scipy,
which the wheels' test environment lacked (now scipy and pygmo, so that every wheel runs the whole Python suite).

## 0.14.0 (2026-11-27)

The first public release; the algorithm is 0.13.0's.


- Published under the Mozilla Public License 2.0; the third-party notices and the licences' texts in
  `THIRD_PARTY_NOTICES.md` and `licenses/`.
- `docs/algorithm.md`, the algorithm with LUNOPT's own equations, which the code's comments cite.
- The benchmarks' records hold a solver's version, not a path of the machine they ran on.
- The benchmarks in public form (`docs/benchmarks.md`): the harness's paths configurable (`LUNOPT_CUTEST_ROOT`,
  `LUNOPT_IPOPT_ROOT`), problems at a SIF size of one's choosing (`NAME@PARAMETER=VALUE`), another solver added from
  outside (`bench/extra.hpp`), and T2, large and sparse problems at about 10^3 and 10^4 unknowns (LUNOPT 99 of 128,
  IPOPT 118).
- `cmake --install` and `find_package( lunopt )`; the Python package's `pyproject.toml` and Linux wheels.

## 0.13.0 (2026-11-27)

- **The quasi-Newton Hessian** (`quasi_newton.hpp`, `with_hessian_by_updates`; Python `method="quasi-newton"`): one
  symmetric rank-one element a function (Q1), (Q2), for problems whose evaluations are dear (single and multiple
  shooting); a large objective by differences of its own gradient, a large constraint's diagonal by (Q3); the elements
  started at zero or by one round of differences.
- **An optimum's parametric sensitivity** (`sensitivity.hpp`; Python `lunopt.sensitivity`): the derivatives of the
  answer, its multipliers and its objective with respect to the problem's parameters (S1) to (S4), the ranges over
  which the active set holds (S5), one-sided derivatives at weakly active bounds (S6), the parameters' partials by
  differences where the user gives none.
- The solves of the default methods are unchanged.

## 0.12.0 (2026-11-27)

- **The feasibility fallback** (on by default): where the iterations end without converging, the answer is that of
  feasibility-keeping iterations (20) from the best feasible point met, or from a feasible point sought from the start
  (19); a solve once feasible never ends worse than its best feasible point. A new stop, `Feasible`. T1 611.

## 0.11.0 (2026-11-26)

- The second-order corrections (14) and the projection (15) keep the bounds the QP holds: near a bang-bang solution
  they no longer lift controls off their bounds. CUTEst's optimal control problems three times faster; T1 603.

## 0.10.0 (2026-11-26)

- **The Hessian by differences** (`differences.hpp`, `with_hessian_by_differences`; Python `method="differences"`):
  Powell and Toint's symmetric groups (D2), central steps by default, a pattern from the first derivatives' structure
  (D3) checked at the first Hessian (D4), for problems with exact first derivatives alone.

## 0.9.0 (2026-11-25)

- **The Python bindings** (`lunopt`, nanobind): the sparse and the dense SQP on problems given as Python functions;
  **the pygmo algorithm** `lunopt.sqp`.

## 0.8.0 (2026-11-25)

- The bounds' interior point centred at its start (every product of a slack and its multiplier at 0.1) and ended at
  its active set (10). T0 110, T1 598.

## 0.7.0 (2026-11-25)

- The QP on the bounds the last one held, by one factor (9), before the interior point; exact multipliers. T0 105,
  T1 573.

## 0.6.1 (2026-11-25)

- The KKT factor's ordering and elimination tree once a system (7): the same iterations to the bit, the factors in a
  third of the time.

## 0.6.0 (2026-11-25)

- The interior point's regularisation floored by the trust region only once a restoration has failed (10), (16). T1
  563.

## 0.5.0 (2026-11-25)

- The interior point's regularisation from the trust region's on retries at points that do not meet the constraints.
  T1 564.

## 0.4.1 (2026-11-25)

- The restoration's own violation held below a tenth of the main iterations' at the stall (16).

## 0.4.0 (2026-11-25)

- **The filter line search** (12), (13) in place of the l1 merit and its penalty in the sparse SQP. T1 559.

## 0.3.0 (2026-11-24)

- **The feasibility restoration** (16) where the iterations stall at a point that does not meet the constraints; a new
  stop, `Infeasible`. T0 101, T1 545.

## 0.2.0 (2026-11-24)

- Why a solve stopped (`SqpStop`) and what it counted (`SqpCounters`); the benchmarks' harness on CUTEst (`bench/`).
  T0 98, T1 531.

## 0.1.1 (2026-11-24)

- `lunopt::with_error`.

## 0.1.0 (2026-11-24)

- The first version: the sparse SQP with the exact Hessian, the dense SQP, the dense QP, the dense solver, the
  diagnosis, the dual numbers and the automatic differentiation, extracted from Luna Space's flight dynamics engine.
