# The benchmarks

LUNOPT is measured against IPOPT on CUTEst's problems, with one harness for both and one verdict made from measures at
each solver's answer, never from the solver's own claim. Everything here can be run again from this repository
(`bench/`) with CUTEst and an IPOPT of your own; the records of the runs are in `bench/results/`, one JSON line a problem
and solver.

## The test sets

| Set | What | Size | Why |
|---|---|---|---|
| T0 | Hock and Schittkowski's HS1 to HS119 (in CUTEst's SIF collection) | 115 problems, n ≤ 15 | Every kind of constraint, with published optima; the regression set, a few seconds a run |
| T1 | CUTEst's constrained problems: classification `R` (smooth) and `2` (second derivatives), constraints `B`, `L`, `Q` or `O`, at their default sizes, n + m ≤ 10⁴, without the over-determined ones | 797 problems | The standard test of robustness |
| T1c | T1's optimal control problems (`bench/control.py`): 7 trajectories (ROCKET, STEERING, HVYCRASH, UBH5, ROBOTARM, CORKSCRW, ZIGZAG), 36 discretised optimal control problems (DTOC, HAGER, OPTC*, READING, SREADIN3, SSNLBEAM, TRAIN*, DRUGDISE, ZAMB2, DNIEPER, HYDROEL*) and 45 model predictive control QPs (MPC, CMPC, LEUVEN, CLEUVEN) counted as one: a score of 44 | 88 problems | What LUNOPT is for; the rest of T1 and T0 guard against losses |
| T2 | Large and sparse problems like LUNOPT's own, each at two of its SIF file's sizes, the one nearest 10³ unknowns and the largest up to about 10⁴ (`bench/t2.py` chose them into `bench/t2.json`): COPS (Dolan, Moré and Munson 2004: ELEC, CHAIN, CATMIX, CHANNEL, GASOIL, GLIDER, METHANOL, PINENE, MARINE, ROBOTARM, ROCKET, STEERING, TORSION1, CAMSHAPE, POLYGON, MINSURFO), Lukšan and Vlček's LUKVLE1 to 18 and LUKVLI1 to 18, discretised optimal control (DTOC1L, DTOC1NA to ND, DTOC2 to 6, OPTCDEG2, OPTCDEG3, OPTCTRL3, OPTCTRL6, CLNLBEAM, CORKSCRW) | 128 problems and sizes, n from 600 to 10⁴ | LUNOPT's scale: tuned and measured up to about 10⁴ unknowns |

The SIF collection (`ralna/SIF`, BSD-3-Clause) is read by SIFDecode and evaluated by CUTEst (`ralna/SIFDecode`,
`ralna/CUTEst`, both LGPL-3.0, Fortran with a C interface: the sparse Jacobian, the Lagrangian's sparse Hessian with a
weight on the objective, `cshj`, and the sparsity patterns). Three of COPS's problems (BEARING, TRIANGLE, TETRA) are not
in it.

## Running them

The tools: SIFDecode 3.1.1 and CUTEst 2.7.1 built with Meson and gfortran, the SIF collection, and IPOPT 3.13 or later
(for instance conda-forge's `ipopt`); LUNOPT's driver is built by CMake with the `bench` preset.

```bash
git clone --depth 1 --branch v3.1.1 https://github.com/ralna/SIFDecode.git ~/opt/cutest/src/sifdecode
git clone --depth 1 --branch v2.7.1 https://github.com/ralna/CUTEst.git ~/opt/cutest/src/cutest
git clone --depth 1 --branch v2026.6.14 https://github.com/ralna/SIF.git ~/opt/cutest/src/sif
# in each of sifdecode and cutest (CUTEst with -Dtests=false), with meson on PATH:
meson setup builddir --prefix=$HOME/opt/cutest --buildtype=release && meson compile -C builddir && meson install -C builddir

cmake --preset bench -DLUNOPT_IPOPT_ROOT=$CONDA_PREFIX && cmake --build --preset bench   # bench/lunopt_cutest, -O3
export LUNOPT_CUTEST_ROOT=~/opt/cutest
python3 bench/run.py t0                          # T0, LUNOPT and IPOPT, into bench/results/
python3 bench/run.py t1 --solvers lunopt         # T1 (about 950 problems before the filters)
python3 bench/run.py t2 --max-size 25000         # T2 (bench/t2.json; bench/t2.py chooses it again)
python3 bench/run.py HS71 LUKVLE1@N=1000 --solvers lunopt --out /tmp/x.jsonl   # problems by name, at a size
python3 bench/control.py bench/results/t1-lunopt-A.jsonl bench/results/t1-ipopt-ipopt-3.13.3.jsonl   # T1c's score
python3 bench/report.py bench/results/A.jsonl bench/results/B.jsonl --out bench/reports/NAME
```

`run.py` runs one problem a core (`--cores`, all of them by default) and ends a run at 3000 iterations or 300 s
(`--max-iterations`, `--max-seconds`); `--hessian` measures LUNOPT's Hessian by differences or by quasi-Newton updates
in place of CUTEst's. Another solver can be added to the driver from outside this repository (`bench/extra.hpp`).

## The harness

`bench/`, built with `LUNOPT_BUILD_BENCH` (the `bench` preset; never in a package):

- **A problem in its own library and process.** `run.py` decodes a SIF file with `sifdecoder` (at a size of its
  choosing: `NAME@PARAMETER=VALUE,...`) and compiles the generated Fortran with CUTEst's double library into
  `build/bench/problems/<name>/libproblem.so`, on the user's machine. The driver `lunopt_cutest` loads that library at
  run time (`cutest.hpp`), so that one build of it serves every problem; one process a problem and a solver, so that a
  crash or a hang ends one run. A watchdog writes the record with the stop "time" at the time limit; `run.py` kills a
  run 60 s after it. The time spent in the problem's routines is measured in the driver and taken out of the solver's.
- **The problem as LUNOPT's** (`lunopt_form.hpp`). CUTEst's `cl <= c( x ) <= cu`: an equation (`cl = cu`) is a
  constraint with that target; an inequality is `c( x ) - s = 0` with a slack `s` bounded by `[ cl, cu ]`; `x`'s bounds
  stay bounds; an unknown fixed by its bounds is left out at its value. The constraints' tolerance and the optimality
  are the run's tolerance (10⁻⁸, IPOPT's `tol`). The Hessian is `cshj`'s, CUTEst's upper triangle made LUNOPT's lower
  one.
- **IPOPT on the problem as CUTEst states it** (`ipopt_run.hpp`): its C interface loaded at run time after the
  problem, the exact Hessian by `cshj`, its defaults but for the limits, `tol` and one: `honor_original_bounds no`.
  IPOPT relaxes every bound by 10⁻⁸ of its size and by default moves its answer back onto the original bounds
  afterwards, which breaks the constraints (HS109: an equation by 7.8·10⁻⁴ where IPOPT reports 8.6·10⁻¹²); its answer
  is taken as the point it converged at.
- **CUTEst's quirk.** CUTEst 2.7.1's `cshj` leaves out the objective's weight `y0` where a problem has no general
  constraints (HS1: the objective's Hessian whatever `y0`). The driver asks for `y0 = 0` when it loads such a problem
  and applies the weight itself.
- **Points counted once.** IPOPT asks for f and c one by one at a point, LUNOPT for both at once: the last point's
  values are kept, and the record counts the points evaluated (`calls.c`), the gradients (`calls.f`), the Jacobians and
  the Hessians.
- **One verdict for both** (`measures.hpp`, `verdict.py`). At the point a solver returns, the driver measures in
  CUTEst's form: the largest violation of a constraint's side or a bound, relative to max( 1, |side| ); the
  stationarity ‖∇f + Jᵀy − z‖∞ with the solver's multipliers y (an inequality's put to 0 where its sign cannot hold the
  side it would), the bounds' z taken from the residual wherever a finite bound can hold it, scaled as IPOPT scales its
  dual infeasibility; the complementarity, the largest multiplier times its side's distance. `verdict.py` divides the
  stationarity and the complementarity by max( 1, ‖∇f‖∞ ) and judges: **solved** where all three are at most 10⁻⁶,
  **acceptable** at most 10⁻⁴, else **failed**. The verdict is made from the records, so its thresholds can change
  without a run, and it overrules a solver's own claim (IPOPT reports HS55 optimal at a point whose stationarity is
  0.14: it takes a square problem for a system of equations).
- **Over-determined systems left out.** `run.py` leaves out the problems with more equations than free unknowns (179 of
  T1's, the least-squares problems' "NE" forms): in general no point meets them, IPOPT refuses them, and they would
  count as failures of both.
- **One thread a run.** `run.py` runs each driver with `OPENBLAS_NUM_THREADS=1` (and OpenMP's and MKL's): conda's IPOPT
  reaches a threaded OpenBLAS through MUMPS, which otherwise starts a thread a core in every run.
- **Records.** One JSON line a problem and solver in `bench/results/<set>-<solver>-<version>.jsonl`: the sizes, the
  stop, the iterations, the calls and their seconds, the solver's time, LUNOPT's counters, the measures, each solver's
  own stationarity, the verdict, the settings, the date, LUNOPT's version and commit.
- **The report** (`report.py`): two or more runs of a set compared on the problems they share. Dolan and Moré's
  performance profiles of iterations, points evaluated, Hessians and the solver's own time as SVG, with the same
  figures in tables; the verdicts; the unsolved runs by reason; the problems one run solves and another does not.

## The results

LUNOPT 0.16.0 with its defaults (the exact Hessian), IPOPT 3.13.3 with its own; problems solved by the verdict above,
and the runs that end at a point meeting the constraints (the verdict's violation at most 10⁻⁶, optimal or not: a
feasible answer) (records `bench/results/t*-lunopt-14b1371.jsonl`, reports `bench/reports/0.16.0-t1` and `0.16.0-t2`):

| Set | LUNOPT | IPOPT |
|---|---|---|
| T0 | 113 of 115 (115 feasible) | 113 (114 feasible) |
| T1 | 663 of 797 (20 more acceptable; 752 feasible) | 678 (24 more acceptable; 726 feasible) |
| T1 with inequalities | 281 of 340 | 303 |
| T1 with equations and bounds alone | 382 of 457 | 375 |
| T1c | 37.7 of 44 (37 of the 43 control problems, 31 of the 45 MPC QPs; feasible 42 and 42) | 43.0 (feasible 42 and 44) |
| T2 | 105 of 128 (9 more acceptable; 123 feasible) | 118 (4 more acceptable; 123 feasible) |

**T2 by family and size** (problems solved, LUNOPT 0.16.0 against IPOPT 3.13.3):

| Family | About 10³ unknowns | About 10⁴ unknowns |
|---|---|---|
| Discretised optimal control | 16 of 16 (IPOPT 16) | 15 of 16 (IPOPT 16) |
| COPS | 13 of 15 (IPOPT 15) | 8 of 9 (IPOPT 9) |
| Lukšan and Vlček | 29 of 36 (IPOPT 33) | 24 of 36 (IPOPT 29) |

Where both solve (100 runs), LUNOPT takes a median of 1.07 times IPOPT's iterations at about 10³ unknowns and 1.11 at
about 10⁴; its own time is a median 0.92 of IPOPT's at about 10³ and 1.21 at about 10⁴ (a median 0.04 s and 0.35 s a
solve; the longest 66 s). The times are those of runs 18 at a time on one machine, and such medians move by about 20 %
from one session to another: 0.15.0's were 0.87 and 1.14 on the same iterations. The optimal control problems hold at
10⁴ as at 10³ (CORKSCRW at 9006 unknowns ends feasible, not converged). Most of LUNOPT's losses are still Lukšan and
Vlček's problems with inequalities (LUKVLI), where it ends at a feasible point without converging (the fallback's
`Feasible`): inequalities are where it is weakest, though it solves more of T1's problems with equations and bounds
alone than IPOPT.

**Feasible answers.** With the limit of 300 s as LUNOPT's own (`max_seconds`, 0.16.0), a run cut by it answers with the
best feasible point it met: of T1's 797 runs, 752 end feasible, IPOPT's 726. Of the 12 that IPOPT ends feasible and
LUNOPT does not, 4 end `Infeasible` (DRUGDISE, FLETCHER, LOOTSMA, FLOSP2TH), 4 at the time limit (LEUVEN3 and LEUVEN5 at
a point that does not meet the constraints, TRO41X9 and ROSEPETAL with none), 2 with an error (DITTERT, LHAIFAM),
HS99EXP out of iterations and SAWPATH stalled.

**The Hessian's methods on T1c** (the score of 44): CUTEst's exact Hessian 34.2 (0.12.0); by central differences on the
pattern derived from the first derivatives (D3), checked by (D4), 30.4; by quasi-Newton updates (Q1) to (Q3) with the
large objectives by differences, 31.1; by damped BFGS updates of the whole Lagrangian (Q4), 6.0 (it solves the problems
of up to 270 unknowns; the others, of 1000 to 6000, are beyond a dense matrix, 18 s an iteration at 1000). Their
limited-memory form (Q5), at every size, 30.0 (none of the MPC QPs, whose Hessian is constant). On these problems the
evaluations are cheap and the exact Hessian or the differences are the methods; the quasi-Newton Hessian is for problems
whose evaluations are dear (shooting), where it takes several times fewer evaluations than the differences, and the
damped BFGS for those of hundreds of unknowns whose Hessian is too indefinite for the inertia correction.

## The history

| Version | T0 | T1 | T1c | What changed (CHANGELOG.md) |
|---|---|---|---|---|
| 0.2.0 | 98 | 531 | 31.0 | the baseline: why a solve stopped, its counters |
| 0.3.0 | 101 | 545 | 31.0 | the feasibility restoration (16) |
| 0.4.0 | 101 | 559 | 29.0 | the filter line search (12), (13) |
| 0.4.1 | 102 | 559 | 28.0 | the restoration's own violation below a tenth of the stall's |
| 0.5.0 | 102 | 564 | 28.0 | the interior point's regularisation on retries at infeasible points |
| 0.6.0 | 102 | 563 | 30.0 | that regularisation only once a restoration has failed |
| 0.6.1 | 102 | 568 | 33.0 | the KKT factor's ordering once a system (7) |
| 0.7.0 | 105 | 573 | 34.0 | the QP on the bounds the last one held (9) |
| 0.8.0 | 110 | 598 | 32.3 | the interior point centred at its start and ended at its active set (10) |
| 0.11.0 | 109 | 603 | 33.3 | the corrections keep the bounds the QP holds (14), (15) |
| 0.12.0 | 109 | 611 | 34.2 | the feasibility fallback (19), (20) |
| 0.13.0 | 109 | 611 | 34.2 | the quasi-Newton Hessian and the sensitivity, beside the solver |
| 0.15.0 | 110 | 659 | 37.7 | inequalities and bounds: the convergence test's complementarity (17), the KKT system's regularisation (7), the fallback's best point (19) |
| 0.16.0 | 113 | 663 | 37.7 | feasible answers: the time limit's best feasible point, the unknowns of large starts scaled (2) |
| 0.17.0 | 113 | 664 | 37.7 | the feasibility search from the start pushed off its bounds (19); the KKT factor's 64-bit indices |
| 0.18.0 | 113 | 665 | 37.7 | the KKT system's supernodal factor on threads (7), for systems of at least 20 000 rows |
| 0.19.0 | 113 | 665 | 37.7 | the damped BFGS update (Q4) and the objective's value alone at trial points, beside the solver |
| 0.20.0 | 113 | 665 | 37.7 | the limited-memory BFGS (Q5) and Hessians with a low-rank part, beside the solver |
| 0.21.0 | 113 | 665 | 37.7 | infeasible problems end as infeasible: the futile cycle (16), the feasibility search's flat steps (19) |
| 0.22.0 | 113 | 665 | 37.7 | the dual numbers are lunad's; the solver unchanged |
| 0.23.0 | 113 | 665 | 37.7 | the KKT system's second regularisation beside a large diagonal Hessian (7); the limited-memory BFGS's pairs on the least-squares multipliers (Q5); POWELLSQ gained, FERRISDC at the time limit's edge |
| 0.24.0 | 113 | 665 | 37.7 | the KKT factor's solves on the threads, its chains of tasks merged (7); the solver's arithmetic unchanged |

IPOPT 3.13.3 throughout: T0 113, T1 678, T1c 43.0.

## References

- Gould, Orban, Toint, "CUTEst: a constrained and unconstrained testing environment with safe threads for
  mathematical optimization", Computational Optimization and Applications 60 (2015); `github.com/ralna/CUTEst`,
  `github.com/ralna/SIF`.
- Dolan, Moré, Munson, "Benchmarking optimization software with COPS 3.0", Argonne National Laboratory, ANL/MCS-TM-273
  (2004).
- Dolan, Moré, "Benchmarking optimization software with performance profiles", Mathematical Programming 91 (2002).
- Hock, Schittkowski, Test Examples for Nonlinear Programming Codes, Lecture Notes in Economics and Mathematical
  Systems 187, Springer (1981).
- Lukšan, Vlček, "Sparse and partially separable test problems for unconstrained and equality constrained
  optimization", Technical Report 767, Institute of Computer Science, Academy of Sciences of the Czech Republic (1999).
- Wächter, Biegler, "On the implementation of an interior-point filter line-search algorithm for large-scale nonlinear
  programming", Mathematical Programming 106 (2006).
