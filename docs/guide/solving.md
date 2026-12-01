# Solving: options, results and the log

`lunopt::minimise_sparse( problem, start, options )` in C++ and `lunopt.minimise( problem, start, **options )` in
Python run the same solver with the same options (`lunopt::SqpOptions`; Python's keywords have the same names). This
page explains the ones that matter in practice; the [reference](reference.md) lists them all with their defaults.

## When a solve is converged

A point is **converged** where every constraint is within its tolerance and the point is stationary:

- the scaled stationarity `‖ ∇f̂ + Ĵᵀ λ − ν ‖` (ν the bounds' multipliers) is at most **`optimality`** (10⁻⁶) relative
  to the scaled gradient's size, and the bounds' complementarity is as small; or
- the step is shorter than **`step_tolerance`** (10⁻⁹ in the unknowns' scales) with nothing but the problem's own
  curvature limiting it.

`optimality` is relative: 10⁻⁶ asks for six digits of balance between the objective's gradient and the constraints'
forces. Loosen it (10⁻⁴) for a quick answer, tighten it where the optimum's last digits matter. The constraints'
tolerances are absolute and per constraint (in C++ `Constraint::tolerance`, in Python `tolerance=`).

**`negligible`** (0, off) ends a solve whose constraints are met when its step's predicted gain is below that share of
the objective: for problems whose evaluations are noisy (a propagation to 10⁻¹² relative accuracy gives the objective's
last digits no meaning), where the solver would otherwise chase noise. **`objective_scale`** divides the objective (0:
its size at the start).

## Limits

- **`max_iterations`** (200): the iterations' limit, the feasibility restoration's counted with them; the fallback
  then has a budget of its own, as many again (at least 100).
- **`max_seconds`** (none): a time limit. The iteration under way when it passes is finished, then the solve ends with
  stop `time`, its answer the best feasible point met where the last point is worse or not feasible.
- **`max_halvings`** (30): how often the line search may halve a step.

## A solve that does not converge: the feasibility fallback

Where the iterations end without converging (out of iterations, stalled), the **fallback** (`fallback`, on by
default) makes sure a solve that once met the constraints never ends worse than its best feasible point: it continues
from that point, or seeks a feasible point from the start where none was met, with iterations that keep the
constraints met and judge each step by the objective alone. Its answer is stop `feasible`: the constraints met, not
proven optimal. On a trajectory, that is a trajectory that can be flown.

## Warm starts

A problem solved again after a small change (a new target, a new parameter) starts from the last answer. With
**`warm`** the solver also trusts it: the trust region starts open, and the start's Hessian is kept while the steps are
taken in full. In [Optimal control](optimal-control.md) a changed target is solved in 3 iterations from the last
answer, against 6 from the first guess.

## Large problems: the factor and threads

Each iteration factors a sparse symmetric indefinite system (the KKT system) at least once. **`kkt_factor`** chooses
the factor (`Auto`: LUNOPT's supernodal factor for systems of 20 000 rows or more, Eigen's simplicial one below) and
**`threads`** the supernodal factor's threads (1 by default, 0 for the machine's). The answer is the same to the bit for
any number of threads. Python's keywords are `factor="auto" | "supernodal" | "simplicial"` and `threads=`.

## Why a solve stopped

`stop` (C++ `stop_name( r->stop )`, Python `r.stop`):

| Stop | Meaning | What to do |
|---|---|---|
| `converged` | the convergence test passed | |
| `iterations` | `max_iterations` reached, the constraints not met (the fallback found no feasible point) | more iterations, a better start, the [diagnosis](diagnosis.md) |
| `feasible` | not converged, the answer the fallback's: the constraints met, not proven optimal | more iterations or time, if the last digits of the objective matter |
| `stalled` | no step acceptable (the line search found none) | the diagnosis; check the derivatives; scale the unknowns |
| `infeasible` | the feasibility restoration lowers the violation no further: the constraints cannot be met from here | the [diagnosis](diagnosis.md): which constraints, which bounds |
| `time` | `max_seconds` reached; the answer the best feasible point met, where one was | more time |

`met` says whether the answer meets the constraints, whatever the stop; `converged` whether the convergence test
passed. A solve that cannot run at all (a function refusing the start, inconsistent sizes) is an error instead of a
result: C++'s `std::expected` holds a `lunopt::Error` (its component and message), Python raises `lunopt.Error`.

## The result

The answer (`z` in C++, which holds the unknowns, slacks included; Python's `x` holds the problem's unknowns alone),
the objective `f`, the constraints' multipliers, the stop, the iterations and evaluations, the last stationarity, the
log (`history`) and counters of the solver's work (factors, restorations, corrections and more). Python's `Result` also
gives the method used, the constraints' values `c`, and for quasi-Newton or differences Hessians their updates or
groups. The [reference](reference.md#the-result) has every field.

## The log

`progress` is called with each iteration as it ends (Python's `progress=True` prints the log). The columns:

- `iter`, `objective`: the iteration and the objective at its point;
- `infeasible`: the largest constraint violation over its tolerance (1 or less: every constraint met);
- `stationary`: how far the point is from the convergence test's stationarity, relative to the gradient's size: the
  larger of the stationarity and the complementarity in the same units, at most `optimality` where the test holds but
  for the constraints. Where the optimum's gradient is zero (an unconstrained minimum), a measure relative to it cannot
  fall, and the solve converges by its short steps instead;
- `step`, `alpha`: the step's largest component in the unknowns' scales, and the share of it the line search took (0:
  the last row); the letter after `alpha` says how the filter line search accepted it, `f` for the objective, `h` for
  the violation;
- `regularised`: the regularisation of the step's system, the inertia correction's or the trust region's;
- `H`: `*` where the Hessian was evaluated anew at the point reached;
- `evals`, `time`: the evaluations so far and the seconds since the start;
- a trailing `restoration` or `fallback` marks the feasibility restoration's and the fallback's iterations.

Typically the violation falls first (steps taken for `h`), then the objective (steps taken for `f`) while the
stationarity falls; steps cut to a fraction of 1 for many iterations, or a regularisation that keeps growing, point at
a problem worth diagnosing.
