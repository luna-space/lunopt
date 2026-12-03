# pygmo

`lunopt.sqp` is LUNOPT as a [pygmo](https://esa.github.io/pygmo2/) algorithm: `pygmo.algorithm( lunopt.sqp() )`
evolves a population as pygmo's own local optimisers do (`pygmo.ipopt`, `pygmo.nlopt`), improving one individual by a
sparse SQP solve. It needs pygmo installed (`pip install lunopt[pygmo]`).

## pygmo's problems

pygmo's problems give a fitness vector `[ f, equality constraints…, inequality constraints… ]` (the inequalities `≤
0`), a gradient (all the components' in one call, on a sparsity pattern), and possibly Hessians. `lunopt.sqp` reads
them as they are:

<!-- example: examples/pygmo_algorithm.py#pygmo -->
```python
# pygmo's Hock and Schittkowski problem 71: its gradient and its Hessians given, so "auto" takes the exact Hessian.
problem = pg.problem(pg.hock_schittkowski_71())
problem.c_tol = [1e-8] * problem.get_nc()  # pygmo's default 0 calls any rounding infeasible
algorithm = pg.algorithm(lunopt.sqp(max_iterations=100))
population = algorithm.evolve(pg.population(problem, size=1, seed=1))
result = algorithm.extract(lunopt.sqp).get_last_result()
print(f"{result.method}: f = {population.champion_f[0]:.7f} in {result.iterations} iterations, {result.stop}")
```

```
exact: f = 17.0140173 in 14 iterations, converged
```

Set the problem's **`c_tol`**: pygmo's default of 0 calls any rounding of a constraint infeasible, and LUNOPT's own
tolerance (`tolerance=`, 10⁻⁸) applies where `c_tol` is smaller.

## A problem with a gradient alone

Most user problems have a gradient and no Hessians. `"auto"` then takes the limited-memory BFGS, one gradient an
iteration (a problem that declares its Hessians' sparsity gets the differences instead):

<!-- example: examples/pygmo_algorithm.py#gradient -->
```python
# A user's problem with a gradient alone (pygmo's gradient is one call for the objective and every constraint): "auto"
# takes the limited-memory BFGS, one gradient an iteration.
class Rosenbrock:
    """min sum 100 ( x_i+1 - x_i^2 )^2 + ( 1 - x_i )^2 subject to sum x_i = n (an equation), -5 <= x <= 5."""

    def __init__(self, n):
        self.n = n

    def fitness(self, x):
        f = np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)
        return [f, np.sum(x) - self.n]

    def gradient(self, x):
        g = np.zeros(self.n)
        g[:-1] += -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1.0 - x[:-1])
        g[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
        return np.concatenate([g, np.ones(self.n)])

    def get_bounds(self):
        return [-5.0] * self.n, [5.0] * self.n

    def get_nec(self):
        return 1


problem = pg.problem(Rosenbrock(10))
problem.c_tol = [1e-8]
uda = lunopt.sqp(max_iterations=500)
uda.set_verbosity(10)  # every 10th iteration of the log
algorithm = pg.algorithm(uda)
population = pg.population(problem)
population.push_back(np.zeros(10))  # the start; a random one may end at a local minimum on a bound
population = algorithm.evolve(population)
result = algorithm.extract(lunopt.sqp).get_last_result()
print(
    f"{result.method} ({result.quasi_newton_update}): f = {population.champion_f[0]:.3e} at {np.round(result.x, 6)} "
    f"in {result.iterations} iterations, {population.problem.get_gevals()} gradients"
)
```

```
 iter        objective  infeasible  stationary      step     alpha  regularised  H  evals     time
    0   9.00000000e+00    1.00e+09    5.50e+00  1.10e+00  1.0000 h     2.22e-01  *      2    0.00 s
   10   7.79533203e-03    1.78e-07    5.77e+00  6.05e-03  1.0000 f     0.00e+00  *     14    0.00 s
   20   1.94006314e-09    0.00e+00    4.29e+00  2.02e-06  1.0000 f     0.00e+00  *     28    0.00 s
   27   1.26211134e-16    1.78e-07    4.37e+00  0.00e+00  0.0000       0.00e+00        34    0.01 s
quasi-newton (lbfgs): f = 1.262e-16 at [1. 1. 1. 1. 1. 1. 1. 1. 1. 1.] in 27 iterations, 29 gradients
```

(The stationarity column stays near 5 here: Rosenbrock's minimum is unconstrained, its gradient zero, and a measure
relative to the gradient's size cannot fall there. The solve converges by its short steps, which the convergence test
also accepts.)

## The algorithm's options

`lunopt.sqp( max_iterations=200, optimality=1e-6, tolerance=1e-8, method="auto", selection="best",
replacement="best", central=True, quasi_newton_update=None, quasi_newton_memory=6, **options )`:

- `method`, `central`, `quasi_newton_update`, `quasi_newton_memory`, `max_iterations`, `optimality`: as
  `lunopt.minimise`'s ([Choosing the Hessian](hessians.md), [Solving](solving.md)). `"auto"` takes the exact Hessian
  where the problem has Hessians, the differences where it has a gradient and its Hessians' sparsity, the
  limited-memory BFGS where it has a gradient alone, and the dense SQP where it has no gradient (pygmo's estimate by
  differences then serves as one).
- `tolerance`: the least tolerance of a constraint (pygmo's `c_tol` where larger).
- Every other keyword is `lunopt.minimise`'s and goes to it as given: `step_tolerance`, `objective_scale`,
  `scale_large_starts`, `negligible`, `warm`, `max_halvings`, `fallback`, `max_seconds`, `threads`, `factor`,
  `quasi_newton_start` ([Solving](solving.md)). A problem whose values carry noise, a propagation's for one, may never
  pass `optimality`: its stationarity stops falling where the steps' gains sink under the noise, and the line search
  then halves for nothing. `negligible` ends such a solve, its constraints met, where a step's predicted gain is below
  that share of the objective (a launcher's ascent through pygmo: 9 iterations with 1e-6 against 21 and a line search
  that found no step without it).
- `selection`, `replacement`: the individual optimised and the one its result replaces (`"best"`, `"worst"`,
  `"random"`, or an index), as pygmo's local optimisers.
- `set_verbosity( n )` prints every n-th line of the log; `get_log()` gives ( iteration, objective, infeasibility,
  stationarity, step, alpha ) for each iteration of the last evolve, and `get_last_result()` its whole `lunopt.Result`
  (the stop, the multipliers, the method used).

The algorithm can be pickled, so islands and archipelagos copy it as they copy pygmo's own.
