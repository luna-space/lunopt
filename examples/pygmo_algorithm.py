# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The guide's pygmo algorithm (docs/guide/pygmo.md): LUNOPT as pygmo.algorithm( lunopt.sqp() ) on pygmo's own problem
and on a user's problem with a gradient alone. Run by the tests where pygmo is installed."""

import sys

try:
    import pygmo as pg
except ImportError:
    print("pygmo is not installed: skipped")
    sys.exit(77)
import numpy as np

import lunopt

# [pygmo]
# pygmo's Hock and Schittkowski problem 71: its gradient and its Hessians given, so "auto" takes the exact Hessian.
problem = pg.problem(pg.hock_schittkowski_71())
problem.c_tol = [1e-8] * problem.get_nc()  # pygmo's default 0 calls any rounding infeasible
algorithm = pg.algorithm(lunopt.sqp(max_iterations=100))
population = algorithm.evolve(pg.population(problem, size=1, seed=1))
result = algorithm.extract(lunopt.sqp).get_last_result()
print(f"{result.method}: f = {population.champion_f[0]:.7f} in {result.iterations} iterations, {result.stop}")
# [pygmo]
right = abs(population.champion_f[0] - 17.0140173) < 1e-6


# [gradient]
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
# [gradient]
right = right and result.converged and population.champion_f[0] < 1e-8
sys.exit(0 if right else 1)
