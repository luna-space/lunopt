# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""LUNOPT as a pygmo algorithm."""

import inspect
import pickle
import unittest

import numpy as np

try:
    import pygmo as pg
except ImportError:  # pygmo is optional: the package works without it, the algorithm's tests need it
    raise unittest.SkipTest("pygmo is not installed") from None

import lunopt


def evolved(problem, algorithm, size=5, seed=1):
    pop = pg.population(problem, size, seed=seed)
    return pg.algorithm(algorithm).evolve(pop)


class Hs71Test(unittest.TestCase):
    def setUp(self):
        self.problem = pg.problem(pg.hock_schittkowski_71())
        self.problem.c_tol = [1e-8, 1e-8]

    def test_the_optimum(self):
        pop = evolved(self.problem, lunopt.sqp())
        self.assertAlmostEqual(pop.champion_f[0], 17.0140173, delta=1e-6)
        self.assertTrue(self.problem.feasibility_f(pop.champion_f))
        self.assertGreater(pop.problem.get_hevals(), 0)  # the exact method on pygmo's Hessians

    def test_bfgs(self):
        pop = evolved(self.problem, lunopt.sqp(method="bfgs"))
        self.assertTrue(self.problem.feasibility_f(pop.champion_f))
        self.assertEqual(pop.problem.get_hevals(), 0)

    def test_the_policies_and_the_log(self):
        algorithm = pg.algorithm(lunopt.sqp(selection=2, replacement=0))
        pop = pg.population(self.problem, 4, seed=3)
        start = np.array(pop.get_x()[2])
        pop = algorithm.evolve(pop)
        uda = algorithm.extract(lunopt.sqp)
        result = uda.get_last_result()
        np.testing.assert_allclose(pop.get_x()[0], result.x)
        self.assertGreater(len(uda.get_log()), 0)
        self.assertEqual(uda.get_log()[0][0], 0)
        self.assertIn("LUNOPT", algorithm.get_name())
        self.assertFalse(np.array_equal(start, result.x))

    def test_pickled(self):
        # Islands and archipelagos copy their algorithms.
        algorithm = pickle.loads(pickle.dumps(pg.algorithm(lunopt.sqp(max_iterations=50, negligible=1e-6))))
        self.assertEqual(algorithm.extract(lunopt.sqp).max_iterations, 50)
        self.assertEqual(algorithm.extract(lunopt.sqp).options, {"negligible": 1e-6})

    def test_minimises_options(self):
        # Every option of lunopt.minimise reaches it (the time limit's stop, here).
        algorithm = pg.algorithm(lunopt.sqp(max_seconds=1e-9, fallback=False))
        algorithm.evolve(pg.population(self.problem, 1, seed=1))
        self.assertEqual(algorithm.extract(lunopt.sqp).get_last_result().stop, "time")
        self.assertIn("max_seconds: 1e-09", algorithm.get_extra_info())
        with self.assertRaisesRegex(ValueError, "negligable: not an option"):
            lunopt.sqp(negligable=1e-6)
        self.assertEqual(
            set(lunopt.algorithm.PASSED),
            {
                name
                for name, p in inspect.signature(lunopt.minimise).parameters.items()
                if p.kind is p.KEYWORD_ONLY
            }
            - {"method", "max_iterations", "optimality", "central", "progress"}
            - {"quasi_newton_update", "quasi_newton_memory"},
        )


class WithoutDerivatives:
    """min ( x - 1 )^2 + ( y - 2 )^2 subject to x + y = 2 and x <= 0.25: a pygmo problem with its fitness alone (the
    gradient pygmo's estimate, no Hessians)."""

    def fitness(self, x):
        return [(x[0] - 1) ** 2 + (x[1] - 2) ** 2, x[0] + x[1] - 2, x[0] - 0.25]

    def get_bounds(self):
        return ([-5, -5], [5, 5])

    def get_nec(self):
        return 1

    def get_nic(self):
        return 1


class GradientAlone:
    """pygmo's luksan_vlcek1 with its gradient alone: neither its Hessians nor their pattern."""

    def __init__(self, n):
        self.inner = pg.problem(pg.luksan_vlcek1(n))

    def fitness(self, x):
        return self.inner.fitness(x)

    def gradient(self, x):
        return self.inner.gradient(x)

    def gradient_sparsity(self):
        return self.inner.gradient_sparsity()

    def get_bounds(self):
        return self.inner.get_bounds()

    def get_nec(self):
        return self.inner.get_nec()

    def get_nic(self):
        return self.inner.get_nic()


class WithoutHessians(GradientAlone):
    """pygmo's luksan_vlcek1 with its gradient and its Hessians' true pattern, not its Hessians (pygmo declares them
    dense: the objective's is tridiagonal, a constraint's a block on its three unknowns)."""

    def hessians_sparsity(self):
        n = self.inner.get_nx()
        j = np.arange(n)
        objective = np.concatenate([np.stack([j, j], 1), np.stack([j[1:], j[:-1]], 1)])
        out = [objective[np.lexsort((objective[:, 1], objective[:, 0]))]]
        g = np.asarray(self.inner.gradient_sparsity())
        for row in range(1, self.inner.get_nc() + 1):
            columns = g[g[:, 0] == row, 1]
            out.append(np.array([(a, b) for a in columns for b in columns if a >= b]))
        return out


class DifferencesTest(unittest.TestCase):
    def test_luksan_vlcek1_by_differences(self):
        # The Hessians' pattern a band: a handful of gradients a Hessian, however many unknowns.
        problem = pg.problem(WithoutHessians(50))
        problem.c_tol = [1e-8] * problem.get_nc()
        algorithm = pg.algorithm(lunopt.sqp())
        pop = algorithm.evolve(pg.population(problem, 1, seed=1))
        result = algorithm.extract(lunopt.sqp).get_last_result()
        self.assertEqual(result.method, "differences")
        self.assertLessEqual(result.hessian_groups, 5)
        self.assertTrue(problem.feasibility_f(pop.champion_f))
        self.assertLess(pop.champion_f[0], 1e-8)
        self.assertLess(pop.problem.get_gevals(), 300)

    def test_luksan_vlcek1_by_auto(self):
        # A gradient alone: "auto" takes the limited-memory BFGS, a gradient an iteration (with the Hessians' pattern,
        # the differences: the test above).
        problem = pg.problem(GradientAlone(50))
        problem.c_tol = [1e-8] * problem.get_nc()
        algorithm = pg.algorithm(lunopt.sqp())
        pop = algorithm.evolve(pg.population(problem, 1, seed=1))
        result = algorithm.extract(lunopt.sqp).get_last_result()
        self.assertEqual((result.method, result.quasi_newton_update), ("quasi-newton", "lbfgs"))
        self.assertTrue(problem.feasibility_f(pop.champion_f))
        # A local optimum: the one at 0, or (since 0.23.0, the pairs on the least-squares multipliers) the one at
        # 6.2324586, to which a solve from a point 1e-3 off it returns.
        self.assertTrue(result.converged)
        self.assertTrue(pop.champion_f[0] < 1e-8 or abs(pop.champion_f[0] - 6.2324586) < 1e-6, pop.champion_f[0])
        self.assertLessEqual(pop.problem.get_gevals(), result.iterations + 3)
        print(f"luksan_vlcek1 (50) by auto: {result.iterations} iterations, {pop.problem.get_gevals()} gradients")

    def test_hs71_from_its_gradient_pattern(self):
        problem = pg.problem(pg.hock_schittkowski_71())
        problem.c_tol = [1e-8, 1e-8]
        pop = evolved(problem, lunopt.sqp(method="differences"))
        self.assertAlmostEqual(pop.champion_f[0], 17.0140173, delta=1e-6)
        self.assertEqual(pop.problem.get_hevals(), 0)

    def test_luksan_vlcek1_by_updates(self):
        # Each component's Hessian by rank-one updates: no gradient beyond the iterations' own.
        problem = pg.problem(WithoutHessians(50))
        problem.c_tol = [1e-8] * problem.get_nc()
        algorithm = pg.algorithm(lunopt.sqp(method="quasi-newton"))
        pop = algorithm.evolve(pg.population(problem, 1, seed=1))
        result = algorithm.extract(lunopt.sqp).get_last_result()
        self.assertEqual(result.method, "quasi-newton")
        self.assertTrue(problem.feasibility_f(pop.champion_f))
        self.assertLess(pop.champion_f[0], 1e-8)
        print(f"luksan_vlcek1 (50) by updates: {result.iterations} iterations, {pop.problem.get_gevals()} gradients")


class EstimatesTest(unittest.TestCase):
    def test_the_estimated_gradient(self):
        problem = pg.problem(WithoutDerivatives())
        problem.c_tol = [1e-7, 1e-7]
        pop = evolved(problem, lunopt.sqp(), size=1)
        np.testing.assert_allclose(pop.champion_x, [0.25, 1.75], atol=1e-6)

    def test_luksan_vlcek1(self):
        problem = pg.problem(pg.luksan_vlcek1(10))
        problem.c_tol = [1e-8] * problem.get_nc()
        pop = evolved(problem, lunopt.sqp(), size=1)
        self.assertTrue(problem.feasibility_f(pop.champion_f))


class RefusedTest(unittest.TestCase):
    def test_multiobjective(self):
        with self.assertRaisesRegex(ValueError, "single-objective"):
            evolved(pg.problem(pg.zdt(1)), lunopt.sqp())

    def test_policies(self):
        with self.assertRaises(ValueError):
            lunopt.sqp(selection="first")


if __name__ == "__main__":
    unittest.main()
