# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""LUNOPT's Python layer and bindings."""

import dataclasses
import math
import unittest

import numpy as np
import scipy.sparse

import lunopt

# The README's problem: min x0^2 + x1^2  subject to  x0 x1 = 1,  x0 >= 0; the answer ( 1, 1 ), its multiplier -2
# (the Lagrangian f + y c: 2 + y = 0).
README = dict(
    objective=lambda x: x[0] ** 2 + x[1] ** 2,
    gradient=lambda x: 2.0 * x,
    constraints=lambda x: [x[0] * x[1] - 1.0],
    lower=[0.0, -np.inf],
    tolerance=1e-10,
)


def readme(jacobian, hessian) -> lunopt.Problem:
    return lunopt.Problem(**README, jacobian=jacobian, hessian=hessian)


def hs71(**kw) -> lunopt.Problem:
    """Hock and Schittkowski's problem 71: f* = 17.0140173 at ( 1, 4.7430, 3.8211, 1.3794)."""

    def hessian(x, s, y):
        h = np.zeros((4, 4))
        h[1, 0] = s * x[3]
        h[2, 0] = s * x[3]
        h[3, 0] = s * (2 * x[0] + x[1] + x[2])
        h[3, 1] = s * x[0]
        h[3, 2] = s * x[0]
        h[0, 0] = s * 2 * x[3]
        p = y[0]  # x0 x1 x2 x3 >= 25
        h[1, 0] += p * x[2] * x[3]
        h[2, 0] += p * x[1] * x[3]
        h[3, 0] += p * x[1] * x[2]
        h[2, 1] += p * x[0] * x[3]
        h[3, 1] += p * x[0] * x[2]
        h[3, 2] += p * x[0] * x[1]
        h[np.diag_indices(4)] += 2 * y[1]  # x . x = 40
        return scipy.sparse.csr_matrix(h)

    return lunopt.Problem(
        objective=lambda x: x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2],
        gradient=lambda x: np.array(
            [x[3] * (2 * x[0] + x[1] + x[2]), x[0] * x[3], x[0] * x[3] + 1, x[0] * (x[0] + x[1] + x[2])]
        ),
        constraints=lambda x: np.array([np.prod(x), x @ x]),
        jacobian=lambda x: np.array([np.prod(x) / x, 2 * x]),
        hessian=hessian,
        lower=1.0,
        upper=5.0,
        constraint_lower=[25.0, 40.0],
        constraint_upper=[np.inf, 40.0],
        tolerance=1e-10,
        **kw,
    )


class ReadmeTest(unittest.TestCase):
    def check(self, r):
        self.assertTrue(r.converged, r.stop)
        np.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-8)
        np.testing.assert_allclose(r.multipliers, [-2.0], atol=1e-7)
        self.assertEqual(r.stop, "converged")

    def test_each_form_of_a_matrix(self):
        dense = readme(lambda x: [[x[1], x[0]]], lambda x, s, y: [[2 * s, 0.0], [y[0], 2 * s]])
        sparse = readme(
            lambda x: scipy.sparse.csr_matrix([[x[1], x[0]]]),
            lambda x, s, y: scipy.sparse.coo_matrix([[2 * s, y[0]], [y[0], 2 * s]]),  # the upper triangle not read
        )
        triplets = readme(
            lambda x: ([0, 0], [0, 1], [x[1], x[0]]),
            lambda x, s, y: ([0, 1, 1, 1], [0, 0, 1, 1], [2 * s, y[0], s, s]),  # repeated places summed
        )
        answers = [lunopt.minimise(p, [2.0, 0.3]) for p in (dense, sparse, triplets)]
        for r in answers:
            self.check(r)
            self.assertEqual(r.method, "exact")
        self.assertEqual({r.iterations for r in answers}, {answers[0].iterations})

    def test_bfgs_without_a_hessian(self):
        r = lunopt.minimise(readme(lambda x: [[x[1], x[0]]], None), [2.0, 0.3], method="bfgs")
        self.assertEqual(r.method, "bfgs")
        self.check(r)

    def test_auto_without_a_hessian(self):
        # The limited-memory BFGS: one gradient an iteration; an update named is kept.
        r = lunopt.minimise(readme(lambda x: [[x[1], x[0]]], None), [2.0, 0.3])
        self.assertEqual((r.method, r.quasi_newton_update), ("quasi-newton", "lbfgs"))
        self.check(r)
        r = lunopt.minimise(readme(lambda x: [[x[1], x[0]]], None), [2.0, 0.3], quasi_newton_update="sr1")
        self.assertEqual((r.method, r.quasi_newton_update), ("quasi-newton", "sr1"))
        r = lunopt.minimise(readme(lambda x: [[x[1], x[0]]], None), [2.0, 0.3], method="quasi-newton")
        self.assertEqual(r.quasi_newton_update, "sr1")

    def test_differences_without_a_hessian(self):
        exact = lunopt.minimise(readme(lambda x: [[x[1], x[0]]], lambda x, s, y: [[2 * s, 0.0], [y[0], 2 * s]]), [2.0, 0.3])
        r = lunopt.minimise(readme(lambda x: [[x[1], x[0]]], None), [2.0, 0.3], method="differences")
        self.assertEqual(r.method, "differences")
        self.check(r)
        self.assertEqual(r.hessian_groups, 2)  # x0 and x1 curve together: one each
        self.assertEqual(r.iterations, exact.iterations)

    def test_the_log(self):
        seen = []
        r = lunopt.minimise(
            readme(lambda x: [[x[1], x[0]]], lambda x, s, y: [[2 * s, 0.0], [y[0], 2 * s]]),
            [2.0, 0.3],
            progress=seen.append,
        )
        self.assertEqual(len(seen), r.iterations + 1)  # and the last point's row
        self.assertEqual(len(r.history), len(seen))
        self.assertIn("objective", lunopt.heading())
        self.assertEqual(str(seen[0]).split()[0], "0")
        self.assertEqual(seen[-1].alpha, 0.0)
        self.assertGreater(r.counters.factors, 0)


class FactorTest(unittest.TestCase):
    def test_each_factor_and_any_threads(self):
        """The KKT system's factor: LUNOPT's supernodal one on any number of threads, the same answer to the bit;
        Eigen's simplicial one (auto's for a problem this small), the same optimum."""
        one = lunopt.minimise(hs71(), [1.0, 5.0, 5.0, 1.0], factor="supernodal")
        three = lunopt.minimise(hs71(), [1.0, 5.0, 5.0, 1.0], factor="supernodal", threads=3)
        np.testing.assert_array_equal(one.x, three.x)
        simplicial = lunopt.minimise(hs71(), [1.0, 5.0, 5.0, 1.0], factor="simplicial")
        auto = lunopt.minimise(hs71(), [1.0, 5.0, 5.0, 1.0])
        np.testing.assert_array_equal(auto.x, simplicial.x)
        self.assertTrue(simplicial.converged, simplicial.stop)
        self.assertAlmostEqual(simplicial.f, one.f, delta=1e-9)
        with self.assertRaises(ValueError):
            lunopt.minimise(hs71(), [1.0, 5.0, 5.0, 1.0], factor="pardiso")


class RangesTest(unittest.TestCase):
    def test_hs71(self):
        r = lunopt.minimise(hs71(), [1.0, 5.0, 5.0, 1.0])
        self.assertTrue(r.converged, r.stop)
        self.assertAlmostEqual(r.f, 17.0140173, delta=1e-6)
        np.testing.assert_allclose(r.x, [1.0, 4.7429994, 3.8211503, 1.3794082], atol=1e-6)
        self.assertGreaterEqual(r.c[0], 25.0 - 1e-9)
        self.assertAlmostEqual(r.c[1], 40.0, delta=1e-9)
        # The sign: grad f + J^T y = 0 on the unknowns no bound holds (x1, x2, x3).
        p = hs71()
        residual = p.gradient(r.x) + p.jacobian(r.x).T @ r.multipliers
        np.testing.assert_allclose(residual[1:], 0.0, atol=1e-6)
        self.assertLess(r.multipliers[0], 0.0)  # the product held at its lower bound: raising it costs

    def test_names_in_the_diagnosis(self):
        # x0 + x1 = 1 and x0 + x1 = 2: never both met.
        p = lunopt.Problem(
            objective=lambda x: x @ x,
            gradient=lambda x: 2 * x,
            constraints=lambda x: [x[0] + x[1] - 1.0, x[0] + x[1] - 2.0],
            jacobian=lambda x: [[1.0, 1.0], [1.0, 1.0]],
            hessian=lambda x, s, y: 2 * s * np.eye(2),
            names=["a", "b"],
            constraint_names=["one", "two"],
        )
        r = lunopt.minimise(p, [0.0, 0.0], max_iterations=50)
        self.assertFalse(r.met)
        d = lunopt.diagnose(p, r)
        self.assertEqual(d.rank, 1)
        self.assertEqual(len(d.dependent), 1)
        self.assertTrue({v.name for v in d.violated} <= {"one", "two"})
        self.assertIn("one", str(d) + "two")


class SensitivityTest(unittest.TestCase):
    @staticmethod
    def problem_at(q):
        # min ( x0 - q0 )^2 + ( x1 - 2 )^2 subject to x0 + x1 <= q1: held where q1 < q0 + 2, x = ( q1 + q0 - 2,
        # q1 - q0 + 2 ) / 2, f* = ( q1 - q0 - 2 )^2 / 2.
        return lunopt.Problem(
            objective=lambda x: (x[0] - q[0]) ** 2 + (x[1] - 2.0) ** 2,
            gradient=lambda x: [2.0 * (x[0] - q[0]), 2.0 * (x[1] - 2.0)],
            constraints=lambda x: [x[0] + x[1]],
            jacobian=lambda x: [[1.0, 1.0]],
            constraint_lower=-np.inf,
            constraint_upper=q[1],
        )

    def test_a_range_held_at_a_parameter(self):
        q = np.array([1.0, 2.0])
        r = lunopt.minimise(self.problem_at(q), [0.0, 0.0])
        self.assertTrue(r.converged, r.stop)
        s = lunopt.sensitivity(self.problem_at, q, r, second_order=True)
        np.testing.assert_allclose(s.x, [[0.5, 0.5], [-0.5, 0.5]], atol=1e-7)
        np.testing.assert_allclose(s.objective, [1.0, -1.0], atol=1e-7)  # f* = ( q1 - q0 - 2 )^2 / 2 at -1
        np.testing.assert_allclose(s.second, [[1.0, -1.0], [-1.0, 1.0]], atol=1e-4)
        self.assertEqual(s.held, ["slack c[0]"])
        self.assertEqual(s.weak, [])
        # The range is let go where q1 - q0 - 2 reaches 0: q0 down by 1, or q1 up by 1.
        self.assertAlmostEqual(s.range_behind[0], 1.0, delta=1e-6)
        self.assertAlmostEqual(s.range_ahead[1], 1.0, delta=1e-6)
        self.assertEqual(s.limit_ahead[1], "slack c[0]")
        self.assertTrue(np.isinf(s.range_ahead[0]) and np.isinf(s.range_behind[1]))
        # The prediction against a re-solve.
        dq = np.array([0.1, -0.2])
        moved = lunopt.minimise(self.problem_at(q + dq), r.x)
        np.testing.assert_allclose(s.predict(r.x, dq), moved.x, atol=1e-7)
        self.assertAlmostEqual(s.predict_objective(r.f, dq), moved.f, delta=1e-6)


class QuasiNewtonTest(unittest.TestCase):
    def test_hs71_from_either_start(self):
        # Without its Hessian, each function's kept by rank-one updates: from zero (no evaluation beyond the iterations')
        # and from differences at x0 (a gradient and a Jacobian a group there, then none).
        problem = dataclasses.replace(hs71(), hessian=None)
        for start, groups in (("zero", 0), ("differences", 4)):
            r = lunopt.minimise(problem, [1.0, 5.0, 5.0, 1.0], method="quasi-newton", quasi_newton_start=start)
            self.assertTrue(r.converged, r.stop)
            self.assertEqual(r.method, "quasi-newton")
            self.assertAlmostEqual(r.f, 17.0140173, delta=1e-6)
            self.assertEqual(r.hessian_groups, groups)
            self.assertGreater(r.updates, 0)
        with self.assertRaises(ValueError):
            lunopt.minimise(problem, [1.0, 5.0, 5.0, 1.0], method="quasi-newton", quasi_newton_start="identity")

    def test_hs71_by_damped_bfgs(self):
        # The damped BFGS update: positive semi-definite, from zero only; and through the pygmo algorithm's option.
        problem = dataclasses.replace(hs71(), hessian=None)
        r = lunopt.minimise(problem, [1.0, 5.0, 5.0, 1.0], method="quasi-newton", quasi_newton_update="bfgs")
        self.assertTrue(r.converged, r.stop)
        self.assertAlmostEqual(r.f, 17.0140173, delta=1e-6)
        self.assertGreater(r.updates, 0)
        for wrong in ({"quasi_newton_update": "dfp"}, {"quasi_newton_update": "bfgs", "quasi_newton_start": "differences"}):
            with self.assertRaises(ValueError):
                lunopt.minimise(problem, [1.0, 5.0, 5.0, 1.0], method="quasi-newton", **wrong)
        self.assertIn("quasi-Newton update: bfgs", lunopt.algorithm.sqp(quasi_newton_update="bfgs").get_extra_info())
        with self.assertRaises(ValueError):
            lunopt.algorithm.sqp(quasi_newton_update="dfp")

    def test_hs71_by_limited_memory_bfgs(self):
        # The limited-memory BFGS (its compact form beside a diagonal: no dense matrix), from zero only; its memory.
        problem = dataclasses.replace(hs71(), hessian=None)
        for memory in (1, 6):
            r = lunopt.minimise(
                problem, [1.0, 5.0, 5.0, 1.0], method="quasi-newton", quasi_newton_update="lbfgs",
                quasi_newton_memory=memory,
            )
            self.assertTrue(r.converged, r.stop)
            self.assertAlmostEqual(r.f, 17.0140173, delta=1e-6)
            self.assertGreater(r.updates, 0)
        with self.assertRaises(ValueError):
            lunopt.minimise(
                problem, [1.0, 5.0, 5.0, 1.0], method="quasi-newton", quasi_newton_update="lbfgs",
                quasi_newton_start="differences",
            )
        algorithm = lunopt.algorithm.sqp(quasi_newton_update="lbfgs", quasi_newton_memory=10)
        self.assertIn("quasi-Newton update: lbfgs", algorithm.get_extra_info())


class DifferencesTest(unittest.TestCase):
    def test_hs71_on_each_pattern(self):
        # Without its Hessian: on the pattern its derivatives give (dense here), and on one given as a matrix's places.
        exact = lunopt.minimise(hs71(), [1.0, 5.0, 5.0, 1.0])
        for pattern in (None, np.ones((4, 4))):
            problem = dataclasses.replace(hs71(), hessian=None, hessian_pattern=pattern)
            r = lunopt.minimise(problem, [1.0, 5.0, 5.0, 1.0], method="differences")
            self.assertTrue(r.converged, r.stop)
            self.assertEqual(r.method, "differences")
            self.assertAlmostEqual(r.f, 17.0140173, delta=1e-6)
            self.assertEqual(r.hessian_groups, 4)
            self.assertLessEqual(r.iterations, exact.iterations + 2)
        # A pattern of places as ( rows, columns ), and one outside the matrix.
        diagonal = dataclasses.replace(hs71(), hessian=None, hessian_pattern=(np.arange(4), np.arange(4)))
        self.assertEqual(lunopt.minimise(diagonal, [1.0, 5.0, 5.0, 1.0], max_iterations=1).hessian_groups, 1)
        outside = dataclasses.replace(hs71(), hessian=None, hessian_pattern=([0, 4], [0, 0]))
        with self.assertRaisesRegex(ValueError, "outside"):
            lunopt.minimise(outside, [1.0, 5.0, 5.0, 1.0])

    def test_a_band_with_a_free_duration(self):
        # The minimum-time double integrator by trapezoids (as the C++ tests'): x' = v, v' = u, |u| <= 1, from rest at 0
        # to rest at 1, T in every defect; the gradient and the Jacobian alone, the pattern from their structure.
        n = 40
        h = 1.0 / n
        size = 3 * (n + 1) + 1

        def split(z):
            return z[0:-1:3], z[1:-1:3], z[2:-1:3], z[-1]

        def constraints(z):
            x, v, u, t = split(z)
            return np.concatenate(
                [[x[0], v[0], x[-1] - 1.0, v[-1]], x[1:] - x[:-1] - t * h / 2 * (v[:-1] + v[1:]),
                 v[1:] - v[:-1] - t * h / 2 * (u[:-1] + u[1:])]
            )

        def jacobian(z):
            x, v, u, t = split(z)
            rows, columns, entries = [0, 1, 2, 3], [0, 1, 3 * n, 3 * n + 1], [1.0, 1.0, 1.0, 1.0]
            for k in range(n):
                for row, (a, b, w) in ((4 + k, (3 * k, 3 * k + 1, v)), (4 + n + k, (3 * k + 1, 3 * k + 2, u))):
                    rows += [row] * 6
                    columns += [a + 3, a, b, b + 3, size - 1, size - 1]
                    entries += [1.0, -1.0, -t * h / 2, -t * h / 2, -h / 2 * w[k], -h / 2 * w[k + 1]]
            return np.array(rows), np.array(columns), np.array(entries)

        z0 = np.zeros(size)
        z0[0:-1:3] = np.linspace(0.0, 1.0, n + 1)
        z0[1:-1:3] = 1.0 / 3.0
        z0[2:-1:3] = 0.1 * np.sin(1.0 + 3.0 * np.linspace(0.0, 1.0, n + 1))  # no Jacobian entry zero by chance
        z0[-1] = 3.0
        gradient = np.zeros(size)
        gradient[-1] = 1.0
        lower = np.full(size, -np.inf)
        upper = np.full(size, np.inf)
        lower[2:-1:3], upper[2:-1:3] = -1.0, 1.0
        lower[-1], upper[-1] = 0.1, 10.0
        p = lunopt.Problem(
            objective=lambda z: z[-1],
            gradient=lambda z: gradient,
            constraints=constraints,
            jacobian=jacobian,
            lower=lower,
            upper=upper,
            tolerance=1e-10,
        )
        r = lunopt.minimise(p, z0)
        self.assertTrue(r.converged, r.stop)
        self.assertLessEqual(r.hessian_groups, 8)  # of 124 unknowns
        self.assertAlmostEqual(r.f, 2.0, delta=0.01)


class CheckedPatternTest(unittest.TestCase):
    def test_widened_where_the_objective_couples(self):
        # The chained Rosenbrock function, unconstrained: its curvature off the diagonal, which the derived pattern
        # (the diagonal, no constraints) leaves out; the check widens it to the objective's unknowns.
        n = 8

        def objective(x):
            return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))

        def gradient(x):
            g = np.zeros(n)
            g[:-1] += -400 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2 * (1 - x[:-1])
            g[1:] += 200 * (x[1:] - x[:-1] ** 2)
            return g

        start = np.full(n, -1.2)
        r = lunopt.minimise(
            lunopt.Problem(objective=objective, gradient=gradient), start, max_iterations=500, method="differences"
        )
        self.assertTrue(r.widened)
        self.assertTrue(r.converged, r.stop)
        np.testing.assert_allclose(r.x, np.ones(n), atol=1e-6)
        # Its band given: no check, three groups.
        rows = np.concatenate([np.arange(n), np.arange(1, n)])
        columns = np.concatenate([np.arange(n), np.arange(n - 1)])
        banded = lunopt.Problem(objective=objective, gradient=gradient, hessian_pattern=(rows, columns))
        r = lunopt.minimise(banded, start, max_iterations=500, central=True)
        self.assertFalse(r.widened)
        self.assertEqual(r.hessian_groups, 3)
        self.assertTrue(r.converged, r.stop)

    def test_kept_where_the_constraints_hold_it(self):
        # min sum u^2 + sum x^2 / 10 along x_{k+1} = x_k + u_k, x_0 = 1: the objective's curvature on the diagonal,
        # which the derived pattern holds: no widening, four groups however long the path (the states then the
        # controls: not a band in the unknowns' order).
        n = 30

        def constraints(z):
            x, u = z[: n + 1], z[n + 1 :]
            return np.concatenate([[x[0] - 1.0], x[1:] - x[:-1] - u])

        def jacobian(z):
            rows = [0] + [1 + k for k in range(n) for _ in range(3)]
            columns = [0] + [c for k in range(n) for c in (k + 1, k, n + 1 + k)]
            entries = [1.0] + [e for k in range(n) for e in (1.0, -1.0, -1.0)]
            return np.array(rows), np.array(columns), np.array(entries)

        p = lunopt.Problem(
            objective=lambda z: float(z[n + 1 :] @ z[n + 1 :] + z[: n + 1] @ z[: n + 1] / 10),
            gradient=lambda z: np.concatenate([z[: n + 1] / 5, 2 * z[n + 1 :]]),
            constraints=constraints,
            jacobian=jacobian,
        )
        r = lunopt.minimise(p, np.full(2 * n + 1, 0.3), method="differences")
        self.assertFalse(r.widened)
        self.assertTrue(r.converged, r.stop)
        self.assertEqual(r.hessian_groups, 4)


class FunctionsTest(unittest.TestCase):
    def test_refused_points(self):
        # min exp( x ) - 2 x (x* = ln 2) from -3, the function refusing x > 2 (as a propagation might fail): the solver
        # takes shorter steps there.
        refused = []

        def objective(x):
            if x[0] > 2.0:
                refused.append(x[0])
                raise lunopt.PointRefused()
            return math.exp(x[0]) - 2.0 * x[0]

        p = lunopt.Problem(
            objective=objective,
            gradient=lambda x: [math.exp(x[0]) - 2.0],
            hessian=lambda x, s, y: [[s * math.exp(x[0])]],
        )
        r = lunopt.minimise(p, [-6.0], warm=True)
        self.assertTrue(r.converged, r.stop)
        self.assertAlmostEqual(r.x[0], math.log(2.0), delta=1e-7)
        self.assertGreater(len(refused), 0)

    def test_an_exception_raised_again(self):
        def objective(x):
            if x[0] < 1.5:
                raise ZeroDivisionError("the problem's own")
            return x[0] ** 2 + x[1] ** 2

        p = lunopt.Problem(**{**README, "objective": objective}, jacobian=lambda x: [[x[1], x[0]]])
        with self.assertRaisesRegex(ZeroDivisionError, "the problem's own"):
            lunopt.minimise(p, [2.0, 0.3])

    def test_wrong_sizes(self):
        p = lunopt.Problem(**{**README, "gradient": lambda x: [1.0, 2.0, 3.0]}, jacobian=lambda x: [[x[1], x[0]]])
        with self.assertRaisesRegex(ValueError, "gradient"):
            lunopt.minimise(p, [2.0, 0.3])
        q = lunopt.Problem(**README, jacobian=lambda x: ([0], [5], [1.0]), hessian=lambda x, s, y: np.eye(2))
        with self.assertRaisesRegex(ValueError, "outside"):
            lunopt.minimise(q, [2.0, 0.3])

    def test_a_start_refused(self):
        def refuse(x):
            raise lunopt.PointRefused()

        for objective in (lambda x: math.nan, refuse):  # a value that is not finite refuses the point too
            p = lunopt.Problem(objective=objective, gradient=lambda x: [0.0], hessian=lambda x, s, y: [[1.0]])
            with self.assertRaises(lunopt.Error):
                lunopt.minimise(p, [0.0])

    def test_unconstrained(self):
        # Rosenbrock's function from ( -1.2, 1 ).
        def hessian(x, s, y):
            return s * np.array([[1200 * x[0] ** 2 - 400 * x[1] + 2, -400 * x[0]], [-400 * x[0], 200.0]])

        p = lunopt.Problem(
            objective=lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2,
            gradient=lambda x: np.array(
                [-400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0]), 200 * (x[1] - x[0] ** 2)]
            ),
            hessian=hessian,
        )
        r = lunopt.minimise(p, [-1.2, 1.0], max_iterations=500)
        self.assertTrue(r.converged, r.stop)
        np.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-6)
        self.assertEqual(r.c.size, 0)

    def test_a_large_start_scaled(self):
        # min ( x0 - 4e5 )^2 / 1e10 + ( x1 - 1 )^2  s.t.  x0 / 1e5 + x1 = 5: ( 4e5, 1 ). x0 from 2e5 at scale 1 takes
        # its start's size as its scale (scale_large_starts); unscaled, it crawls (the C++ test of the same problem).
        p = lunopt.Problem(
            objective=lambda x: (x[0] - 4e5) ** 2 / 1e10 + (x[1] - 1) ** 2,
            gradient=lambda x: np.array([2 * (x[0] - 4e5) / 1e10, 2 * (x[1] - 1)]),
            constraints=lambda x: [x[0] / 1e5 + x[1]],
            jacobian=lambda x: np.array([[1e-5, 1.0]]),
            hessian=lambda x, s, y: s * np.diag([2e-10, 2.0]),
            lower=[1e5, -np.inf],
            upper=[1e6, np.inf],
            constraint_lower=[5.0],
            constraint_upper=[5.0],
            tolerance=1e-10,
        )
        r = lunopt.minimise(p, [2e5, 3.0])
        self.assertTrue(r.converged, r.stop)
        np.testing.assert_allclose(r.x, [4e5, 1.0], atol=1e-3)
        self.assertFalse(lunopt.minimise(p, [2e5, 3.0], scale_large_starts=math.inf).converged)

    def test_the_time_limit(self):
        # A limit of 0 ends the iterations before the first: the start, met as it is, stop "time".
        r = lunopt.minimise(hs71(), [1.0, 5.0, 5.0, 1.0], max_seconds=0.0)
        self.assertEqual(r.stop, "time")
        self.assertEqual(r.iterations, 0)
        self.assertFalse(r.met)
        self.assertTrue(lunopt.minimise(hs71(), [1.0, 5.0, 5.0, 1.0], max_seconds=60.0).converged)

    def test_gradients_at_accepted_points_alone(self):
        # Hock and Schittkowski's problem 6 (min ( 1 - x0 )^2 subject to 10 ( x1 - x0^2 ) = 0, from ( -1.2, 1 )), whose
        # line search refuses trial points: those take the objective's value alone, the gradient comes at the start and
        # at each point accepted.
        calls = {"objective": 0, "gradient": 0}

        def objective(x):
            calls["objective"] += 1
            return (1.0 - x[0]) ** 2

        def gradient(x):
            calls["gradient"] += 1
            return np.array([-2.0 * (1.0 - x[0]), 0.0])

        problem = lunopt.Problem(
            objective=objective,
            gradient=gradient,
            constraints=lambda x: np.array([10.0 * (x[1] - x[0] ** 2)]),
            jacobian=lambda x: np.array([[-20.0 * x[0], 10.0]]),
            hessian=lambda x, s, y: np.array([[2.0 * s - 20.0 * y[0], 0.0], [0.0, 0.0]]),
        )
        r = lunopt.minimise(problem, [-1.2, 1.0])
        self.assertTrue(r.converged, r.stop)
        self.assertGreater(r.evaluations, r.iterations + 1)  # trial points refused
        self.assertLessEqual(calls["gradient"], r.iterations + 2)  # the start (its scale, its point) and the accepted
        self.assertGreaterEqual(calls["objective"], r.evaluations)


class ReadmeExamplesTest(unittest.TestCase):
    def test_the_readme_runs(self):
        # The README's Python blocks, run in turn in one namespace (as the C++ example is by the tests).
        import contextlib
        import io
        import pathlib
        import re

        text = (pathlib.Path(__file__).resolve().parents[2] / "README.md").read_text()
        blocks = re.findall(r"```python\n(.*?)```", text, re.S)
        self.assertEqual(len(blocks), 3)
        namespace = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for block in blocks:
                exec(block, namespace)  # noqa: S102 (the README's own code)
        r = namespace["r"]
        self.assertTrue(r.converged)
        np.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-8)
        s = namespace["s"]
        np.testing.assert_allclose(s.x[:, 0], [0.5, 0.5], atol=1e-7)
        self.assertAlmostEqual(s.objective[0], 2.0, delta=1e-7)
        self.assertAlmostEqual(s.second[0, 0], 0.0, delta=1e-4)
        self.assertEqual(len(namespace["pop"]), 5)


if __name__ == "__main__":
    unittest.main()
