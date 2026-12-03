# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""LUNOPT as a pygmo algorithm: `pygmo.algorithm( lunopt.sqp() )`, a local optimiser in the manner of pygmo's own
`ipopt` and `nlopt`, in pure Python on LUNOPT's bindings, so that any pip pygmo serves (its wheel carries its own
pagmo).

A pygmo problem gives the objective, the equality constraints and the inequality constraints (at most 0) in one fitness
vector, a tolerance a constraint (`c_tol`), the bounds, a sparse gradient and, maybe, a Hessian a component. Here the
inequalities are LUNOPT's constraints bounded above by 0 (a slack each), the components' Hessians summed with the
multipliers into the Lagrangian's, the tolerances pygmo's (at least `tolerance`). Without Hessians, the Hessian by
differences of the gradient (the method "differences") on the problem's `hessians_sparsity` where it has one, else on
the pattern its gradient's gives (lunopt.Problem's `hessian_pattern`), or kept by quasi-Newton updates of each
component's own (the method "quasi-newton": no evaluation beyond the iterations', for a fitness that propagates); without
a gradient, pygmo's estimate by differences
and the dense SQP with a damped BFGS matrix (the method "bfgs": differences of an estimated gradient would be second
differences).
"""

from __future__ import annotations

import numpy as np

from . import Problem, minimise

POLICIES = ("best", "worst", "random")
METHODS = ("auto", "exact", "differences", "quasi-newton", "bfgs")
# lunopt.minimise's options the algorithm passes as they are given: a pygmo user sets every one of them.
PASSED = (
    "step_tolerance",
    "objective_scale",
    "scale_large_starts",
    "negligible",
    "warm",
    "max_halvings",
    "fallback",
    "max_seconds",
    "threads",
    "factor",
    "quasi_newton_start",
)


class _Cached:
    """A pygmo problem's fitness and gradient, each kept for the last point asked (the solver asks the objective, the
    constraints and their derivatives at one point separately; pygmo evaluates them together)."""

    def __init__(self, problem):
        self.problem = problem
        self._x = None
        self._f = None
        self._gx = None
        self._g = None

    def fitness(self, x):
        if self._x is None or not np.array_equal(x, self._x):
            self._f = np.asarray(self.problem.fitness(x), dtype=float)
            self._x = np.array(x)
        return self._f

    def gradient(self, x):
        if self._gx is None or not np.array_equal(x, self._gx):
            if self.problem.has_gradient():
                self._g = np.asarray(self.problem.gradient(x), dtype=float)
            else:
                import pygmo  # noqa: PLC0415 (only where a problem has no gradient)

                self._g = np.asarray(pygmo.estimate_gradient(self.problem.fitness, x), dtype=float)
            self._gx = np.array(x)
        return self._g


class sqp:  # noqa: N801 (pygmo's algorithms are lower case: pygmo.ipopt, pygmo.nlopt)
    """LUNOPT's SQP as a pygmo algorithm.

    sqp( max_iterations=200, optimality=1e-6, tolerance=1e-8, method="auto", selection="best", replacement="best",
         central=True, quasi_newton_update=None, quasi_newton_memory=6 )

    method: "exact" (the sparse SQP on the problem's Hessians), "differences" (the sparse SQP on the Hessian by
        differences of the gradient), "quasi-newton" (the sparse SQP on each component's Hessian kept by symmetric
        rank-one updates of its gradient's changes, from zero, or the whole Lagrangian's by damped BFGS updates:
        `quasi_newton_update`), "bfgs" (the dense SQP with a damped BFGS matrix) or "auto" (exact where the problem has
        Hessians, differences where it has a gradient and its Hessians' sparsity, the quasi-Newton by limited-memory BFGS
        updates where it has a gradient alone, else bfgs). tolerance: the least tolerance of a constraint
        (pygmo's c_tol where larger). selection, replacement: the individual optimised and the one its result replaces
        ("best", "worst", "random" or an index), as pygmo's ipopt and nlopt. central: the differences central
        (lunopt.minimise's). quasi_newton_update: the quasi-Newton's update (none: "lbfgs" under "auto", else "sr1"), "sr1", "bfgs" (positive definite, one
        gradient an iteration, at most 1000 unknowns) or "lbfgs" (its limited-memory form, any size), and
        quasi_newton_memory the latter's pairs: lunopt.minimise's. set_verbosity( n ) prints every n-th iteration
        of the sparse SQP; get_log() lists ( iteration, objective, infeasibility, stationarity, step, alpha ) of the
        last evolve. Every other keyword is lunopt.minimise's and passed to it: step_tolerance, objective_scale,
        scale_large_starts, negligible, warm, max_halvings, fallback, max_seconds, threads, factor,
        quasi_newton_start (minimise's defaults where not given).
    """

    def __init__(
        self,
        max_iterations: int = 200,
        optimality: float = 1e-6,
        tolerance: float = 1e-8,
        method: str = "auto",
        selection: str | int = "best",
        replacement: str | int = "best",
        central: bool = True,
        quasi_newton_update: str | None = None,
        quasi_newton_memory: int = 6,
        **options,
    ):
        if method not in METHODS:
            raise ValueError(f"lunopt.sqp: the method is one of {METHODS}")
        if quasi_newton_update not in (None, "sr1", "bfgs", "lbfgs"):
            raise ValueError('lunopt.sqp: the quasi-Newton\'s update is "sr1", "bfgs" or "lbfgs"')
        unknown = sorted(set(options) - set(PASSED))
        if unknown:
            raise ValueError(
                f"lunopt.sqp: {', '.join(unknown)}: not an option; lunopt.minimise's are {', '.join(PASSED)}"
            )
        for name, policy in (("selection", selection), ("replacement", replacement)):
            if not (isinstance(policy, int) or policy in POLICIES):
                raise ValueError(f"lunopt.sqp: the {name} is one of {POLICIES} or an index")
        self.max_iterations = max_iterations
        self.optimality = optimality
        self.tolerance = tolerance
        self.method = method
        self.selection = selection
        self.replacement = replacement
        self.central = central
        self.quasi_newton_update = quasi_newton_update
        self.quasi_newton_memory = int(quasi_newton_memory)
        self.options = dict(options)
        self.verbosity = 0
        self._seed = None
        self._log = []
        self._last = None

    def set_verbosity(self, level: int) -> None:
        self.verbosity = int(level)

    def set_random_sr_seed(self, seed: int) -> None:
        self._seed = int(seed)

    def get_name(self) -> str:
        return "LUNOPT: sparse SQP (Luna Space)"

    def get_extra_info(self) -> str:
        return (
            f"\tmethod: {self.method}\n\tmax iterations: {self.max_iterations}\n\toptimality: {self.optimality}\n"
            f"\tconstraint tolerance at least: {self.tolerance}\n\tselection: {self.selection}\n"
            f"\treplacement: {self.replacement}\n\tquasi-Newton update: {self._update() or 'sr1'}"
            f"{f' ({self.quasi_newton_memory} pairs)' if self._update() == 'lbfgs' else ''}\n"
            + "".join(f"\t{key}: {value}\n" for key, value in self.options.items())
            + f"\tverbosity: {self.verbosity}"
        )

    def get_log(self) -> list:
        return list(self._log)

    def get_last_result(self):
        """The last evolve's `lunopt.Result` (None before one)."""
        return self._last

    def _index(self, pop, policy, rng) -> int:
        if isinstance(policy, int):
            if not 0 <= policy < len(pop):
                raise ValueError(f"lunopt.sqp: the index {policy} outside the population of {len(pop)}")
            return policy
        if policy == "best":
            return int(pop.best_idx())
        if policy == "worst":
            return int(pop.worst_idx())
        return int(rng.integers(len(pop)))

    def evolve(self, pop):
        if len(pop) == 0:
            return pop
        prob = pop.problem
        if prob.get_nobj() != 1:
            raise ValueError("lunopt.sqp: single-objective problems only")
        if prob.get_nix() != 0:
            raise ValueError("lunopt.sqp: continuous problems only (the problem has integer unknowns)")
        rng = np.random.default_rng(self._seed)
        start = self._index(pop, self.selection, rng)
        x0 = np.array(pop.get_x()[start], dtype=float)
        method = self._method(prob)
        result = minimise(self._problem(prob, method), x0, **self._options(method))
        f = prob.fitness(result.x)
        pop.set_xf(self._index(pop, self.replacement, rng), result.x, f)
        self._last = result
        self._log = [
            (it.iteration, it.objective, it.infeasibility, it.stationarity, it.step, it.alpha) for it in result.history
        ]
        return pop

    def _method(self, prob) -> str:
        if self.method != "auto":
            return self.method
        if prob.has_hessians():
            return "exact"
        if not prob.has_gradient():
            return "bfgs"
        return "differences" if prob.has_hessians_sparsity() else "quasi-newton"

    def _update(self) -> str | None:
        """The quasi-Newton's update: the one given, else under "auto" the limited-memory BFGS (else lunopt.minimise's
        choice for "quasi-newton")."""
        if self.quasi_newton_update is None and self.method == "auto":
            return "lbfgs"
        return self.quasi_newton_update

    def _options(self, method: str) -> dict:
        progress = None
        if self.verbosity > 0:
            from . import heading  # noqa: PLC0415

            print(heading())

            def progress(it):
                if it.iteration % self.verbosity == 0 or it.alpha == 0.0:
                    print(it, flush=True)

        return {
            "method": method,
            "central": self.central,
            "quasi_newton_update": self._update(),
            "quasi_newton_memory": self.quasi_newton_memory,
            "max_iterations": self.max_iterations,
            "optimality": self.optimality,
            "progress": progress,
            **self.options,
        }

    @staticmethod
    def _pattern(prob):
        """The Hessian's pattern ( rows, columns ): the problem's hessians_sparsity (all of its components'), or none
        (lunopt's own from the gradient's structure)."""
        if not prob.has_hessians_sparsity():
            return None
        places = np.concatenate([np.asarray(s, dtype=np.int64).reshape(-1, 2) for s in prob.hessians_sparsity()])
        return places[:, 0], places[:, 1]

    def _problem(self, prob, method: str) -> Problem:
        nx = prob.get_nx()
        nec, nic = prob.get_nec(), prob.get_nic()
        m = nec + nic
        cached = _Cached(prob)
        lower, upper = prob.get_bounds()
        if prob.has_gradient():
            pattern = np.asarray(prob.gradient_sparsity(), dtype=np.int64).reshape(-1, 2)
        else:  # pygmo's estimate: every component dense
            pattern = np.array([(i, j) for i in range(1 + m) for j in range(nx)], dtype=np.int64).reshape(-1, 2)
        objective_entries = np.flatnonzero(pattern[:, 0] == 0)
        objective_columns = pattern[objective_entries, 1]
        constraint_entries = np.flatnonzero(pattern[:, 0] > 0)
        jacobian_rows = pattern[constraint_entries, 0] - 1
        jacobian_columns = pattern[constraint_entries, 1]

        def gradient(x):
            out = np.zeros(nx)
            np.add.at(out, objective_columns, cached.gradient(x)[objective_entries])
            return out

        def jacobian(x):
            return jacobian_rows, jacobian_columns, cached.gradient(x)[constraint_entries]

        hessian = None
        hessian_pattern = self._pattern(prob) if method == "differences" else None
        if method == "exact" and prob.has_hessians():
            sparsity = [np.asarray(s, dtype=np.int64).reshape(-1, 2) for s in prob.hessians_sparsity()]
            rows = np.concatenate([s[:, 0] for s in sparsity])
            columns = np.concatenate([s[:, 1] for s in sparsity])

            def hessian(x, sigma, y):
                weights = np.concatenate([[sigma], np.asarray(y, dtype=float)])
                parts = prob.hessians(x)
                return rows, columns, np.concatenate([w * np.asarray(h, dtype=float) for w, h in zip(weights, parts)])

        c_tol = np.asarray(prob.c_tol, dtype=float).ravel() if m else np.zeros(0)
        return Problem(
            objective=lambda x: cached.fitness(x)[0],
            gradient=gradient,
            constraints=(lambda x: cached.fitness(x)[1:]) if m else None,
            jacobian=jacobian if m else None,
            hessian=hessian,
            hessian_pattern=hessian_pattern,
            lower=lower,
            upper=upper,
            constraint_lower=np.concatenate([np.zeros(nec), np.full(nic, -np.inf)]),
            constraint_upper=np.zeros(m),
            tolerance=np.maximum(c_tol, self.tolerance) if m else 1e-9,
        )
