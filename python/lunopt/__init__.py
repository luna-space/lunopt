# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""LUNOPT, the Lightweight Unified Nonlinear OPTimiser (Luna Space): a sparse SQP for smooth nonlinear programmes

    min f( x )   subject to   c_L <= c( x ) <= c_U,   x_L <= x <= x_U.

A problem is a `Problem` of Python functions (numpy arrays in and out; matrices as scipy.sparse matrices, dense arrays
or triplets); `minimise( problem, x0 )` solves it and returns a `Result`; `diagnose( problem, result )` says why a
solve ended where it did; `sensitivity( problem_at, q, result )` gives an optimum's derivatives with respect to the
problem's parameters. `sqp` is the same solver as a pygmo algorithm: `pygmo.algorithm( lunopt.sqp() )`.

The sign of the multipliers: the Lagrangian is f + y^T c, so that grad f + J^T y = 0 where no bound holds; the Hessian a
problem gives is that of sigma f + y^T c.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ._lunopt import (
    Constraint,
    ConstraintFamily,
    ConstraintReport,
    Counters,
    Diagnosis,
    Error,
    Iteration,
    Options,
    UnknownFamily,
    UnknownReport,
    Variable,
    __version__,
    heading,
)
from . import _lunopt

__all__ = [
    "Constraint",
    "ConstraintFamily",
    "ConstraintReport",
    "Counters",
    "Diagnosis",
    "Error",
    "Iteration",
    "Options",
    "PointRefused",
    "Problem",
    "Result",
    "Sensitivity",
    "UnknownFamily",
    "UnknownReport",
    "Variable",
    "__version__",
    "diagnose",
    "heading",
    "minimise",
    "sensitivity",
    "sqp",
]

METHODS = ("auto", "exact", "differences", "quasi-newton", "bfgs")
STARTS = ("zero", "differences")
UPDATES = ("sr1", "bfgs", "lbfgs")


class PointRefused(Exception):
    """Raised by a problem's function where it cannot be evaluated at the point given (a propagation that fails, a
    model outside its domain): the solver refuses that trial point and takes a shorter step."""


@dataclasses.dataclass
class Problem:
    """A nonlinear programme in Python functions.

    objective( x ) -> float and gradient( x ) -> its gradient (n values).
    constraints( x ) -> c( x ) (m values; none: no constraints) and jacobian( x ) -> dc / dx, (m, n).
    hessian( x, sigma, y ) -> the Hessian of sigma f + y^T c, (n, n), of which the lower triangle is read; none: the
        Hessian by differences of the gradient (`minimise`'s method "differences"), by quasi-Newton updates
        ("quasi-newton"), or a damped BFGS matrix ("bfgs").
    hessian_pattern: where the Hessian is by differences (or the quasi-Newton's start is), the places of its entries that may not be zero, (n, n) (a
        matrix as below, its entries' values not read, or ( rows, columns )), read as symmetric; none: those the first
        derivatives' structure gives at x0, each constraint's curvature among the unknowns its Jacobian's row holds,
        and the objective's where the constraints' is and on the diagonal (a quadrature over a path, a final state, a
        duration), checked at the first Hessian by one more difference and widened to all of the objective's unknowns
        where it fails. Give the pattern where it is known, or where an entry of the Jacobian may be zero at x0.
    lower, upper: the unknowns' bounds (none: free); constraint_lower, constraint_upper: c's (none: 0 each, so that the
        constraints are equations c( x ) = 0; an inequality c( x ) <= 0 has constraint_lower -inf). A constraint whose
        bounds differ is solved as the equation c_i( x ) - s_i = 0 with a slack s_i bounded by them.
    tolerance: a constraint is met where it is within this of its bounds (one value, or one a constraint).
    scale: the unknowns' scales: the solver works in x / scale (one value, or one an unknown).
    names, constraint_names: the unknowns' and the constraints' names, for the diagnosis.

    A matrix is a scipy.sparse matrix, a dense array or a tuple ( rows, columns, entries ) (repeated places summed). A
    function may raise `PointRefused` where it cannot evaluate a point.
    """

    objective: Callable[[np.ndarray], float]
    gradient: Callable[[np.ndarray], Any]
    constraints: Callable[[np.ndarray], Any] | None = None
    jacobian: Callable[[np.ndarray], Any] | None = None
    hessian: Callable[[np.ndarray, float, np.ndarray], Any] | None = None
    hessian_pattern: Any = None
    lower: Any = None
    upper: Any = None
    constraint_lower: Any = None
    constraint_upper: Any = None
    tolerance: Any = 1e-9
    scale: Any = None
    names: Sequence[str] | None = None
    constraint_names: Sequence[str] | None = None


@dataclasses.dataclass
class Result:
    """A solve's result in the problem's terms: the unknowns x, the objective f, the constraints c and their multipliers
    (the Lagrangian f + y^T c); whether it converged (the solver's test) and met the constraints; why it stopped
    ("converged", "iterations", "stalled", "infeasible", "feasible": the fallback's last feasible point, not
    converged, or "time": max_seconds reached, at the best feasible point met where one was); its iterations (with the feasibility restoration's and the fallback's), the evaluations of the values,
    its last stationarity (relative), its log (the sparse SQP's), its counters; the method used (and the quasi-Newton's update
    where it is "quasi-newton") and the solver's own
    result (in its unknowns: x and the slacks); with differences, their groups at the start (a gradient and a Jacobian
    each a Hessian) and whether the first Hessian's check widened the derived pattern; with quasi-Newton updates, the
    functions' updates made and skipped."""

    x: np.ndarray
    f: float
    c: np.ndarray
    multipliers: np.ndarray
    converged: bool
    met: bool
    stop: str
    iterations: int
    evaluations: int
    stationarity: float
    history: list
    counters: Counters
    method: str
    solver: Any
    quasi_newton_update: str = ""
    hessian_groups: int = 0
    widened: bool = False
    updates: int = 0
    skipped: int = 0


def _values(value, size: int, what: str) -> np.ndarray:
    out = np.asarray(value, dtype=float).ravel()
    if out.size != size:
        raise ValueError(f"lunopt: {what}: {size} values, not {out.size}")
    return out


def _each(value, size: int, default: float, what: str) -> np.ndarray:
    if value is None:
        return np.full(size, default)
    out = np.asarray(value, dtype=float)
    if out.ndim == 0:
        return np.full(size, float(out))
    return _values(out, size, what)


def _triplets(value, shape: tuple[int, int], what: str, lower: bool = False):
    """A matrix's ( rows, columns, entries ), from a scipy.sparse matrix, a dense array or the triplets."""
    if hasattr(value, "tocoo"):
        if tuple(value.shape) != shape:
            raise ValueError(f"lunopt: {what}: a {shape[0]} x {shape[1]} matrix, not {value.shape}")
        coo = value.tocoo()
        rows, columns, entries = coo.row, coo.col, coo.data
    elif isinstance(value, tuple) and len(value) == 3:
        rows, columns, entries = value
    else:
        a = np.asarray(value, dtype=float)
        if a.shape != shape:
            raise ValueError(f"lunopt: {what}: a {shape[0]} x {shape[1]} matrix, not {a.shape}")
        rows, columns = np.nonzero(a)
        entries = a[rows, columns]
    rows = np.asarray(rows, dtype=np.int64).ravel()
    columns = np.asarray(columns, dtype=np.int64).ravel()
    entries = np.asarray(entries, dtype=float).ravel()
    if lower:
        keep = rows >= columns
        rows, columns, entries = rows[keep], columns[keep], entries[keep]
    return rows, columns, entries


def _structure(value, shape: tuple[int, int], what: str):
    """A pattern's ( rows, columns ): from ( rows, columns ), or a matrix's places (its entries' values not read)."""
    if isinstance(value, tuple) and len(value) == 2:
        rows, columns = (np.asarray(v, dtype=np.int64).ravel() for v in value)
    elif hasattr(value, "tocoo"):
        rows, columns, _ = _triplets(value, shape, what)
    else:
        a = np.asarray(value)
        if a.shape != shape:
            raise ValueError(f"lunopt: {what}: a {shape[0]} x {shape[1]} matrix, not {a.shape}")
        rows, columns = np.nonzero(a)
    rows = np.asarray(rows, dtype=np.int64)
    columns = np.asarray(columns, dtype=np.int64)
    outside = rows.size and (min(rows.min(), columns.min()) < 0 or rows.max() >= shape[0] or columns.max() >= shape[1])
    if rows.size != columns.size or outside:
        raise ValueError(f"lunopt: {what}: places outside the {shape[0]} x {shape[1]} matrix")
    return rows, columns


def _refusing(f):
    """f with `PointRefused` as None, the solvers' refusal."""

    def call(*args):
        try:
            return f(*args)
        except PointRefused:
            return None

    return call


class _Form:
    """The problem in the solver's form: the unknowns z = ( x, the slacks of the constraints whose bounds differ ), the
    constraints c( x ) - s = 0 for those and c( x ) = c_L for the others."""

    def __init__(self, problem: Problem, x0):
        self.problem = problem
        x0 = np.asarray(x0, dtype=float).ravel()
        self.n = n = x0.size
        if problem.constraints is None:
            c0 = np.zeros(0)
        else:
            c0 = np.asarray(problem.constraints(x0), dtype=float).ravel()
        self.m = m = c0.size
        if m and problem.jacobian is None:
            raise ValueError("lunopt: a problem with constraints needs their jacobian")
        lower = _each(problem.lower, n, -np.inf, "lower")
        upper = _each(problem.upper, n, np.inf, "upper")
        scale = _each(problem.scale, n, 1.0, "scale")
        cl = _each(problem.constraint_lower, m, 0.0, "constraint_lower")
        cu = _each(problem.constraint_upper, m, 0.0, "constraint_upper")
        tolerance = _each(problem.tolerance, m, 1e-9, "tolerance")
        if np.any(cl > cu):
            raise ValueError("lunopt: a constraint's lower bound above its upper one")
        if np.any(tolerance <= 0.0):
            raise ValueError("lunopt: the constraints' tolerances must be positive")
        names = list(problem.names) if problem.names is not None else [f"x[{j}]" for j in range(n)]
        cnames = (
            list(problem.constraint_names) if problem.constraint_names is not None else [f"c[{i}]" for i in range(m)]
        )
        if len(names) != n or len(cnames) != m:
            raise ValueError("lunopt: one name an unknown and one a constraint")
        self.slack_rows = np.flatnonzero(cl < cu)
        self.ns = ns = self.slack_rows.size
        self.variables = [
            Variable(name=names[j], scale=float(scale[j]), lower=float(lower[j]), upper=float(upper[j])) for j in range(n)
        ] + [Variable(name=f"slack {cnames[i]}", lower=float(cl[i]), upper=float(cu[i])) for i in self.slack_rows]
        self.constraints = [
            Constraint(name=cnames[i], target=0.0 if cl[i] < cu[i] else float(cl[i]), tolerance=float(tolerance[i]))
            for i in range(m)
        ]
        self.z0 = np.concatenate([x0, np.clip(c0[self.slack_rows], cl[self.slack_rows], cu[self.slack_rows])])
        self.slack_columns = n + np.arange(ns, dtype=np.int64)

    def x(self, z):
        return z[: self.n]

    def objective(self, z):
        x = self.x(z)
        f = float(self.problem.objective(x))
        gradient = _values(self.problem.gradient(x), self.n, "gradient( x )")
        return f, np.concatenate([gradient, np.zeros(self.ns)])

    def objective_value(self, z):
        return float(self.problem.objective(self.x(z)))

    def values(self, z):
        if not self.m:
            return np.zeros(0)
        g = _values(self.problem.constraints(self.x(z)), self.m, "constraints( x )")
        g[self.slack_rows] -= z[self.n :]
        return g

    def derivatives(self, z):
        g = self.values(z)
        if not self.m:
            empty = np.zeros(0, dtype=np.int64)
            return g, empty, empty, np.zeros(0)
        rows, columns, entries = _triplets(self.problem.jacobian(self.x(z)), (self.m, self.n), "jacobian( x )")
        return (
            g,
            np.concatenate([rows, self.slack_rows.astype(np.int64)]),
            np.concatenate([columns, self.slack_columns]),
            np.concatenate([entries, -np.ones(self.ns)]),
        )

    def hessian(self, z, sigma, y):
        return _triplets(self.problem.hessian(self.x(z), sigma, np.asarray(y)), (self.n, self.n), "hessian( x )", True)

    def evaluate(self, z):
        g, rows, columns, entries = self.derivatives(z)
        jacobian = np.zeros((self.m, self.n + self.ns))
        np.add.at(jacobian, (rows, columns), entries)
        return g, jacobian

    def pattern(self) -> dict:
        """The differences' pattern for the binding, in z: {"pattern": ( rows, columns )}, the problem's
        `hessian_pattern`, or {"structure": ( rows, columns, objective )}, its first derivatives' structure at x0 (the
        Jacobian's places on x, the slacks' left out as linear; the objective's unknowns those of its gradient that are
        not zero there and those no constraint holds)."""
        n = self.n
        if self.problem.hessian_pattern is not None:
            return {"pattern": _structure(self.problem.hessian_pattern, (n, n), "hessian_pattern")}
        x0 = self.z0[:n]
        objective = np.flatnonzero(_values(self.problem.gradient(x0), n, "gradient( x )"))
        if self.m:
            rows, columns, _ = _triplets(self.problem.jacobian(x0), (self.m, n), "jacobian( x )")
        else:
            rows = columns = np.zeros(0, dtype=np.int64)
        free = np.setdiff1d(np.arange(n), columns)
        objective = np.union1d(objective, free).astype(np.int64)
        return {"structure": (rows, columns, objective)}

    def functions(self, method):
        """The solver's functions, `PointRefused` as their refusal."""
        if method == "bfgs":
            return _refusing(self.objective), _refusing(self.evaluate)
        hessian = _refusing(self.hessian) if method == "exact" else None
        return _refusing(self.objective), _refusing(self.values), _refusing(self.derivatives), hessian


def _options(**given) -> Options:
    options = Options()
    for key, value in given.items():
        setattr(options, key, value)
    return options


def _reporter(progress):
    if progress is True:
        print(heading())
        return lambda it: print(it, flush=True)
    return progress or None


def minimise(
    problem: Problem,
    x0,
    *,
    method: str = "auto",
    max_iterations: int = 200,
    optimality: float = 1e-6,
    step_tolerance: float = 1e-9,
    objective_scale: float = 0.0,
    scale_large_starts: float = 1e5,
    negligible: float = 0.0,
    warm: bool = False,
    max_halvings: int = 30,
    fallback: bool = True,
    max_seconds: float = math.inf,
    threads: int = 1,
    factor: str = "auto",
    central: bool = True,
    quasi_newton_start: str = "zero",
    quasi_newton_update: str | None = None,
    quasi_newton_memory: int = 6,
    progress: bool | Callable[[Iteration], None] | None = None,
) -> Result:
    """Solves the problem from x0.

    method: "exact" (the sparse SQP on the problem's Hessian), "differences" (the sparse SQP on the Hessian by
        differences of the gradient, a gradient and a Jacobian a group of unknowns: `hessian_pattern`), "quasi-newton"
        (the sparse SQP on a Hessian kept by symmetric rank-one updates of each function's own, from its gradient's
        changes, or by damped BFGS updates of the whole Lagrangian's: `quasi_newton_update`; no evaluation beyond the
        iterations' own, for functions whose evaluations are dear such as propagations), "bfgs" (the dense SQP with a
        damped BFGS matrix, for small problems) or "auto" (exact where the problem has a Hessian, differences where it
        gives the Hessian's pattern alone, else the quasi-Newton Hessian by limited-memory BFGS updates: one gradient an
        iteration).
    max_iterations, optimality (the relative stationarity of the convergence test), step_tolerance (a step this small
        in the unknowns' scales is no step), objective_scale (0: | f | at the start), scale_large_starts (the sparse
        SQP: an unknown of scale 1 whose start is at least this in size takes that size as its scale; inf: never),
        negligible, warm, max_halvings: the solver's options (lunopt::SqpOptions). fallback: where the sparse SQP ends without converging, the
        feasibility fallback (its best feasible point met kept, or one sought from x0; then iterations that keep the
        constraints met: stop "feasible" where they do not converge). max_seconds: the sparse SQP's time limit (its
        iterations end at the first one begun after it; the answer is the best feasible point met where the last
        point does not meet the constraints or is worse, stop "time"; inf: none). threads: the sparse SQP's KKT factor
        and solves on this many threads (0: the machine's; the answer is the same for any number). factor: the KKT
        system's factor, "supernodal" (LUNOPT's), "simplicial" (Eigen's) or "auto" (the former for systems of at least
        20 000 rows, the latter below). central: the differences central (two gradients a group, about
        1e-11 of the entries; False: forward, one a group, about 1e-8). quasi_newton_update: the quasi-Newton's update
        (none: "sr1" for the method "quasi-newton", "lbfgs" where "auto" takes the quasi-Newton Hessian), "sr1" (each function's own curvature by symmetric rank-one updates; the solver corrects the inertia of the
        whole), "bfgs" (the whole Lagrangian's by damped BFGS updates, one dense matrix: positive definite, no inertia
        shift, for problems of up to 1000 unknowns whose Hessian is so indefinite that the shifts make the steps short)
        or "lbfgs" (the same updates from the last `quasi_newton_memory` steps alone, kept in a compact form beside a
        diagonal: no dense matrix, any size; for problems whose gradient is dear and whose Hessian is not given; "bfgs"
        and "lbfgs" started at zero only). quasi_newton_start: the quasi-Newton's first
        Hessian, "zero" or "differences" (every function's by one round of differences at x0, on `hessian_pattern`).
    progress: True prints the sparse SQP's log as it solves; a function is called with each `Iteration`.

    Raises `lunopt.Error` where the solver fails outright, and an exception a problem's function raised (other than
    `PointRefused`) once the solve has ended."""
    if method not in METHODS:
        raise ValueError(f"lunopt: the method is one of {METHODS}")
    if method == "auto":
        if problem.hessian is not None:
            method = "exact"
        else:
            method = "differences" if problem.hessian_pattern is not None else "quasi-newton"
        if method == "quasi-newton" and quasi_newton_update is None:
            quasi_newton_update = "lbfgs"
    if quasi_newton_update is None:
        quasi_newton_update = "sr1"
    if method == "exact" and problem.hessian is None:
        raise ValueError("lunopt: the method exact needs the problem's hessian")
    if quasi_newton_start not in STARTS:
        raise ValueError(f"lunopt: the quasi-Newton's start is one of {STARTS}")
    if quasi_newton_update not in UPDATES:
        raise ValueError(f"lunopt: the quasi-Newton's update is one of {UPDATES}")
    if quasi_newton_update in ("bfgs", "lbfgs") and quasi_newton_start != "zero":
        raise ValueError("lunopt: the quasi-Newton's BFGS update starts at zero only")
    form = _Form(problem, x0)
    options = _options(
        max_iterations=max_iterations,
        optimality=optimality,
        step_tolerance=step_tolerance,
        objective_scale=objective_scale,
        scale_large_starts=scale_large_starts,
        negligible=negligible,
        warm=warm,
        max_halvings=max_halvings,
        fallback=fallback,
        max_seconds=max_seconds,
        threads=threads,
        factor=factor,
    )
    groups, widened, updates, skipped = 0, False, 0, 0
    if method == "bfgs":
        objective, evaluate = form.functions(method)
        raw = _lunopt.minimise_dense(
            form.variables, form.constraints, objective, evaluate, form.z0, options, _reporter(progress)
        )
    else:
        quasi_newton = quasi_newton_start if method == "quasi-newton" else None
        needs_pattern = method == "differences" or quasi_newton == "differences"
        differences = form.pattern() if needs_pattern else {}
        raw, groups, widened, updates, skipped = _lunopt.minimise_sparse(
            form.variables,
            form.constraints,
            *form.functions(method),
            form.z0,
            options,
            _reporter(progress),
            central=central,
            quasi_newton=quasi_newton,
            quasi_newton_update=quasi_newton_update,
            quasi_newton_memory=quasi_newton_memory,
            objective_value=_refusing(form.objective_value),
            **differences,
        )
    x = np.array(raw.z[: form.n])
    c = np.asarray(problem.constraints(x), dtype=float).ravel() if form.m else np.zeros(0)
    return Result(
        x=x,
        f=float(problem.objective(x)),
        c=c,
        multipliers=np.array(raw.multipliers),
        converged=bool(raw.converged),
        met=bool(raw.met),
        stop=raw.stop,
        iterations=int(raw.iterations),
        evaluations=int(raw.evaluations),
        stationarity=float(raw.stationarity),
        history=list(raw.history),
        counters=raw.counters,
        method=method,
        quasi_newton_update=quasi_newton_update if method == "quasi-newton" else "",
        solver=raw,
        hessian_groups=int(groups),
        widened=bool(widened),
        updates=int(updates),
        skipped=int(skipped),
    )


@dataclasses.dataclass
class Sensitivity:
    """An optimum's derivatives with respect to the problem's k parameters q (`sensitivity`), in the problem's terms.

    x (n, k): dx*/dq, the active set the answer's; multipliers (m, k): dy/dq; objective (k): df*/dq; second (k, k):
    d2f*/dq2 where asked (None otherwise).
    held: the names of the unknowns held on a bound and of the constraints held at an end of their range (their slacks,
    "slack <name>"); weak: those of them whose multiplier is about zero, where the derivatives are one-sided.
    x_ahead, x_behind (n, k): the one-sided derivatives along +q_k and -q_k: x( q + t e_k ) ~ x* + t x_ahead[:, k],
    x( q - t e_k ) ~ x* - t x_behind[:, k] (both x where no bound is weak).
    range_ahead, range_behind (k): the steps along +q_k and -q_k to the first change of the active set (inf: none);
    limit_ahead, limit_behind: the name of the unknown (or slack) whose bound or multiplier limits each (None: none).
    residual: the KKT system's relative residual; solver: the binding's result, in the solver's unknowns.
    """

    x: np.ndarray
    multipliers: np.ndarray
    objective: np.ndarray
    second: np.ndarray | None
    held: list
    weak: list
    x_ahead: np.ndarray
    x_behind: np.ndarray
    range_ahead: np.ndarray
    range_behind: np.ndarray
    limit_ahead: list
    limit_behind: list
    residual: float
    solver: Any

    def predict(self, x, dq) -> np.ndarray:
        """The first-order prediction of the optimum at q + dq from x* at q: each parameter's one-sided derivative by
        its sign (exact to first order along one parameter; with weak bounds an estimate along several)."""
        dq = _values(dq, self.objective.size, "dq")
        return np.asarray(x, dtype=float) + self.x_ahead @ np.maximum(dq, 0.0) + self.x_behind @ np.minimum(dq, 0.0)

    def predict_objective(self, f: float, dq) -> float:
        """f* at q + dq from f* at q: to first order, or to second where `second` is known."""
        dq = _values(dq, self.objective.size, "dq")
        out = float(f) + float(self.objective @ dq)
        if self.second is not None:
            out += 0.5 * float(dq @ self.second @ dq)
        return out


def sensitivity(
    problem_at: Callable[[np.ndarray], Problem],
    q,
    result: Result,
    *,
    steps=None,
    second_order: bool = False,
    second_steps=None,
    at_bound: float = 1e-8,
    weak: float = 1e-6,
) -> Sensitivity:
    """An optimum's sensitivity to the problem's parameters q (after Fiacco (1983) and Büskens and Maurer (2001);
    docs/algorithm.md section 8).

    problem_at( q ) makes the problem at q: the same unknowns and constraints at every q; anything of it may depend on q
    (its functions, the constraints' bounds, the unknowns' bounds). result: a converged `minimise` of problem_at( q ),
    by the sparse SQP. The parameters' partials are by central differences of problem_at at q +- h (steps: one a
    parameter, default the cube root of epsilon times max( | q_k |, 1 ): two evaluations of the gradient and the Jacobian
    a parameter); with second_order, d2f*/dq2 too (2 k^2 more evaluations of the functions, steps second_steps, default
    the fourth root of epsilon times max( | q_k |, 1 )). The Hessian at the answer is the problem's, or by central
    differences of the gradient on `hessian_pattern` or the derivatives' structure (never a quasi-Newton's).

    at_bound: an unknown within this of its scale of a bound is on it; weak: a held bound whose multiplier is within
    this of the gradient's size of zero is weakly held (one-sided derivatives)."""
    if result.method == "bfgs":
        raise ValueError("lunopt: the sensitivity of a sparse solve's result")
    q = np.asarray(q, dtype=float).ravel()
    k = q.size
    z = np.array(result.solver.z, dtype=float)
    y = np.array(result.solver.multipliers, dtype=float)

    def form_at(at):
        form = _Form(problem_at(at), result.x)
        if form.n + form.ns != z.size or form.m != y.size:
            raise ValueError("lunopt: the problem's sizes change with its parameters")
        return form

    def evaluate(form, derivatives):
        f, gradient = form.objective(z)
        targets = np.array([c.target for c in form.constraints], dtype=float)
        lower = np.array([v.lower for v in form.variables])
        upper = np.array([v.upper for v in form.variables])
        if not derivatives:
            return f, None, form.values(z) - targets, lower, upper
        g, rows, columns, entries = form.derivatives(z)
        pull = np.zeros(z.size)
        np.add.at(pull, columns, entries * y[rows])
        return f, gradient + pull, g - targets, lower, upper

    h = np.asarray(steps, dtype=float).ravel() if steps is not None else 6.0554544523933395e-6 * np.maximum(abs(q), 1.0)
    hh = (
        np.asarray(second_steps, dtype=float).ravel()
        if second_steps is not None
        else 1.220703125e-4 * np.maximum(abs(q), 1.0)
    )
    if h.size != k or hh.size != k or np.any(h <= 0.0) or np.any(hh <= 0.0):
        raise ValueError("lunopt: one positive step a parameter")
    gradient = np.zeros((z.size, k))
    constraints = np.zeros((y.size, k))
    objective = np.zeros(k)
    lower = np.zeros((z.size, k))
    upper = np.zeros((z.size, k))
    for c in range(k):
        up, down = q.copy(), q.copy()
        up[c] += h[c]
        down[c] -= h[c]
        span = up[c] - down[c]
        fa, ga, ca, la, ua = evaluate(form_at(up), True)
        fb, gb, cb, lb, ub = evaluate(form_at(down), True)
        gradient[:, c] = (ga - gb) / span
        constraints[:, c] = (ca - cb) / span
        objective[c] = (fa - fb) / span
        with np.errstate(invalid="ignore"):
            moves = np.isfinite(la) & np.isfinite(lb)
            lower[moves, c] = (la[moves] - lb[moves]) / span
            moves = np.isfinite(ua) & np.isfinite(ub)
            upper[moves, c] = (ua[moves] - ub[moves]) / span
    second = np.zeros((0, 0))
    if second_order:

        def lagrangian(at):
            f, _, cc, _, _ = evaluate(form_at(at), False)
            return f + float(y @ cc)

        centre = lagrangian(q)
        second = np.zeros((k, k))
        for i in range(k):
            up, down = q.copy(), q.copy()
            up[i] += hh[i]
            down[i] -= hh[i]
            span = up[i] - down[i]
            second[i, i] = (lagrangian(up) - 2.0 * centre + lagrangian(down)) / (0.25 * span * span)
            for j in range(i):
                total = 0.0
                for si in (1.0, -1.0):
                    for sj in (1.0, -1.0):
                        at = q.copy()
                        at[i] += si * hh[i]
                        at[j] += sj * hh[j]
                        total += si * sj * lagrangian(at)
                second[i, j] = second[j, i] = total / (4.0 * hh[i] * hh[j])
    base = form_at(q)
    partials = _lunopt.ParameterPartials(
        gradient=gradient,
        constraints=constraints,
        objective=objective,
        second=second,
        lower=lower if np.any(lower) else np.zeros((0, 0)),
        upper=upper if np.any(upper) else np.zeros((0, 0)),
    )
    exact = base.problem.hessian is not None
    pattern = {} if exact else base.pattern()
    objective_f, values, derivatives, hessian = base.functions("exact" if exact else "differences")
    raw = _lunopt.sensitivity(
        base.variables,
        base.constraints,
        objective_f,
        values,
        derivatives,
        hessian,
        result.solver,
        partials,
        at_bound=at_bound,
        weak=weak,
        **pattern,
    )
    n = base.n
    names = [v.name for v in base.variables]

    def named(indices):
        return [names[i] for i in indices]

    def limits(side):
        return [names[i] if i >= 0 else None for i in side.limit]

    return Sensitivity(
        x=np.array(raw.z)[:n],
        multipliers=np.array(raw.multipliers),
        objective=np.array(raw.objective),
        second=np.array(raw.second) if second_order else None,
        held=named(raw.held),
        weak=named(raw.weak),
        x_ahead=np.array(raw.ahead.z)[:n],
        x_behind=np.array(raw.behind.z)[:n],
        range_ahead=np.array(raw.ahead.range),
        range_behind=np.array(raw.behind.range),
        limit_ahead=limits(raw.ahead),
        limit_behind=limits(raw.behind),
        residual=float(raw.residual),
        solver=raw,
    )


def diagnose(problem: Problem, result: Result, count: int = 10) -> Diagnosis:
    """Why a solve ended where it did, at its result's point: the violated constraints, the prices, the bounds held, the
    unsettled unknowns, the dependent constraints and the unknowns nothing depends on (str() of it reads as a report)."""
    form = _Form(problem, result.x)
    _, values, derivatives, hessian = form.functions("exact" if problem.hessian is not None else "differences")
    objective = _refusing(form.objective)
    return _lunopt.diagnose(
        form.variables, form.constraints, objective, values, derivatives, hessian, result.solver, count
    )


from .algorithm import sqp  # noqa: E402 (needs minimise)
