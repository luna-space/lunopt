# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The guide's Hessians in Python (docs/guide/hessians.md): a hanging chain solved by each method, its gradient's and
Jacobian's evaluations counted. Run by the tests."""

import sys

import numpy as np

import lunopt

# [chain]
# A chain of 20 links, each 0.075 long, hung from ( 0, 0 ) and ( 1, 0 ): its 19 inner nodes' ( x, y ) the unknowns
# (interleaved), its links' squared lengths the constraints, the nodes' height the objective.
links = 20
link = 1.5 / links
calls = {"gradient": 0, "jacobian": 0}


def nodes(z):
    return np.concatenate([[0.0], z[0::2], [1.0]]), np.concatenate([[0.0], z[1::2], [0.0]])


def objective(z):
    return float(np.sum(z[1::2]))


def gradient(z):
    calls["gradient"] += 1
    g = np.zeros(z.size)
    g[1::2] = 1.0
    return g


def constraints(z):
    x, y = nodes(z)
    return np.diff(x) ** 2 + np.diff(y) ** 2 - link**2


def jacobian(z):
    # Link i joins nodes i and i + 1; node k's unknowns are 2 ( k - 1 ) and 2 ( k - 1 ) + 1 (the ends have none).
    calls["jacobian"] += 1
    x, y = nodes(z)
    rows, columns, entries = [], [], []
    for i in range(links):
        for k, sign in ((i, -1.0), (i + 1, 1.0)):
            if 0 < k < links:
                rows += [i, i]
                columns += [2 * (k - 1), 2 * (k - 1) + 1]
                entries += [sign * 2.0 * (x[i + 1] - x[i]), sign * 2.0 * (y[i + 1] - y[i])]
    return rows, columns, entries


def hessian(z, sigma, y):
    # Each link's squared length: 2 on its nodes' diagonals, -2 between them; the objective is linear.
    rows, columns, entries = [], [], []
    for i in range(links):
        for k in (i, i + 1):
            if 0 < k < links:
                rows += [2 * (k - 1), 2 * (k - 1) + 1]
                columns += [2 * (k - 1), 2 * (k - 1) + 1]
                entries += [2.0 * y[i]] * 2
        if 0 < i and i + 1 < links:
            rows += [2 * i, 2 * i + 1]
            columns += [2 * (i - 1), 2 * (i - 1) + 1]
            entries += [-2.0 * y[i]] * 2
    return rows, columns, entries


def chain(with_hessian):
    return lunopt.Problem(
        objective=objective,
        gradient=gradient,
        constraints=constraints,
        jacobian=jacobian,
        hessian=hessian if with_hessian else None,
        tolerance=1e-12,
    )
# [chain]


s = np.arange(1, links) / links
start = np.ravel(np.column_stack([s, -0.3 * np.sin(np.pi * s)]))
# [methods]
ways = {
    "exact": (chain(True), {}),
    "auto": (chain(False), {}),  # no Hessian: the limited-memory BFGS
    "differences": (chain(False), {"method": "differences"}),
    "rank-one": (chain(False), {"method": "quasi-newton"}),
}
results = {}
for name, (problem, options) in ways.items():
    calls.update(gradient=0, jacobian=0)
    r = results[name] = lunopt.minimise(problem, start, **options)
    print(
        f"{name:12} {r.method:13} {r.quasi_newton_update:6} {r.iterations:3} iterations, "
        f"{calls['gradient']:3} gradients, {calls['jacobian']:3} Jacobians, height {r.f:.9f}"
    )
# [methods]
right = all(r.converged and abs(r.f - results["exact"].f) < 1e-8 for r in results.values())
sys.exit(0 if right else 1)
