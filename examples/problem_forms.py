# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The guide's problem forms in Python (docs/guide/problems.md): Hock and Schittkowski's problem 71 with an inequality,
bounds and names; its matrices as scipy.sparse, a dense array and triplets; a point the functions refuse. Run by the
tests."""

import sys

import numpy as np
import scipy.sparse

import lunopt


# [problem]
# Hock and Schittkowski's problem 71:
#   min x0 x3 ( x0 + x1 + x2 ) + x2
#   subject to x0 x1 x2 x3 >= 25,  x0^2 + x1^2 + x2^2 + x3^2 = 40,  1 <= x0, x1, x2, x3 <= 5.
def objective(x):
    return x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]


def gradient(x):
    a = x[0] + x[1] + x[2]
    return np.array([x[3] * (a + x[0]), x[0] * x[3], x[0] * x[3] + 1.0, x[0] * a])


def constraints(x):
    return np.array([x[0] * x[1] * x[2] * x[3], x @ x])


def jacobian(x):
    p = np.prod(x)
    return scipy.sparse.csr_matrix(np.vstack([p / x, 2.0 * x]))  # any scipy.sparse matrix, or a dense array


def hessian(x, sigma, y):
    # The lower triangle of sigma grad^2 f + y0 grad^2 c0 + y1 grad^2 c1, as triplets ( rows, columns, entries ).
    rows, columns, entries = [], [], []
    for i in range(4):
        rows.append(i)
        columns.append(i)
        entries.append(2.0 * y[1] + (2.0 * sigma * x[3] if i == 0 else 0.0))
        for j in range(i):
            others = [x[k] for k in range(4) if k not in (i, j)]
            rows.append(i)
            columns.append(j)
            entries.append(y[0] * others[0] * others[1])
    f = {(1, 0): x[3], (2, 0): x[3], (3, 0): 2.0 * x[0] + x[1] + x[2], (3, 1): x[0], (3, 2): x[0]}
    for (i, j), value in f.items():  # repeated places are summed
        rows.append(i)
        columns.append(j)
        entries.append(sigma * value)
    return rows, columns, entries


problem = lunopt.Problem(
    objective=objective,
    gradient=gradient,
    constraints=constraints,
    jacobian=jacobian,
    hessian=hessian,
    lower=[1.0] * 4,
    upper=[5.0] * 4,
    constraint_lower=[25.0, 40.0],  # c0 >= 25: an inequality (its upper bound infinite)
    constraint_upper=[np.inf, 40.0],  # c1 = 40: an equation (equal bounds)
    tolerance=1e-10,
    names=["x0", "x1", "x2", "x3"],
    constraint_names=["product", "sphere"],
)
r = lunopt.minimise(problem, [1.0, 5.0, 5.0, 1.0])
print(f"{r.stop} in {r.iterations} iterations: f = {r.f:.7f} at {np.round(r.x, 7)}, multipliers {r.multipliers}")
# [problem]
right = r.converged and abs(r.f - 17.0140173) < 1e-6

# [refused]
# A function raises lunopt.PointRefused where it cannot evaluate a point (a propagation that fails, a root not found,
# an overflow): the solver takes a shorter step. min exp( x ) - 2 x from x = -6, where the curvature is tiny and the
# steps long: the function refuses x > 2 (as if exp overflowed there), and the step that reaches beyond is shortened.
refusals = []


def exponential(x):
    if x[0] > 2.0:
        refusals.append(x[0])
        raise lunopt.PointRefused
    return np.exp(x[0]) - 2.0 * x[0]


steep = lunopt.Problem(
    objective=exponential,
    gradient=lambda x: np.array([np.exp(x[0]) - 2.0]),
    hessian=lambda x, sigma, y: np.array([[sigma * np.exp(x[0])]]),
)
r = lunopt.minimise(steep, [-6.0])
print(f"{r.stop}: x = {r.x[0]:.9f} (ln 2 = {np.log(2.0):.9f}); refused: {np.round(refusals, 3)}")
# [refused]
right = right and r.converged and abs(r.x[0] - np.log(2.0)) < 1e-7 and len(refusals) > 0
sys.exit(0 if right else 1)
