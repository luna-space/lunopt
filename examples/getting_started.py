# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The guide's first program in Python (docs/guide/getting-started.md): a problem of Python functions, solved with its
log printed, and its answer read. Run by the tests."""

import sys

import numpy as np

import lunopt

# [problem]
# The point of the unit circle nearest to ( 1, 2 ), in the half plane x0 >= 0:
#   min ( x0 - 1 )^2 + ( x1 - 2 )^2   subject to   x0^2 + x1^2 - 1 = 0,   x0 >= 0.
problem = lunopt.Problem(
    objective=lambda x: (x[0] - 1.0) ** 2 + (x[1] - 2.0) ** 2,
    gradient=lambda x: np.array([2.0 * (x[0] - 1.0), 2.0 * (x[1] - 2.0)]),
    constraints=lambda x: np.array([x[0] ** 2 + x[1] ** 2 - 1.0]),
    jacobian=lambda x: np.array([[2.0 * x[0], 2.0 * x[1]]]),
    # The Hessian of sigma f + y^T c (its lower triangle is read).
    hessian=lambda x, sigma, y: np.diag([2.0 * sigma + 2.0 * y[0]] * 2),
    lower=[0.0, -np.inf],
    tolerance=1e-10,
    names=["x0", "x1"],
    constraint_names=["circle"],
)
# [problem]

# [solve]
r = lunopt.minimise(problem, [0.5, 0.5], progress=True)
print(f"{r.stop} in {r.iterations} iterations: x = {r.x}, f = {r.f:.6f}, the multiplier {r.multipliers[0]:.6f}")
# [solve]

# The answer: ( 1, 2 ) / sqrt( 5 ), the multiplier sqrt( 5 ) - 1.
root = np.sqrt(5.0)
right = r.converged and np.allclose(r.x, [1.0 / root, 2.0 / root], atol=1e-8)
right = right and abs(r.multipliers[0] - (root - 1)) < 1e-6
sys.exit(0 if right else 1)
