# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The guide's diagnosis and sensitivity in Python (docs/guide/diagnosis.md, docs/guide/sensitivity.md): why an
infeasible problem's solve ended where it did, and an optimum's derivatives with respect to the problem's parameters
against a solve at moved parameters. Run by the tests."""

import sys

import numpy as np

import lunopt

# [diagnose]
# The circle x0^2 + x1^2 = 9 does not meet the box 0 <= x0 <= 1, 0 <= x1 <= 2.
box = lunopt.Problem(
    objective=lambda x: float(x @ x),
    gradient=lambda x: 2.0 * x,
    constraints=lambda x: np.array([x @ x - 9.0]),
    jacobian=lambda x: 2.0 * x.reshape(1, 2),
    hessian=lambda x, sigma, y: (2.0 * sigma + 2.0 * y[0]) * np.eye(2),
    lower=[0.0, 0.0],
    upper=[1.0, 2.0],
    tolerance=1e-8,
    names=["x0", "x1"],
    constraint_names=["circle"],
)
r = lunopt.minimise(box, [0.2, 0.3])
print(f"stop: {r.stop}, met: {r.met}, at {r.x}")
print(lunopt.diagnose(box, r))
# [diagnose]
right = r.stop == "infeasible" and not r.met


# [sensitivity]
# The point of the circle of radius sqrt( q2 ) nearest to ( q0, q1 ): f* = ( |( q0, q1 )| - sqrt( q2 ) )^2.
def nearest(q):
    return lunopt.Problem(
        objective=lambda x: float((x[0] - q[0]) ** 2 + (x[1] - q[1]) ** 2),
        gradient=lambda x: 2.0 * (x - q[:2]),
        constraints=lambda x: np.array([x @ x]),
        jacobian=lambda x: 2.0 * x.reshape(1, 2),
        hessian=lambda x, sigma, y: (2.0 * sigma + 2.0 * y[0]) * np.eye(2),
        constraint_lower=[q[2]],
        constraint_upper=[q[2]],
        tolerance=1e-12,
    )


q = np.array([1.0, 2.0, 1.0])
solved = lunopt.minimise(nearest(q), [0.5, 0.5])
s = lunopt.sensitivity(nearest, q, solved, second_order=True)
print(f"df*/dq = {s.objective}, dx*/dq =\n{s.x}")
dq = np.array([0.01, -0.02, 0.03])
moved = lunopt.minimise(nearest(q + dq), solved.x)
print(f"at q + dq: x predicted {s.predict(solved.x, dq)}, solved {moved.x}")
print(f"f* predicted {s.predict_objective(solved.f, dq):.8f}, solved {moved.f:.8f}")
# [sensitivity]
right = (
    right
    and abs(s.objective[2] - (1.0 - np.sqrt(5.0))) < 1e-6
    and np.abs(s.predict(solved.x, dq) - moved.x).max() < 1e-3
    and abs(s.predict_objective(solved.f, dq) - moved.f) < 1e-4
)
sys.exit(0 if right else 1)
