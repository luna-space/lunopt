# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The guide's optimal control problem in Python (docs/guide/optimal-control.md): the minimum-time double integrator by
trapezoids in numpy, its sparse Jacobian and Hessian as triplets, solved with its Hessian and without, then again warm
after a change of its target. Run by the tests."""

import sys

import numpy as np

import lunopt

# [transcription]
# x' = v, v' = u, |u| <= 1, from rest at 0 to rest at `target` in the least time T. On n intervals of s = t / T the
# unknowns are ( x_k, v_k, u_k ) at the n + 1 nodes, interleaved, then T; the constraints the ends and the trapezoids'
# defects  x_k+1 - x_k - h T ( v_k + v_k+1 ) / 2  and  v_k+1 - v_k - h T ( u_k + u_k+1 ) / 2.
n = 100
h = 1.0 / n
size = 3 * (n + 1) + 1
k = np.arange(n)
X, V, U, T = 3 * k, 3 * k + 1, 3 * k + 2, size - 1  # node k's unknowns (and node k + 1's: + 3)


def split(z):
    return z[0:-1:3], z[1:-1:3], z[2:-1:3], z[-1]


def constraints(z):
    x, v, u, t = split(z)
    ends = [x[0], v[0], x[-1], v[-1]]
    dx = x[1:] - x[:-1] - h * t * (v[:-1] + v[1:]) / 2
    dv = v[1:] - v[:-1] - h * t * (u[:-1] + u[1:]) / 2
    return np.concatenate([ends, dx, dv])


def jacobian(z):
    x, v, u, t = split(z)
    dx, dv = 4 + k, 4 + n + k
    rows = np.concatenate([[0, 1, 2, 3], np.repeat(dx, 5), np.repeat(dv, 5)])
    columns = np.concatenate(
        [[0, 1, 3 * n, 3 * n + 1], np.ravel(np.column_stack([X + 3, X, V, V + 3, np.full(n, T)])),
         np.ravel(np.column_stack([V + 3, V, U, U + 3, np.full(n, T)]))]
    )
    entries = np.concatenate(
        [[1.0, 1.0, 1.0, 1.0],
         np.ravel(np.column_stack([np.ones(n), -np.ones(n), np.full(n, -h * t / 2), np.full(n, -h * t / 2),
                                   -h * (v[:-1] + v[1:]) / 2])),
         np.ravel(np.column_stack([np.ones(n), -np.ones(n), np.full(n, -h * t / 2), np.full(n, -h * t / 2),
                                   -h * (u[:-1] + u[1:]) / 2]))]
    )
    return rows, columns, entries


def hessian(z, sigma, y):
    # Each defect is bilinear in T and its rates: -h / 2 times its multiplier at ( T, rate ), the lower triangle.
    wx, wv = -h / 2 * y[4 : 4 + n], -h / 2 * y[4 + n :]
    rows = np.full(4 * n, T)
    columns = np.concatenate([V, V + 3, U, U + 3])
    return rows, columns, np.concatenate([wx, wx, wv, wv])


def double_integrator(target, with_hessian=True):
    gradient = np.zeros(size)
    gradient[T] = 1.0
    lower, upper = np.full(size, -np.inf), np.full(size, np.inf)
    lower[2:-1:3], upper[2:-1:3] = -1.0, 1.0  # |u| <= 1
    lower[T], upper[T] = 0.1, 10.0
    bounds = np.zeros(4 + 2 * n)
    bounds[2] = target  # x_n = target; the other ends and the defects 0
    return lunopt.Problem(
        objective=lambda z: z[T],
        gradient=lambda z: gradient,
        constraints=constraints,
        jacobian=jacobian,
        hessian=hessian if with_hessian else None,
        lower=lower,
        upper=upper,
        constraint_lower=bounds,
        constraint_upper=bounds,
        tolerance=1e-10,
    )
# [transcription]


# [solve]
s = np.linspace(0.0, 1.0, n + 1)
start = np.zeros(size)
start[0:-1:3], start[1:-1:3], start[2:-1:3], start[T] = s, 1.0 / 3.0, 0.1 * np.sin(1.0 + 3.0 * s), 3.0
cold = lunopt.minimise(double_integrator(1.0), start)
print(f"to 1: T = {cold.f:.6f} in {cold.iterations} iterations (bang-bang: T = 2)")
auto = lunopt.minimise(double_integrator(1.0, with_hessian=False), start, max_iterations=1000)
print(f"to 1 without the Hessian ({auto.method}, {auto.quasi_newton_update}): T = {auto.f:.6f}, {auto.iterations} iterations")
warm = lunopt.minimise(double_integrator(1.21), cold.x, warm=True)
print(f"to 1.21 from the last answer, warm: T = {warm.f:.6f} in {warm.iterations} iterations (T = 2.2)")
# [solve]
right = all(r.converged for r in (cold, auto, warm)) and abs(cold.f - 2.0) < 0.01 and abs(auto.f - cold.f) < 1e-6
sys.exit(0 if right and abs(warm.f - 2.2) < 0.01 else 1)
