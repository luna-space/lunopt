#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""T1c, the optimal control problems of T1 (docs/benchmarks.md): their score, their feasible answers and iterations.

The 45 model predictive control QPs (one process-control source) count as one problem, weighted by the share of them
solved, beside the 43 others: a score of 44. Beside it, the answers that meet the constraints (the verdict's violation
at most its threshold for solved), optimal or not: on a trajectory a feasible answer is the one that can be flown.

    python3 bench/control.py bench/results/t1-lunopt-A.jsonl bench/results/t1-lunopt-B.jsonl bench/results/t1-ipopt-ipopt-3.13.3.jsonl
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verdict  # noqa: E402

# Trajectories: a rocket's climb (Goddard), a particle's steering by thrust, a spacecraft's landing, a vehicle by the
# least control, a robot arm in the least time, two paths with state and control constraints.
TRAJECTORY = ["ROCKET", "STEERING", "HVYCRASH", "UBH5", "ROBOTARM", "CORKSCRW", "ZIGZAG"]
# Discrete-time and discretised optimal control: academic (DTOC, Hager, Murtagh–Saunders, the damped spring), tides
# (Reading), a beam, a train, drug displacement, hydropower and water (Zambezi, Dnieper, a reservoir).
OPTIMAL_CONTROL = [
    "DTOC1L", "DTOC1NA", "DTOC1NB", "DTOC1NC", "DTOC1ND", "DTOC2", "DTOC3", "DTOC4",
    "HAGER1", "HAGER2", "HAGER3", "HAGER4", "OPTCDEG2", "OPTCDEG3", "OPTCNTRL", "OPTCTRL3", "OPTCTRL6",
    "READING1", "READING3", "READING6", "READING7", "READING8", "SREADIN3", "SSNLBEAM", "TRAINF", "TRAINH",
    "DRUGDISE", "ZAMB2", "ZAMB2-8", "ZAMB2-9", "ZAMB2-10", "ZAMB2-11", "DNIEPER", "HYDROELL", "HYDROELM", "HYDROELS",
]
CONTROL = TRAJECTORY + OPTIMAL_CONTROL
MPC = ([f"MPC{k}" for k in range(1, 17)] + [f"CMPC{k}" for k in range(1, 17)] + [f"LEUVEN{k}" for k in range(1, 8)]
       + [f"CLEUVEN{k}" for k in range(2, 8)])
T1C = CONTROL + MPC


def solved(r):
    return r is not None and r.get("verdict") == "solved"


def feasible(r):
    m = verdict.measures(r) if r is not None else None
    return m is not None and m[0] <= verdict.SOLVED


def score(records):
    """(the 43 solved, the MPC QPs solved, the score of 44) of one record file's problems."""
    control = sum(solved(records.get(n)) for n in CONTROL)
    mpc = sum(solved(records.get(n)) for n in MPC)
    return control, mpc, control + mpc / len(MPC)


def load(path):
    with open(path) as f:
        return {r["problem"]: r for r in map(json.loads, f)}


def main():
    files = sys.argv[1:]
    if not files:
        sys.exit(__doc__)
    runs = [load(p) for p in files]
    common = [n for n in CONTROL if all(solved(r.get(n)) for r in runs)]
    print(f"{'records':48s} {'control':>8s} {'MPC':>7s} {'score':>8s} {'iterations':>11s} {'feasible':>14s}")
    for path, r in zip(files, runs):
        control, mpc, total = score(r)
        iterations = sum(r[n].get("iterations", 0) for n in common)
        met = sum(feasible(r.get(n)) for n in CONTROL)
        met_mpc = sum(feasible(r.get(n)) for n in MPC)
        print(f"{path.split('/')[-1]:48s} {control:4d}/{len(CONTROL)} {mpc:3d}/{len(MPC)} {total:5.1f}/{len(CONTROL) + 1} "
              f"{iterations:11d} {met:4d}/{len(CONTROL)} {met_mpc:3d}/{len(MPC)}")
    print(f"iterations: the {len(common)} of the {len(CONTROL)} solved in every file")
    for n in CONTROL:
        line = [r.get(n) for r in runs]
        if not all(solved(x) for x in line):
            print(f"  {n:10s} " + " ".join(
                f"{(x or {}).get('verdict', '-')[:6]:6s} {(x or {}).get('stop', '-')[:10]:10s} {(x or {}).get('iterations', 0):5d}"
                for x in line))


if __name__ == "__main__":
    main()
