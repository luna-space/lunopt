# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The verdict on one record (docs/benchmarks.md): made from the measures the driver writes at a solver's answer, the same
for every solver, so that the thresholds can change without a run."""

SOLVED = 1e-6
ACCEPTABLE = 1e-4


def measures(record):
    """Violation, relative stationarity and complementarity, or None where the run left no point."""
    if record.get("violation") is None or record.get("stationarity") is None:
        return None
    violation = max(record["violation"], record.get("bound_violation") or 0.0)
    # The stationarity and the complementarity (both in the multipliers' units, the objective's) relative to the
    # objective's gradient where that is larger than 1: an objective of 5e6 (HS84) has no absolute 1e-6 in double
    # precision, and IPOPT's own test is on the objective scaled to a gradient of 100.
    size = max(1.0, record.get("gradient") or 0.0)
    return violation, record["stationarity"] / size, (record.get("complementarity") or 0.0) / size


def verdict(record):
    """'solved', 'acceptable' or 'failed'."""
    m = measures(record)
    if m is None:
        return "failed"
    if all(v <= SOLVED for v in m):
        return "solved"
    if all(v <= ACCEPTABLE for v in m):
        return "acceptable"
    return "failed"


def reason(record):
    """Why an unsolved run stopped, in a few words: the solver's own stop, a crash, the limits."""
    stop = record.get("stop", "none")
    if stop.startswith("error: "):
        return "error: " + stop[len("error: "):].split(":")[0][:60]
    return stop
