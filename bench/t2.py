#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""T2's problems and sizes (docs/benchmarks.md): large and sparse problems like LUNOPT's own (collocations and
discretisations of optimal control), each at two of its SIF file's sizes, the one nearest 10^3 unknowns and the largest
up to about 10^4 (LUNOPT's scale), written to bench/t2.json for run.py's set t2.

    LUNOPT_CUTEST_ROOT=~/opt/cutest python3 bench/t2.py --cores 19

A size is one of the options the SIF file lists ($-PARAMETER lines): where it lists several integer parameters with as
many options each (DTOC1L's N, NX and NY; MINSURFO's NX and NY), the k-th of each together; else the one with the most
options, the others at their defaults. Each option is decoded and built to read its unknowns.
"""
import argparse
import concurrent.futures
import json
import math
import pathlib
import sys

import run

# COPS 3.0 (Dolan, Moré and Munson 2004) as CUTEst has them (TORSION1 for torsion, MINSURFO for minsurf; BEARING,
# TRIANGLE and TETRA are not in the SIF collection); Lukšan and Vlček's sparse test problems (1999); discretised optimal
# control.
COPS = ["ELEC", "CHAIN", "CATMIX", "CHANNEL", "GASOIL", "GLIDER", "METHANOL", "PINENE", "MARINE", "ROBOTARM", "ROCKET",
        "STEERING", "TORSION1", "CAMSHAPE", "POLYGON", "MINSURFO"]
LUKSAN_VLCEK = [f"LUKVL{kind}{k}" for kind in "EI" for k in range(1, 19)]
CONTROL = ["DTOC1L", "DTOC1NA", "DTOC1NB", "DTOC1NC", "DTOC1ND", "DTOC2", "DTOC3", "DTOC4", "DTOC5", "DTOC6",
           "OPTCDEG2", "OPTCDEG3", "OPTCTRL3", "OPTCTRL6", "CLNLBEAM", "CORKSCRW"]
FAMILIES = {"COPS": COPS, "Lukšan–Vlček": LUKSAN_VLCEK, "optimal control": CONTROL}
LARGEST = 12_000  # unknowns: "about 10^4"


def options(name):
    """The sizes a SIF file offers: a list of {parameter: value} (empty: its default alone)."""
    values = {}
    for line in (run.SIF / f"{name}.SIF").read_text(errors="replace").splitlines():
        m = run.PARAMETER.match(line)
        if m and m.group(2) == "IE":
            values.setdefault(m.group(4), []).append(m.group(6))
    varying = {k: v for k, v in values.items() if len(set(v)) > 1}
    if not varying:
        return []
    lengths = {len(v) for v in varying.values()}
    if len(varying) > 1 and len(lengths) == 1:
        count = lengths.pop()
        return [{k: v[i] for k, v in varying.items()} for i in range(count)]
    key = max(varying, key=lambda k: len(varying[k]))
    return [{key: value} for value in dict.fromkeys(varying[key])]


def name_of(problem, parameters):
    return problem + ("@" + ",".join(f"{k}={v}" for k, v in parameters.items()) if parameters else "")


def unknowns(name):
    """n and m of a built problem, or None."""
    d, error = run.build(name)
    if error or run.sizes(d) is None:
        return None
    with open(d / "sizes.json") as f:
        r = json.load(f)
    return r["n"], r["m"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cores", type=int, default=run.CORES)
    args = parser.parse_args()
    if not (run.CUTEST / "bin" / "sifdecoder").exists():
        sys.exit("LUNOPT_CUTEST_ROOT: where CUTEst and SIFDecode are installed (bin/sifdecoder)")
    candidates = []
    for family, problems in FAMILIES.items():
        for problem in problems:
            if not (run.SIF / f"{problem}.SIF").exists():
                print(f"  {problem}: not in the SIF collection")
                continue
            for parameters in options(problem) or [{}]:
                candidates.append((family, problem, name_of(problem, parameters)))
    print(f"{len(candidates)} sizes to decode", flush=True)
    with concurrent.futures.ThreadPoolExecutor(args.cores) as pool:
        sized = list(pool.map(lambda c: unknowns(c[2]), candidates))
    by_problem = {}
    for (family, problem, name), size in zip(candidates, sized):
        if size is not None and size[0] <= LARGEST:
            by_problem.setdefault((family, problem), []).append((name, *size))
    chosen = []
    for (family, problem), sizes in by_problem.items():
        small = [s for s in sizes if 300 <= s[1] <= 3000]
        large = [s for s in sizes if s[1] > 3000]
        picks = []
        if small:
            picks.append(min(small, key=lambda s: abs(math.log10(s[1]) - 3)))
        if large:
            picks.append(max(large, key=lambda s: s[1]))
        for name, n, m in picks:
            chosen.append({"name": name, "problem": problem, "family": family, "n": n, "m": m})
    chosen.sort(key=lambda e: (list(FAMILIES).index(e["family"]), e["problem"], e["n"]))
    out = pathlib.Path(__file__).resolve().parent / "t2.json"
    out.write_text(json.dumps(chosen, indent=1) + "\n")
    print(f"{len(chosen)} problems and sizes -> {out}")
    for e in chosen:
        print(f"  {e['name']:28} n {e['n']:6} m {e['m']:6}")


if __name__ == "__main__":
    main()
