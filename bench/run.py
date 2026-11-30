#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The benchmarks' runner (docs/benchmarks.md): decodes a set's SIF problems, builds each one's library (its decoded
Fortran with CUTEst's double library), runs the driver on each with each solver, one problem a core, and writes one JSON
line a problem and solver to bench/results/.

    LUNOPT_CUTEST_ROOT=~/opt/cutest python3 bench/run.py t0 --solvers lunopt ipopt
    LUNOPT_CUTEST_ROOT=~/opt/cutest python3 bench/run.py HS71 HS72 --solvers lunopt --out /tmp/x.jsonl

LUNOPT_CUTEST_ROOT is where CUTEst and SIFDecode are installed (bin/sifdecoder, lib/libcutest_double.a), the SIF
collection in its src/sif or in LUNOPT_SIF_DIR; gfortran builds the problems.
"""
import argparse
import concurrent.futures
import datetime
import json
import os
import pathlib
import re
import subprocess
import sys

from control import T1C
from verdict import reason, verdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
CUTEST = pathlib.Path(os.environ.get("LUNOPT_CUTEST_ROOT", ""))
SIF = pathlib.Path(os.environ.get("LUNOPT_SIF_DIR", CUTEST / "src" / "sif"))
DRIVER = pathlib.Path(os.environ.get("LUNOPT_BENCH_DRIVER", ROOT / "build" / "bench" / "bench" / "lunopt_cutest"))
PROBLEMS = ROOT / "build" / "bench" / "problems"
RESULTS = ROOT / "bench" / "results"
CORES = os.cpu_count() or 1


PARAMETER = re.compile(r"^([ *])([IR]E)(\s+)(\S+)(\s+)(\S+)(\s+\$-PARAMETER.*)$")


def split(name):
    """A problem's SIF name and its parameters: 'LUKVLE1@N=1000' is ('LUKVLE1', {'N': '1000'})."""
    base, _, given = name.partition("@")
    return base, dict(item.split("=", 1) for item in given.split(",")) if given else {}


def with_parameters(text, parameters):
    """A SIF file's text with the given parameters' lines switched on at those values and their others off (what
    sifdecoder's -param does, which refuses some files' option lists)."""
    out = []
    for line in text.splitlines():
        m = PARAMETER.match(line)
        if m and m.group(4) in parameters:
            on = m.group(6) == parameters[m.group(4)]
            line = (" " if on else "*") + line[1:]
        out.append(line)
    return "\n".join(out) + "\n"


def classification(name):
    """The SIF file's classification, e.g. 'OOR2-AN-4-2', or None."""
    with open(SIF / f"{split(name)[0]}.SIF", errors="replace") as f:
        for line in f:
            m = re.match(r"\*\s+classification\s+(\S+)", line, re.IGNORECASE)
            if m:
                return m.group(1).upper()
    return None


def problem_set(name):
    """The problems of a set: t0 (HS1 to HS119), t1 (CUTEst's constrained, smooth, second derivatives), t1c (T1's
    optimal control problems, bench/control.py), t2 (large and sparse problems at about 10^3 and 10^4 unknowns,
    bench/t2.json), or names (NAME, or NAME@PARAMETER=VALUE,... for a size other than the SIF file's default)."""
    if name == "t0":
        return [f"HS{k}" for k in range(1, 120) if (SIF / f"HS{k}.SIF").exists()]
    if name == "t1":
        out = []
        for path in sorted(SIF.glob("*.SIF")):
            c = classification(path.stem)
            if c and len(c) >= 4 and c[1] in "BLQO" and c[2] == "R" and c[3] == "2":
                out.append(path.stem)
        return out
    if name == "t1c":
        return list(T1C)
    if name == "t2":
        with open(pathlib.Path(__file__).resolve().parent / "t2.json") as f:
            return [entry["name"] for entry in json.load(f)]
    return [name]


def build(name):
    """Decodes and compiles one problem into PROBLEMS/name; the directory, or an error."""
    d = PROBLEMS / name
    library = d / "libproblem.so"
    base, parameters = split(name)
    sif = SIF / f"{base}.SIF"
    if library.exists() and library.stat().st_mtime >= sif.stat().st_mtime:
        return d, None
    d.mkdir(parents=True, exist_ok=True)
    source = sif
    if parameters:
        source = d / f"{base}.SIF"
        source.write_text(with_parameters(sif.read_text(errors="replace"), parameters))
    r = subprocess.run([str(CUTEST / "bin" / "sifdecoder"), str(source)], cwd=d, capture_output=True, text=True)
    if r.returncode != 0 or not (d / "OUTSDIF.d").exists():
        return d, f"decode: {(r.stdout + r.stderr).strip()[-200:]}"
    sources = [f for f in ("ELFUN.f", "GROUP.f", "RANGE.f", "EXTER.f") if (d / f).exists()]
    (d / "sizes.json").unlink(missing_ok=True)
    # Written under another name and renamed, so that a run stopped mid-link leaves no library behind.
    r = subprocess.run(
        ["gfortran", "-O2", "-fPIC", "-shared", "-o", "libproblem.so.partial", *sources, "-Wl,--whole-archive",
         str(CUTEST / "lib" / "libcutest_double.a"), "-Wl,--no-whole-archive"],
        cwd=d, capture_output=True, text=True)
    if r.returncode != 0:
        return d, f"compile: {r.stderr.strip()[-200:]}"
    os.replace(d / "libproblem.so.partial", library)
    return d, None


def sizes(d):
    """n + m of a built problem and its equations' excess over its free unknowns, from the driver's sizes-only record;
    None where it cannot be read."""
    path = d / "sizes.json"
    if not path.exists():
        subprocess.run([str(DRIVER), "--problem", str(d), "--solver", "none", "--record", str(path)], cwd=d,
                       capture_output=True, timeout=600)
    try:
        with open(path) as f:
            r = json.loads(f.read())
        return r["n"] + r["m"], r["equations"] - (r["n"] - r["fixed"])
    except (OSError, ValueError, KeyError):
        return None


def run(name, d, solver, args):
    """One run of the driver; its record."""
    record_path = d / f"{solver}.json"
    record_path.unlink(missing_ok=True)
    # One thread a run: conda's IPOPT reaches OpenBLAS (its threaded build) through MUMPS, which otherwise starts a
    # thread a core in every run (33 threads, 25 runs at once: a load of 250 on 32 cores).
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [str(DRIVER), "--problem", str(d), "--solver", solver, "--record", str(record_path),
               "--max-iterations", str(args.max_iterations), "--max-seconds", str(args.max_seconds),
               "--tolerance", str(args.tolerance)]
    if solver == "lunopt":
        command += ["--hessian", args.hessian, "--central", "no" if args.forward else "yes"]
        if args.factor != "auto" or args.threads != 1:  # the defaults (older drivers take neither)
            command += ["--factor", args.factor, "--threads", str(args.threads)]
    if solver not in ("lunopt", "ipopt") and args.options:
        command += ["--options", args.options]
    try:
        r = subprocess.run(command, cwd=d, env=env, capture_output=True, text=True, timeout=args.max_seconds + 120)
        code = r.returncode
    except subprocess.TimeoutExpired:
        code = None
    if record_path.exists():
        with open(record_path) as f:
            record = json.loads(f.read())
        if "stop" not in record:
            record["stop"] = f"crash: exit {code}"
    else:
        record = {"problem": name, "solver": solver,
                  "stop": "killed" if code is None else f"crash: exit {code}"}
    record["problem"] = name if "@" in name else record.get("problem") or name
    return record


def ipopt_release(records):
    """IPOPT's name and version from its records' library (libipopt.so.3.13.3: ipopt-3.13.3), else 'ipopt'."""
    for r in records:
        m = re.search(r"\.so\.(\d+(?:\.\d+)*)$", str(r.get("version", "")))
        if m:
            return f"ipopt-{m.group(1)}"
    return "ipopt"


def commit():
    """LUNOPT's commit, with '-dirty' where the working tree differs from it."""
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "include"], cwd=ROOT, capture_output=True, text=True)
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("problems", nargs="+", help="t0, t1, t1c, or problem names")
    parser.add_argument("--solvers", nargs="+", default=["lunopt", "ipopt"],
                        help="lunopt, ipopt, or another solver the driver was built with (bench/extra.hpp)")
    parser.add_argument("--max-iterations", type=int, default=3000)
    parser.add_argument("--max-seconds", type=float, default=300.0)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--max-size", type=int, default=10_000, help="n + m at most (larger: skipped)")
    parser.add_argument("--cores", type=int, default=CORES)
    parser.add_argument("--hessian", default="exact",
                        choices=["exact", "differences", "derived", "updates", "updates-differences", "updates-bfgs",
                                 "updates-lbfgs"],
                        help="LUNOPT's Hessian: CUTEst's, or by differences on CUTEst's pattern or the derived one, or "
                             "by quasi-Newton updates from zero or from differences on the derived pattern, or by "
                             "the damped BFGS update of the Lagrangian's (positive semi-definite)")
    parser.add_argument("--forward", action="store_true", help="the differences forward (one gradient a group)")
    parser.add_argument("--factor", choices=["auto", "supernodal", "simplicial"], default="auto",
                        help="LUNOPT's KKT factor: its own supernodal one, Eigen's SimplicialLDLT, or by size (auto)")
    parser.add_argument("--threads", type=int, default=1, help="LUNOPT's threads a run (its factor's and solves')")
    parser.add_argument("--options", help="another solver's settings by name, NAME=VALUE,... (its defaults otherwise)")
    parser.add_argument("--release", help="another solver's name and version in the results' file name (default: its "
                                          "name)")
    parser.add_argument("--label", help="the results' file name (default: set, solver, commit)")
    parser.add_argument("--out", type=pathlib.Path, help="one file for every record (default: one per solver)")
    args = parser.parse_args()
    if not (CUTEST / "bin" / "sifdecoder").exists():
        sys.exit("LUNOPT_CUTEST_ROOT: where CUTEst and SIFDecode are installed (bin/sifdecoder)")
    if not DRIVER.exists():
        sys.exit(f"{DRIVER} missing: cmake --preset bench && cmake --build --preset bench")
    names = [n for p in args.problems for n in problem_set(p)]
    set_name = args.problems[0] if len(args.problems) == 1 and args.problems[0] in ("t0", "t1", "t1c", "t2") else "list"
    cores = min(args.cores, CORES)
    print(f"{len(names)} problems, {cores} cores", flush=True)
    with concurrent.futures.ThreadPoolExecutor(cores) as pool:
        built = dict(zip(names, pool.map(build, names)))
    failed_builds = {n: e for n, (_, e) in built.items() if e}
    for n, e in failed_builds.items():
        print(f"  {n}: {e}")
    with concurrent.futures.ThreadPoolExecutor(cores) as pool:
        size = dict(zip(names, pool.map(lambda n: None if n in failed_builds else sizes(built[n][0]), names)))
    large = [n for n in names if size[n] is not None and size[n][0] > args.max_size]
    # More equations than free unknowns (the least-squares problems' "NE" forms): in general no point meets them, and
    # IPOPT refuses them (Not_Enough_Degrees_Of_Freedom).
    over = [n for n in names if size[n] is not None and size[n][1] > 0]
    names = [n for n in names if n not in large and n not in over]
    print(f"{len(large)} larger than n + m = {args.max_size} and {len(over)} with more equations than unknowns left "
          f"out, {len(names)} to run", flush=True)
    version = commit()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    RESULTS.mkdir(parents=True, exist_ok=True)
    for solver in args.solvers:
        jobs = [(n, built[n][0]) for n in names if n not in failed_builds]
        with concurrent.futures.ThreadPoolExecutor(cores) as pool:
            records = list(pool.map(lambda j: run(j[0], j[1], solver, args), jobs))
        records += [{"problem": n, "solver": solver, "stop": f"build: {e}"} for n, e in failed_builds.items()]
        kept = []
        for r in records:
            r["set"] = set_name
            r["commit"] = version if solver == "lunopt" else solver
            r["date"] = stamp
            r["verdict"] = verdict(r)
            kept.append(r)
        kept.sort(key=lambda r: r["problem"])
        hessian = f"-{args.hessian}" if solver == "lunopt" and args.hessian != "exact" else ""
        hessian += "-forward" if solver == "lunopt" and args.hessian != "exact" and args.forward else ""
        release = version if solver == "lunopt" else ipopt_release(kept) if solver == "ipopt" else args.release or solver
        label = args.label or f"{set_name}-{solver}{hessian}-{release}"
        path = args.out or RESULTS / f"{label}.jsonl"
        with open(path, "a" if args.out else "w") as f:
            for r in kept:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        counts = {}
        for r in kept:
            counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
        print(f"{solver}: {counts} -> {path}")
        for r in kept:
            if r["verdict"] != "solved":
                print(f"  {r['problem']:10} {r['verdict']:10} {reason(r)}")


if __name__ == "__main__":
    main()
