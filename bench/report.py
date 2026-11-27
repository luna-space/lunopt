#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The benchmarks' report (docs/benchmarks.md): records of two or more runs of the same set (bench/results/*.jsonl, one
solver and version each) compared on the problems they share. Dolan and Moré's performance profiles (2002) of
iterations, evaluations of the values, of the Hessian and the solver's own time (its seconds less the problem's) as SVG
files; the verdicts; the unsolved runs by reason; the problems one run solves and another does not; the problems two
runs solve at different objectives (different local optima, not failures).

    python3 bench/report.py bench/results/t0-lunopt-X.jsonl bench/results/t0-ipopt-ipopt-3.13.3.jsonl \
        --out bench/reports/t0-baseline
"""
import argparse
import collections
import json
import re
import math
import pathlib

from verdict import reason, verdict

# The dataviz reference palette's first three categorical slots (validated all-pairs, light and dark), text and
# surface tokens; the third slot is under 3:1 on the light surface, so every line is labelled at its end and the
# figures are in a table beside the chart.
LIGHT = {"surface": "#fcfcfb", "primary": "#0b0b0b", "secondary": "#52514e", "grid": "#e6e5e1",
         "series": ["#2a78d6", "#eb6834", "#1baf7a"]}
DARK = {"surface": "#1a1a19", "primary": "#f0efec", "secondary": "#c3c2b7", "grid": "#34342f",
        "series": ["#3987e5", "#d95926", "#199e70"]}

METRICS = [
    ("iterations", "Iterations", lambda r: max(r.get("iterations") or 0, 1)),
    ("evaluations", "Points evaluated (f and c)", lambda r: max((r.get("calls") or {}).get("c", 0), 1)),
    ("hessians", "Hessian evaluations", lambda r: max((r.get("calls") or {}).get("h", 0), 1)),
    # At least 0.1 s: IPOPT spends about 50 ms on starting each solve, which is all of a small problem's time.
    ("time", "Solver time (s, the problem's taken out, at least 0.1 s)",
     lambda r: max((r.get("seconds") or 0.0) - (r.get("seconds_problem") or 0.0), 0.1)),
]
TAUS = [1, 2, 4, 8, 16, 64]
DIFFERENT = 1e-6


def load(path):
    records = {}
    for line in open(path):
        r = json.loads(line)
        # CUTEst's records are judged here from their measures; a record of another harness keeps its own verdict.
        if "measures" in r or "stationarity" in r or "verdict" not in r:
            r["verdict"] = verdict(r)
        records[r["problem"]] = r
    first = next(iter(records.values()))
    version = str(first.get("version", ""))
    so = re.search(r"\.so\.(\d+(?:\.\d+)*)$", version)
    label = (f"LUNOPT {version} ({first.get('commit')})" if first["solver"] == "lunopt"
             else f"IPOPT {so.group(1)}" if first["solver"] == "ipopt" and so
             else f"{first['solver']} {version}".strip())
    return label, records


def profile(runs, names, metric):
    """For each run, the sorted log2 ratios to the best run on each problem (inf where unsolved)."""
    out = []
    for _, records in runs:
        ratios = []
        for n in names:
            solved = [metric(rs[n]) for _, rs in runs if rs[n]["verdict"] == "solved"]
            r = records[n]
            if r["verdict"] != "solved" or not solved:
                ratios.append(math.inf)
            else:
                ratios.append(math.log2(metric(r) / min(solved)))
        out.append(sorted(ratios))
    return out


def svg(title, labels, ratios, count):
    """A performance profile: the share of problems each run solves within 2^x of the best run's cost."""
    w, h = 660, 380
    left, right, top, bottom = 56, 170, 48, 46
    finite = [x for rs in ratios for x in rs if math.isfinite(x)]
    x_max = max(1.0, math.ceil(max(finite, default=1.0)))
    x_max = min(x_max, 12.0)

    def px(x):
        return left + (w - left - right) * min(x, x_max) / x_max

    def py(y):
        return top + (h - top - bottom) * (1.0 - y)

    css = []
    for name, theme in (("light", LIGHT), ("dark", DARK)):
        rules = [f".bg{{fill:{theme['surface']}}}", f".t1{{fill:{theme['primary']}}}",
                 f".t2{{fill:{theme['secondary']}}}", f".grid{{stroke:{theme['grid']}}}",
                 f".axis{{stroke:{theme['secondary']}}}"]
        rules += [f".s{k}{{stroke:{c}}} .d{k}{{fill:{c}}}" for k, c in enumerate(theme["series"])]
        block = "".join(rules)
        css.append(block if name == "light" else f"@media (prefers-color-scheme: dark){{{block}}}")
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
             f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="12">',
             f"<style>{''.join(css)} text{{font-variant-numeric:tabular-nums}}</style>",
             f'<rect class="bg" width="{w}" height="{h}"/>',
             f'<text class="t1" x="{left}" y="20" font-size="14" font-weight="600">{title}</text>',
             f'<text class="t2" x="{left}" y="36">share of {count} problems solved within a factor of the best '
             f'run\'s cost</text>']
    for k in range(0, 11):
        y = k / 10
        parts.append(f'<line class="grid" x1="{left}" x2="{w - right}" y1="{py(y):.1f}" y2="{py(y):.1f}"/>')
        if k % 2 == 0:
            parts.append(f'<text class="t2" x="{left - 8}" y="{py(y) + 4:.1f}" text-anchor="end">{y:.1f}</text>')
    step = 1 if x_max <= 8 else 2
    for x in range(0, int(x_max) + 1, step):
        parts.append(f'<text class="t2" x="{px(x):.1f}" y="{h - bottom + 18}" text-anchor="middle">{2 ** x}</text>')
    parts.append(f'<text class="t2" x="{(left + w - right) / 2:.0f}" y="{h - 8}" text-anchor="middle">'
                 f'within this factor of the best (log scale)</text>')
    parts.append(f'<line class="axis" x1="{left}" x2="{w - right}" y1="{py(0):.1f}" y2="{py(0):.1f}"/>')
    ends = []
    for k, (label, rs) in enumerate(zip(labels, ratios)):
        points = [(0.0, 0.0)]
        share = 0.0
        for i, x in enumerate(rs):
            if not math.isfinite(x):
                break
            points.append((x, share))
            share = (i + 1) / len(rs)
            points.append((x, share))
        points.append((x_max, share))
        d = " ".join(f"{'M' if i == 0 else 'L'}{px(x):.1f},{py(y):.1f}" for i, (x, y) in enumerate(points))
        parts.append(f'<path class="s{k}" d="{d}" fill="none" stroke-width="2" stroke-linejoin="round">'
                     f'<title>{label}: {share:.0%} solved</title></path>')
        ends.append([py(share), k, label, share])
    # The labels at the lines' ends, pushed apart where they would overlap.
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 30)
    for y, k, label, share in ends:
        name, _, detail = label.partition(" (")
        detail = f"{detail.rstrip(')')}, " if detail else ""
        parts.append(f'<circle class="d{k}" cx="{w - right + 8}" cy="{y - 4:.1f}" r="4"/>')
        parts.append(f'<text class="t1" x="{w - right + 16}" y="{y:.1f}">{name}</text>')
        parts.append(f'<text class="t2" x="{w - right + 16}" y="{y + 14:.1f}">{detail}{share:.0%} solved</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    runs = [load(f) for f in args.files]
    labels = [label for label, _ in runs]
    names = sorted(set.intersection(*(set(rs) for _, rs in runs)))
    args.out.mkdir(parents=True, exist_ok=True)
    md = [f"# Benchmark report: {', '.join(labels)}", "",
          f"{len(names)} problems in common; records: {', '.join(f'`{f.name}`' for f in args.files)}. Made by "
          "`bench/report.py`; the verdicts by `bench/verdict.py` (docs/benchmarks.md).", "",
          "## Verdicts", "", "| Run | Solved | Acceptable | Failed |", "|---|---|---|---|"]
    for label, rs in runs:
        c = collections.Counter(rs[n]["verdict"] for n in names)
        md.append(f"| {label} | {c['solved']} | {c['acceptable']} | {c['failed']} |")
    md += ["", "## Performance profiles", "",
           "The share of the problems a run solves within a factor of the best run's cost on each (Dolan and Moré "
           "2002): at 1, how often it is the best; to the right, how often it solves at all.", ""]
    for key, title, metric in METRICS:
        ratios = profile(runs, names, metric)
        (args.out / f"profile-{key}.svg").write_text(svg(title, labels, ratios, len(names)))
        md += [f"### {title}", "", f"![{title}](profile-{key}.svg)", "",
               "| Run | " + " | ".join(f"within {t}×" for t in TAUS) + " |",
               "|---|" + "---|" * len(TAUS)]
        for label, rs in zip(labels, ratios):
            shares = [sum(1 for x in rs if x <= math.log2(t) + 1e-12) / len(rs) for t in TAUS]
            md.append(f"| {label} | " + " | ".join(f"{s:.0%}" for s in shares) + " |")
        md.append("")
    md += ["## Unsolved, by reason", ""]
    for label, rs in runs:
        groups = collections.defaultdict(list)
        for n in names:
            if rs[n]["verdict"] != "solved":
                groups[(rs[n]["verdict"], reason(rs[n]))].append(n)
        md += [f"### {label}", "", "| Verdict | Stopped | Count | Problems |", "|---|---|---|---|"]
        for (v, why), ps in sorted(groups.items(), key=lambda g: (-len(g[1]), g[0])):
            shown = ", ".join(ps[:12]) + (f", and {len(ps) - 12} more" if len(ps) > 12 else "")
            md.append(f"| {v} | {why} | {len(ps)} | {shown} |")
        md.append("")
    md += ["## Solved by one run only", ""]
    for label, rs in runs:
        others = [o for o in runs if o[0] != label]
        only = [n for n in names
                if rs[n]["verdict"] == "solved" and all(o[1][n]["verdict"] != "solved" for o in others)]
        md.append(f"- {label}: {len(only)}" + (f" ({', '.join(only)})" if only else ""))
    md += ["", "## Different local optima", "",
           f"Both runs solved, objectives more than {DIFFERENT:g} apart relative to max(1, |f|): the lower first.", ""]
    rows = []
    for i, (la, ra) in enumerate(runs):
        for lb, rb in runs[i + 1:]:
            for n in names:
                a, b = ra[n], rb[n]
                if a["verdict"] == b["verdict"] == "solved":
                    fa, fb = a["f"], b["f"]
                    if abs(fa - fb) > DIFFERENT * max(1.0, abs(fa), abs(fb)):
                        low = la if fa < fb else lb
                        rows.append(f"| {n} | {la}: {fa:.10g} | {lb}: {fb:.10g} | {low} |")
    md += ["| Problem | Objective | Objective | Lower |", "|---|---|---|---|", *rows] if rows else ["None."]
    (args.out / "README.md").write_text("\n".join(md) + "\n")
    print(f"{args.out / 'README.md'}")


if __name__ == "__main__":
    main()
