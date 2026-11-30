# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The guide's quoted code against the examples it quotes (docs/guide): a block that follows the line
`<!-- example: examples/<file>#<region> -->` must equal the region of that file between its two marker lines
`// [<region>]` (C++) or `# [<region>]` (Python), dedented. The examples are programs the tests build and run, so the
guide's code is code that runs.

    python3 tools/check_docs.py            # the check (the gate's)
    python3 tools/check_docs.py --update   # each quoted block rewritten from its region
"""

import pathlib
import re
import sys
import textwrap

ROOT = pathlib.Path(__file__).resolve().parent.parent
MARKER = re.compile(r"^<!-- example: (?P<path>[^#\s]+)#(?P<region>[\w-]+) -->$")


def region(path: pathlib.Path, name: str) -> str:
    lines = path.read_text().splitlines()
    marks = [i for i, line in enumerate(lines) if line.strip() in (f"// [{name}]", f"# [{name}]")]
    if len(marks) != 2:
        raise ValueError(f"{path.relative_to(ROOT)}: the region [{name}] needs two marker lines, not {len(marks)}")
    return textwrap.dedent("\n".join(lines[marks[0] + 1 : marks[1]])).strip("\n")


def check(page: pathlib.Path, update: bool) -> list[str]:
    lines = page.read_text().splitlines()
    problems = []
    out = []
    i = 0
    while i < len(lines):
        out.append(lines[i])
        match = MARKER.match(lines[i].strip())
        i += 1
        if not match:
            continue
        where = f"{page.relative_to(ROOT)}:{i}"
        if i >= len(lines) or not lines[i].startswith("```"):
            problems.append(f"{where}: the marker is not followed by a fenced block")
            continue
        fence = lines[i]
        end = next((j for j in range(i + 1, len(lines)) if lines[j].startswith("```")), None)
        if end is None:
            problems.append(f"{where}: the fenced block is not closed")
            break
        quoted = "\n".join(lines[i + 1 : end]).strip("\n")
        try:
            expected = region(ROOT / match["path"], match["region"])
        except (OSError, ValueError) as e:
            problems.append(f"{where}: {e}")
            out.extend(lines[i : end + 1])
            i = end + 1
            continue
        if quoted != expected:
            problems.append(f"{where}: differs from {match['path']}#{match['region']}")
        out.extend([fence, *(expected.splitlines() if update else lines[i + 1 : end]), "```"])
        i = end + 1
    if update:
        page.write_text("\n".join(out) + "\n")
    return problems


def main() -> int:
    update = "--update" in sys.argv[1:]
    pages = sorted((ROOT / "docs" / "guide").glob("*.md"))
    problems = [p for page in pages for p in check(page, update)]
    if update:
        problems = [p for page in pages for p in check(page, False)]
    for p in problems:
        print(p)
    print(f"{len(pages)} pages, {'every quoted block its example' if not problems else f'{len(problems)} problems'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
