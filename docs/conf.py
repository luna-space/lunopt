# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The documentation site (Read the Docs; locally `bash tools/check.sh site`): Sphinx on the repository's own Markdown
(MyST), the Furo theme. The pages are the files as GitHub shows them; two things are done in the build alone:

- a line `<!-- include: PATH -->` is replaced by that file (the README on the front page, the CHANGELOG);
- a link to a file of the repository that is no page of the site (an example, the licence, a header) goes to that file
  on GitHub, and a link to a page is made relative to the page that holds it (an included file's links were written
  from its own directory).

The Python API page imports the package from python/ with its compiled module and numpy stubbed (autodoc's mocks): the
docstrings and signatures are the source's own, whatever is installed."""

import os
import pathlib
import re
import sys

DOCS = pathlib.Path(__file__).resolve().parent
ROOT = DOCS.parent
GITHUB = "https://github.com/luna-space/lunopt"

sys.path.insert(0, str(ROOT / "python"))


def _version() -> str:
    text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    return re.search(r"VERSION\s+(\d+\.\d+\.\d+)", text).group(1)


project = "LUNOPT"
author = "Luna Space Ltd."
copyright = "2026, Luna Space Ltd."  # noqa: A001 (Sphinx's name)
release = _version()
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
]
source_suffix = {".md": "markdown"}
root_doc = "index"
# docs/internal is private material linked into a working clone (never in git): never part of a build.
exclude_patterns = ["_build", "internal", "**/internal"]

myst_heading_anchors = 3
highlight_language = "none"

autodoc_mock_imports = ["numpy", "lunopt._lunopt"]
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
default_role = "literal"  # `x` in a docstring is code

html_theme = "furo"
html_title = f"LUNOPT {release}"
html_theme_options = {
    "source_repository": f"{GITHUB}/",
    "source_branch": "main",
    "source_directory": "docs/",
}

_PAGES = {"README.md": "index.md", "CHANGELOG.md": "changelog.md"}
_LINK = re.compile(r"(\]\()([^)\s]+)(\))")
_INCLUDE = re.compile(r"^<!-- include: (\S+) -->$", re.MULTILINE)
_FENCE = re.compile(r"^\s*(```|~~~)")


def _target(target: str, written_from: pathlib.Path, page_dir: pathlib.Path) -> str:
    """A link's target written from the directory `written_from`, for the page in `page_dir`."""
    if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
        return target
    path, hash_, anchor = target.partition("#")
    resolved = (written_from / path).resolve()
    if not resolved.exists():
        return target  # not a file: code that looks like a link, or a link the build will report
    relative = resolved.relative_to(ROOT)
    if relative.as_posix() in _PAGES:  # a file at the root whose page includes it
        resolved = DOCS / _PAGES[relative.as_posix()]
        relative = resolved.relative_to(ROOT)
    page = relative.parts[0] == "docs" and resolved.suffix == ".md" and "internal" not in relative.parts
    if page:
        return os.path.relpath(resolved, page_dir) + hash_ + anchor
    kind = "tree" if resolved.is_dir() else "blob"
    return f"{GITHUB}/{kind}/main/{relative.as_posix()}" + hash_ + anchor


def _links(text: str, written_from: pathlib.Path, page_dir: pathlib.Path) -> str:
    """The text's Markdown links rewritten (_target), outside fenced code."""
    out, fenced = [], False
    for line in text.splitlines(keepends=True):
        if _FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            line = _LINK.sub(lambda m: m.group(1) + _target(m.group(2), written_from, page_dir) + m.group(3), line)
        out.append(line)
    return "".join(out)


def _source_read(app, docname: str, source: list) -> None:
    page = DOCS / docname
    page_dir = page.parent

    def include(m):
        path = (page_dir / m.group(1)).resolve()
        return _links(path.read_text(encoding="utf-8"), path.parent, page_dir)

    # The page's own links first: an included file's were rewritten from its own directory.
    source[0] = _INCLUDE.sub(include, _links(source[0], page_dir, page_dir))


def _escaped(text: str) -> str:
    """Plain text as reStructuredText: `code` spans kept (the default role, literal), the rest's markup characters
    escaped (| x | for norms, * for products, a word's trailing _)."""
    parts = re.split(r"(`[^`]+`)", text)
    for i in range(0, len(parts), 2):
        part = parts[i].replace("\\", "\\\\").replace("*", r"\*").replace("|", r"\|")
        parts[i] = re.sub(r"_(?=\W|$)", r"\_", part)
    return "".join(parts)


def _docstring(app, what, name, obj, options, lines: list) -> None:
    """A docstring written as plain text for help() (indented entries without blank lines, | x | for norms), as
    reStructuredText: its first paragraph as it is; after it, in each group of lines between blank lines, an entry (a
    line with its indented continuation) a bullet of one reflowed line where the group has entries, else one paragraph."""
    if "" not in lines:
        return
    end = lines.index("")
    groups, group = [], []
    for line in lines[end + 1 :] + [""]:
        if line.strip():
            group.append(line)
        elif group:
            groups.append(group)
            group = []
    out = []
    for group in groups:
        entries = []
        for line in group:
            if line.startswith(" ") and entries:
                entries[-1].append(line.strip())
            else:
                entries.append([line.strip()])
        if any(len(entry) > 1 for entry in entries):
            out += [f"- {_escaped(' '.join(entry))}" for entry in entries] + [""]
        else:
            out += [_escaped(" ".join(line.strip() for line in group)), ""]
    lines[end:] = [""] + out


def setup(app):
    app.connect("source-read", _source_read)
    app.connect("autodoc-process-docstring", _docstring)
