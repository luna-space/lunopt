# Contributing to LUNOPT

Thank you for your interest. Bug reports, problems that LUNOPT fails on or solves slowly, questions and ideas are all
welcome, as issues.

## Issues

- Report a bug, or a problem LUNOPT fails on or solves slowly: the problem (or a short program that sets it up), the
  options, LUNOPT's version and what you expected. A problem it fails on is often worth as much as a patch.
- LUNOPT is tuned for optimal control and multiple shooting problems of up to about 10^4 unknowns; ideas are weighed by
  what they would do on such problems.
- Security issues never go into a public issue: see [SECURITY.md](SECURITY.md).

## Pull requests

For now LUNOPT takes no pull requests from outside Luna Space, and they are closed unmerged. If you would like to
contribute code, say so in an issue or write to info@lunaspace.eu first. A contribution then needs Luna Space's
contributor licence agreement, accepted once: the [Individual Contributor Licence Agreement](cla/individual.md) on your
own behalf, or the [Entity Contributor Licence Agreement](cla/entity.md) from your organisation if you contribute as
part of your work for it. You keep the copyright in your contributions; the agreement gives Luna Space a licence to use
them, including on terms other than the Mozilla Public License 2.0, and in return every public release that contains
them stays available under the MPL-2.0 or another open-source licence.

## Building and testing

LUNOPT is a header-only C++23 library on Eigen 5 and lunad (its dual numbers), with a Python module (nanobind) and a
pygmo algorithm. The compilers
are GCC 16 (`g++-16` on the path, or a build of it in `LUNOPT_GCC_ROOT`) and Clang 22. The Python tests use Python 3.12
in `.venv-python`, with pygmo and nanobind 3.1.0 installed.

```bash
bash tools/check.sh        # the full gate: GCC, Clang, the sanitizers, clang-format, the licence
                           # notices and clang-tidy
bash tools/check.sh gate   # one build and its tests alone
cmake --preset gate && cmake --build --preset gate && ctest --preset gate
```

## Writing a change

- **Tests.** Every change comes with its tests: C++ in `tests/` (Catch2), Python in `python/tests/` (unittest). The
  tests are compiled without floating-point contraction, so their figures are the same on every machine.
- **Style.** `.clang-format` and `.clang-tidy` decide: Allman braces, spaces inside brackets, types in `CamelCase`,
  functions and variables in `snake_case`. Errors are returned as `std::expected< T, lunopt::Error >`, never thrown.
- **Licence notice.** Each new source file starts with the MPL-2.0 notice of the existing files; the gate checks it.
- **Dependencies and other people's code.** The library depends on Eigen and lunad alone. A new dependency, or code taken from
  another project, is discussed in an issue first: it must be under a licence compatible with the MPL-2.0, it is
  identified as third-party work when you submit it (section 5 of the agreement), and it goes into
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Text.** British spelling in anything a user reads ("optimiser", "licence"); LF line endings.
- **Pull requests.** One change each, with a description of what changed and why, and for a change to the algorithm,
  its measured effect on the problems it is meant for.

## Conduct

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md). Report a breach to info@lunaspace.eu.
