# Third-party software

LUNOPT's binary packages contain the third-party software below, compiled in and
unmodified. Each is under its own licence; nothing in LUNOPT's licence limits your rights
under them. Their texts are in [licenses/](licenses/), and each binary package carries them.

| Software | Version | Licence | Text | Source code |
|---|---|---|---|---|
| Eigen | 5.0.1 | MPL-2.0 (the files below aside) | `licenses/Eigen-MPL-2.0.txt` | https://gitlab.com/libeigen/eigen/-/releases/5.0.1 |
| Eigen's `Core/arch/Default/BFloat16.h` (in every build: Eigen's core includes it) | 5.0.1's | Apache-2.0 (the TensorFlow Authors) | `licenses/Eigen-Apache-2.0.txt` | as Eigen |
| Eigen's `Core/util/MKL_support.h` (in every build; MKL itself is not used) | 5.0.1's | BSD-3-Clause (Intel Corporation) | `licenses/Eigen-BSD-3-Clause-Intel.txt` | as Eigen |
| Eigen's COLAMD ordering (`OrderingMethods/Eigen_Colamd.h`; in the sensitivity, `lunopt/sensitivity.hpp`, 0.13.0 on) | 5.0.1's | MPL-2.0 in Eigen, modified from the colamd/symamd library, whose notice (University of Florida) must stay accessible to the end user | `licenses/COLAMD-notice.txt` | as Eigen; the original at https://www.suitesparse.com |
| Eigen's sparse LU (`SparseLU/`; in the sensitivity, 0.13.0 on) | 5.0.1's | MPL-2.0 in Eigen, modified from SuperLU (Xerox, UC Berkeley, LBNL), whose notice must be retained | `licenses/SuperLU-notice.txt` | as Eigen |
| Eigen's AMD ordering and simplicial LDLᵀ (`OrderingMethods/Amd.h`, `SparseCholesky/`; the KKT factor) | 5.0.1's | MPL-2.0 (Timothy A. Davis's CSparse and LDL, licensed for Eigen under MPL-2.0) | `licenses/Eigen-MPL-2.0.txt` | as Eigen |
| nanobind (the Python module `lunopt._lunopt`) | 3.1.0 | BSD-3-Clause | `licenses/nanobind-BSD-3-Clause.txt` | https://github.com/wjakob/nanobind/releases/tag/v3.1.0 |
| robin-map (within nanobind) | nanobind 3.1.0's | MIT | `licenses/robin-map-MIT.txt` | https://github.com/Tessil/robin-map |
| GCC's runtime libraries libstdc++ and libgcc (linked statically into the Python module) | the building GCC's (manylinux_2_28's for the Linux wheels) | GPL-3.0 with the GCC Runtime Library Exception 3.1 | `licenses/GCC-Runtime-Library-Exception-3.1.txt` | https://gcc.gnu.org/ |

The Python package (`lunopt`, 0.9.0 on) contains the module built from LUNOPT's sources with nanobind; the GCC
Runtime Library Exception lets a program compiled with GCC carry its runtime under the program's own licence. pygmo,
numpy and scipy are not in the package: the package uses whatever the user has installed. The library itself is
header-only: a program that includes its headers compiles the Eigen files above into itself, and carries their notices.
Its dual numbers (`lunopt/dual.hpp`) are [lunad](https://github.com/luna-space/lunad)'s, Luna Space's own under the same
licence (MPL-2.0), which its `ad.hpp` needs; the Python package does not contain it.

A dependency added to a binary package is added here in the same change, with its licence's text in `licenses/`.
Found 2026-11-27: 0.13.0's sensitivity brought in COLAMD and the sparse LU without their notices here; added since
(no binary package of 0.13.0 had been given out).
