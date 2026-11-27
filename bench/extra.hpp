// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// Another solver for the benchmarks' driver, from outside this repository: a build that sets the CMake variable
// LUNOPT_BENCH_EXTRA_CMAKE to a CMake file of its own, which defines LUNOPT_BENCH_EXTRA on the target lunopt_cutest as
// the path of a header (in quotes) that defines
//
//   std::optional< std::expected< bench::ExtraAnswer, std::string > > bench::extra::run(
//       const std::string& solver, bench::Cutest& problem, const bench::ExtraSettings& settings,
//       std::atomic< int >& iterations );
//
// none for a solver it does not know. The solver works on the problem as CUTEst states it (cutest.hpp), counts its
// iterations into `iterations` as it goes (the watchdog's record at the time limit reads them), and answers with x and
// CUTEst's multipliers y; the driver measures the answer as it measures IPOPT's. The driver's --options
// NAME=VALUE,... reach it as the settings' options.
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

namespace bench
{

struct ExtraSettings
{
    int max_iterations{ 3000 };
    double tolerance{ 1e-8 };
    double max_seconds{ 300.0 };
    bool log{ false };
    std::vector< std::pair< std::string, std::string > > options{}; // --options, by name, as given
};

// The answer: why it stopped, its iterations, the record's further fields, and the point with its multipliers.
struct ExtraAnswer
{
    std::string stop;
    int iterations{ 0 };
    std::vector< std::pair< std::string, int > > integers{};
    std::vector< std::pair< std::string, double > > reals{};
    Eigen::VectorXd x{};
    Eigen::VectorXd y{};
};

} // namespace bench
