// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The problem interface in its dense form (docs/algorithm.md (24); with an objective, the dense SQP's (1)): named
// unknowns with scales and bounds, named constraints with targets and tolerances, and an evaluation giving the
// constraint functions g( z ) with their dense Jacobian. `by_ad` (ad.hpp) makes the evaluation from one function
// generic over the scalar type, so that the Jacobian is exact: the function is called once with dual numbers of as many
// columns as there are unknowns. The sparse form: sparse.hpp.
#include <cstddef>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "lunopt/error.hpp"

namespace lunopt
{

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
// An unknown: its name, the size of a typical change (the derivative checker's steps and the solver's measure of a
// small step), and bounds (kept for the optimisers; the dense solver reports whether its answer is within them).
struct Variable
{
    std::string name{};
    double scale{ 1.0 };
    double lower{ -std::numeric_limits< double >::infinity() };
    double upper{ std::numeric_limits< double >::infinity() };
};

// A constraint g_i( z ) = target, met when | g_i - target | <= tolerance.
struct Constraint
{
    std::string name{};
    double target{ 0.0 };
    double tolerance{ 1e-9 };
};
// NOLINTEND(readability-redundant-member-init)

// g( z ) and J = dg / dz (m x n).
struct Evaluation
{
    Eigen::VectorXd g;
    Eigen::MatrixXd jacobian;
};

using Evaluate = std::function< std::expected< Evaluation, Error >( const Eigen::VectorXd& z ) >;

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct DenseProblem
{
    std::vector< Variable > variables{};
    std::vector< Constraint > constraints{};
    Evaluate evaluate{};

    [[nodiscard]] std::size_t unknowns() const noexcept { return variables.size(); }
    [[nodiscard]] std::size_t equations() const noexcept { return constraints.size(); }
};
// NOLINTEND(readability-redundant-member-init)

namespace detail::dense_impl
{

[[nodiscard]] inline Error error( std::string message )
{
    return Error{ "lunopt.dense", std::move( message ) };
}

} // namespace detail::dense_impl

// The values g( z ) alone, through the evaluation.
[[nodiscard]] inline std::expected< Eigen::VectorXd, Error > values( const DenseProblem& p, const Eigen::VectorXd& z )
{
    auto e = p.evaluate( z );
    if ( !e )
    {
        return std::unexpected{ e.error() };
    }
    return std::move( e->g );
}

} // namespace lunopt
