// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The derivative checker: a problem's Jacobian against central differences of its values, column by column with a step
// of `step` times the unknown's scale. An entry's error is measured against the largest entry of its row (by
// differences), so that entries near zero are judged on the row's scale and not their own.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <vector>

#include <Eigen/Core>

#include "lunopt/dense.hpp"
#include "lunopt/error.hpp"

namespace lunopt
{

struct CheckOptions
{
    double step{ 1e-6 };      // the differences' step, in units of each unknown's scale
    double tolerance{ 1e-6 }; // an entry fails beyond this error relative to its row
};

// One entry of the Jacobian.
struct JacobianEntry
{
    std::size_t row{ 0 };
    std::size_t column{ 0 };
    double given{ 0.0 };      // the problem's own
    double difference{ 0.0 }; // central differences
    double error{ 0.0 };      // | given - difference | / the row's largest difference
};

struct DerivativeCheck
{
    JacobianEntry worst;                // the entry with the largest error
    std::vector< JacobianEntry > wrong; // every entry beyond the tolerance, by row and column

    [[nodiscard]] bool passed() const noexcept { return wrong.empty(); }
};

// The check at z.
[[nodiscard]] inline std::expected< DerivativeCheck, Error > check_derivatives(
    const DenseProblem& p, const Eigen::VectorXd& z, const CheckOptions& options = {} )
{
    const auto at = p.evaluate( z );
    if ( !at )
    {
        return std::unexpected{ at.error() };
    }
    const Eigen::Index m = at->g.size();
    const Eigen::Index n = z.size();
    Eigen::MatrixXd differences( m, n );
    for ( Eigen::Index j = 0; j < n; ++j )
    {
        const double h = options.step * p.variables[static_cast< std::size_t >( j )].scale;
        Eigen::VectorXd plus = z;
        Eigen::VectorXd minus = z;
        plus[j] += h;
        minus[j] -= h;
        const auto g_plus = values( p, plus );
        if ( !g_plus )
        {
            return std::unexpected{ g_plus.error() };
        }
        const auto g_minus = values( p, minus );
        if ( !g_minus )
        {
            return std::unexpected{ g_minus.error() };
        }
        differences.col( j ) = ( *g_plus - *g_minus ) / ( 2.0 * h );
    }
    DerivativeCheck out;
    for ( Eigen::Index i = 0; i < m; ++i )
    {
        const double row_scale = std::max( differences.row( i ).cwiseAbs().maxCoeff(), 1e-300 );
        for ( Eigen::Index j = 0; j < n; ++j )
        {
            const JacobianEntry entry{ .row = static_cast< std::size_t >( i ),
                                       .column = static_cast< std::size_t >( j ),
                                       .given = at->jacobian( i, j ),
                                       .difference = differences( i, j ),
                                       .error = std::fabs( at->jacobian( i, j ) - differences( i, j ) ) / row_scale };
            if ( entry.error > out.worst.error )
            {
                out.worst = entry;
            }
            if ( entry.error > options.tolerance )
            {
                out.wrong.push_back( entry );
            }
        }
    }
    return out;
}

} // namespace lunopt
