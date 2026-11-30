// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The guide's problem written by hand (docs/guide/problems.md): Hock and Schittkowski's problem 71 as a SparseProblem,
// its functions, its sparse Jacobian and its Hessian's lower triangle, an inequality as an equation on a slack.
// Compiled and run by the tests.
#include <cmath>
#include <cstdio>
#include <exception>
#include <expected>
#include <print>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "lunopt/sparse_sqp.hpp"

namespace
{

// [problem]
// Hock and Schittkowski's problem 71:
//   min x0 x3 ( x0 + x1 + x2 ) + x2
//   subject to x0 x1 x2 x3 >= 25,  x0^2 + x1^2 + x2^2 + x3^2 = 40,  1 <= x0, x1, x2, x3 <= 5.
// The inequality is the equation x0 x1 x2 x3 - s = 0 on a slack s >= 25 (unknown 4).
Eigen::VectorXd constraints_of( const Eigen::VectorXd& z )
{
    return Eigen::VectorXd{ { ( z[0] * z[1] * z[2] * z[3] ) - z[4], z.head( 4 ).squaredNorm() } };
}

lunopt::SparseProblem hs71()
{
    lunopt::SparseProblem p{ .variables = { { .name = "x0", .lower = 1.0, .upper = 5.0 },
                                            { .name = "x1", .lower = 1.0, .upper = 5.0 },
                                            { .name = "x2", .lower = 1.0, .upper = 5.0 },
                                            { .name = "x3", .lower = 1.0, .upper = 5.0 },
                                            { .name = "s", .lower = 25.0 } },
                             .constraints = { { .name = "product", .target = 0.0, .tolerance = 1e-10 },
                                              { .name = "sphere", .target = 40.0, .tolerance = 1e-10 } } };
    // The objective and its gradient.
    p.objective = []( const Eigen::VectorXd& z ) -> std::expected< lunopt::ObjectiveValue, lunopt::Error >
    {
        const double a = z[0] + z[1] + z[2];
        const Eigen::VectorXd gradient{ { z[3] * ( a + z[0] ), z[0] * z[3], ( z[0] * z[3] ) + 1.0, z[0] * a, 0.0 } };
        return lunopt::ObjectiveValue{ .f = ( z[0] * z[3] * a ) + z[2], .gradient = gradient };
    };
    // The constraints' values alone (the line search's trial points)...
    p.values = []( const Eigen::VectorXd& z ) -> std::expected< Eigen::VectorXd, lunopt::Error >
    { return constraints_of( z ); };
    // ... and with their Jacobian, m x n (the points the solver accepts).
    p.derivatives = []( const Eigen::VectorXd& z ) -> std::expected< lunopt::SparseEvaluation, lunopt::Error >
    {
        const std::vector< Eigen::Triplet< double > > entries{ { 0, 0, z[1] * z[2] * z[3] },
                                                               { 0, 1, z[0] * z[2] * z[3] },
                                                               { 0, 2, z[0] * z[1] * z[3] },
                                                               { 0, 3, z[0] * z[1] * z[2] },
                                                               { 0, 4, -1.0 },
                                                               { 1, 0, 2.0 * z[0] },
                                                               { 1, 1, 2.0 * z[1] },
                                                               { 1, 2, 2.0 * z[2] },
                                                               { 1, 3, 2.0 * z[3] } };
        lunopt::SparseMatrix jacobian( 2, 5 );
        jacobian.setFromTriplets( entries.begin(), entries.end() );
        return lunopt::SparseEvaluation{ .g = constraints_of( z ), .jacobian = std::move( jacobian ) };
    };
    // The lower triangle of the Lagrangian's Hessian sigma grad^2 f + y0 grad^2 g0 + y1 grad^2 g1.
    p.hessian = []( const Eigen::VectorXd& z, double sigma,
                    const Eigen::VectorXd& y ) -> std::expected< lunopt::SparseMatrix, lunopt::Error >
    {
        const double s = sigma;
        const std::vector< Eigen::Triplet< double > > entries{
            { 0, 0, ( s * 2.0 * z[3] ) + ( y[1] * 2.0 ) },
            { 1, 0, ( s * z[3] ) + ( y[0] * z[2] * z[3] ) },
            { 2, 0, ( s * z[3] ) + ( y[0] * z[1] * z[3] ) },
            { 3, 0, ( s * ( ( 2.0 * z[0] ) + z[1] + z[2] ) ) + ( y[0] * z[1] * z[2] ) },
            { 1, 1, y[1] * 2.0 },
            { 2, 1, y[0] * z[0] * z[3] },
            { 3, 1, ( s * z[0] ) + ( y[0] * z[0] * z[2] ) },
            { 2, 2, y[1] * 2.0 },
            { 3, 2, ( s * z[0] ) + ( y[0] * z[0] * z[1] ) },
            { 3, 3, y[1] * 2.0 }
        };
        lunopt::SparseMatrix w( 5, 5 );
        w.setFromTriplets( entries.begin(), entries.end() );
        return w;
    };
    return p;
}
// [problem]

int run()
{
    // [solve]
    const auto r = lunopt::minimise_sparse( hs71(), Eigen::VectorXd{ { 1.0, 5.0, 5.0, 1.0, 25.0 } } );
    if ( !r )
    {
        std::println( "no solve: {}", r.error().message );
        return 1;
    }
    std::println(
        "{} in {} iterations: f = {:.7f} at ( {:.7f}, {:.7f}, {:.7f}, {:.7f} ), the slack {:.6f}",
        lunopt::stop_name( r->stop ), r->iterations, r->f, r->z[0], r->z[1], r->z[2], r->z[3], r->z[4] );
    std::println( "multipliers: product {:.6f}, sphere {:.6f}", r->multipliers[0], r->multipliers[1] );
    // [solve]
    // The published optimum: f* = 17.0140173 at ( 1, 4.7429994, 3.8211503, 1.3794082 ), the product's bound held.
    const bool right = r->converged && std::fabs( r->f - 17.0140173 ) < 1e-6 &&
                       std::fabs( r->z[1] - 4.7429994 ) < 1e-6 && std::fabs( r->z[4] - 25.0 ) < 1e-8;
    return right ? 0 : 1;
}

} // namespace

int main()
{
    try
    {
        return run();
    }
    catch ( const std::exception& e )
    {
        std::fputs( e.what(), stderr );
        return 2;
    }
}
