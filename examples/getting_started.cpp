// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The guide's first program (docs/guide/getting-started.md): a problem by automatic differentiation, solved with its
// log printed, and its answer read. Compiled and run by the tests.
#include <cmath>
#include <cstdio>
#include <exception>
#include <print>
#include <vector>

#include <Eigen/Core>

#include "lunopt/ad.hpp"
#include "lunopt/sparse_sqp.hpp"

namespace
{

int run()
{
    // [problem]
    // The point of the unit circle nearest to ( 1, 2 ), in the half plane x0 >= 0:
    //   min ( x0 - 1 )^2 + ( x1 - 2 )^2   subject to   x0^2 + x1^2 = 1,   x0 >= 0.
    const lunopt::SparseProblem problem = lunopt::sparse_by_ad(
        { { .name = "x0", .lower = 0.0 }, { .name = "x1" } },
        { { .name = "circle", .target = 1.0, .tolerance = 1e-10 } },
        []( const auto& x ) { return std::vector{ x[0] * x[0] + x[1] * x[1] }; },
        []( const auto& x ) { return ( x[0] - 1.0 ) * ( x[0] - 1.0 ) + ( x[1] - 2.0 ) * ( x[1] - 2.0 ); } );
    // [problem]

    // [solve]
    lunopt::SqpOptions options;
    options.progress = []( const lunopt::SqpIteration& it ) { std::println( "{}", lunopt::sqp_line( it ) ); };
    std::println( "{}", lunopt::sqp_heading() );
    const auto r = lunopt::minimise_sparse( problem, Eigen::VectorXd{ { 0.5, 0.5 } }, options );
    if ( !r )
    {
        std::println( "no solve: {}: {}", r.error().component, r.error().message );
        return 1;
    }
    std::println(
        "{} in {} iterations: x = ( {:.6f}, {:.6f} ), f = {:.6f}, the circle's multiplier {:.6f}",
        lunopt::stop_name( r->stop ), r->iterations, r->z[0], r->z[1], r->f, r->multipliers[0] );
    // [solve]

    // The answer: ( 1, 2 ) / sqrt( 5 ), f = ( sqrt( 5 ) - 1 )^2, the multiplier sqrt( 5 ) - 1.
    const double root = std::sqrt( 5.0 );
    const bool right = r->converged && std::fabs( r->z[0] - 1.0 / root ) < 1e-8 &&
                       std::fabs( r->z[1] - 2.0 / root ) < 1e-8 &&
                       std::fabs( r->multipliers[0] - ( root - 1.0 ) ) < 1e-6;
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
