// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The guide's diagnosis and sensitivity (docs/guide/diagnosis.md, docs/guide/sensitivity.md): why an infeasible
// problem's solve ended where it did, and an optimum's derivatives with respect to the problem's parameters against
// re-solves. Compiled and run by the tests.
#include <cmath>
#include <cstdio>
#include <exception>
#include <expected>
#include <print>
#include <vector>

#include <Eigen/Core>

#include "lunopt/ad.hpp"
#include "lunopt/sensitivity.hpp"
#include "lunopt/sparse_sqp.hpp"
#include "lunopt/sqp_diagnosis.hpp"

namespace
{

// [infeasible]
// The circle x0^2 + x1^2 = 9 does not meet the box 0 <= x0 <= 1, 0 <= x1 <= 2: the solve ends at the least violation,
// the box's corner ( 1, 2 ).
lunopt::SparseProblem infeasible()
{
    return lunopt::sparse_by_ad(
        { { .name = "x0", .lower = 0.0, .upper = 1.0 }, { .name = "x1", .lower = 0.0, .upper = 2.0 } },
        { { .name = "circle", .target = 9.0, .tolerance = 1e-8 } },
        []( const auto& x ) { return std::vector{ ( x[0] * x[0] ) + ( x[1] * x[1] ) }; },
        []( const auto& x ) { return ( x[0] * x[0] ) + ( x[1] * x[1] ); } );
}
// [infeasible]

// [parametric]
// The point of the circle of radius sqrt( q2 ) nearest to ( q0, q1 ): f* = ( |( q0, q1 )| - sqrt( q2 ) )^2.
lunopt::SparseProblem nearest( const Eigen::VectorXd& q )
{
    return lunopt::sparse_by_ad(
        { { .name = "x0" }, { .name = "x1" } }, { { .name = "circle", .target = q[2], .tolerance = 1e-12 } },
        []( const auto& x ) { return std::vector{ ( x[0] * x[0] ) + ( x[1] * x[1] ) }; },
        [a = q[0], b = q[1]]( const auto& x )
        { return ( ( x[0] - a ) * ( x[0] - a ) ) + ( ( x[1] - b ) * ( x[1] - b ) ); } );
}
// [parametric]

int run()
{
    // [diagnose]
    const lunopt::SparseProblem p = infeasible();
    const auto r = lunopt::minimise_sparse( p, Eigen::VectorXd{ { 0.2, 0.3 } } );
    if ( !r )
    {
        std::println( "no solve: {}", r.error().message );
        return 1;
    }
    std::println( "stop: {}, constraints met: {}", lunopt::stop_name( r->stop ), r->met );
    const auto d = lunopt::diagnose( p, *r );
    if ( !d )
    {
        std::println( "no diagnosis: {}", d.error().message );
        return 1;
    }
    std::println( "{}", lunopt::describe( *d ) );
    // [diagnose]
    if ( r->stop != lunopt::SqpStop::Infeasible || d->violated.empty() )
    {
        return 1;
    }

    // [sensitivity]
    const Eigen::VectorXd q{ { 1.0, 2.0, 1.0 } };
    const auto solved = lunopt::minimise_sparse( nearest( q ), Eigen::VectorXd{ { 0.5, 0.5 } } );
    if ( !solved || !solved->converged )
    {
        return 1;
    }
    // The parameters' partials by central differences of the problem made at q +- h; then the derivatives at the
    // answer.
    const auto at = []( const Eigen::VectorXd& moved ) -> std::expected< lunopt::SparseProblem, lunopt::Error >
    { return nearest( moved ); };
    const auto partials = lunopt::partials_by_differences( at, q, solved->z, solved->multipliers );
    const auto s = partials
                       ? lunopt::sensitivity( nearest( q ), *solved, *partials )
                       : std::expected< lunopt::Sensitivity, lunopt::Error >{ std::unexpected{ partials.error() } };
    if ( !s )
    {
        std::println( "no sensitivity: {}", s.error().message );
        return 1;
    }
    std::println( "df*/dq = ( {:.6f}, {:.6f}, {:.6f} )", s->objective[0], s->objective[1], s->objective[2] );
    // The answer at q + dq predicted to first order, against a solve there.
    const Eigen::VectorXd dq{ { 0.01, -0.02, 0.03 } };
    const Eigen::VectorXd predicted = solved->z + ( s->z * dq );
    const auto moved = lunopt::minimise_sparse( nearest( q + dq ), solved->z );
    if ( !moved || !moved->converged )
    {
        return 1;
    }
    std::println(
        "at q + dq: x predicted ( {:.6f}, {:.6f} ), solved ( {:.6f}, {:.6f} )", predicted[0], predicted[1], moved->z[0],
        moved->z[1] );
    // [sensitivity]
    // f* = ( sqrt( q0^2 + q1^2 ) - sqrt( q2 ) )^2: df*/dq2 = 1 - sqrt( 5 ) / sqrt( q2 ) = 1 - sqrt( 5 ) at q2 = 1.
    const bool right = std::fabs( s->objective[2] - ( 1.0 - std::sqrt( 5.0 ) ) ) < 1e-6 &&
                       ( predicted - moved->z ).cwiseAbs().maxCoeff() < 1e-3;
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
