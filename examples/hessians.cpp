// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The guide's Hessians (docs/guide/hessians.md): a hanging chain solved with its exact Hessian, with the Hessian by
// differences of its gradient, and with quasi-Newton Hessians, each solve's derivatives counted. Compiled and run by
// the tests.
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <numbers>
#include <print>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "lunopt/ad.hpp"
#include "lunopt/differences.hpp"
#include "lunopt/quasi_newton.hpp"
#include "lunopt/sparse_sqp.hpp"

namespace
{

// [chain]
// A chain of 20 links, each 0.075 long, hung from ( 0, 0 ) and ( 1, 0 ): its 19 inner nodes' ( x, y ) the unknowns, its
// links' squared lengths the constraints, the nodes' height the objective (their potential energy).
constexpr int links = 20;
constexpr int inner = 2 * ( links - 1 ); // the unknowns
constexpr double link = 1.5 / links;

// Node i: an end, or unknowns 2 ( i - 1 ) and 2 ( i - 1 ) + 1.
template< class T >
std::pair< T, T > node( const std::vector< T >& z, int i )
{
    if ( i == 0 || i == links )
    {
        return { T( i == 0 ? 0.0 : 1.0 ), T( 0.0 ) };
    }
    const std::size_t k = 2 * static_cast< std::size_t >( i - 1 );
    return { z[k], z[k + 1] };
}

lunopt::SparseProblem chain()
{
    std::vector< lunopt::Variable > unknowns;
    std::vector< lunopt::Constraint > lengths;
    unknowns.reserve( static_cast< std::size_t >( inner ) );
    lengths.reserve( static_cast< std::size_t >( links ) );
    for ( int i = 1; i < links; ++i )
    {
        unknowns.push_back( { .name = std::format( "x[{}]", i ) } );
        unknowns.push_back( { .name = std::format( "y[{}]", i ) } );
    }
    for ( int i = 0; i < links; ++i )
    {
        lengths.push_back( { .name = std::format( "link[{}]", i ), .target = link * link, .tolerance = 1e-12 } );
    }
    const auto squared_lengths = []( const auto& z )
    {
        using T = std::remove_cvref_t< decltype( z[0] ) >;
        std::vector< T > out;
        for ( int i = 0; i < links; ++i )
        {
            const auto [xa, ya] = node( z, i );
            const auto [xb, yb] = node( z, i + 1 );
            out.push_back( ( ( xb - xa ) * ( xb - xa ) ) + ( ( yb - ya ) * ( yb - ya ) ) );
        }
        return out;
    };
    const auto height = []( const auto& z )
    {
        using T = std::remove_cvref_t< decltype( z[0] ) >;
        T sum( 0.0 );
        for ( int i = 1; i < links; ++i )
        {
            sum += node( z, i ).second;
        }
        return sum;
    };
    return lunopt::sparse_by_ad( std::move( unknowns ), std::move( lengths ), squared_lengths, height );
}
// [chain]

// The problem with its gradient-and-Jacobian evaluations counted (`derivatives`: a whole gradient for a pygmo problem,
// a propagation's variational equations for a trajectory).
lunopt::SparseProblem counted( lunopt::SparseProblem p, const std::shared_ptr< int >& calls )
{
    p.derivatives = [calls, d = p.derivatives]( const Eigen::VectorXd& z )
    {
        ++*calls;
        return d( z );
    };
    return p;
}

int run()
{
    const lunopt::SparseProblem exact = chain();
    Eigen::VectorXd start( inner );
    for ( int i = 1; i < links; ++i )
    {
        const double s = static_cast< double >( i ) / links;
        const Eigen::Index at = Eigen::Index{ 2 } * ( i - 1 );
        start[at] = s;
        start[at + 1] = -0.3 * std::sin( std::numbers::pi * s );
    }

    // [hessians]
    // By differences of the gradient, on the Hessian's pattern: here the one the Jacobian's structure gives (each
    // constraint's curvature among its own unknowns; the objective is linear).
    const auto first = exact.derivatives( start );
    if ( !first )
    {
        return 1;
    }
    const lunopt::SparseMatrix pattern = lunopt::hessian_pattern( first->jacobian, {} );
    const auto by_differences = [&]( lunopt::SparseProblem p )
    { return lunopt::with_hessian_by_differences( std::move( p ), pattern ); };
    // By quasi-Newton updates: the symmetric rank-one updates of each function's own Hessian, and the limited-memory
    // BFGS of the whole Lagrangian's.
    const auto by_rank_one = []( lunopt::SparseProblem p )
    { return lunopt::with_hessian_by_updates( std::move( p ) ); };
    const auto by_limited_bfgs = []( lunopt::SparseProblem p )
    {
        return lunopt::with_hessian_by_updates(
            std::move( p ), { .update = lunopt::QuasiNewtonUpdate::LimitedBfgs, .memory = 6 } );
    };
    // [hessians]
    using Way = std::function< std::expected< lunopt::SparseProblem, lunopt::Error >( lunopt::SparseProblem ) >;
    const std::vector< std::pair< std::string, Way > > ways{
        { "exact",
          []( lunopt::SparseProblem p ) -> std::expected< lunopt::SparseProblem, lunopt::Error > { return p; } },
        { "differences", by_differences },
        { "rank-one", by_rank_one },
        { "limited BFGS", by_limited_bfgs }
    };
    std::println( "{} unknowns; the differences' groups: {}", start.size(), lunopt::group_columns( pattern ).count() );
    std::println(
        "{:16}  {:>10}  {:>11}  {:>11}  {:>12}", "Hessian", "iterations", "evaluations", "derivatives", "height" );
    double reference = 0.0;
    bool right = true;
    for ( const auto& [name, way] : ways )
    {
        // The derivatives counted below the Hessian's own evaluations (the differences take theirs from them).
        const auto calls = std::make_shared< int >( 0 );
        const auto problem = way( counted( exact, calls ) );
        const auto r = problem
                           ? lunopt::minimise_sparse( *problem, start )
                           : std::expected< lunopt::SqpResult, lunopt::Error >{ std::unexpected{ problem.error() } };
        if ( !r || !r->converged )
        {
            std::println( "{}: not converged", name );
            return 1;
        }
        std::println( "{:16}  {:>10}  {:>11}  {:>11}  {:12.9f}", name, r->iterations, r->evaluations, *calls, r->f );
        reference = name == "exact" ? r->f : reference;
        right = right && std::fabs( r->f - reference ) < 1e-8;
    }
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
