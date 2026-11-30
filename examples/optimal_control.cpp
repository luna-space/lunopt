// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The guide's optimal control problem (docs/guide/optimal-control.md): the minimum-time double integrator transcribed
// by trapezoids, its sparse Jacobian and Hessian assembled by hand, solved, then solved again warm after a change of
// its target. Compiled and run by the tests.
#include <cmath>
#include <cstdio>
#include <exception>
#include <format>
#include <print>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "lunopt/sparse_sqp.hpp"

namespace
{

// [transcription]
// x' = v, v' = u, |u| <= 1, from rest at 0 to rest at `target` in the least time T. On n intervals of the normalised
// time s = t / T (h = 1 / n) the unknowns are ( x_k, v_k, u_k ) at the n + 1 nodes, then T; the constraints the ends
// (x_0, v_0, x_n, v_n) and the trapezoids' defects
//   x_k+1 - x_k - h T ( v_k + v_k+1 ) / 2 = 0,   v_k+1 - v_k - h T ( u_k + u_k+1 ) / 2 = 0.
constexpr int n = 100;
constexpr double h = 1.0 / n;
constexpr int size = ( 3 * ( n + 1 ) ) + 1;
constexpr int t_at = size - 1;

constexpr int x_at( int k )
{
    return 3 * k;
}
constexpr int v_at( int k )
{
    return ( 3 * k ) + 1;
}
constexpr int u_at( int k )
{
    return ( 3 * k ) + 2;
}

Eigen::VectorXd values( const Eigen::VectorXd& z )
{
    Eigen::VectorXd g( 4 + ( 2 * n ) );
    g.head( 4 ) << z[x_at( 0 )], z[v_at( 0 )], z[x_at( n )], z[v_at( n )];
    const double t = z[t_at];
    for ( int k = 0; k < n; ++k )
    {
        g[4 + k] = z[x_at( k + 1 )] - z[x_at( k )] - ( 0.5 * h * t * ( z[v_at( k )] + z[v_at( k + 1 )] ) );
        g[4 + n + k] = z[v_at( k + 1 )] - z[v_at( k )] - ( 0.5 * h * t * ( z[u_at( k )] + z[u_at( k + 1 )] ) );
    }
    return g;
}

lunopt::SparseProblem double_integrator( double target )
{
    lunopt::SparseProblem p;
    for ( int k = 0; k <= n; ++k )
    {
        p.variables.push_back( { .name = std::format( "x[{}]", k ) } );
        p.variables.push_back( { .name = std::format( "v[{}]", k ) } );
        p.variables.push_back( { .name = std::format( "u[{}]", k ), .lower = -1.0, .upper = 1.0 } );
    }
    p.variables.push_back( { .name = "T", .lower = 0.1, .upper = 10.0 } );
    p.constraints = { { .name = "x[0]", .tolerance = 1e-10 },
                      { .name = "v[0]", .tolerance = 1e-10 },
                      { .name = "x[n]", .target = target, .tolerance = 1e-10 },
                      { .name = "v[n]", .tolerance = 1e-10 } };
    for ( int k = 0; k < n; ++k )
    {
        p.constraints.push_back( { .name = std::format( "dx[{}]", k ), .tolerance = 1e-10 } );
    }
    for ( int k = 0; k < n; ++k )
    {
        p.constraints.push_back( { .name = std::format( "dv[{}]", k ), .tolerance = 1e-10 } );
    }
    // The least time: f = T.
    p.objective = []( const Eigen::VectorXd& z ) -> std::expected< lunopt::ObjectiveValue, lunopt::Error >
    { return lunopt::ObjectiveValue{ .f = z[t_at], .gradient = Eigen::VectorXd::Unit( size, t_at ) }; };
    p.values = []( const Eigen::VectorXd& z ) -> std::expected< Eigen::VectorXd, lunopt::Error >
    { return values( z ); };
    // Six entries a defect: its two nodes' state, their rates, and T.
    p.derivatives = []( const Eigen::VectorXd& z ) -> std::expected< lunopt::SparseEvaluation, lunopt::Error >
    {
        std::vector< Eigen::Triplet< double > > j{
            { 0, x_at( 0 ), 1.0 }, { 1, v_at( 0 ), 1.0 }, { 2, x_at( n ), 1.0 }, { 3, v_at( n ), 1.0 }
        };
        const double t = z[t_at];
        for ( int k = 0; k < n; ++k )
        {
            const int dx = 4 + k;
            const int dv = 4 + n + k;
            j.insert(
                j.end(), { { dx, x_at( k + 1 ), 1.0 },
                           { dx, x_at( k ), -1.0 },
                           { dx, v_at( k ), -0.5 * h * t },
                           { dx, v_at( k + 1 ), -0.5 * h * t },
                           { dx, t_at, -0.5 * h * ( z[v_at( k )] + z[v_at( k + 1 )] ) },
                           { dv, v_at( k + 1 ), 1.0 },
                           { dv, v_at( k ), -1.0 },
                           { dv, u_at( k ), -0.5 * h * t },
                           { dv, u_at( k + 1 ), -0.5 * h * t },
                           { dv, t_at, -0.5 * h * ( z[u_at( k )] + z[u_at( k + 1 )] ) } } );
        }
        lunopt::SparseMatrix jacobian( 4 + ( 2 * n ), size );
        jacobian.setFromTriplets( j.begin(), j.end() );
        return lunopt::SparseEvaluation{ .g = values( z ), .jacobian = std::move( jacobian ) };
    };
    // The objective is linear; each defect is bilinear in T and the rates: its multiplier times -h / 2 at ( T, rate ),
    // in the lower triangle (T is the last unknown). Entries at the same place are summed.
    p.hessian = []( const Eigen::VectorXd&, double,
                    const Eigen::VectorXd& y ) -> std::expected< lunopt::SparseMatrix, lunopt::Error >
    {
        std::vector< Eigen::Triplet< double > > w;
        for ( int k = 0; k < n; ++k )
        {
            const double dx = -0.5 * h * y[4 + k];
            const double dv = -0.5 * h * y[4 + n + k];
            w.insert(
                w.end(), { { t_at, v_at( k ), dx },
                           { t_at, v_at( k + 1 ), dx },
                           { t_at, u_at( k ), dv },
                           { t_at, u_at( k + 1 ), dv } } );
        }
        lunopt::SparseMatrix out( size, size );
        out.setFromTriplets( w.begin(), w.end() );
        return out;
    };
    return p;
}
// [transcription]

int run()
{
    // [solve]
    // A first guess: x from 0 to 1, v constant, u small, T = 3.
    Eigen::VectorXd start( size );
    for ( int k = 0; k <= n; ++k )
    {
        start[x_at( k )] = h * k;
        start[v_at( k )] = 1.0 / 3.0;
        start[u_at( k )] = 0.1 * std::sin( 1.0 + ( 3.0 * h * k ) );
    }
    start[t_at] = 3.0;
    const auto cold = lunopt::minimise_sparse( double_integrator( 1.0 ), start );
    if ( !cold || !cold->converged )
    {
        std::println( "not converged" );
        return 1;
    }
    std::println( "to 1: T = {:.6f} in {} iterations (bang-bang: T = 2)", cold->f, cold->iterations );
    // The same problem a little changed, from the last answer: a warm start keeps the trust region open and the start's
    // Hessian while the steps are full.
    lunopt::SqpOptions warm;
    warm.warm = true;
    const auto moved = lunopt::minimise_sparse( double_integrator( 1.21 ), cold->z, warm );
    const auto again = lunopt::minimise_sparse( double_integrator( 1.21 ), start );
    if ( !moved || !again || !moved->converged || !again->converged )
    {
        std::println( "not converged" );
        return 1;
    }
    std::println(
        "to 1.21: T = {:.6f} in {} iterations from the last answer, warm; {} from the first guess (T = 2.2)", moved->f,
        moved->iterations, again->iterations );
    // [solve]
    return std::fabs( cold->f - 2.0 ) < 0.01 && std::fabs( moved->f - 2.2 ) < 0.01 &&
                   std::fabs( moved->f - again->f ) < 1e-8
               ? 0
               : 1;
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
