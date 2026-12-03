// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The SQPs (sqp.hpp, sparse_sqp.hpp; docs/algorithm.md sections 1 to 5): the dense QP (qp.hpp; the form of (6), its
// answer (23)) against the KKT system's closed form, with bounds that become active against hand solutions and with
// targets the bounds make unreachable; the SQPs on Hock–Schittkowski problems with equality constraints and bounds
// against their published optima.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <numeric>
#include <print>
#include <ranges>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SparseCore>
#include <catch2/catch_test_macros.hpp>

#include "lunopt/ad.hpp"
#include "lunopt/dense.hpp"
#include "lunopt/derivative_check.hpp"
#include "lunopt/differences.hpp"
#include "lunopt/qp.hpp"
#include "lunopt/quasi_newton.hpp"
#include "lunopt/sensitivity.hpp"
#include "lunopt/sparse.hpp"
#include "lunopt/sparse_sqp.hpp"
#include "lunopt/sqp.hpp"

namespace pr = lunopt;
using Eigen::MatrixXd;
using Eigen::VectorXd;

namespace
{

constexpr double inf = std::numeric_limits< double >::infinity();

VectorXd vec( std::initializer_list< double > values )
{
    VectorXd out( static_cast< Eigen::Index >( values.size() ) );
    Eigen::Index i = 0;
    for ( const double v : values )
    {
        out[i++] = v;
    }
    return out;
}

// A Hock–Schittkowski problem: its unknowns with bounds, its equality constraints (all = 0), the objective, the
// start and the published optimum; in the dense SQP's form (dense.hpp) and the sparse one's (sparse.hpp), from the
// same functions.
struct HsProblem
{
    std::string name;
    pr::DenseProblem problem;
    pr::Objective objective;
    pr::SparseProblem sparse;
    VectorXd start;
    VectorXd optimum;
    double f_optimum;
    double tolerance; // the optimum's digits as published
};

std::vector< pr::Variable > unbounded( std::size_t n )
{
    return std::vector< pr::Variable >( n, pr::Variable{ .name = "x" } );
}

std::vector< pr::Variable > boxed( std::initializer_list< std::pair< double, double > > bounds )
{
    std::vector< pr::Variable > out;
    for ( const auto& [lo, hi] : bounds )
    {
        out.push_back( pr::Variable{ .name = "x", .lower = lo, .upper = hi } );
    }
    return out;
}

// The constraints g and the objective f are generic over the scalar (double, AdScalar and its dual).
struct HsData
{
    std::string name;
    std::vector< pr::Variable > variables;
    std::size_t m;
    VectorXd start;
    VectorXd optimum;
    double f_optimum;
    double tolerance;
};

template< class G, class F >
HsProblem hs( HsData d, G g, F f )
{
    const std::vector< pr::Constraint > constraints(
        d.m, pr::Constraint{ .name = "c", .target = 0.0, .tolerance = 1e-10 } );
    return HsProblem{ .name = d.name,
                      .problem = pr::DenseProblem{ .variables = d.variables,
                                                   .constraints = constraints,
                                                   .evaluate = pr::by_ad( g, d.m ) },
                      .objective = pr::objective_by_ad( f ),
                      .sparse = pr::sparse_by_ad( d.variables, constraints, g, f ),
                      .start = std::move( d.start ),
                      .optimum = std::move( d.optimum ),
                      .f_optimum = d.f_optimum,
                      .tolerance = d.tolerance };
}

std::vector< HsProblem > hock_schittkowski()
{
    std::vector< HsProblem > out;
    // HS 6: min ( 1 - x1 )^2  s.t.  10 ( x2 - x1^2 ) = 0.
    out.push_back( hs(
        { .name = "HS 6",
          .variables = unbounded( 2 ),
          .m = 1,
          .start = vec( { -1.2, 1.0 } ),
          .optimum = vec( { 1.0, 1.0 } ),
          .f_optimum = 0.0,
          .tolerance = 1e-6 },
        []( const auto& x ) { return std::vector{ 10.0 * ( x[1] - x[0] * x[0] ) }; },
        []( const auto& x ) { return ( 1.0 - x[0] ) * ( 1.0 - x[0] ); } ) );
    // HS 39: min -x1  s.t.  x2 - x1^3 - x3^2 = 0,  x1^2 - x2 - x4^2 = 0.
    out.push_back( hs(
        { .name = "HS 39",
          .variables = unbounded( 4 ),
          .m = 2,
          .start = vec( { 2.0, 2.0, 2.0, 2.0 } ),
          .optimum = vec( { 1.0, 1.0, 0.0, 0.0 } ),
          .f_optimum = -1.0,
          .tolerance = 1e-5 },
        []( const auto& x )
        { return std::vector{ x[1] - x[0] * x[0] * x[0] - x[2] * x[2], x[0] * x[0] - x[1] - x[3] * x[3] }; },
        []( const auto& x ) { return -x[0]; } ) );
    // HS 40: min -x1 x2 x3 x4  s.t.  x1^3 + x2^2 - 1 = 0,  x1^2 x4 - x3 = 0,  x4^2 - x2 = 0.
    out.push_back( hs(
        { .name = "HS 40",
          .variables = unbounded( 4 ),
          .m = 3,
          .start = vec( { 0.8, 0.8, 0.8, 0.8 } ),
          .optimum =
              vec( { std::pow( 2.0, -1.0 / 3.0 ), std::pow( 2.0, -0.5 ), std::pow( 2.0, -11.0 / 12.0 ),
                     std::pow( 2.0, -0.25 ) } ),
          .f_optimum = -0.25,
          .tolerance = 1e-6 },
        []( const auto& x )
        {
            return std::vector{ x[0] * x[0] * x[0] + x[1] * x[1] - 1.0, x[0] * x[0] * x[3] - x[2], x[3] * x[3] - x[1] };
        },
        []( const auto& x ) { return -( x[0] * x[1] * x[2] * x[3] ); } ) );
    // HS 41: min 2 - x1 x2 x3  s.t.  x1 + 2 x2 + 2 x3 - x4 = 0,  0 <= x1, x2, x3 <= 1,  0 <= x4 <= 2.
    out.push_back( hs(
        { .name = "HS 41",
          .variables = boxed( { { 0.0, 1.0 }, { 0.0, 1.0 }, { 0.0, 1.0 }, { 0.0, 2.0 } } ),
          .m = 1,
          .start = vec( { 2.0, 2.0, 2.0, 2.0 } ),
          .optimum = vec( { 2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 } ),
          .f_optimum = 52.0 / 27.0,
          .tolerance = 1e-6 },
        []( const auto& x ) { return std::vector{ x[0] + 2.0 * x[1] + 2.0 * x[2] - x[3] }; },
        []( const auto& x ) { return 2.0 - x[0] * x[1] * x[2]; } ) );
    // HS 48: min ( x1 - 1 )^2 + ( x2 - x3 )^2 + ( x4 - x5 )^2  s.t.  x1 + ... + x5 - 5 = 0,
    // x3 - 2 ( x4 + x5 ) + 3 = 0.
    out.push_back( hs(
        { .name = "HS 48",
          .variables = unbounded( 5 ),
          .m = 2,
          .start = vec( { 3.0, 5.0, -3.0, 2.0, -2.0 } ),
          .optimum = vec( { 1.0, 1.0, 1.0, 1.0, 1.0 } ),
          .f_optimum = 0.0,
          .tolerance = 1e-6 },
        []( const auto& x )
        { return std::vector{ x[0] + x[1] + x[2] + x[3] + x[4] - 5.0, x[2] - 2.0 * ( x[3] + x[4] ) + 3.0 }; },
        []( const auto& x )
        {
            return ( x[0] - 1.0 ) * ( x[0] - 1.0 ) + ( x[1] - x[2] ) * ( x[1] - x[2] ) +
                   ( x[3] - x[4] ) * ( x[3] - x[4] );
        } ) );
    // HS 71 with a slack s >= 0 for its inequality: min x1 x4 ( x1 + x2 + x3 ) + x3  s.t.  x1 x2 x3 x4 - s - 25 = 0,
    // x1^2 + x2^2 + x3^2 + x4^2 - 40 = 0,  1 <= x <= 5.
    out.push_back( hs(
        { .name = "HS 71",
          .variables = boxed( { { 1.0, 5.0 }, { 1.0, 5.0 }, { 1.0, 5.0 }, { 1.0, 5.0 }, { 0.0, inf } } ),
          .m = 2,
          .start = vec( { 1.0, 5.0, 5.0, 1.0, 0.0 } ),
          .optimum = vec( { 1.0, 4.7429994, 3.8211503, 1.3794082, 0.0 } ),
          .f_optimum = 17.0140173,
          .tolerance = 1e-6 },
        []( const auto& x )
        {
            return std::vector{ x[0] * x[1] * x[2] * x[3] - x[4] - 25.0,
                                x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] - 40.0 };
        },
        []( const auto& x ) { return x[0] * x[3] * ( x[0] + x[1] + x[2] ) + x[2]; } ) );
    return out;
}

} // namespace

TEST_CASE( "The QP (6): equality constraints alone against the KKT system", "[problem][qp]" )
{
    // A positive definite H of 6 unknowns, three equality constraints, no bounds.
    MatrixXd r( 6, 6 );
    for ( Eigen::Index i = 0; i < 6; ++i )
    {
        for ( Eigen::Index k = 0; k < 6; ++k )
        {
            r( i, k ) = std::sin( static_cast< double >( 3 * i * k + 7 * k + 1 ) );
        }
    }
    const MatrixXd h = r.transpose() * r + MatrixXd::Identity( 6, 6 );
    MatrixXd a( 3, 6 );
    for ( Eigen::Index i = 0; i < 3; ++i )
    {
        for ( Eigen::Index k = 0; k < 6; ++k )
        {
            // The identity beside a small coupling: rank 3, well conditioned.
            a( i, k ) = ( k == i ? 1.0 : 0.0 ) + 0.25 / static_cast< double >( i + k + 1 );
        }
    }
    const VectorXd g = vec( { 1.0, -2.0, 0.5, 0.0, 3.0, -1.0 } );
    const VectorXd b = vec( { 0.3, -0.7, 1.1 } );
    const VectorXd lo = VectorXd::Constant( 6, -inf );
    const VectorXd hi = VectorXd::Constant( 6, inf );
    const pr::QpResult qp = pr::solve_qp( h, g, a, b, lo, hi );
    MatrixXd kkt = MatrixXd::Zero( 9, 9 );
    kkt.topLeftCorner( 6, 6 ) = h;
    kkt.topRightCorner( 6, 3 ) = a.transpose();
    kkt.bottomLeftCorner( 3, 6 ) = a;
    VectorXd rhs( 9 );
    rhs << -g, b;
    const VectorXd x = kkt.fullPivLu().solve( rhs );
    REQUIRE( qp.feasible );
    REQUIRE( qp.converged );
    CHECK( ( qp.p - x.head( 6 ) ).cwiseAbs().maxCoeff() < 1e-12 );
    CHECK( ( qp.lambda - x.tail( 3 ) ).cwiseAbs().maxCoeff() < 1e-12 );
    CHECK( qp.nu.cwiseAbs().maxCoeff() == 0.0 );
}

TEST_CASE( "The QP (6): bounds that become active, and targets out of reach", "[problem][qp]" )
{
    const MatrixXd h = MatrixXd::Identity( 2, 2 );
    const VectorXd g = vec( { -2.0, 3.0 } ); // the unconstrained minimum at ( 2, -3 )
    const VectorXd lo = vec( { -1.0, -1.0 } );
    const VectorXd hi = vec( { 1.0, 1.0 } );
    const MatrixXd none( 0, 2 );
    const VectorXd zero( 0 );
    // Bounds alone: the corner ( 1, -1 ), its multipliers p + g of the right signs.
    const pr::QpResult corner = pr::solve_qp( h, g, none, zero, lo, hi );
    CHECK( corner.p == vec( { 1.0, -1.0 } ) );
    CHECK( corner.nu == vec( { -1.0, 2.0 } ) );
    // With p1 + p2 = 0.5: by hand, p1 at its upper bound and p2 = -0.5, lambda = -2.5, nu1 = -3.5.
    MatrixXd a( 1, 2 );
    a << 1.0, 1.0;
    const pr::QpResult on = pr::solve_qp( h, g, a, vec( { 0.5 } ), lo, hi );
    REQUIRE( on.feasible );
    CHECK( ( on.p - vec( { 1.0, -0.5 } ) ).cwiseAbs().maxCoeff() < 1e-14 );
    CHECK( std::abs( on.lambda[0] + 2.5 ) < 1e-14 );
    CHECK( std::abs( on.nu[0] + 3.5 ) < 1e-14 );
    CHECK( on.nu[1] == 0.0 );
    // p1 + p2 = 5 cannot be met within the bounds: the point of least violation, ( 1, 1 ), 3 short.
    const pr::QpResult out_of_reach = pr::solve_qp( h, g, a, vec( { 5.0 } ), lo, hi );
    CHECK_FALSE( out_of_reach.feasible );
    CHECK( out_of_reach.p == vec( { 1.0, 1.0 } ) );
    CHECK( std::abs( out_of_reach.violation - 3.0 ) < 1e-14 );
}

TEST_CASE( "The SQP on Hock–Schittkowski problems", "[problem][sqp]" )
{
    for ( const HsProblem& hs : hock_schittkowski() )
    {
        const auto r = pr::minimise( hs.problem, hs.objective, hs.start );
        INFO( hs.name << ( r ? "" : r.error().message ) );
        REQUIRE( r );
        UNSCOPED_INFO(
            hs.name << ": f " << r->f << ", " << r->iterations << " iterations, " << r->evaluations
                    << " evaluations, stationarity " << r->stationarity );
        CHECK( r->converged );
        CHECK( r->met );
        CHECK( r->within_bounds );
        CHECK( ( r->z - hs.optimum ).cwiseAbs().maxCoeff() < hs.tolerance );
        CHECK( std::abs( r->f - hs.f_optimum ) < 1e-6 * ( 1.0 + std::abs( hs.f_optimum ) ) );
        CHECK( r->iterations < 100 );
    }
}

namespace
{

// The Lagrangian's Hessian (5) of a sparse problem against central differences of its gradient
// sigma grad f + J^T y; the largest difference relative to the largest entry.
double hessian_error( const pr::SparseProblem& p, const VectorXd& z, double sigma, const VectorXd& y )
{
    const auto w = p.hessian( z, sigma, y );
    REQUIRE( w );
    const MatrixXd lower = MatrixXd( *w );
    const MatrixXd full = MatrixXd( lower.selfadjointView< Eigen::Lower >() );
    const auto gradient = [&]( const VectorXd& x )
    {
        const auto f = p.objective( x );
        const auto e = p.derivatives( x );
        REQUIRE( f );
        REQUIRE( e );
        return VectorXd{ sigma * f->gradient + e->jacobian.transpose() * y };
    };
    double worst = 0.0;
    for ( Eigen::Index k = 0; k < z.size(); ++k )
    {
        const double h = 1e-6 * std::max( 1.0, std::abs( z[k] ) );
        VectorXd plus = z;
        VectorXd minus = z;
        plus[k] += h;
        minus[k] -= h;
        const VectorXd column = ( gradient( plus ) - gradient( minus ) ) / ( 2.0 * h );
        worst = std::max( worst, ( column - full.col( k ) ).cwiseAbs().maxCoeff() );
    }
    return worst / std::max( full.cwiseAbs().maxCoeff(), 1e-12 );
}

} // namespace

TEST_CASE( "The sparse SQP on Hock–Schittkowski problems", "[problem][sqp][sparse]" )
{
    for ( const HsProblem& hs : hock_schittkowski() )
    {
        const VectorXd y = VectorXd::LinSpaced( static_cast< Eigen::Index >( hs.sparse.equations() ), 0.5, 1.5 );
        CHECK( hessian_error( hs.sparse, hs.start, 0.7, y ) < 1e-6 );
        const auto dense = pr::minimise( hs.problem, hs.objective, hs.start );
        const auto r = pr::minimise_sparse( hs.sparse, hs.start );
        INFO( hs.name << ( r ? "" : r.error().message ) );
        REQUIRE( dense );
        REQUIRE( r );
        std::println(
            "sparse SQP: {}: f {:.9f}, {} iterations (dense {}), {} evaluations (dense {}), stationarity {:.1e}",
            hs.name, r->f, r->iterations, dense->iterations, r->evaluations, dense->evaluations, r->stationarity );
        CHECK( r->converged );
        CHECK( r->met );
        CHECK( r->within_bounds );
        CHECK( ( r->z - hs.optimum ).cwiseAbs().maxCoeff() < hs.tolerance );
        CHECK( std::abs( r->f - hs.f_optimum ) < 1e-6 * ( 1.0 + std::abs( hs.f_optimum ) ) );
        CHECK( r->iterations <= dense->iterations );
    }
}

// The double integrator x'' = u from rest at 0 to rest at 1 in unit time, least int u^2 dt, by Hermite-Simpson on n
// intervals. Unknowns: the states ( x, v ) at the points 1 ... 2n (midpoints odd), then u at the points 0 ... 2n;
// constraints: per interval Simpson's and Hermite's defects of x and v, then x( 1 ) = 1, v( 1 ) = 0.
namespace
{

struct DoubleIntegrator
{
    Eigen::Index n;
    [[nodiscard]] static Eigen::Index x( Eigen::Index k ) { return 2 * ( k - 1 ); } // the state of point k >= 1
    [[nodiscard]] Eigen::Index u( Eigen::Index k ) const { return 4 * n + k; }
    [[nodiscard]] Eigen::Index unknowns() const { return 4 * n + 2 * n + 1; }
    [[nodiscard]] Eigen::Index equations() const { return 4 * n + 2; }
    [[nodiscard]] double h() const { return 1.0 / static_cast< double >( n ); }
    // Simpson's weights of the points for int u^2.
    [[nodiscard]] double weight( Eigen::Index k ) const
    {
        if ( k % 2 == 1 )
        {
            return 4.0 * h() / 6.0;
        }
        return ( k == 0 || k == 2 * n ) ? h() / 6.0 : 2.0 * h() / 6.0;
    }

    [[nodiscard]] pr::SparseProblem problem() const
    {
        const DoubleIntegrator d = *this;
        pr::SparseProblem p{ .variables = std::vector< pr::Variable >(
                                 static_cast< std::size_t >( unknowns() ), pr::Variable{ .name = "z" } ),
                             .constraints = std::vector< pr::Constraint >(
                                 static_cast< std::size_t >( equations() ),
                                 pr::Constraint{ .name = "c", .target = 0.0, .tolerance = 1e-10 } ) };
        p.objective = [d]( const VectorXd& z ) -> std::expected< pr::ObjectiveValue, lunopt::Error >
        {
            pr::ObjectiveValue out{ .f = 0.0, .gradient = VectorXd::Zero( z.size() ) };
            for ( Eigen::Index k = 0; k <= 2 * d.n; ++k )
            {
                const double uk = z[d.u( k )];
                out.f += d.weight( k ) * uk * uk;
                out.gradient[d.u( k )] = 2.0 * d.weight( k ) * uk;
            }
            return out;
        };
        p.values = [d]( const VectorXd& z ) -> std::expected< VectorXd, lunopt::Error >
        { return VectorXd{ d.jacobian() * z - d.offset() }; };
        p.derivatives = [d]( const VectorXd& z ) -> std::expected< pr::SparseEvaluation, lunopt::Error >
        {
            const pr::SparseMatrix j = d.jacobian();
            return pr::SparseEvaluation{ .g = j * z - d.offset(), .jacobian = j };
        };
        p.hessian = [d]( const VectorXd&, double sigma,
                         const VectorXd& ) -> std::expected< pr::SparseMatrix, lunopt::Error >
        {
            pr::SparseMatrix w( d.unknowns(), d.unknowns() );
            w.reserve( Eigen::VectorXi::Constant( d.unknowns(), 1 ) );
            for ( Eigen::Index k = 0; k <= 2 * d.n; ++k )
            {
                w.insert( d.u( k ), d.u( k ) ) = 2.0 * sigma * d.weight( k );
            }
            w.makeCompressed();
            return w;
        };
        return p;
    }

    // The constraints are linear: g = J z - offset (the start at rest at 0 adds nothing; the end's targets do).
    [[nodiscard]] VectorXd offset() const
    {
        VectorXd out = VectorXd::Zero( equations() );
        out[4 * n] = 1.0;
        return out;
    }

    [[nodiscard]] pr::SparseMatrix jacobian() const
    {
        std::vector< Eigen::Triplet< double > > e;
        const double hh = h();
        // The state's component c (0: x, 1: v) of point k, or nothing at point 0 (fixed at rest).
        const auto add_state = [&]( Eigen::Index row, Eigen::Index k, Eigen::Index c, double value )
        {
            if ( k > 0 )
            {
                e.emplace_back( row, x( k ) + c, value );
            }
        };
        for ( Eigen::Index i = 0; i < n; ++i )
        {
            const Eigen::Index a = 2 * i;
            const Eigen::Index mid = a + 1;
            const Eigen::Index b = a + 2;
            const Eigen::Index row = 4 * i;
            // Simpson: x_b - x_a - h / 6 ( v_a + 4 v_mid + v_b ),  v_b - v_a - h / 6 ( u_a + 4 u_mid + u_b ).
            add_state( row, b, 0, 1.0 );
            add_state( row, a, 0, -1.0 );
            add_state( row, a, 1, -hh / 6.0 );
            add_state( row, mid, 1, -4.0 * hh / 6.0 );
            add_state( row, b, 1, -hh / 6.0 );
            add_state( row + 1, b, 1, 1.0 );
            add_state( row + 1, a, 1, -1.0 );
            e.emplace_back( row + 1, u( a ), -hh / 6.0 );
            e.emplace_back( row + 1, u( mid ), -4.0 * hh / 6.0 );
            e.emplace_back( row + 1, u( b ), -hh / 6.0 );
            // Hermite: x_mid - ( x_a + x_b ) / 2 - h / 8 ( v_a - v_b ),  v_mid - ( v_a + v_b ) / 2 - h / 8 ( u_a - u_b
            // ).
            add_state( row + 2, mid, 0, 1.0 );
            add_state( row + 2, a, 0, -0.5 );
            add_state( row + 2, b, 0, -0.5 );
            add_state( row + 2, a, 1, -hh / 8.0 );
            add_state( row + 2, b, 1, hh / 8.0 );
            add_state( row + 3, mid, 1, 1.0 );
            add_state( row + 3, a, 1, -0.5 );
            add_state( row + 3, b, 1, -0.5 );
            e.emplace_back( row + 3, u( a ), -hh / 8.0 );
            e.emplace_back( row + 3, u( b ), hh / 8.0 );
        }
        e.emplace_back( 4 * n, x( 2 * n ), 1.0 );
        e.emplace_back( 4 * n + 1, x( 2 * n ) + 1, 1.0 );
        // Every entry is distinct: inserted, not summed (setFromTriplets on a list the analyser takes as possibly
        // empty is reported as an allocation of 0 bytes inside Eigen).
        pr::SparseMatrix out( equations(), unknowns() );
        out.reserve( Eigen::VectorXi::Constant( unknowns(), 8 ) );
        for ( const auto& entry : e )
        {
            out.insert( entry.row(), entry.col() ) = entry.value();
        }
        out.makeCompressed();
        return out;
    }
};

} // namespace

TEST_CASE( "The sparse SQP: the double integrator by Hermite–Simpson", "[problem][sqp][sparse]" )
{
    for ( const Eigen::Index n : { Eigen::Index{ 10 }, Eigen::Index{ 100 }, Eigen::Index{ 1000 } } )
    {
        const DoubleIntegrator d{ n };
        const pr::SparseProblem p = d.problem();
        const auto t0 = std::chrono::steady_clock::now();
        // The trust region starts closed (11): a QP takes a few regularised steps before the exact one, so the
        // optimality is asked to the rounding's level.
        const auto r = pr::minimise_sparse( p, VectorXd::Zero( d.unknowns() ), { .optimality = 1e-12 } );
        const double seconds = std::chrono::duration< double >( std::chrono::steady_clock::now() - t0 ).count();
        INFO( n << ( r ? "" : r.error().message ) );
        REQUIRE( r );
        double u_error = 0.0;
        for ( Eigen::Index k = 0; k <= 2 * n; ++k )
        {
            const double t = 0.5 * static_cast< double >( k ) / static_cast< double >( n );
            u_error = std::max( u_error, std::abs( r->z[d.u( k )] - ( 6.0 - 12.0 * t ) ) );
        }
        std::println(
            "double integrator: {:4} intervals, {:5} unknowns: cost {:.15f}, u within {:.2e}, {} iterations, {:.3f} s",
            n, d.unknowns(), r->f, u_error, r->iterations, seconds );
        CHECK( r->converged );
        CHECK( r->met );
        CHECK( std::abs( r->f - 12.0 ) < 1e-10 );
        CHECK( u_error < 1e-9 );
        CHECK( r->iterations <= 8 );
    }
}

TEST_CASE(
    "The sparse SQP's KKT factors: the supernodal one on any threads, against Eigen's (7)", "[problem][sqp][sparse]" )
{
    const DoubleIntegrator d{ 1000 };
    const pr::SparseProblem p = d.problem();
    const VectorXd z0 = VectorXd::Zero( d.unknowns() );
    const auto one =
        pr::minimise_sparse( p, z0, { .optimality = 1e-12, .kkt_factor = pr::KktFactor::Supernodal, .threads = 1 } );
    const auto three =
        pr::minimise_sparse( p, z0, { .optimality = 1e-12, .kkt_factor = pr::KktFactor::Supernodal, .threads = 3 } );
    const auto eigen = pr::minimise_sparse( p, z0, { .optimality = 1e-12, .kkt_factor = pr::KktFactor::Simplicial } );
    const auto automatic = pr::minimise_sparse( p, z0, { .optimality = 1e-12 } );
    REQUIRE( one );
    REQUIRE( three );
    REQUIRE( eigen );
    REQUIRE( automatic );
    CHECK( one->converged );
    CHECK( three->z == one->z );
    CHECK( three->iterations == one->iterations );
    CHECK( std::abs( one->f - eigen->f ) < 1e-10 );
    CHECK( ( one->z - eigen->z ).cwiseAbs().maxCoeff() < 1e-8 );
    // Auto: Eigen's below 20 000 rows (this system has about 7000).
    CHECK( automatic->z == eigen->z );
}

TEST_CASE( "The SQP: a wrong Jacobian is found before the solve", "[problem][sqp]" )
{
    const HsProblem hs40 = hock_schittkowski()[2];
    pr::DenseProblem wrong = hs40.problem;
    wrong.evaluate = [right =
                          hs40.problem.evaluate]( const VectorXd& z ) -> std::expected< pr::Evaluation, lunopt::Error >
    {
        auto e = right( z );
        if ( e )
        {
            e->jacobian( 1, 3 ) *= 1.01;
        }
        return e;
    };
    const auto good = pr::check_derivatives( hs40.problem, hs40.start ).value();
    const auto bad = pr::check_derivatives( wrong, hs40.start ).value();
    CHECK( good.passed() );
    REQUIRE( bad.wrong.size() == 1 );
    CHECK( bad.wrong[0].row == 1 );
    CHECK( bad.wrong[0].column == 3 );
}

TEST_CASE( "The SQPs: why they stop, and what the sparse one counted", "[problem][sqp][sparse]" )
{
    const HsProblem hs71 = hock_schittkowski()[5];
    REQUIRE( hs71.name == "HS 71" );
    const auto dense = pr::minimise( hs71.problem, hs71.objective, hs71.start );
    REQUIRE( dense );
    CHECK( dense->stop == pr::SqpStop::Converged );
    const auto r = pr::minimise_sparse( hs71.sparse, hs71.start );
    REQUIRE( r );
    CHECK( r->stop == pr::SqpStop::Converged );
    CHECK( pr::stop_name( r->stop ) == "converged" );
    const pr::SqpCounters& n = r->counters;
    std::println(
        "HS 71: {} iterations, {} evaluations, {} Jacobians, {} Hessians, {} factors ({:.2e} s), {} inertia, {} "
        "interior, "
        "{} corrections ({} taken), {} projections ({} taken), {} raises",
        r->iterations, r->evaluations, n.jacobians, n.hessians, n.factors, n.factor_seconds, n.inertia, n.interior,
        n.corrections, n.corrected, n.projections, n.projected, n.regularised );
    // A Jacobian at the start and at each point accepted; a Hessian at the start and at most one an iteration; a factor
    // at least an iteration; HS 71's bounds are active at its optimum, so the interior point steps.
    CHECK( n.jacobians == r->iterations + 1 );
    CHECK( n.hessians >= 1 );
    CHECK( n.hessians <= r->iterations + 1 );
    CHECK( n.factors >= r->iterations );
    CHECK( n.factor_seconds >= 0.0 );
    CHECK( n.interior >= 1 );
    CHECK( n.corrected <= n.corrections );
    CHECK( n.projected <= n.projections );
    // Stopped by the iterations' limit.
    const auto short_dense = pr::minimise( hs71.problem, hs71.objective, hs71.start, { .max_iterations = 1 } );
    REQUIRE( short_dense );
    CHECK( short_dense->stop == pr::SqpStop::Iterations );
    const auto short_sparse =
        pr::minimise_sparse( hs71.sparse, hs71.start, { .max_iterations = 1, .fallback = false } );
    REQUIRE( short_sparse );
    CHECK( short_sparse->stop == pr::SqpStop::Iterations );
    CHECK( !short_sparse->converged );
    // With the feasibility fallback (the default; (19), (20)): at a feasible point it found, from which the
    // feasibility-keeping iterations (their own budget, at least 100) here reach the optimum.
    const auto fallen = pr::minimise_sparse( hs71.sparse, hs71.start, { .max_iterations = 1 } );
    REQUIRE( fallen );
    CHECK( ( fallen->stop == pr::SqpStop::Feasible || fallen->stop == pr::SqpStop::Converged ) );
    CHECK( fallen->counters.fallbacks == 1 );
    CHECK( fallen->met );
    CHECK( pr::stop_name( pr::SqpStop::Stalled ) == "stalled" );
}

TEST_CASE( "The sparse SQP's feasibility restoration (16)", "[problem][sqp][sparse]" )
{
    // HS15 with its inequalities as slacks: x1 x2 - s1 = 0 (s1 >= 1), x1 + x2^2 - s2 = 0 (s2 >= 0), x1 <= 0.5. From
    // (-2, 1) the main iterations stalled with the constraints unmet (0.3.0: the penalty at 1e13; 0.4.0 to 0.14: no
    // step the filter took, the trust region at its limit), and the restoration found the feasible point they then
    // converged from; with the second block's regularisation scaled to the multipliers (7) they converge without one,
    // to the published optimum, 306.5 at (0.5, 2). The restoration's own checks are on x^2 + 1 = 0 below.
    const auto c = []( const auto& x )
    {
        using T = std::remove_cvref_t< decltype( x[0] ) >;
        return std::vector< T >{ x[0] * x[1] - x[2], x[0] + x[1] * x[1] - x[3] };
    };
    const auto f = []( const auto& x )
    { return 100.0 * ( x[1] - x[0] * x[0] ) * ( x[1] - x[0] * x[0] ) + ( 1.0 - x[0] ) * ( 1.0 - x[0] ); };
    const pr::SparseProblem hs15 = pr::sparse_by_ad(
        { { .name = "x1", .upper = 0.5 },
          { .name = "x2" },
          { .name = "s1", .lower = 1.0 },
          { .name = "s2", .lower = 0.0 } },
        { { .name = "c1", .tolerance = 1e-8 }, { .name = "c2", .tolerance = 1e-8 } }, c, f );
    std::vector< pr::SqpIteration > rows;
    pr::SqpOptions options{ .optimality = 1e-8 };
    options.progress = [&rows]( const pr::SqpIteration& it ) { rows.push_back( it ); };
    const auto r = pr::minimise_sparse( hs15, vec( { -2.0, 1.0, 1.0, 0.0 } ), options );
    INFO( ( r ? "" : r.error().message ) );
    REQUIRE( r );
    std::println(
        "restoration: HS15: f {:.9f}, {} iterations ({} restoring)", r->f, r->iterations,
        r->counters.restoration_iterations );
    CHECK( r->stop == pr::SqpStop::Converged );
    CHECK( r->met );
    CHECK( std::abs( r->f - 306.5 ) < 1e-5 );
    CHECK( std::abs( r->z[0] - 0.5 ) < 1e-6 );
    CHECK( std::abs( r->z[1] - 2.0 ) < 1e-6 );
    CHECK( r->history.size() == rows.size() );

    // x^2 + 1 = 0 has no solution: the restoration finds the least violation (x = 0) and lowers it no further. Under
    // the l1 merit (0.3.0) its own iterations converged there, and the solve stopped as infeasible; under the filter
    // (12) they stall there (its Hessian without the constraints' curvature, the filter takes steps that bend its
    // constraints for small falls of the violation), and the solve stops as stalled: not converged, at the least
    // violation.
    const pr::SparseProblem none = pr::sparse_by_ad(
        { { .name = "x" } }, { { .name = "c", .target = -1.0, .tolerance = 1e-8 } },
        []( const auto& x )
        {
            using T = std::remove_cvref_t< decltype( x[0] ) >;
            return std::vector< T >{ x[0] * x[0] };
        },
        []( const auto& x ) { return x[0]; } );
    std::vector< pr::SqpIteration > restoring;
    pr::SqpOptions reported;
    reported.progress = [&restoring]( const pr::SqpIteration& it ) { restoring.push_back( it ); };
    const auto infeasible = pr::minimise_sparse( none, vec( { 2.0 } ), reported );
    REQUIRE( infeasible );
    std::println(
        "restoration: x^2 + 1 = 0: {} after {} iterations, {} restorations, x = {:.3e}",
        pr::stop_name( infeasible->stop ), infeasible->iterations, infeasible->counters.restorations,
        infeasible->z[0] );
    CHECK( ( infeasible->stop == pr::SqpStop::Infeasible || infeasible->stop == pr::SqpStop::Stalled ) );
    CHECK( !infeasible->converged );
    CHECK( !infeasible->met );
    CHECK( std::abs( infeasible->z[0] ) < 1e-3 );
    CHECK( pr::stop_name( pr::SqpStop::Infeasible ) == "infeasible" );
    CHECK( infeasible->counters.restorations >= 1 );
    CHECK( infeasible->counters.restoration_iterations >= 1 );
    // The restoration's iterations reported with the main ones, marked, numbered on from them.
    REQUIRE( !restoring.empty() );
    CHECK( std::ranges::any_of( restoring, []( const pr::SqpIteration& it ) { return it.restoration; } ) );
    CHECK( pr::sqp_line( restoring.front() ).find( "restoration" ) == std::string::npos );
    for ( std::size_t k = 1; k < restoring.size(); ++k )
    {
        CHECK( restoring[k].iteration >= restoring[k - 1].iteration );
    }
    CHECK( infeasible->history.size() == restoring.size() );
}

TEST_CASE( "Infeasible problems: a restoration cycle (16), the search's flat steps (19)", "[problem][sqp][sparse]" )
{
    // x0 + x1 = 3 and x0 x1 = b, the objective x . x. With b = 4 and no bounds there is no real solution: the least
    // violation (the l1 norm, its row factors 1 here) is at ( 2, 2 ), where x0 x1 = 4 and x0 + x1 - 3 = 1 (IPOPT's
    // answer). Until 0.21.0 the restorations took the violation from 1.42 to 1.0 and the main iterations took it back,
    // five times, the feasibility search then spent 190 iterations on steps of 5e-15, and the solve ended stalled after
    // 281 iterations at ( 1.76, 1.76 ). Now the second futile cycle in a row ends it, at the third restoration's
    // answer.
    const auto two = []( double b, double lower, double upper )
    {
        return pr::sparse_by_ad(
            { { .name = "x0", .lower = lower, .upper = upper }, { .name = "x1", .lower = lower, .upper = upper } },
            { { .name = "sum", .target = 3.0, .tolerance = 1e-8 },
              { .name = "product", .target = b, .tolerance = 1e-8 } },
            []( const auto& x )
            {
                using T = std::remove_cvref_t< decltype( x[0] ) >;
                return std::vector< T >{ x[0] + x[1], x[0] * x[1] };
            },
            []( const auto& x ) { return ( x[0] * x[0] ) + ( x[1] * x[1] ); } );
    };
    const auto no_solution = pr::minimise_sparse( two( 4.0, -inf, inf ), vec( { 1.0, 0.5 } ) );
    REQUIRE( no_solution );
    std::println(
        "infeasible: no real solution: {} after {} iterations ({} restoring, {} searching), x = ( {:.4f}, {:.4f} )",
        pr::stop_name( no_solution->stop ), no_solution->iterations, no_solution->counters.restoration_iterations,
        no_solution->counters.fallback_iterations, no_solution->z[0], no_solution->z[1] );
    CHECK( no_solution->stop == pr::SqpStop::Infeasible );
    CHECK( !no_solution->met );
    CHECK( no_solution->iterations < 100 );
    CHECK( no_solution->counters.fallback_iterations < 30 ); // the search ended by its flat steps
    CHECK( no_solution->counters.restorations == 3 );
    CHECK( std::abs( no_solution->residual[0] - 1.0 ) < 0.05 );
    CHECK( std::abs( no_solution->residual[1] ) < 0.05 );

    // With b = 0.5 within [ 0, 1 ]^2 the first step reaches the corner ( 1, 1 ), and from it the iterations stay on the
    // diagonal: the restorations end near x0 x1 = 0.5 there, ( 0.7071, 0.7071 ), the least violation along it (with the
    // start's row factors 1 and 2) and a saddle of it in the plane (( 1, 0.5 ) is lower): the second converges there
    // without meeting the constraints, infeasible.
    const auto boxed = pr::minimise_sparse( two( 0.5, 0.0, 1.0 ), vec( { 0.5, 0.5 } ) );
    REQUIRE( boxed );
    std::println(
        "infeasible: within bounds: {} after {} iterations, x = ( {:.6f}, {:.6f} )", pr::stop_name( boxed->stop ),
        boxed->iterations, boxed->z[0], boxed->z[1] );
    CHECK( boxed->stop == pr::SqpStop::Infeasible );
    CHECK( boxed->iterations < 20 );
    CHECK( std::abs( boxed->z[0] - std::sqrt( 0.5 ) ) < 1e-2 );
    CHECK( std::abs( boxed->z[0] - boxed->z[1] ) < 1e-9 ); // on the diagonal
}

TEST_CASE( "The log's stationarity counts the complementarity (section 9)", "[problem][sqp][sparse]" )
{
    // min ( x0 - 2 )^2 + ( x1 - 2 )^2 within [ 0, 1 ]^2: every residual points at a finite bound, so (17) counts each
    // in the complementarity, and the log's column read 0 throughout (until 0.21.0). At the start ( 0.5, 0.5 ) the
    // gradient is ( -3, -3 ) and each unknown is 0.5 from its upper bound: 1.5 over the gradient's size, 0.5.
    const pr::SparseProblem p = pr::sparse_by_ad(
        { { .name = "x0", .lower = 0.0, .upper = 1.0 }, { .name = "x1", .lower = 0.0, .upper = 1.0 } }, {},
        []( const auto& x )
        {
            using T = std::remove_cvref_t< decltype( x[0] ) >;
            return std::vector< T >{};
        },
        []( const auto& x ) { return ( ( x[0] - 2.0 ) * ( x[0] - 2.0 ) ) + ( ( x[1] - 2.0 ) * ( x[1] - 2.0 ) ); } );
    const auto r = pr::minimise_sparse( p, vec( { 0.5, 0.5 } ) );
    REQUIRE( r );
    CHECK( r->converged );
    REQUIRE( r->history.size() >= 2 );
    CHECK( std::abs( r->history.front().stationarity - 0.5 ) < 1e-12 );
    CHECK( r->history.back().stationarity <= 1e-6 );
    CHECK( std::abs( r->z[0] - 1.0 ) < 1e-6 );
}

TEST_CASE( "The sparse SQP's filter (12), (13)", "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    // A pair enters with its margins, ( ( 1 - 1e-5 ) theta, f - 1e-8 theta ), and the pairs it dominates leave;
    // theta_max refuses what reaches it, and is only ever lowered.
    impl::Filter filter{ 1.0 };
    CHECK( filter.acceptable( 0.5, 10.0 ) );
    CHECK( !filter.acceptable( 1.0, -10.0 ) );
    filter.add( 0.5, 2.0 );
    CHECK( filter.size() == 1 );
    CHECK( !filter.acceptable( 0.5, 2.0 ) );
    CHECK( !filter.acceptable( 0.6, 2.0 ) );
    CHECK( filter.acceptable( 0.5 * ( 1.0 - 2e-5 ), 3.0 ) );
    CHECK( filter.acceptable( 0.6, 1.9 ) );
    filter.add( 0.1, 1.0 );
    CHECK( filter.size() == 1 );
    filter.add( 0.05, 5.0 );
    CHECK( filter.size() == 2 );
    filter.cap( 2.0 );
    CHECK( filter.acceptable( 0.9, 0.0 ) );
    filter.cap( 0.2 );
    CHECK( !filter.acceptable( 0.3, -1.0 ) );
    // theta_max: twice the least violation reached, at least 1e-2.
    CHECK( impl::ceiling( 1.0 ) == 2.0 );
    CHECK( impl::ceiling( 0.0 ) == 1e-2 );

    // Away from feasibility a trial point is taken where theta or f falls enough (the filter gains the point's pair);
    // near it, where the step descends, by f's Armijo condition (the filter unchanged).
    const impl::Filter none{};
    const impl::Here infeasible{ .theta = 1.0, .f = 1.0, .theta_min = 1e-4, .descent = -1.0 };
    CHECK( impl::take( none, infeasible, 0.9, 1.5, 1.0 ) == impl::Taken::Violation );
    CHECK( impl::take( none, infeasible, 1.5, 0.9, 1.0 ) == impl::Taken::Violation );
    CHECK( impl::take( none, infeasible, 1.0, 1.0, 1.0 ) == impl::Taken::Refused );
    CHECK( impl::take( none, infeasible, std::nan( "" ), 0.0, 1.0 ) == impl::Taken::Refused );
    CHECK( impl::take( filter, infeasible, 0.3, 0.0, 1.0 ) == impl::Taken::Refused ); // above theta_max
    const impl::Here feasible{ .theta = 0.0, .f = 1.0, .theta_min = 1e-4, .descent = -1.0 };
    CHECK( impl::take( none, feasible, 1e-6, 0.5, 1.0 ) == impl::Taken::Objective );
    CHECK( impl::take( none, feasible, 0.0, 1.0, 1.0 ) == impl::Taken::Refused );
    // From a feasible point along a step that does not descend, a violation of 0 kept is no fall of it (HS70: such a
    // step taken left the pair ( 0, f ) in the filter, which refused every later point).
    const impl::Here uphill{ .theta = 0.0, .f = 1.0, .theta_min = 1e-4, .descent = 0.5 };
    CHECK( impl::take( none, uphill, 0.0, 1.5, 1.0 ) == impl::Taken::Refused );
    CHECK( impl::take( none, uphill, 0.0, 0.9, 1.0 ) == impl::Taken::Violation );
    CHECK( impl::smallest_step( uphill ) == 0.05 * 1e-5 );
}

TEST_CASE(
    "The KKT system: a factor that breaks down solves to NaN, never to uninitialised memory", "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    // W = -delta_s: with the static regularisation the only pivot is exactly 0, and the LDL^T breaks down. Eigen's
    // solve then writes nothing; the second-order corrections read what was there (found by valgrind on CUTEst's
    // A0NSDSDS, whose result depended on the process's memory layout).
    Eigen::SparseMatrix< double > w( 1, 1 );
    w.insert( 0, 0 ) = -impl::Kkt::delta_s;
    const Eigen::SparseMatrix< double > j( 0, 1 );
    impl::Kkt kkt{ w, j };
    CHECK( !kkt.factor( VectorXd::Zero( 1 ), 0.0 ) );
    CHECK( !kkt.factored() );
    CHECK( kkt.solve( vec( { 1.0 } ) ).array().isNaN().all() );
    CHECK( kkt.factor( VectorXd::Zero( 1 ), 1.0 ) );
    CHECK( kkt.factored() );
    CHECK( std::abs( kkt.solve( vec( { 1.0 } ) )[0] - 1.0 / ( 1.0 - impl::Kkt::delta_s ) ) < 1e-12 );
}

TEST_CASE(
    "The KKT system with a low-rank part: the Sherman-Morrison-Woodbury solve and Haynsworth's inertia (7)",
    "[problem][sqp][sparse][low-rank]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    // W = a sparse part + u c u^T (n 6, m 2, rank 3, c of both signs and one zero eigenvalue): the solve against the
    // dense KKT matrix's, and the inertia ( n, m ) found where the dense matrix has it and refused where it has not.
    const Eigen::Index n = 6;
    const Eigen::Index m = 2;
    Eigen::SparseMatrix< double > w( n, n );
    for ( Eigen::Index i = 0; i < n; ++i )
    {
        w.insert( i, i ) = 1.0 + 0.25 * static_cast< double >( i );
    }
    w.insert( 3, 1 ) = 0.4;
    Eigen::SparseMatrix< double > j( m, n );
    j.insert( 0, 0 ) = 1.0;
    j.insert( 0, 2 ) = -2.0;
    j.insert( 1, 3 ) = 0.5;
    j.insert( 1, 5 ) = 1.5;
    MatrixXd u( n, 3 );
    u << 0.3, -1.0, 0.2, 1.1, 0.4, -0.7, -0.5, 0.9, 0.0, 0.8, 0.1, 0.6, 0.2, -0.3, 1.2, -0.9, 0.5, 0.4;
    const auto dense = [&]( const MatrixXd& c, const VectorXd& sigma, double delta )
    {
        MatrixXd k = MatrixXd::Zero( n + m, n + m );
        k.topLeftCorner( n, n ) =
            MatrixXd( Eigen::SparseMatrix< double >( w.selfadjointView< Eigen::Lower >() ) ) + u * c * u.transpose();
        k.topLeftCorner( n, n ).diagonal() += sigma + VectorXd::Constant( n, delta );
        k.bottomLeftCorner( m, n ) = MatrixXd( j );
        k.topRightCorner( n, m ) = MatrixXd( j ).transpose();
        return k;
    };
    const auto inertia = []( const MatrixXd& k )
    {
        const VectorXd e = Eigen::SelfAdjointEigenSolver< MatrixXd >( k ).eigenvalues();
        return std::pair{ ( e.array() > 0.0 ).count(), ( e.array() < 0.0 ).count() };
    };
    const VectorXd rhs{ { 1.0, -2.0, 0.5, 3.0, -1.0, 0.25, 0.7, -0.4 } };
    const VectorXd sigma{ { 0.0, 0.5, 0.0, 0.0, 2.0, 0.0 } };
    for ( const double scale : { 0.5, -0.3, -2.0 } )
    {
        INFO( "c's scale " << scale );
        MatrixXd c{ { 1.0, 0.3, 0.0 }, { 0.3, -0.6, 0.2 }, { 0.0, 0.2, 0.8 } };
        c *= scale;
        const pr::LowRank low{ .u = u, .c = c };
        impl::Kkt kkt{ w, j, nullptr, 0.0, &low };
        const MatrixXd k = dense( c, sigma, 0.1 );
        const bool right = kkt.factor( sigma, 0.1 );
        const auto [positive, negative] = inertia( k );
        std::println(
            "low rank: c x {}: the dense matrix's inertia ( {}, {} ), the factor's verdict {}", scale, positive,
            negative, right );
        CHECK( right == ( positive == n && negative == m ) );
        const VectorXd x = kkt.solve( rhs );
        const VectorXd reference = k.fullPivLu().solve( rhs );
        CHECK( ( x - reference ).cwiseAbs().maxCoeff() < 1e-10 * reference.cwiseAbs().maxCoeff() );
        const VectorXd p = rhs.head( n );
        CHECK(
            ( kkt.curvature( p, 0.1 ) - ( k.topLeftCorner( n, n ) * p - sigma.cwiseProduct( p ) ) )
                .cwiseAbs()
                .maxCoeff() < 1e-12 );
    }
    // c singular (rank 2 of 3): its zero direction dropped.
    MatrixXd c{ { 1.0, 1.0, 0.0 }, { 1.0, 1.0, 0.0 }, { 0.0, 0.0, 0.5 } };
    const pr::LowRank low{ .u = u, .c = c };
    impl::Kkt kkt{ w, j, nullptr, 0.0, &low };
    REQUIRE( kkt.factor( sigma, 0.1 ) );
    const VectorXd reference = dense( c, sigma, 0.1 ).fullPivLu().solve( rhs );
    CHECK( ( kkt.solve( rhs ) - reference ).cwiseAbs().maxCoeff() < 1e-10 * reference.cwiseAbs().maxCoeff() );
}

TEST_CASE(
    "The fallback's best feasible point: the objective first, ties by stationarity (19)", "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    const impl::Feasible best{ .z = vec( { 0.0 } ), .f = 100.0, .stationarity = 1e-3 };
    // A lower objective by more than the tie (1e-6 relative to | f | = 100: 1e-4) wins whatever its stationarity.
    CHECK( impl::better( 99.9998, 1.0, best, 1e-6 ) );
    // Within the tie, the more stationary wins; a higher objective beyond it never does.
    CHECK( impl::better( 100.00005, 1e-7, best, 1e-6 ) );
    CHECK( !impl::better( 100.00005, 1e-2, best, 1e-6 ) );
    CHECK( !impl::better( 100.001, 1e-9, best, 1e-6 ) );
}

TEST_CASE( "The KKT system's second block's regularisation for the multipliers' size (7)", "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    CHECK( impl::Kkt::delta_c_for( 0.0 ) == 1e-8 );
    CHECK( impl::Kkt::delta_c_for( 1.0 ) == 1e-8 );
    CHECK( std::abs( impl::Kkt::delta_c_for( 100.0 ) - 1e-10 ) < 1e-24 );
    CHECK( impl::Kkt::delta_c_for( 1e6 ) == 1e-10 );
    CHECK( std::abs( impl::Kkt::delta_c_for( 10.0 ) - 1e-9 ) < 1e-23 );
    // A size that is not finite (a failed QP's multipliers): 1e-8, so that a factor of the right inertia exists.
    CHECK( impl::Kkt::delta_c_for( std::numeric_limits< double >::quiet_NaN() ) == 1e-8 );
    CHECK( impl::Kkt::delta_c_for( inf ) == 1e-8 );
}

TEST_CASE( "The KKT system's second block's regularisation beside a diagonal W's size (7)", "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    // The same beside a (positive diagonal) W of unit size or less, the base over the size above it.
    CHECK( impl::Kkt::delta_c_beside( 1e-8, 0.0 ) == 1e-8 );
    CHECK( impl::Kkt::delta_c_beside( 1e-8, 1.0 ) == 1e-8 );
    CHECK( std::abs( impl::Kkt::delta_c_beside( 1e-8, 1e3 ) - 1e-11 ) < 1e-25 );
    CHECK( std::abs( impl::Kkt::delta_c_beside( 1e-10, 1e4 ) - 1e-14 ) < 1e-28 );
    CHECK( impl::Kkt::delta_c_beside( 1e-8, std::numeric_limits< double >::quiet_NaN() ) == 1e-8 );
    // A chain of 200 steps x_{j+1} - x_j = d under kappa / 2 sum x_j^2, from x = 0: a convex QP, one iteration. The
    // steps' Jacobian has singular values down to pi / 201, so that J H^-1 J^T has eigenvalues down to 2.4e-4 / kappa:
    // beside kappa = 1e8 a regularisation of 1e-8 (1e-10 once the steps are seen to leave the constraints unmet)
    // outweighs the smooth part of the steps' residuals, refinement no longer takes it out, and each iteration took a
    // few per cent of it (until 0.23.0: not converged in 200 iterations; at kappa = 1e4, x to 2e-10 only).
    constexpr Eigen::Index steps = 200;
    constexpr double d = 1e-3;
    for ( const double kappa : { 1.0, 1e4, 1e8 } )
    {
        pr::SparseProblem p{ .variables = std::vector< pr::Variable >(
                                 static_cast< std::size_t >( steps ) + 1, pr::Variable{ .name = "x" } ),
                             .constraints = std::vector< pr::Constraint >(
                                 static_cast< std::size_t >( steps ),
                                 pr::Constraint{ .name = "step", .target = d, .tolerance = 1e-10 } ) };
        p.objective = [kappa]( const VectorXd& z ) -> std::expected< pr::ObjectiveValue, lunopt::Error >
        { return pr::ObjectiveValue{ .f = 0.5 * kappa * z.squaredNorm(), .gradient = kappa * z }; };
        p.values = []( const VectorXd& z ) -> std::expected< VectorXd, lunopt::Error >
        { return VectorXd{ z.tail( steps ) - z.head( steps ) }; };
        p.derivatives = []( const VectorXd& z ) -> std::expected< pr::SparseEvaluation, lunopt::Error >
        {
            pr::SparseMatrix j( steps, steps + 1 );
            j.reserve( Eigen::VectorXi::Constant( steps + 1, 2 ) );
            for ( Eigen::Index i = 0; i < steps; ++i )
            {
                j.insert( i, i ) = -1.0;
                j.insert( i, i + 1 ) = 1.0;
            }
            j.makeCompressed();
            return pr::SparseEvaluation{ .g = z.tail( steps ) - z.head( steps ), .jacobian = j };
        };
        p.hessian = [kappa](
                        const VectorXd& z, double sigma,
                        const VectorXd& ) -> std::expected< pr::SparseMatrix, lunopt::Error >
        {
            pr::SparseMatrix w( z.size(), z.size() );
            w.setIdentity();
            w *= sigma * kappa;
            return w;
        };
        const auto r = pr::minimise_sparse( p, VectorXd::Zero( steps + 1 ), { .optimality = 1e-9 } );
        INFO( ( r ? std::string{} : r.error().message ) );
        REQUIRE( r );
        CHECK( r->converged );
        CHECK( r->iterations <= 2 );
        double worst = 0.0;
        for ( Eigen::Index j = 0; j <= steps; ++j )
        {
            worst = std::max( worst, std::abs( r->z[j] - ( d * ( static_cast< double >( j ) - ( 0.5 * steps ) ) ) ) );
        }
        std::println(
            "a chain of {} steps beside a Hessian of {:.0e}: {} iterations, x within {:.2e}", steps, kappa,
            r->iterations, worst );
        CHECK( worst < 1e-12 );
    }
}

TEST_CASE(
    "The Hessian's weights: the step's multipliers, or the least-squares ones (section 7)", "[problem][sqp][sparse]" )
{
    // min | x - a |^2 on a sphere and the surface x0 + x1 x2 = 1, from a start off both: the Hessian's calls recorded.
    struct Call
    {
        VectorXd z;
        double sigma;
        VectorXd y;
    };
    const auto gradient = []( const VectorXd& z ) { return VectorXd{ 2.0 * ( z - vec( { 2.0, 0.5, -1.0 } ) ) }; };
    const auto jacobian = []( const VectorXd& z )
    {
        MatrixXd j( 2, 3 );
        j << 2.0 * z[0], 2.0 * z[1], 2.0 * z[2], 1.0, z[2], z[1];
        return j;
    };
    const auto problem = [&]( std::shared_ptr< std::vector< Call > > calls )
    {
        pr::SparseProblem p{ .variables = std::vector< pr::Variable >( 3, pr::Variable{ .name = "x" } ),
                             .constraints = {
                                 pr::Constraint{ .name = "sphere", .target = 4.0, .tolerance = 1e-10 },
                                 pr::Constraint{ .name = "surface", .target = 1.0, .tolerance = 1e-10 } } };
        p.objective = [gradient]( const VectorXd& z ) -> std::expected< pr::ObjectiveValue, lunopt::Error >
        {
            const VectorXd g = gradient( z );
            return pr::ObjectiveValue{ .f = 0.25 * g.squaredNorm(), .gradient = g };
        };
        p.values = []( const VectorXd& z ) -> std::expected< VectorXd, lunopt::Error >
        { return vec( { z.squaredNorm(), z[0] + ( z[1] * z[2] ) } ); };
        p.derivatives = [jacobian]( const VectorXd& z ) -> std::expected< pr::SparseEvaluation, lunopt::Error >
        {
            return pr::SparseEvaluation{ .g = vec( { z.squaredNorm(), z[0] + ( z[1] * z[2] ) } ),
                                         .jacobian = jacobian( z ).sparseView() };
        };
        p.hessian = [calls = std::move( calls )](
                        const VectorXd& z, double sigma,
                        const VectorXd& y ) -> std::expected< pr::SparseMatrix, lunopt::Error >
        {
            calls->push_back( { .z = z, .sigma = sigma, .y = y } );
            MatrixXd w = 2.0 * ( sigma + y[0] ) * MatrixXd::Identity( 3, 3 );
            w( 2, 1 ) += y[1];
            w( 1, 2 ) += y[1];
            return pr::SparseMatrix{ w.sparseView() };
        };
        return p;
    };
    const VectorXd start = vec( { 3.0, 2.0, 1.0 } );
    // The least-squares multipliers at a call's point, in the solver's unit scales: min | sigma grad f + J^T y |.
    const auto off = [&]( const Call& c )
    {
        const MatrixXd j = jacobian( c.z );
        const VectorXd y = -( j * j.transpose() ).ldlt().solve( j * ( c.sigma * gradient( c.z ) ) );
        return ( c.y - y ).cwiseAbs().maxCoeff() / std::max( y.cwiseAbs().maxCoeff(), 1e-12 );
    };
    double step = 0.0;
    double least = 0.0;
    for ( const bool least_squares : { false, true } )
    {
        auto calls = std::make_shared< std::vector< Call > >();
        pr::SparseProblem p = problem( calls );
        p.weights = least_squares ? pr::HessianWeights::LeastSquares : pr::HessianWeights::Step;
        const auto r = pr::minimise_sparse( p, start, { .optimality = 1e-9 } );
        INFO( ( r ? std::string{} : r.error().message ) );
        REQUIRE( r );
        CHECK( r->converged );
        REQUIRE( calls->size() >= 3 );
        double worst = 0.0;
        for ( const Call& c : *calls )
        {
            worst = std::max( worst, off( c ) );
        }
        ( least_squares ? least : step ) = worst;
        std::println(
            "the Hessian's weights, {}: {} iterations, {} Hessians, off the least-squares multipliers by {:.1e} of "
            "them "
            "at most",
            least_squares ? "least squares" : "the step's", r->iterations, calls->size(), worst );
    }
    // Asked for, every call's weights are the least-squares multipliers there; the step's are not, off the optimum.
    CHECK( least < 1e-6 );
    CHECK( step > 1e-3 );
    // The limited-memory BFGS asks for the least-squares ones; the other updates take the step's.
    for ( const auto update : { pr::QuasiNewtonUpdate::SymmetricRankOne, pr::QuasiNewtonUpdate::DampedBfgs,
                                pr::QuasiNewtonUpdate::LimitedBfgs } )
    {
        const auto q = pr::with_hessian_by_updates(
            problem( std::make_shared< std::vector< Call > >() ), pr::QuasiNewtonOptions{ .update = update } );
        REQUIRE( q );
        CHECK( ( q->weights == pr::HessianWeights::LeastSquares ) == ( update == pr::QuasiNewtonUpdate::LimitedBfgs ) );
    }
}

TEST_CASE( "The unknowns of large starts scaled by their size (2)", "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    // min ( x - 4e5 )^2 / 1e10 + ( y - 1 )^2  s.t.  x / 1e5 + y = 5: x* = 4e5 + 2e10 t, y* = 1 + t with
    // 2e10 t / 1e5 + 1 + t = 1, so t = 0 and x* = 4e5, y* = 1.
    pr::SparseProblem p{ .variables = { { .name = "x", .lower = 1e5, .upper = 1e6 }, { .name = "y" } },
                         .constraints = { { .name = "c", .target = 5.0, .tolerance = 1e-10 } } };
    p.objective = []( const VectorXd& z ) -> std::expected< pr::ObjectiveValue, pr::Error >
    {
        const double dx = z[0] - 4e5;
        const double dy = z[1] - 1.0;
        return pr::ObjectiveValue{ .f = dx * dx / 1e10 + dy * dy, .gradient = vec( { 2.0 * dx / 1e10, 2.0 * dy } ) };
    };
    p.values = []( const VectorXd& z ) -> std::expected< VectorXd, pr::Error > { return vec( { z[0] / 1e5 + z[1] } ); };
    p.derivatives = []( const VectorXd& z ) -> std::expected< pr::SparseEvaluation, pr::Error >
    {
        pr::SparseMatrix j( 1, 2 );
        j.insert( 0, 0 ) = 1e-5;
        j.insert( 0, 1 ) = 1.0;
        return pr::SparseEvaluation{ .g = vec( { z[0] / 1e5 + z[1] } ), .jacobian = j };
    };
    p.hessian = []( const VectorXd&, double sigma, const VectorXd& ) -> std::expected< pr::SparseMatrix, pr::Error >
    {
        pr::SparseMatrix w( 2, 2 );
        w.insert( 0, 0 ) = sigma * 2.0 / 1e10;
        w.insert( 1, 1 ) = sigma * 2.0;
        return w;
    };
    // Which unknowns: x (scale 1, its start 2e5) takes 2e5; y (its start 3) is left; a start beyond the bounds is
    // clipped into them first; a scale the problem gives is never changed; none at all where no unknown is large.
    const auto scaled = impl::large_starts_scaled( p, vec( { 2e5, 3.0 } ), 1e5 );
    const auto clipped = impl::large_starts_scaled( p, vec( { 5e6, 3.0 } ), 1e5 );
    REQUIRE( scaled.has_value() );
    REQUIRE( clipped.has_value() );
    if ( !scaled || !clipped )
    {
        return;
    }
    CHECK( scaled->variables[0].scale == 2e5 );
    CHECK( scaled->variables[1].scale == 1.0 );
    CHECK( clipped->variables[0].scale == 1e6 );
    CHECK( !impl::large_starts_scaled( p, vec( { 2e5, 3.0 } ), 1e6 ) );
    CHECK( !impl::large_starts_scaled( p, vec( { 2e5, 3.0 } ), inf ) );
    pr::SparseProblem given = p;
    given.variables[0].scale = 10.0;
    CHECK( !impl::large_starts_scaled( given, vec( { 2e5, 3.0 } ), 1e5 ) );
    // Scaled, the answer in the problem's own units in a few iterations. Unscaled, x's curvature in the objective's
    // scale (2e-10 / 8) is below the static regularisation 1e-8 (7), which then acts as a trust region: x crawls toward
    // 4e5 a few hundred an iteration and is far from it after 200 (CUTEst's HYDROELS, in two unknowns).
    const auto r = pr::minimise_sparse( p, vec( { 2e5, 3.0 } ) );
    REQUIRE( r );
    CHECK( r->converged );
    CHECK( r->iterations <= 10 );
    CHECK( std::abs( r->z[0] - 4e5 ) < 1e-3 );
    CHECK( std::abs( r->z[1] - 1.0 ) < 1e-8 );
    const auto unscaled = pr::minimise_sparse( p, vec( { 2e5, 3.0 } ), { .scale_large_starts = inf } );
    REQUIRE( unscaled );
    CHECK( !unscaled->converged );
    CHECK( std::abs( unscaled->z[0] - 4e5 ) > 1e4 );
}

TEST_CASE( "The time limit: its deadline, and the best feasible point met at it", "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    const auto now = impl::Clock::now();
    CHECK( impl::deadline_of( now, inf ) == impl::Clock::time_point::max() );
    CHECK( impl::deadline_of( now, std::numeric_limits< double >::quiet_NaN() ) == impl::Clock::time_point::max() );
    CHECK( !impl::past( impl::Clock::time_point::max() ) );
    CHECK( impl::seconds_to( impl::Clock::time_point::max() ) == inf );
    CHECK( impl::past( impl::deadline_of( now, 0.0 ) ) );
    CHECK( impl::seconds_to( impl::deadline_of( now, 0.0 ) ) == 0.0 );
    CHECK( impl::seconds_to( impl::deadline_of( impl::Clock::now(), 3600.0 ) ) > 3500.0 );

    // min ( x - 2 )^2  s.t.  x^2 = 1 (x* = 1): a limit of 0 ends the iterations before the first, at the start, stop
    // "time" (met or not as the start is).
    pr::SparseProblem p{ .variables = { { .name = "x" } }, .constraints = { { .name = "c", .target = 1.0 } } };
    p.objective = []( const VectorXd& z ) -> std::expected< pr::ObjectiveValue, pr::Error >
    { return pr::ObjectiveValue{ .f = ( z[0] - 2.0 ) * ( z[0] - 2.0 ), .gradient = vec( { 2.0 * ( z[0] - 2.0 ) } ) }; };
    p.values = []( const VectorXd& z ) -> std::expected< VectorXd, pr::Error > { return vec( { z[0] * z[0] } ); };
    p.derivatives = []( const VectorXd& z ) -> std::expected< pr::SparseEvaluation, pr::Error >
    {
        pr::SparseMatrix j( 1, 1 );
        j.insert( 0, 0 ) = 2.0 * z[0];
        return pr::SparseEvaluation{ .g = vec( { z[0] * z[0] } ), .jacobian = j };
    };
    p.hessian = []( const VectorXd&, double sigma, const VectorXd& y ) -> std::expected< pr::SparseMatrix, pr::Error >
    {
        pr::SparseMatrix w( 1, 1 );
        w.insert( 0, 0 ) = 2.0 * sigma + 2.0 * y[0];
        return w;
    };
    for ( const double x0 : { -1.0, 3.0 } )
    {
        const auto r = pr::minimise_sparse( p, vec( { x0 } ), { .max_seconds = 0.0 } );
        REQUIRE( r );
        CHECK( r->stop == pr::SqpStop::Time );
        CHECK( r->iterations == 0 );
        CHECK( r->z[0] == x0 );
        CHECK( r->met == ( x0 == -1.0 ) );
    }
    const auto unlimited = pr::minimise_sparse( p, vec( { 3.0 } ) );
    REQUIRE( unlimited );
    CHECK( unlimited->converged );
    CHECK( std::abs( unlimited->z[0] - 1.0 ) < 1e-9 );
    CHECK( pr::stop_name( pr::SqpStop::Time ) == "time" );

    // At the limit, the last point (x = 3, not met) gives way to the best feasible point met (x = -1, with its
    // multipliers); a last point that meets the constraints and is better stays.
    pr::SqpResult out;
    auto started = impl::start( p, vec( { 3.0 } ), {}, out );
    REQUIRE( started );
    if ( !started )
    {
        return;
    }
    impl::Point at = started->at;
    const std::optional< impl::Feasible > best = impl::Feasible{
        .z = vec( { -1.0 } ), .f = 9.0 / started->scaling.s.objective, .stationarity = 0.5, .lambda = vec( { 3.0 } )
    };
    REQUIRE( impl::at_time_limit( p, started->scaling, {}, best, at, out ) );
    CHECK( out.stop == pr::SqpStop::Time );
    CHECK( at.z[0] == -1.0 );
    CHECK( out.multipliers[0] == 3.0 );
    impl::Point feasible = started->at;
    auto there = impl::values_at( p, started->scaling, vec( { 1.0 } ), out.evaluations );
    REQUIRE( there );
    if ( !there )
    {
        return;
    }
    feasible = *there;
    out.stationarity = 0.0;
    REQUIRE( impl::at_time_limit( p, started->scaling, {}, best, feasible, out ) );
    CHECK( feasible.z[0] == 1.0 );
}

TEST_CASE( "The convergence test's measures (17): the bounds' multipliers the point implies", "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    impl::Point at;
    at.z = vec( { 0.5, 2.0, 1.0, 7.0 } );
    at.f = 4.0;
    at.grad = vec( { 2.0, -1.0, -0.5, 1e-7 } );
    at.j = Eigen::SparseMatrix< double >( 0, 4 );
    lunopt::detail::sqp_impl::Scales s;
    s.lower = vec( { 0.0, -inf, 0.0, 7.0 } );
    s.upper = vec( { 1.0, 3.0, inf, 9.0 } );
    // r = grad (no constraints): r_0 > 0 held by the lower bound 0.5 away (complementarity 1), r_1 < 0 by the upper 1
    // away (1), r_2 < 0 by no bound (an infinite upper one: stationarity 0.5, relative to the gradient's 2), r_3 > 0 by
    // the lower bound the unknown is on (0).
    const impl::Optimality o = impl::optimality_at( at, s, VectorXd::Zero( 0 ) );
    CHECK( std::abs( o.complementarity - 1.0 ) < 1e-15 );
    CHECK( o.held == 0.0 );
    CHECK( std::abs( o.stationarity - 0.25 ) < 1e-15 );
    CHECK( !impl::kkt_point( o, at, 1e-6 ) );
    // A KKT point: every row held by a bound the unknown is on, or met within the tolerance relative to the gradient's
    // size.
    at.z = vec( { 0.0, 3.0, 1.0, 7.0 } );
    at.grad = vec( { 2.0, -1.0, 0.0, 1e-7 } );
    CHECK( impl::kkt_point( impl::optimality_at( at, s, VectorXd::Zero( 0 ) ), at, 1e-6 ) );
    at.z[0] = 0.9e-6; // on its bound (within 1e-6): 2 x 0.9e-6 below 1e-6 x 2
    CHECK( impl::kkt_point( impl::optimality_at( at, s, VectorXd::Zero( 0 ) ), at, 1e-6 ) );
    at.z[0] = 1.1e-6;
    CHECK( !impl::kkt_point( impl::optimality_at( at, s, VectorXd::Zero( 0 ) ), at, 1e-6 ) );
    // The floor, 1e-9: on a bound as it is; off it relative to the objective's size (at most 1e-9), so that an
    // objective fallen far below its start does not stop far from its bounds.
    at.grad = vec( { 5e-4, 0.0, 0.0, 0.0 } );
    at.z[0] = 0.9e-6; // on its bound: 4.5e-10
    const impl::Optimality on = impl::optimality_at( at, s, VectorXd::Zero( 0 ) );
    CHECK( std::abs( on.held - 4.5e-10 ) < 1e-22 );
    CHECK( impl::kkt_point( on, at, 1e-8 ) );
    at.z[0] = 1.5e-6; // off it: 7.5e-10
    const impl::Optimality off = impl::optimality_at( at, s, VectorXd::Zero( 0 ) );
    CHECK( std::abs( off.complementarity - 7.5e-10 ) < 1e-22 );
    CHECK( impl::kkt_point( off, at, 1e-8 ) );
    at.f = 1e-3;
    CHECK( !impl::kkt_point( off, at, 1e-8 ) );
    CHECK( impl::kkt_point( on, at, 1e-8 ) );
}

TEST_CASE(
    "The KKT system refactored with other Sigma and delta solves as one assembled afresh, to the bit (7)",
    "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    // W with a coupling and no entry on one diagonal (unknown 2), J of two rows: the second factor of one system (its
    // ordering kept, the diagonal's values replaced) against a system that only ever had that factor.
    Eigen::SparseMatrix< double > w( 4, 4 );
    w.insert( 0, 0 ) = 2.0;
    w.insert( 1, 0 ) = 0.3;
    w.insert( 1, 1 ) = 1.5;
    w.insert( 3, 1 ) = -0.7;
    w.insert( 3, 3 ) = 0.9;
    Eigen::SparseMatrix< double > j( 2, 4 );
    j.insert( 0, 0 ) = 1.0;
    j.insert( 0, 2 ) = 3.0;
    j.insert( 1, 1 ) = -2.0;
    j.insert( 1, 3 ) = 0.5;
    w.makeCompressed();
    j.makeCompressed();
    const VectorXd rhs = vec( { 1.0, -2.0, 0.5, 3.0, 0.25, -1.0 } );
    const VectorXd sigma = vec( { 0.0, 1e3, 7.0, 1e-6 } );
    impl::Kkt twice{ w, j };
    CHECK( twice.factor( VectorXd::Zero( 4 ), 0.1 ) );
    CHECK( twice.factor( sigma, 2.5 ) );
    impl::Kkt once{ w, j };
    CHECK( once.factor( sigma, 2.5 ) );
    const VectorXd a = twice.solve( rhs );
    const VectorXd b = once.solve( rhs );
    CHECK( ( a.array() == b.array() ).all() );
}

TEST_CASE(
    "The bounds' interior point from a floor: a raised trust region shortens a bounded step (10), (11)",
    "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    // min -10 p + 1/2 p ( W + delta ) p, -1 <= p <= 1, W = 0: from no regularisation the bound holds the step at 1;
    // from delta = 20 (a raised trust region) it is 10 / 20 = 0.5, inside the bounds.
    Eigen::SparseMatrix< double > w( 1, 1 );
    w.insert( 0, 0 ) = 0.0;
    const Eigen::SparseMatrix< double > j( 0, 1 );
    const VectorXd lo = vec( { -1.0 } );
    const VectorXd hi = vec( { 1.0 } );
    const VectorXd grad = vec( { -10.0 } );
    const VectorXd none( 0 );
    for ( const double floor : { 0.0, 20.0 } )
    {
        impl::Kkt kkt{ w, j };
        impl::InteriorPoint ip{ kkt, lo, hi, floor };
        const impl::Step step =
            ip.solve( grad, none, impl::Step{ .p = vec( { 0.0 } ), .lambda = none, .nu = vec( { 0.0 } ) } );
        std::println( "interior point: from delta {}: p = {:.10f}", floor, step.p[0] );
        CHECK( step.converged );
        CHECK( ip.delta() == floor );
        CHECK( std::abs( step.p[0] - ( floor > 0.0 ? 0.5 : 1.0 ) ) < 1e-8 );
    }
}

TEST_CASE(
    "The QP on the bounds the last one held: its answer where they still hold, none where not (9)",
    "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    // min -10 p0 - p1 + 1/2 ( p0^2 + 2 p1^2 ), p0 + p1 = 0.5, -1 <= p <= 1: p0 = 10 / 3 without the bounds, so p0 = 1
    // on its upper bound, p1 = -0.5 free, lambda = 2 (2 p1 - 1 + lambda = 0), p0's multiplier 1 - 10 + 2 = -7 (the
    // upper's 7).
    Eigen::SparseMatrix< double > w( 2, 2 );
    w.insert( 0, 0 ) = 1.0;
    w.insert( 1, 1 ) = 2.0;
    Eigen::SparseMatrix< double > j( 1, 2 );
    j.insert( 0, 0 ) = 1.0;
    j.insert( 0, 1 ) = 1.0;
    w.makeCompressed();
    j.makeCompressed();
    const VectorXd grad = vec( { -10.0, -1.0 } );
    const VectorXd c = vec( { -0.5 } );
    const VectorXd lo = vec( { -1.0, -1.0 } );
    const VectorXd hi = vec( { 1.0, 1.0 } );
    impl::Kkt kkt{ w, j };
    impl::InteriorPoint ip{ kkt, lo, hi };
    const impl::Step interior = ip.solve(
        grad, c, impl::Step{ .p = vec( { 0.0, 0.0 } ), .lambda = vec( { 0.0 } ), .nu = vec( { 0.0, 0.0 } ) } );
    REQUIRE( interior.converged );
    const impl::Sides sides = impl::held_sides( interior.p, interior.nu, lo, hi );
    CHECK( sides[0] == 1 );
    CHECK( sides[1] == 0 );
    const auto answer = impl::on_sides( kkt, 0.0, grad, c, lo, hi, sides );
    REQUIRE( answer.has_value() );
    if ( !answer )
    {
        return;
    }
    const impl::Step& held = *answer;
    std::println(
        "held bounds: p = ( {:.12f}, {:.12f} ), lambda {:.12f}, nu0 {:.12f}", held.p[0], held.p[1], held.lambda[0],
        held.nu[0] );
    CHECK( held.p[0] == 1.0 );
    CHECK( std::abs( held.p[1] + 0.5 ) < 1e-12 );
    CHECK( std::abs( held.lambda[0] - 2.0 ) < 1e-10 );
    CHECK( std::abs( held.nu[0] + 7.0 ) < 1e-10 );
    CHECK( held.nu[1] == 0.0 );
    CHECK( ( held.p - interior.p ).cwiseAbs().maxCoeff() < 1e-8 );
    // p0 on its lower bound: p1 = 1.5 beyond its own; no bound held: p0 = 10 / 3 beyond its upper.
    impl::Sides lower( 2 );
    lower << -1, 0;
    CHECK( !impl::on_sides( kkt, 0.0, grad, c, lo, hi, lower ).has_value() );
    CHECK( !impl::on_sides( kkt, 0.0, grad, c, lo, hi, impl::Sides::Zero( 2 ) ).has_value() );
    // Only p1 held at its lower bound: p0 = 1.5 beyond its bound.
    impl::Sides other( 2 );
    other << 0, -1;
    CHECK( !impl::on_sides( kkt, 0.0, grad, c, lo, hi, other ).has_value() );
}

TEST_CASE( "The interior point ended on the bounds it has found, by one factor (10)", "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    // The QP of the test of (9) above: the interior point stops on p0's upper bound as soon as its iterates hold it
    // twice running, with the exact answer, in fewer factors than to mu = 1e-10.
    Eigen::SparseMatrix< double > w( 2, 2 );
    w.insert( 0, 0 ) = 1.0;
    w.insert( 1, 1 ) = 2.0;
    Eigen::SparseMatrix< double > j( 1, 2 );
    j.insert( 0, 0 ) = 1.0;
    j.insert( 0, 1 ) = 1.0;
    w.makeCompressed();
    j.makeCompressed();
    const VectorXd grad = vec( { -10.0, -1.0 } );
    const VectorXd c = vec( { -0.5 } );
    const VectorXd lo = vec( { -1.0, -1.0 } );
    const VectorXd hi = vec( { 1.0, 1.0 } );
    pr::SqpCounters counters;
    impl::Kkt kkt{ w, j, &counters };
    impl::InteriorPoint ip{ kkt, lo, hi };
    const impl::Step step = ip.solve(
        grad, c, impl::Step{ .p = vec( { 0.0, 0.0 } ), .lambda = vec( { 0.0 } ), .nu = vec( { 0.0, 0.0 } ) } );
    std::println(
        "interior point ended: crossed {}, {} factors, p = ( {:.12f}, {:.12f} )", ip.crossed(), counters.factors,
        step.p[0], step.p[1] );
    CHECK( ip.crossed() );
    CHECK( step.converged );
    CHECK( step.p[0] == 1.0 );
    CHECK( std::abs( step.p[1] + 0.5 ) < 1e-12 );
    CHECK( std::abs( step.nu[0] + 7.0 ) < 1e-10 );
}

TEST_CASE( "The interior point's floor once a restoration has failed (10), (16)", "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    // No floor until a restoration has failed (0.4.1's rule); after, the trust region's (11) on a retry at a point that
    // does not meet the constraints (0.5.0's).
    CHECK( impl::interior_floor( 1, false, 5.0, false ) == 0.0 );
    CHECK( impl::interior_floor( 0, false, 5.0, true ) == 0.0 );
    CHECK( impl::interior_floor( 1, true, 5.0, true ) == 0.0 );
    CHECK( impl::interior_floor( 1, false, 5.0, true ) == 5.0 );
}

TEST_CASE( "A value that is not finite refuses the point (0.9.0)", "[problem][sqp][sparse]" )
{
    // min exp( x ) - 2 x (x* = ln 2), its objective NaN beyond x = 2 (an evaluation that breaks down): at the start the
    // solve's error, at a trial point a shorter step. Found by the Python bindings' tests: a NaN objective at the start
    // "converged" in no iteration.
    const auto problem = []( double beyond )
    {
        pr::SparseProblem p{ .variables = { { .name = "x" } } };
        p.objective = [beyond]( const VectorXd& z ) -> std::expected< pr::ObjectiveValue, pr::Error >
        {
            if ( z[0] > beyond )
            {
                const double nan = std::numeric_limits< double >::quiet_NaN();
                return pr::ObjectiveValue{ .f = nan, .gradient = VectorXd::Constant( 1, nan ) };
            }
            return pr::ObjectiveValue{ .f = std::exp( z[0] ) - 2.0 * z[0],
                                       .gradient = VectorXd::Constant( 1, std::exp( z[0] ) - 2.0 ) };
        };
        p.values = []( const VectorXd& ) -> std::expected< VectorXd, pr::Error > { return VectorXd( 0 ); };
        p.derivatives = []( const VectorXd& ) -> std::expected< pr::SparseEvaluation, pr::Error >
        { return pr::SparseEvaluation{ .g = VectorXd( 0 ), .jacobian = pr::SparseMatrix( 0, 1 ) }; };
        p.hessian = []( const VectorXd& z, double sigma,
                        const VectorXd& ) -> std::expected< pr::SparseMatrix, pr::Error >
        {
            pr::SparseMatrix w( 1, 1 );
            w.insert( 0, 0 ) = sigma * std::exp( z[0] );
            return w;
        };
        return p;
    };
    CHECK( !pr::minimise_sparse( problem( -10.0 ), vec( { 0.0 } ) ) );
    const auto r = pr::minimise_sparse( problem( 2.0 ), vec( { -6.0 } ), { .warm = true } );
    REQUIRE( r );
    CHECK( r->converged );
    CHECK( std::abs( r->z[0] - std::log( 2.0 ) ) < 1e-7 );
}

// The Hessian by differences (differences.hpp; docs/algorithm.md section 7, (D1) to (D4)).
namespace
{

// The lower triangle of a full matrix's pattern, ones.
pr::SparseMatrix lower_pattern( const MatrixXd& a )
{
    pr::SparseMatrix out( a.rows(), a.cols() );
    for ( Eigen::Index j = 0; j < a.cols(); ++j )
    {
        for ( Eigen::Index i = j; i < a.rows(); ++i )
        {
            if ( a( i, j ) != 0.0 || a( j, i ) != 0.0 )
            {
                out.insert( i, j ) = 1.0;
            }
        }
    }
    out.makeCompressed();
    return out;
}

// The quadratic 1/2 z^T A z, its Hessian A, as a problem without constraints or Hessian.
pr::SparseProblem quadratic( const MatrixXd& a )
{
    pr::SparseProblem p{ .variables = std::vector< pr::Variable >(
                             static_cast< std::size_t >( a.cols() ), pr::Variable{ .name = "z" } ) };
    p.objective = [a]( const VectorXd& z ) -> std::expected< pr::ObjectiveValue, pr::Error >
    { return pr::ObjectiveValue{ .f = 0.5 * z.dot( a * z ), .gradient = a * z }; };
    p.values = []( const VectorXd& ) -> std::expected< VectorXd, pr::Error > { return VectorXd( 0 ); };
    p.derivatives = [n = a.cols()]( const VectorXd& ) -> std::expected< pr::SparseEvaluation, pr::Error >
    { return pr::SparseEvaluation{ .g = VectorXd( 0 ), .jacobian = pr::SparseMatrix( 0, n ) }; };
    return p;
}

// A band of half-width `width` with, where `arrow`, unknown n - 1 coupled to every other (a transfer's duration).
MatrixXd band( Eigen::Index n, Eigen::Index width, bool arrow )
{
    MatrixXd a = MatrixXd::Zero( n, n );
    for ( Eigen::Index i = 0; i < n; ++i )
    {
        for ( Eigen::Index j = std::max( Eigen::Index{ 0 }, i - width ); j <= std::min( n - 1, i + width ); ++j )
        {
            a( i, j ) = 1.0 / static_cast< double >( 1 + i + 2 * j ) + ( i == j ? 4.0 : 0.0 );
        }
    }
    if ( arrow )
    {
        for ( Eigen::Index i = 0; i < n; ++i )
        {
            a( i, n - 1 ) = a( n - 1, i ) = 0.25 + 0.01 * static_cast< double >( i );
        }
    }
    return MatrixXd( 0.5 * ( a + a.transpose() ) );
}

// The minimum-time double integrator by trapezoids: x' = v, v' = u, |u| <= 1, from rest at 0 to rest at 1, its
// duration T an unknown in every defect. Unknowns ( x, v, u ) a point, then T; constraints: the start, the end, then
// per interval the defects x_b - x_a - T h / 2 ( v_a + v_b ) and v_b - v_a - T h / 2 ( u_a + u_b ).
struct MinimumTime
{
    std::size_t n; // intervals

    [[nodiscard]] std::size_t unknowns() const { return ( 3 * ( n + 1 ) ) + 1; }

    [[nodiscard]] pr::SparseProblem problem() const
    {
        std::vector< pr::Variable > variables;
        for ( std::size_t k = 0; k <= n; ++k )
        {
            variables.push_back( { .name = std::format( "x{}", k ) } );
            variables.push_back( { .name = std::format( "v{}", k ) } );
            variables.push_back( { .name = std::format( "u{}", k ), .lower = -1.0, .upper = 1.0 } );
        }
        variables.push_back( { .name = "T", .lower = 0.1, .upper = 10.0 } );
        const std::size_t m = 4 + ( 2 * n );
        const std::vector< pr::Constraint > constraints( m, pr::Constraint{ .name = "c", .tolerance = 1e-10 } );
        const std::size_t intervals = n;
        const auto g = [intervals]( const auto& z )
        {
            using T = std::remove_cvref_t< decltype( z[0] ) >;
            const auto at = [&z]( std::size_t k, std::size_t c ) -> const T& { return z[( 3 * k ) + c]; };
            const T& duration = z[3 * ( intervals + 1 )];
            const double h = 1.0 / static_cast< double >( intervals );
            std::vector< T > out{ at( 0, 0 ), at( 0, 1 ), at( intervals, 0 ) - 1.0, at( intervals, 1 ) };
            for ( std::size_t k = 0; k < intervals; ++k )
            {
                out.push_back( at( k + 1, 0 ) - at( k, 0 ) - duration * ( 0.5 * h ) * ( at( k, 1 ) + at( k + 1, 1 ) ) );
                out.push_back( at( k + 1, 1 ) - at( k, 1 ) - duration * ( 0.5 * h ) * ( at( k, 2 ) + at( k + 1, 2 ) ) );
            }
            return out;
        };
        const auto f = [intervals]( const auto& z ) { return z[3 * ( intervals + 1 )]; };
        return pr::sparse_by_ad( std::move( variables ), constraints, g, f );
    }

    // The first guess: x a ramp, v and u level, T = 3; `generic` moves every value a little off, so that no entry of
    // the Jacobian is zero by chance.
    [[nodiscard]] VectorXd start( bool generic ) const
    {
        VectorXd z( static_cast< Eigen::Index >( unknowns() ) );
        for ( std::size_t k = 0; k <= n; ++k )
        {
            const double s = static_cast< double >( k ) / static_cast< double >( n );
            const auto at = static_cast< Eigen::Index >( 3 * k );
            z[at] = s;
            z[at + 1] = 1.0 / 3.0;
            z[at + 2] = generic ? 0.1 * std::sin( 1.0 + 3.0 * s ) : 0.0;
        }
        z[static_cast< Eigen::Index >( 3 * ( n + 1 ) )] = 3.0;
        return z;
    }
};

} // namespace

TEST_CASE( "The Hessian by differences: the groups of a band and of an arrow (D2)", "[problem][differences]" )
{
    // A tridiagonal pattern: three groups, as grouping the columns alone gives.
    const pr::HessianGroups tri = pr::group_columns( lower_pattern( band( 12, 1, false ) ) );
    CHECK( tri.count() == 3 );
    // A band of half-width 3 with an unknown coupled to every other: the arrow's unknown alone in a group, the band's
    // others as without it (Curtis, Powell and Reid's grouping of the columns alone needs one an unknown here).
    const pr::HessianGroups plain = pr::group_columns( lower_pattern( band( 40, 3, false ) ) );
    const pr::HessianGroups arrow = pr::group_columns( lower_pattern( band( 40, 3, true ) ) );
    CHECK( plain.count() == 7 );
    CHECK( arrow.count() <= plain.count() + 1 );
    CHECK( arrow.members[0] == std::vector< Eigen::Index >{ 39 } );
    // Every entry of the lower triangle read once.
    CHECK( arrow.rows.size() == static_cast< std::size_t >( lower_pattern( band( 40, 3, true ) ).nonZeros() ) );
    // On a quadratic the differences of a linear gradient: the Hessian to rounding.
    for ( const bool with_arrow : { false, true } )
    {
        const MatrixXd a = band( 40, 3, with_arrow );
        const auto p = pr::with_hessian_by_differences( quadratic( a ), lower_pattern( a ) );
        REQUIRE( p );
        const VectorXd z = VectorXd::LinSpaced( 40, -2.0, 3.0 );
        const auto w = p->hessian( z, 1.0, VectorXd( 0 ) );
        REQUIRE( w );
        const MatrixXd full = MatrixXd( MatrixXd( *w ).selfadjointView< Eigen::Lower >() );
        CHECK( ( full - a ).cwiseAbs().maxCoeff() < 1e-6 );
    }
    // A pattern not of the unknowns' size, an empty column (an unknown nothing curves: in no group).
    CHECK( !pr::with_hessian_by_differences( quadratic( band( 4, 1, false ) ), pr::SparseMatrix( 3, 3 ) ) );
    MatrixXd gap = band( 5, 1, false );
    gap.row( 2 ).setZero();
    gap.col( 2 ).setZero();
    const pr::HessianGroups g = pr::group_columns( lower_pattern( gap ) );
    CHECK( g.group[2] == -1 );
}

TEST_CASE(
    "The Hessian by differences against the exact one, and the solves on it", "[problem][sqp][sparse][differences]" )
{
    for ( const HsProblem& hs : hock_schittkowski() )
    {
        INFO( hs.name );
        const auto e = hs.sparse.derivatives( hs.start );
        REQUIRE( e );
        std::vector< Eigen::Index > all( hs.sparse.unknowns() );
        std::ranges::iota( all, Eigen::Index{ 0 } );
        const auto p = pr::with_hessian_by_differences( hs.sparse, pr::hessian_pattern( e->jacobian, all ) );
        REQUIRE( p );
        const VectorXd y = VectorXd::LinSpaced( static_cast< Eigen::Index >( hs.sparse.equations() ), 0.5, 1.5 );
        const auto exact = hs.sparse.hessian( hs.start, 0.7, y );
        const auto by_differences = p->hessian( hs.start, 0.7, y );
        REQUIRE( exact );
        REQUIRE( by_differences );
        const MatrixXd a = MatrixXd( MatrixXd( *exact ).selfadjointView< Eigen::Lower >() );
        const MatrixXd b = MatrixXd( MatrixXd( *by_differences ).selfadjointView< Eigen::Lower >() );
        CHECK( ( a - b ).cwiseAbs().maxCoeff() < 1e-6 * std::max( 1.0, a.cwiseAbs().maxCoeff() ) );
        const auto r = pr::minimise_sparse( *p, hs.start );
        const auto reference = pr::minimise_sparse( hs.sparse, hs.start );
        REQUIRE( r );
        REQUIRE( reference );
        std::println(
            "differences: {}: f {:.9f}, {} iterations (exact {}), {} Hessians", hs.name, r->f, r->iterations,
            reference->iterations, r->counters.hessians );
        CHECK( r->converged );
        CHECK( ( r->z - hs.optimum ).cwiseAbs().maxCoeff() < hs.tolerance );
        CHECK( r->iterations <= reference->iterations + 2 );
    }
}

TEST_CASE(
    "The Hessian by differences on an optimal control problem with a free duration",
    "[problem][sqp][sparse][differences]" )
{
    const MinimumTime mt{ .n = 20 };
    const pr::SparseProblem exact = mt.problem();
    const auto e = exact.derivatives( mt.start( true ) );
    REQUIRE( e );
    const pr::SparseMatrix pattern =
        pr::hessian_pattern( e->jacobian, { static_cast< Eigen::Index >( mt.unknowns() - 1 ) } );
    const pr::HessianGroups groups = pr::group_columns( pattern );
    // 64 unknowns, T in every defect: a handful of groups, T's alone.
    std::println( "differences: minimum time, {} unknowns, {} groups", mt.unknowns(), groups.count() );
    CHECK( groups.count() <= 8 );
    CHECK( groups.members[0] == std::vector< Eigen::Index >{ static_cast< Eigen::Index >( mt.unknowns() - 1 ) } );
    // Counting the problem's evaluations: the Hessian at an accepted point costs a group's each (two where central),
    // the point's own kept.
    int objectives = 0;
    pr::SparseProblem counted = exact;
    counted.objective = [&objectives, f = exact.objective]( const VectorXd& z )
    {
        ++objectives;
        return f( z );
    };
    const auto p = pr::with_hessian_by_differences( counted, pattern );
    REQUIRE( p );
    const auto r = pr::minimise_sparse( *p, mt.start( false ) );
    const auto reference = pr::minimise_sparse( exact, mt.start( false ) );
    REQUIRE( r );
    REQUIRE( reference );
    std::println(
        "differences: minimum time: T {:.9f} in {} iterations (exact {:.9f} in {}), {} objectives for {} evaluations "
        "and "
        "{} Hessians",
        r->f, r->iterations, reference->f, reference->iterations, objectives, r->evaluations, r->counters.hessians );
    CHECK( r->converged );
    CHECK( reference->converged );
    CHECK( std::abs( r->f - reference->f ) < 1e-8 );
    CHECK( r->iterations <= reference->iterations + 3 );
    // (and the objective's scale, once at the start, not among the evaluations)
    const int per_group = pr::DifferenceOptions{}.central ? 2 : 1;
    CHECK( objectives == 1 + r->evaluations + r->counters.hessians * per_group * static_cast< int >( groups.count() ) );
}

TEST_CASE( "The Hessian by differences: a refused side tried on the other", "[problem][differences]" )
{
    // f = exp( z0 ) + z0 z1 + z1^2, refused for z0 > 1 (or, `strict`, for z0 other than 1): at z0 = 1 the forward step
    // is refused and the backward one taken; where both are refused, an error naming the unknown.
    const auto problem = []( bool strict )
    {
        pr::SparseProblem p{ .variables = { { .name = "a" }, { .name = "b" } } };
        p.objective = [strict]( const VectorXd& z ) -> std::expected< pr::ObjectiveValue, pr::Error >
        {
            if ( z[0] > 1.0 || ( strict && z[0] != 1.0 ) )
            {
                return std::unexpected{ pr::Error{ "test", "outside" } };
            }
            return pr::ObjectiveValue{ .f = std::exp( z[0] ) + z[0] * z[1] + z[1] * z[1],
                                       .gradient = vec( { std::exp( z[0] ) + z[1], z[0] + 2.0 * z[1] } ) };
        };
        p.values = []( const VectorXd& ) -> std::expected< VectorXd, pr::Error > { return VectorXd( 0 ); };
        p.derivatives = []( const VectorXd& ) -> std::expected< pr::SparseEvaluation, pr::Error >
        { return pr::SparseEvaluation{ .g = VectorXd( 0 ), .jacobian = pr::SparseMatrix( 0, 2 ) }; };
        MatrixXd full( 2, 2 );
        full << 1.0, 1.0, 1.0, 1.0;
        auto q = pr::with_hessian_by_differences( p, lower_pattern( full ) );
        REQUIRE( q );
        return *q;
    };
    const auto w = problem( false ).hessian( vec( { 1.0, 0.5 } ), 1.0, VectorXd( 0 ) );
    REQUIRE( w );
    // The backward side alone over the central step h = 6e-6: an error of h exp( 1 ) / 2 in a's entry.
    CHECK( std::abs( w->coeff( 0, 0 ) - std::exp( 1.0 ) ) < 1e-5 );
    CHECK( std::abs( w->coeff( 1, 0 ) - 1.0 ) < 1e-6 );
    CHECK( std::abs( w->coeff( 1, 1 ) - 2.0 ) < 1e-6 );
    const auto refused = problem( true ).hessian( vec( { 1.0, 0.5 } ), 1.0, VectorXd( 0 ) );
    REQUIRE( !refused );
    CHECK( refused.error().message.find( "either side of a" ) != std::string::npos );
}

TEST_CASE( "The Hessian by differences: a pattern's assumption checked (D4)", "[problem][differences]" )
{
    // The objective's curvature assumed on the diagonal: on a tridiagonal Hessian the check fails and the full
    // pattern's groups are taken (W then exact to rounding); on a diagonal one it passes at the cost of one gradient.
    const auto counted = []( const MatrixXd& a, int& calls )
    {
        pr::SparseProblem p = quadratic( a );
        p.objective = [&calls, f = p.objective]( const VectorXd& z )
        {
            ++calls;
            return f( z );
        };
        return p;
    };
    const MatrixXd tri = band( 12, 1, false );
    const MatrixXd diagonal = MatrixXd( tri.diagonal().asDiagonal() );
    const VectorXd z = VectorXd::LinSpaced( 12, -2.0, 3.0 );
    for ( const bool coupled : { true, false } )
    {
        INFO( ( coupled ? "tridiagonal" : "diagonal" ) );
        const MatrixXd& a = coupled ? tri : diagonal;
        int calls = 0;
        const auto p = pr::with_hessian_by_differences(
            counted( a, calls ), lower_pattern( diagonal ), { .central = false },
            [&tri] { return lower_pattern( tri ); } );
        REQUIRE( p );
        const auto w = p->hessian( z, 1.0, VectorXd( 0 ) );
        REQUIRE( w );
        const MatrixXd full = MatrixXd( MatrixXd( *w ).selfadjointView< Eigen::Lower >() );
        CHECK( ( full - a ).cwiseAbs().maxCoeff() < 1e-6 );
        // The point itself, a group (the diagonal's), the check; widened, the tridiagonal's three groups too.
        CHECK( calls == ( coupled ? 6 : 3 ) );
        // Checked once: the next Hessian on the groups chosen, without the check.
        calls = 0;
        REQUIRE( p->hessian( z, 1.0, VectorXd( 0 ) ) );
        CHECK( calls == ( coupled ? 4 : 2 ) );
    }
    // The objective's diagonal form of (D3): its unknowns' diagonal beyond the constraints' pattern.
    pr::SparseMatrix j( 1, 4 );
    j.insert( 0, 0 ) = 2.0;
    j.insert( 0, 1 ) = 3.0;
    const pr::SparseMatrix assumed = pr::hessian_pattern( j, { 1, 2, 3 }, pr::ObjectiveCurvature::Diagonal );
    const pr::SparseMatrix whole = pr::hessian_pattern( j, { 1, 2, 3 } );
    CHECK( assumed.nonZeros() == 5 ); // ( 0, 0 ), ( 1, 0 ), ( 1, 1 ), ( 2, 2 ), ( 3, 3 )
    CHECK( whole.nonZeros() == 8 );   // and ( 2, 1 ), ( 3, 1 ), ( 3, 2 )
}

TEST_CASE( "The feasibility fallback: once feasible, never worse (19), (20)", "[problem][sqp][sparse]" )
{
    // HS 71 cut to two iterations: whatever the iterations reach, the answer meets the constraints, converged or at the
    // best feasible point the fallback found ("feasible").
    const auto all = hock_schittkowski();
    const auto hs71 = std::ranges::find_if( all, []( const HsProblem& h ) { return h.name == "HS 71"; } );
    REQUIRE( hs71 != all.end() );
    for ( const int limit : { 1, 2, 3 } )
    {
        INFO( "max_iterations " << limit );
        const auto r = pr::minimise_sparse( hs71->sparse, hs71->start, { .max_iterations = limit } );
        REQUIRE( r );
        std::println(
            "fallback: HS 71 in {}: {}, f {:.9f}, {} fallback iterations", limit, pr::stop_name( r->stop ), r->f,
            r->counters.fallback_iterations );
        CHECK( r->met );
        CHECK( ( r->converged || r->stop == pr::SqpStop::Feasible ) );
    }
    CHECK( pr::stop_name( pr::SqpStop::Feasible ) == "feasible" );
}

TEST_CASE( "The feasibility fallback: no feasible point met, one sought from the start", "[problem][sqp][sparse]" )
{
    // The minimum-time double integrator from its infeasible start, three iterations: without the fallback the answer
    // breaks the constraints; with it, the violation's least squares from the start finds a feasible point and the
    // feasibility-keeping iterations go on from there.
    const MinimumTime mt{ .n = 20 };
    const pr::SparseProblem p = mt.problem();
    const auto without = pr::minimise_sparse( p, mt.start( false ), { .max_iterations = 3, .fallback = false } );
    const auto with = pr::minimise_sparse( p, mt.start( false ), { .max_iterations = 3 } );
    REQUIRE( without );
    REQUIRE( with );
    std::println(
        "fallback: minimum time in 3: without met {} f {:.6f}; with met {} f {:.6f} stop {} ({} fallback iterations)",
        without->met, without->f, with->met, with->f, pr::stop_name( with->stop ), with->counters.fallback_iterations );
    CHECK( !without->met );
    CHECK( with->met );
    CHECK( with->counters.fallbacks == 1 );
    CHECK( with->counters.fallback_iterations > 0 );
    // The search's rows report its violation (the residuals' Euclidean norm over their tolerances, from the search's
    // objective), not 0: from the start's, which breaks the constraints, to the met point's.
    const auto search = std::ranges::find_if( with->history, []( const pr::SqpIteration& it ) { return it.fallback; } );
    REQUIRE( search != with->history.end() );
    CHECK( search->infeasibility > 1.0 );
    CHECK( search->infeasibility == std::sqrt( 2.0 * search->objective ) );
}

TEST_CASE( "The feasibility search from the start pushed off its bounds (19)", "[problem][sqp][sparse]" )
{
    namespace impl = pr::detail::sparse_sqp_impl;
    // IPOPT's rule: at least min( 1e-2 max( 1, |bound| ), 1e-2 ( upper - lower ) ) inside each finite bound; a point
    // already that far in, an unknown without bounds or a fixed one, as it is.
    const VectorXd pushed = impl::pushed_inside(
        vec( { 0.0, 5.0, 0.5, 3.0, -7.0, 2.0 } ), vec( { 0.0, 0.0, 0.0, -inf, -inf, 2.0 } ),
        vec( { 5.0, 5.0, 1.0, inf, inf, 2.0 } ) );
    CHECK( pushed[0] == 0.01 );
    CHECK( pushed[1] == 4.95 );
    CHECK( pushed[2] == 0.5 );
    CHECK( pushed[3] == 3.0 );
    CHECK( pushed[4] == -7.0 );
    CHECK( pushed[5] == 2.0 );
    CHECK( impl::pushed_inside( vec( { 0.0 } ), vec( { 0.0 } ), vec( { 0.001 } ) )[0] == 1e-5 );
    // Lootsma's problem (CUTEst's LOOTSMA): min x1^3 - 6 x1^2 + 11 x1 + x3 s.t. x3^2 - x1^2 - x2^2 >= 0,
    // x1^2 + x2^2 + x3^2 >= 4, x >= 0, x3 <= 5, with slacks; the optimum sqrt( 2 ) at ( 0, sqrt( 2 ), sqrt( 2 ) ). From
    // ( 1, 1, 0 ), x3 on its bound: both constraints' derivatives along x3 vanish there and their violation, 2, is
    // stationary within the bounds, so that the iterations and the restoration (16) end there, and so did the
    // feasibility search from that start. Pushed off its bounds, it finds a feasible point and the keeping iterations
    // (20) the optimum.
    const std::vector< pr::Variable > variables{ { .name = "x1", .lower = 0.0 },
                                                 { .name = "x2", .lower = 0.0 },
                                                 { .name = "x3", .lower = 0.0, .upper = 5.0 },
                                                 { .name = "s1", .lower = 0.0 },
                                                 { .name = "s2", .lower = 0.0 } };
    const std::vector< pr::Constraint > constraints{ { .name = "cone" }, { .name = "sphere", .target = 4.0 } };
    const auto g = []( const auto& z )
    {
        using T = std::remove_cvref_t< decltype( z[0] ) >;
        return std::vector< T >{ ( z[2] * z[2] ) - ( z[0] * z[0] ) - ( z[1] * z[1] ) - z[3],
                                 ( z[0] * z[0] ) + ( z[1] * z[1] ) + ( z[2] * z[2] ) - z[4] };
    };
    const auto f = []( const auto& z ) { return ( ( ( z[0] - 6.0 ) * z[0] + 11.0 ) * z[0] ) + z[2]; };
    const pr::SparseProblem p = pr::sparse_by_ad( variables, constraints, g, f );
    const auto r = pr::minimise_sparse( p, vec( { 1.0, 1.0, 0.0, 0.0, 0.0 } ) );
    REQUIRE( r );
    std::println(
        "feasibility search: Lootsma: {} in {} iterations ({} restorations, {} fallback iterations), f {:.9f}",
        pr::stop_name( r->stop ), r->iterations, r->counters.restorations, r->counters.fallback_iterations, r->f );
    CHECK( r->counters.fallbacks == 1 );
    CHECK( r->met );
    CHECK( r->converged );
    CHECK( std::abs( r->f - std::sqrt( 2.0 ) ) < 1e-6 );
}

namespace
{

// Quadratic functions of four unknowns: the objective, two quadratic constraints and a linear one.
pr::SparseProblem quadratics()
{
    const std::vector< pr::Variable > variables( 4, pr::Variable{ .name = "z" } );
    const std::vector< pr::Constraint > constraints( 3, pr::Constraint{ .name = "c" } );
    const auto g = []( const auto& z )
    {
        using T = std::remove_cvref_t< decltype( z[0] ) >;
        return std::vector< T >{ ( z[0] * z[0] ) + ( z[1] * z[2] ) - 1.0, z[2] + z[3],
                                 ( z[1] * z[3] ) + ( 0.5 * z[3] * z[3] ) };
    };
    const auto f = []( const auto& z )
    {
        return ( 0.5 * ( ( 2.0 * z[0] * z[0] ) + ( z[1] * z[1] ) + ( 3.0 * z[2] * z[2] ) + ( z[3] * z[3] ) ) ) +
               ( z[0] * z[1] ) + ( 0.5 * z[2] * z[3] );
    };
    return pr::sparse_by_ad( variables, constraints, g, f );
}

MatrixXd full_of( const pr::SparseMatrix& lower )
{
    return MatrixXd( MatrixXd( lower ).selfadjointView< Eigen::Lower >() );
}

} // namespace

TEST_CASE( "The Hessian by updates: each function's exact once the steps span it (Q1, Q2)", "[problem][quasi-newton]" )
{
    const pr::SparseProblem exact = quadratics();
    auto counts = std::make_shared< pr::QuasiNewtonCounts >();
    const auto p = pr::with_hessian_by_updates( exact, { .start = pr::QuasiNewtonStart::Zero }, {}, counts );
    REQUIRE( p );
    const VectorXd y{ { 0.5, -1.2, 2.0 } };
    VectorXd z{ { 0.3, -0.2, 0.7, 1.1 } };
    // At the first point, nothing learnt: W is zero.
    const auto first = p->hessian( z, 0.7, y );
    REQUIRE( first );
    CHECK( first->nonZeros() == 0 );
    // Four steps that span the unknowns: every element exact, for any weights (the multipliers' changes do not matter).
    const MatrixXd steps{
        { 0.4, -0.1, 0.2, 0.3 }, { 0.1, 0.5, -0.3, 0.2 }, { -0.2, 0.3, 0.6, -0.1 }, { 0.3, 0.2, 0.1, -0.7 }
    };
    for ( Eigen::Index k = 0; k < steps.rows(); ++k )
    {
        z += steps.row( k ).transpose();
        REQUIRE( p->hessian(
            z, 1.0 + static_cast< double >( k ), VectorXd::Constant( 3, 0.1 * static_cast< double >( k ) ) ) );
    }
    for ( const double sigma : { 0.7, 0.0, -2.0 } )
    {
        const auto w = p->hessian( z, sigma, y );
        const auto reference = exact.hessian( z, sigma, y );
        REQUIRE( w );
        REQUIRE( reference );
        CHECK( ( full_of( *w ) - full_of( *reference ) ).cwiseAbs().maxCoeff() < 1e-12 );
    }
    std::println( "updates: quadratics: {} updates, {} skipped", counts->updates, counts->skipped );
    // The linear constraint's element learnt nothing: W with its weight alone is zero.
    const auto linear = p->hessian( z, 0.0, VectorXd{ { 0.0, 3.0, 0.0 } } );
    REQUIRE( linear );
    CHECK( linear->nonZeros() == 0 );
    CHECK( counts->starts == 0 );
}

TEST_CASE( "The Hessian by updates: a diagonal element's secant condition (Q3)", "[problem][quasi-newton]" )
{
    namespace qn = pr::detail::quasi_newton_impl;
    // An element grown beyond `largest` keeps its diagonal.
    qn::Element e{ .unknowns = { 1, 4 }, .b = MatrixXd{ { 2.0, 0.5 }, { 0.5, 3.0 } } };
    qn::grow( e, { 0, 4, 7 }, 3 );
    CHECK( e.diagonal );
    CHECK( e.unknowns == std::vector< Eigen::Index >{ 0, 1, 4, 7 } );
    CHECK( e.b.cols() == 1 );
    CHECK( e.b.col( 0 ) == VectorXd{ { 0.0, 2.0, 3.0, 0.0 } } );
    // (Q3) meets the secant condition along s.
    const VectorXd s{ { 0.3, -0.1, 0.4, 0.2 } };
    const VectorXd y{ { 1.0, 0.2, -0.3, 0.5 } };
    REQUIRE( qn::update( e, s, y, 1e-8 ) );
    CHECK( std::abs( s.dot( e.b.col( 0 ).cwiseProduct( s ) ) - s.dot( y ) ) < 1e-15 );
    // A dense element grown keeps its entries at their unknowns.
    qn::Element d{ .unknowns = { 2, 5 }, .b = MatrixXd{ { 1.0, 0.25 }, { 0.25, 4.0 } } };
    qn::grow( d, { 3 }, 200 );
    CHECK( !d.diagonal );
    CHECK( d.b == MatrixXd{ { 1.0, 0.0, 0.25 }, { 0.0, 0.0, 0.0 }, { 0.25, 0.0, 4.0 } } );
}

TEST_CASE(
    "The Hessian by updates: started by differences, and the solves on it", "[problem][sqp][sparse][quasi-newton]" )
{
    for ( const HsProblem& hs : hock_schittkowski() )
    {
        INFO( hs.name );
        const auto e = hs.sparse.derivatives( hs.start );
        REQUIRE( e );
        std::vector< Eigen::Index > all( hs.sparse.unknowns() );
        std::ranges::iota( all, Eigen::Index{ 0 } );
        const pr::SparseMatrix pattern = pr::hessian_pattern( e->jacobian, all );
        // The start: every function's Hessian by differences, so W for any weights is the exact one to the steps'
        // error.
        const auto started =
            pr::with_hessian_by_updates( hs.sparse, { .start = pr::QuasiNewtonStart::Differences }, pattern );
        REQUIRE( started );
        const VectorXd y = VectorXd::LinSpaced( static_cast< Eigen::Index >( hs.sparse.equations() ), 0.5, 1.5 );
        const auto w = started->hessian( hs.start, 0.7, y );
        const auto exact = hs.sparse.hessian( hs.start, 0.7, y );
        REQUIRE( w );
        REQUIRE( exact );
        const MatrixXd a = full_of( *exact );
        CHECK( ( a - full_of( *w ) ).cwiseAbs().maxCoeff() < 1e-6 * std::max( 1.0, a.cwiseAbs().maxCoeff() ) );
        const auto reference = pr::minimise_sparse( hs.sparse, hs.start );
        REQUIRE( reference );
        for ( const auto start : { pr::QuasiNewtonStart::Differences, pr::QuasiNewtonStart::Zero } )
        {
            const auto p = pr::with_hessian_by_updates( hs.sparse, { .start = start }, pattern );
            REQUIRE( p );
            const auto r = pr::minimise_sparse( *p, hs.start );
            REQUIRE( r );
            std::println(
                "updates: {} from {}: f {:.9f}, {} iterations (exact {}), {}", hs.name,
                start == pr::QuasiNewtonStart::Zero ? "zero" : "differences", r->f, r->iterations,
                reference->iterations, pr::stop_name( r->stop ) );
            CHECK( r->converged );
            CHECK( ( r->z - hs.optimum ).cwiseAbs().maxCoeff() < hs.tolerance );
        }
    }
}

TEST_CASE(
    "The Hessian by updates: a large objective's by its own differences", "[problem][sqp][sparse][quasi-newton]" )
{
    // `largest` 2: every objective of more unknowns by differences of its gradient at each new point, its constraints
    // by the updates.
    for ( const HsProblem& hs : hock_schittkowski() )
    {
        INFO( hs.name );
        auto counts = std::make_shared< pr::QuasiNewtonCounts >();
        const auto p = pr::with_hessian_by_updates( hs.sparse, { .largest = 2 }, {}, counts );
        REQUIRE( p );
        const auto r = pr::minimise_sparse( *p, hs.start );
        REQUIRE( r );
        std::println(
            "updates: {} with its objective by differences: f {:.9f}, {} iterations, {} objective Hessians of {} "
            "groups",
            hs.name, r->f, r->iterations, counts->objectives, counts->objective_groups );
        CHECK( r->converged );
        CHECK( ( r->z - hs.optimum ).cwiseAbs().maxCoeff() < hs.tolerance );
        CHECK( ( hs.name != "HS 71" || counts->objectives > 0 ) );
    }
}

TEST_CASE(
    "The Hessian by updates on an optimal control problem with a free duration",
    "[problem][sqp][sparse][quasi-newton]" )
{
    const MinimumTime mt{ .n = 20 };
    const pr::SparseProblem exact = mt.problem();
    const auto reference = pr::minimise_sparse( exact, mt.start( false ) );
    REQUIRE( reference );
    for ( const auto start : { pr::QuasiNewtonStart::Differences, pr::QuasiNewtonStart::Zero } )
    {
        int derivatives = 0;
        pr::SparseProblem counted = exact;
        counted.derivatives = [&derivatives, d = exact.derivatives]( const VectorXd& z )
        {
            ++derivatives;
            return d( z );
        };
        auto counts = std::make_shared< pr::QuasiNewtonCounts >();
        const auto p = pr::with_hessian_by_updates( counted, { .start = start }, {}, counts );
        REQUIRE( p );
        const auto r = pr::minimise_sparse( *p, mt.start( false ) );
        REQUIRE( r );
        std::println(
            "updates: minimum time from {}: T {:.9f} in {} iterations (exact {:.9f} in {}), {} Jacobians, {} updates, "
            "{} "
            "skipped",
            start == pr::QuasiNewtonStart::Zero ? "zero" : "differences", r->f, r->iterations, reference->f,
            reference->iterations, derivatives, counts->updates, counts->skipped );
        CHECK( r->converged );
        CHECK( std::abs( r->f - reference->f ) < 1e-8 );
    }
}

TEST_CASE( "The Hessian by damped BFGS updates: the update (Q4)", "[problem][quasi-newton][bfgs]" )
{
    namespace qn = pr::detail::quasi_newton_impl;
    MatrixXd b = MatrixXd::Zero( 3, 3 );
    // The first update: the scaled identity, then BFGS: the secant condition met where the curvature is positive.
    const VectorXd s{ { 0.3, -0.1, 0.4 } };
    const VectorXd y{ { 1.0, 0.2, 0.6 } };
    REQUIRE( qn::update_bfgs( b, s, y ) );
    CHECK( ( b * s - y ).cwiseAbs().maxCoeff() < 1e-14 );
    // Negative curvature along a step: damped, B stays positive definite and s^T B+ s = 0.2 s^T B s.
    const VectorXd t{ { -0.2, 0.5, 0.1 } };
    const double before = t.dot( b * t );
    REQUIRE( qn::update_bfgs( b, t, -0.3 * ( b * t ) ) );
    CHECK( std::abs( t.dot( b * t ) - 0.2 * before ) < 1e-14 * before );
    const Eigen::SelfAdjointEigenSolver< MatrixXd > eigen( b );
    CHECK( eigen.eigenvalues().minCoeff() > 0.0 );
    CHECK( ( b - b.transpose() ).cwiseAbs().maxCoeff() == 0.0 );
    // No change of the gradient: nothing to learn.
    CHECK( !qn::update_bfgs( b, t, VectorXd::Zero( 3 ) ) );
    // The start by differences is the symmetric rank-one update's only; the dense update has its limit.
    CHECK( !pr::with_hessian_by_updates(
        quadratics(), { .start = pr::QuasiNewtonStart::Differences, .update = pr::QuasiNewtonUpdate::DampedBfgs } ) );
    CHECK( !pr::with_hessian_by_updates(
        quadratics(), { .update = pr::QuasiNewtonUpdate::DampedBfgs, .dense_limit = 3 } ) );
}

namespace
{

// The smallest eigenvalue of W (lower triangle) relative to its largest entry.
double smallest_relative( const pr::SparseMatrix& lower )
{
    if ( lower.nonZeros() == 0 )
    {
        return 0.0;
    }
    const MatrixXd w = full_of( lower );
    const Eigen::SelfAdjointEigenSolver< MatrixXd > eigen( w );
    return eigen.eigenvalues().minCoeff() / std::max( w.cwiseAbs().maxCoeff(), 1e-300 );
}

// The problem with its Hessian by damped BFGS updates, every W the solver asks for checked: its smallest eigenvalue
// relative to its largest entry, the least met.
struct Watched
{
    pr::SparseProblem problem;
    std::shared_ptr< double > least;
    std::shared_ptr< pr::QuasiNewtonCounts > counts;
};

Watched watched( const pr::SparseProblem& exact, std::size_t largest = 200 )
{
    auto counts = std::make_shared< pr::QuasiNewtonCounts >();
    auto p = pr::with_hessian_by_updates(
        exact, { .update = pr::QuasiNewtonUpdate::DampedBfgs, .largest = largest }, {}, counts );
    REQUIRE( p );
    auto least = std::make_shared< double >( 0.0 );
    p->hessian = [least, h = p->hessian]( const VectorXd& z, double sigma, const VectorXd& y )
    {
        auto w = h( z, sigma, y );
        if ( w )
        {
            *least = std::min( *least, smallest_relative( *w ) );
        }
        return w;
    };
    return { .problem = std::move( *p ), .least = least, .counts = counts };
}

} // namespace

TEST_CASE(
    "The Hessian by damped BFGS updates: positive semi-definite, and the solves on it",
    "[problem][sqp][sparse][quasi-newton][bfgs]" )
{
    for ( const HsProblem& hs : hock_schittkowski() )
    {
        INFO( hs.name );
        const Watched w = watched( hs.sparse );
        const auto r = pr::minimise_sparse( w.problem, hs.start );
        REQUIRE( r );
        const auto sr1 = pr::with_hessian_by_updates( hs.sparse );
        REQUIRE( sr1 );
        const auto rank_one = pr::minimise_sparse( *sr1, hs.start );
        REQUIRE( rank_one );
        std::println(
            "bfgs: {}: f {:.9f}, {} iterations (rank one {}), {} updates; W's least eigenvalue {:.1e} of its largest "
            "entry",
            hs.name, r->f, r->iterations, rank_one->iterations, w.counts->updates, *w.least );
        CHECK( *w.least > -1e-12 );
        CHECK( r->converged );
        CHECK( ( r->z - hs.optimum ).cwiseAbs().maxCoeff() < hs.tolerance );
    }
    // The minimum time problem: the duration free, a Hessian of either sign by the exact one.
    const MinimumTime mt{ .n = 20 };
    const Watched w = watched( mt.problem() );
    const auto r = pr::minimise_sparse( w.problem, mt.start( false ) );
    REQUIRE( r );
    const auto reference = pr::minimise_sparse( mt.problem(), mt.start( false ) );
    REQUIRE( reference );
    std::println(
        "bfgs: minimum time: T {:.9f} in {} iterations (exact {:.9f} in {}), {} updates; W's least eigenvalue {:.1e}",
        r->f, r->iterations, reference->f, reference->iterations, w.counts->updates, *w.least );
    CHECK( *w.least > -1e-12 );
    CHECK( r->converged );
    CHECK( std::abs( r->f - reference->f ) < 1e-8 );
}

TEST_CASE( "The limited-memory BFGS: the compact form (Q5)", "[problem][quasi-newton][bfgs]" )
{
    namespace qn = pr::detail::quasi_newton_impl;
    // Pairs of positive curvature, undamped: gamma I + u c u^T is the dense BFGS of the same pairs from gamma I.
    const std::vector< VectorXd > steps{ VectorXd{ { 0.3, -0.1, 0.4, 0.2 } }, VectorXd{ { -0.2, 0.5, 0.1, 0.0 } },
                                         VectorXd{ { 0.1, 0.1, -0.3, 0.6 } } };
    const MatrixXd a{ { 4.0, 1.0, 0.0, 0.5 }, { 1.0, 3.0, 0.2, 0.0 }, { 0.0, 0.2, 2.0, 0.3 }, { 0.5, 0.0, 0.3, 1.0 } };
    std::vector< VectorXd > changes;
    changes.reserve( steps.size() );
    for ( const VectorXd& s : steps )
    {
        changes.emplace_back( a * s );
    }
    const double gamma = 1.7;
    const auto low = qn::compact_form( steps, changes, gamma );
    REQUIRE( low );
    MatrixXd b = gamma * MatrixXd::Identity( 4, 4 );
    for ( std::size_t i = 0; i < steps.size(); ++i )
    {
        REQUIRE( qn::update_bfgs( b, steps[i], changes[i] ) );
    }
    const MatrixXd compact = gamma * MatrixXd::Identity( 4, 4 ) + low->u * low->c * low->u.transpose();
    CHECK( ( compact - b ).cwiseAbs().maxCoeff() < 1e-12 * b.cwiseAbs().maxCoeff() );
    // The secant condition of the newest pair.
    CHECK( ( compact * steps.back() - changes.back() ).cwiseAbs().maxCoeff() < 1e-12 );
    // A step the others span: M stays nonsingular while every pair's curvature is positive (Byrd, Nocedal and Schnabel
    // 1994, theorem 2.3), and the compact form is still the dense BFGS.
    std::vector< VectorXd > spanned = steps;
    spanned.emplace_back( steps[0] + steps[1] );
    std::vector< VectorXd > spanned_changes = changes;
    spanned_changes.emplace_back( a * spanned.back() );
    const auto more = qn::compact_form( spanned, spanned_changes, gamma );
    REQUIRE( more );
    REQUIRE( qn::update_bfgs( b, spanned.back(), spanned_changes.back() ) );
    const MatrixXd again = gamma * MatrixXd::Identity( 4, 4 ) + more->u * more->c * more->u.transpose();
    CHECK( ( again - b ).cwiseAbs().maxCoeff() < 1e-10 * b.cwiseAbs().maxCoeff() );
}

TEST_CASE(
    "The limited-memory BFGS: the solves on it, W positive definite (Q5)",
    "[problem][sqp][sparse][quasi-newton][bfgs][low-rank]" )
{
    // Every W the solver asks for, its diagonal and its low-rank part together: the least eigenvalue relative to its
    // largest entry.
    const auto limited = []( const pr::SparseProblem& exact, std::size_t memory )
    {
        auto counts = std::make_shared< pr::QuasiNewtonCounts >();
        auto p = pr::with_hessian_by_updates(
            exact, { .update = pr::QuasiNewtonUpdate::LimitedBfgs, .memory = memory }, {}, counts );
        REQUIRE( p );
        auto least = std::make_shared< double >( 0.0 );
        p->low_rank = [least, h = p->hessian, l = p->low_rank]( const VectorXd& z, double sigma, const VectorXd& y )
        {
            auto low = l( z, sigma, y );
            const auto w = h( z, sigma, y );
            if ( low && w )
            {
                MatrixXd full = MatrixXd( pr::SparseMatrix( w->selfadjointView< Eigen::Lower >() ) );
                if ( low->u.cols() > 0 )
                {
                    full += low->u * low->c * low->u.transpose();
                }
                const double size = std::max( full.cwiseAbs().maxCoeff(), 1e-300 );
                *least = std::min( *least, Eigen::SelfAdjointEigenSolver< MatrixXd >( full ).eigenvalues()[0] / size );
            }
            return low;
        };
        return std::tuple{ std::move( *p ), least, counts };
    };
    for ( const HsProblem& hs : hock_schittkowski() )
    {
        INFO( hs.name );
        const auto [problem, least, counts] = limited( hs.sparse, 6 );
        const auto r = pr::minimise_sparse( problem, hs.start );
        REQUIRE( r );
        std::println(
            "limited-memory BFGS: {}: f {:.9f}, {} iterations, {} updates, {} skipped; W's least eigenvalue {:.1e}",
            hs.name, r->f, r->iterations, counts->updates, counts->skipped, *least );
        CHECK( *least > -1e-12 );
        CHECK( r->converged );
        CHECK( ( r->z - hs.optimum ).cwiseAbs().maxCoeff() < hs.tolerance );
    }
    // The minimum time problem (64 unknowns): the duration free, a Hessian of either sign by the exact one.
    const MinimumTime mt{ .n = 20 };
    const auto reference = pr::minimise_sparse( mt.problem(), mt.start( false ) );
    REQUIRE( reference );
    for ( const std::size_t memory : { std::size_t{ 3 }, std::size_t{ 6 }, std::size_t{ 20 } } )
    {
        const auto [problem, least, counts] = limited( mt.problem(), memory );
        const auto r = pr::minimise_sparse( problem, mt.start( false ) );
        REQUIRE( r );
        std::println(
            "limited-memory BFGS: minimum time, {} pairs: T {:.9f} in {} iterations (exact {:.9f} in {}); W's least "
            "eigenvalue {:.1e}",
            memory, r->f, r->iterations, reference->f, reference->iterations, *least );
        CHECK( *least > -1e-12 );
        CHECK( r->converged );
        CHECK( std::abs( r->f - reference->f ) < 1e-8 );
    }
}

TEST_CASE( "A problem's own low-rank Hessian (section 1)", "[problem][sqp][sparse][low-rank]" )
{
    // min 1/2 x^T ( D + u c u^T ) x - b^T x subject to x0 + x1 + x2 = 1, x3 - x4 = 0.5, 0 <= x5: its Hessian given as
    // the diagonal and the low-rank part, and as the dense matrix: the same answer.
    const VectorXd d{ { 2.0, 1.0, 3.0, 1.5, 2.5, 1.0 } };
    MatrixXd u( 6, 2 );
    u << 1.0, 0.0, 0.5, 1.0, 0.0, -1.0, 0.3, 0.2, -0.4, 0.6, 0.1, 0.1;
    const MatrixXd c{ { 0.8, 0.1 }, { 0.1, 0.5 } };
    const MatrixXd h = MatrixXd( d.asDiagonal() ) + u * c * u.transpose();
    const VectorXd b{ { 1.0, -0.5, 0.2, 0.3, 0.0, -1.0 } };
    const auto problem = [&]( bool low_rank )
    {
        pr::SparseProblem p{ .variables = { { .name = "x0" },
                                            { .name = "x1" },
                                            { .name = "x2" },
                                            { .name = "x3" },
                                            { .name = "x4" },
                                            { .name = "x5", .lower = 0.0 } },
                             .constraints = { { .name = "sum", .target = 1.0, .tolerance = 1e-12 },
                                              { .name = "difference", .target = 0.5, .tolerance = 1e-12 } } };
        p.objective = [h, b]( const VectorXd& x ) -> std::expected< pr::ObjectiveValue, pr::Error >
        { return pr::ObjectiveValue{ .f = 0.5 * x.dot( h * x ) - b.dot( x ), .gradient = h * x - b }; };
        const auto jacobian = []
        {
            pr::SparseMatrix out( 2, 6 );
            out.insert( 0, 0 ) = 1.0;
            out.insert( 0, 1 ) = 1.0;
            out.insert( 0, 2 ) = 1.0;
            out.insert( 1, 3 ) = 1.0;
            out.insert( 1, 4 ) = -1.0;
            out.makeCompressed();
            return out;
        };
        p.values = []( const VectorXd& x ) -> std::expected< VectorXd, pr::Error >
        { return VectorXd{ { x[0] + x[1] + x[2], x[3] - x[4] } }; };
        p.derivatives = [jacobian]( const VectorXd& x ) -> std::expected< pr::SparseEvaluation, pr::Error >
        {
            return pr::SparseEvaluation{ .g = VectorXd{ { x[0] + x[1] + x[2], x[3] - x[4] } }, .jacobian = jacobian() };
        };
        if ( low_rank )
        {
            p.hessian = [d]( const VectorXd&, double sigma,
                             const VectorXd& ) -> std::expected< pr::SparseMatrix, pr::Error >
            {
                pr::SparseMatrix out( 6, 6 );
                for ( Eigen::Index i = 0; i < 6; ++i )
                {
                    out.insert( i, i ) = sigma * d[i];
                }
                return out;
            };
            p.low_rank =
                [u, c]( const VectorXd&, double sigma, const VectorXd& ) -> std::expected< pr::LowRank, pr::Error >
            { return pr::LowRank{ .u = u, .c = sigma * c }; };
        }
        else
        {
            p.hessian = [h]( const VectorXd&, double sigma,
                             const VectorXd& ) -> std::expected< pr::SparseMatrix, pr::Error >
            { return pr::SparseMatrix( ( sigma * h ).sparseView() ); };
        }
        return p;
    };
    const VectorXd start = VectorXd::Zero( 6 );
    const auto a = pr::minimise_sparse( problem( true ), start );
    const auto e = pr::minimise_sparse( problem( false ), start );
    REQUIRE( a );
    REQUIRE( e );
    std::println(
        "a low-rank Hessian: {} iterations, f {:.12f}; the dense one's {} iterations, f {:.12f}", a->iterations, a->f,
        e->iterations, e->f );
    CHECK( a->converged );
    CHECK( ( a->z - e->z ).cwiseAbs().maxCoeff() < 1e-9 );
    CHECK( a->iterations == e->iterations );
}

namespace
{

// The problem with its objective's calls counted, and (`alone`) its value alone given as well, its calls counted too.
struct Counted
{
    pr::SparseProblem problem;
    std::shared_ptr< int > gradients = std::make_shared< int >( 0 );
    std::shared_ptr< int > values = std::make_shared< int >( 0 );
};

Counted counted( pr::SparseProblem p, bool alone )
{
    Counted out;
    const pr::Objective inner = p.objective;
    p.objective = [inner, n = out.gradients]( const VectorXd& z )
    {
        ++*n;
        return inner( z );
    };
    if ( alone )
    {
        p.objective_value = [inner, n = out.values]( const VectorXd& z ) -> std::expected< double, pr::Error >
        {
            ++*n;
            auto f = inner( z );
            if ( !f )
            {
                return std::unexpected{ f.error() };
            }
            return f->f;
        };
    }
    out.problem = std::move( p );
    return out;
}

} // namespace

TEST_CASE( "The objective's value alone at the trial points (section 1)", "[problem][sqp][sparse]" )
{
    // The same iterations to the bit, with the objective's gradient at the start and the points accepted alone: the
    // trial points refused cost none. With the exact Hessian and with the damped BFGS updates (whose Hessian asks for
    // the gradient at the points accepted, which it then finds evaluated).
    const MinimumTime mt{ .n = 20 };
    std::vector< std::pair< std::string, std::pair< pr::SparseProblem, VectorXd > > > cases;
    for ( const HsProblem& hs : hock_schittkowski() )
    {
        cases.push_back( { hs.name, { hs.sparse, hs.start } } );
    }
    cases.push_back( { "minimum time", { mt.problem(), mt.start( false ) } } );
    for ( const bool bfgs : { false, true } )
    {
        for ( const auto& [name, problem_and_start] : cases )
        {
            INFO( name << ( bfgs ? ", damped BFGS" : ", exact" ) );
            const auto& [problem, start] = problem_and_start;
            const auto solve = [&, bfgs]( const Counted& c )
            {
                if ( !bfgs )
                {
                    return pr::minimise_sparse( c.problem, start );
                }
                auto updated = pr::with_hessian_by_updates(
                    c.problem, pr::QuasiNewtonOptions{ .update = pr::QuasiNewtonUpdate::DampedBfgs } );
                REQUIRE( updated );
                return pr::minimise_sparse( *updated, start );
            };
            const Counted both = counted( problem, false );
            const Counted alone = counted( problem, true );
            const auto a = solve( both );
            const auto b = solve( alone );
            REQUIRE( a );
            REQUIRE( b );
            std::println(
                "the objective's value alone: {}{}: {} iterations, {} evaluations; the gradient {} times, else {}",
                name, bfgs ? " (damped BFGS)" : "", b->iterations, b->evaluations, *alone.gradients, *both.gradients );
            CHECK( a->iterations == b->iterations );
            CHECK( a->evaluations == b->evaluations );
            CHECK( a->z == b->z );
            CHECK( a->converged == b->converged );
            CHECK( *alone.gradients <= *both.gradients );
            CHECK( *alone.values > 0 );
        }
    }
}

namespace
{

// min 1/2 ( x0^2 + x1^2 ) - q0 x0 subject to x0 + x1 = q1, x1 >= q2 (0 where q has two entries): where
// q1 - q2 > q0 - q2, x = ( q0 + q1, q1 - q0 ) / 2, lambda = ( q0 - q1 ) / 2, f* = - q0^2 / 4 + q1^2 / 4 - q0 q1 / 2;
// else x = ( q1 - q2, q2 ) on the bound.
pr::SparseProblem parametric( const VectorXd& q )
{
    std::vector< pr::Variable > variables{ { .name = "x0" }, { .name = "x1", .lower = q.size() > 2 ? q[2] : 0.0 } };
    const std::vector< pr::Constraint > constraints{ { .name = "sum", .target = q[1], .tolerance = 1e-12 } };
    const double q0 = q[0];
    const auto g = []( const auto& z )
    {
        using T = std::remove_cvref_t< decltype( z[0] ) >;
        return std::vector< T >{ z[0] + z[1] };
    };
    const auto f = [q0]( const auto& z ) { return ( 0.5 * ( ( z[0] * z[0] ) + ( z[1] * z[1] ) ) ) - ( q0 * z[0] ); };
    return pr::sparse_by_ad( std::move( variables ), constraints, g, f );
}

} // namespace

TEST_CASE(
    "The sensitivity: a parametric QP's derivatives, range and second order (S1) to (S5)", "[problem][sensitivity]" )
{
    const VectorXd q{ { 0.2, 1.0 } };
    const pr::SparseProblem p = parametric( q );
    const auto r = pr::minimise_sparse( p, VectorXd{ { 0.0, 0.5 } } );
    REQUIRE( r );
    REQUIRE( r->converged );
    const auto at = []( const VectorXd& moved ) -> std::expected< pr::SparseProblem, pr::Error >
    { return parametric( moved ); };
    const auto d = pr::partials_by_differences( at, q, r->z, r->multipliers, { .second = true } );
    REQUIRE( d );
    const auto s = pr::sensitivity( p, *r, *d );
    REQUIRE( s );
    std::println( "sensitivity: the QP's residual {:.1e}", s->residual );
    CHECK( s->held.empty() );
    CHECK( s->residual < 1e-12 );
    const MatrixXd dz{ { 0.5, 0.5 }, { -0.5, 0.5 } };
    CHECK( ( s->z - dz ).cwiseAbs().maxCoeff() < 1e-8 );
    CHECK( std::abs( s->multipliers( 0, 0 ) - 0.5 ) < 1e-8 );
    CHECK( std::abs( s->multipliers( 0, 1 ) + 0.5 ) < 1e-8 );
    // (S3): df*/dq0 = -x0, df*/dq1 = -lambda; (S4): the Hessian of f*.
    CHECK( std::abs( s->objective[0] + r->z[0] ) < 1e-8 );
    CHECK( std::abs( s->objective[1] + r->multipliers[0] ) < 1e-8 );
    const MatrixXd second{ { -0.5, -0.5 }, { -0.5, 0.5 } };
    REQUIRE( s->second.size() == 4 );
    CHECK( ( s->second - second ).cwiseAbs().maxCoeff() < 1e-5 );
    // (S5): x1 reaches its bound where q1 - q0 does: q0 up by 0.8, or q1 down by 0.8; the other ways, nothing.
    CHECK( std::abs( s->ahead.range[0] - 0.8 ) < 1e-6 );
    CHECK( s->ahead.limit[0] == 1 );
    CHECK( std::abs( s->behind.range[1] - 0.8 ) < 1e-6 );
    CHECK( std::isinf( s->behind.range[0] ) );
    CHECK( std::isinf( s->ahead.range[1] ) );
    CHECK( s->ahead.z == s->z );
}

TEST_CASE( "The sensitivity: a weakly active bound's one-sided derivatives (S6)", "[problem][sensitivity]" )
{
    // At q0 = q1, x1 is on its bound with a multiplier of zero: q0 up keeps it there (x0 = q1 whatever q0), q0 down
    // frees it ( x0, x1 ) moving by ( 1/2, -1/2 ) per unit of q0.
    const VectorXd q{ { 1.0, 1.0 } };
    const pr::SparseProblem p = parametric( q );
    const auto r = pr::minimise_sparse( p, VectorXd{ { 0.0, 0.5 } } );
    REQUIRE( r );
    REQUIRE( r->converged );
    const auto at = []( const VectorXd& moved ) -> std::expected< pr::SparseProblem, pr::Error >
    { return parametric( moved ); };
    const auto d = pr::partials_by_differences( at, q, r->z, r->multipliers );
    REQUIRE( d );
    const auto s = pr::sensitivity( p, *r, *d );
    REQUIRE( s );
    INFO( "x " << r->z.transpose() << ", lambda " << r->multipliers.transpose() << ", nu " << s->nu.transpose() );
    REQUIRE( s->weak == std::vector< Eigen::Index >{ 1 } );
    CHECK( s->ahead.z.col( 0 ).cwiseAbs().maxCoeff() < 1e-8 );
    CHECK( ( s->behind.z.col( 0 ) - VectorXd{ { 0.5, -0.5 } } ).cwiseAbs().maxCoeff() < 1e-8 );
    // q1 up frees it the other way: x1 grows; q1 down holds it.
    CHECK( ( s->ahead.z.col( 1 ) - VectorXd{ { 0.5, 0.5 } } ).cwiseAbs().maxCoeff() < 1e-8 );
    CHECK( ( s->behind.z.col( 1 ) - VectorXd{ { 1.0, 0.0 } } ).cwiseAbs().maxCoeff() < 1e-8 );
}

TEST_CASE(
    "The sensitivity of an optimal control problem's optimum against its re-solves", "[problem][sqp][sensitivity]" )
{
    // The minimum-time double integrator's duration in the distance to go (the end's target, constraint 2): by (S3)
    // against central differences of re-solves.
    const MinimumTime mt{ .n = 20 };
    const auto at = [&mt]( const VectorXd& q ) -> std::expected< pr::SparseProblem, pr::Error >
    {
        pr::SparseProblem p = mt.problem();
        p.constraints[2].target = q[0];
        return p;
    };
    const VectorXd q{ { 0.0 } };
    const auto p = at( q );
    REQUIRE( p );
    const auto r = pr::minimise_sparse( *p, mt.start( false ) );
    REQUIRE( r );
    REQUIRE( r->converged );
    const auto d = pr::partials_by_differences( at, q, r->z, r->multipliers, { .second = true } );
    REQUIRE( d );
    const auto s = pr::sensitivity( *p, *r, *d );
    REQUIRE( s );
    const double h = 1e-4;
    const auto up = pr::minimise_sparse( *at( VectorXd{ { h } } ), r->z );
    const auto down = pr::minimise_sparse( *at( VectorXd{ { -h } } ), r->z );
    REQUIRE( up );
    REQUIRE( down );
    const double resolved = ( up->f - down->f ) / ( 2.0 * h );
    const double curvature = ( up->f - 2.0 * r->f + down->f ) / ( h * h );
    const VectorXd moved = ( up->z - down->z ) / ( 2.0 * h );
    std::println(
        "sensitivity: minimum time: dT/dd {:.9f} (re-solves {:.9f}), d2T/dd2 {:.6f} ({:.6f}), {} held, {} weak, the "
        "range {:.3e} / {:.3e}, residual {:.1e}",
        s->objective[0], resolved, s->second( 0, 0 ), curvature, s->held.size(), s->weak.size(), s->ahead.range[0],
        s->behind.range[0], s->residual );
    // The distance's target enters as -1: the duration grows with the distance to go beyond 1.
    CHECK( std::abs( s->objective[0] - resolved ) < 1e-6 * std::abs( resolved ) + 1e-8 );
    CHECK( std::abs( s->second( 0, 0 ) - curvature ) < 1e-3 * std::abs( curvature ) + 1e-4 );
    CHECK( ( s->z.col( 0 ) - moved ).cwiseAbs().maxCoeff() < 1e-4 * std::max( 1.0, moved.cwiseAbs().maxCoeff() ) );
}

TEST_CASE( "The sensitivity: a parameter in a held bound", "[problem][sensitivity]" )
{
    // x1 held on its bound q2 (its multiplier nu = q0 - q1 + 2 q2 = 0.5): x = ( q1 - q2, q2 ), and by (S3)
    // df*/dq2 = nu.
    const VectorXd q{ { 1.5, 1.0, 0.0 } };
    const pr::SparseProblem p = parametric( q );
    const auto r = pr::minimise_sparse( p, VectorXd{ { 0.0, 0.5 } } );
    REQUIRE( r );
    REQUIRE( r->converged );
    const auto at = []( const VectorXd& moved ) -> std::expected< pr::SparseProblem, pr::Error >
    { return parametric( moved ); };
    const auto d = pr::partials_by_differences( at, q, r->z, r->multipliers, { .second = true } );
    REQUIRE( d );
    REQUIRE( d->lower.size() == 6 );
    const auto s = pr::sensitivity( p, *r, *d );
    REQUIRE( s );
    CHECK( s->held == std::vector< Eigen::Index >{ 1 } );
    CHECK( s->weak.empty() );
    const MatrixXd dz{ { 0.0, 1.0, -1.0 }, { 0.0, 0.0, 1.0 } };
    CHECK( ( s->z - dz ).cwiseAbs().maxCoeff() < 1e-8 );
    CHECK( std::abs( s->nu[1] - 0.5 ) < 1e-8 );
    // f* = 1/2 ( ( q1 - q2 )^2 + q2^2 ) - q0 ( q1 - q2 ): its gradient ( -1, -0.5, 0.5 ) and Hessian.
    CHECK( ( s->objective - VectorXd{ { -1.0, -0.5, 0.5 } } ).cwiseAbs().maxCoeff() < 1e-8 );
    const MatrixXd second{ { 0.0, -1.0, 1.0 }, { -1.0, 1.0, -1.0 }, { 1.0, -1.0, 2.0 } };
    CHECK( ( s->second - second ).cwiseAbs().maxCoeff() < 1e-5 );
    // The bound's multiplier reaches zero where q0 falls by 0.5 or q1 rises by 0.5 (q2 moves x1 with it: rises by 0.25
    // before nu = q0 - q1 + 2 q2 ... the other way: falls by 0.25).
    CHECK( std::abs( s->behind.range[0] - 0.5 ) < 1e-6 );
    CHECK( std::abs( s->ahead.range[1] - 0.5 ) < 1e-6 );
    CHECK( std::abs( s->behind.range[2] - 0.25 ) < 1e-6 );
    CHECK( std::isinf( s->ahead.range[2] ) );
}

// The KKT factor's ordering at 4.2 10^5 unknowns with a constraint over the last 6000 of them (below the ordering's
// dense threshold, 10 sqrt( n )): Eigen's minimum degree ordering sums a column's row indices for its hash in the
// matrix's index type, which overflowed a 32-bit int here (2.5 10^9; the sanitizers' signed overflow, and a crash at
// 6 10^5 rows); the KKT matrix's indices are 64-bit.
TEST_CASE( "The sparse SQP: a large system's ordering", "[problem][sqp][sparse]" )
{
    constexpr Eigen::Index n = 420'000;
    constexpr Eigen::Index wide = 6'000;
    pr::SparseProblem p{ .variables = std::vector< pr::Variable >(
                             static_cast< std::size_t >( n ), pr::Variable{ .name = "x" } ),
                         .constraints = { pr::Constraint{ .name = "sum", .target = 0.0, .tolerance = 1e-10 } } };
    p.objective = []( const VectorXd& z ) -> std::expected< pr::ObjectiveValue, lunopt::Error >
    {
        const VectorXd r = z.array() - 1.0;
        return pr::ObjectiveValue{ .f = 0.5 * r.squaredNorm(), .gradient = r };
    };
    const auto jacobian = []
    {
        pr::SparseMatrix j( 1, n );
        j.reserve( Eigen::VectorXi::Constant( n, 1 ) );
        for ( Eigen::Index c = n - wide; c < n; ++c )
        {
            j.insert( 0, c ) = 1.0;
        }
        j.makeCompressed();
        return j;
    };
    p.values = [&]( const VectorXd& z ) -> std::expected< VectorXd, lunopt::Error >
    { return VectorXd::Constant( 1, z.tail( wide ).sum() ); };
    p.derivatives = [&]( const VectorXd& z ) -> std::expected< pr::SparseEvaluation, lunopt::Error >
    { return pr::SparseEvaluation{ .g = VectorXd::Constant( 1, z.tail( wide ).sum() ), .jacobian = jacobian() }; };
    p.hessian = []( const VectorXd&, double sigma, const VectorXd& ) -> std::expected< pr::SparseMatrix, lunopt::Error >
    {
        pr::SparseMatrix w( n, n );
        w.setIdentity();
        w *= sigma;
        return w;
    };
    const auto r = pr::minimise_sparse( p, VectorXd::Zero( n ), { .optimality = 1e-9 } );
    INFO( ( r ? std::string{} : r.error().message ) );
    REQUIRE( r );
    CHECK( r->converged );
    // The optimum: 1 off the constraint's unknowns, 0 on them (their sum held at 0, each moved alike).
    CHECK( std::abs( r->z[0] - 1.0 ) < 1e-9 );
    CHECK( std::abs( r->z[n - 1] ) < 1e-9 );
}
