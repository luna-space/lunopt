// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The dense problem interface and its solver (dense_solver.hpp, (24) to (27)): Newton on a square problem with a
// known root; least norm against the closed form of a linear problem and the Lagrange conditions of a non-linear
// one; weighted least squares against a QR solution; the derivative checker finding a wrong entry; step halving
// where Newton alone diverges; the errors.
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/QR>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "lunopt/ad.hpp"
#include "lunopt/dense.hpp"
#include "lunopt/dense_solver.hpp"
#include "lunopt/derivative_check.hpp"

using Catch::Matchers::ContainsSubstring;
namespace pr = lunopt;
using Eigen::MatrixXd;
using Eigen::VectorXd;

namespace
{

std::vector< pr::Variable > unknowns( std::size_t n )
{
    return std::vector< pr::Variable >( n, pr::Variable{ .name = "z" } );
}

std::vector< pr::Constraint > constraints( const VectorXd& targets, double tolerance = 1e-12 )
{
    std::vector< pr::Constraint > out;
    out.reserve( static_cast< std::size_t >( targets.size() ) );
    for ( const double target : targets )
    {
        out.push_back( pr::Constraint{ .name = "g", .target = target, .tolerance = tolerance } );
    }
    return out;
}

// A linear problem g = A z, by AD.
pr::DenseProblem linear(
    const MatrixXd& a, const VectorXd& b, double tolerance = 1e-12,
    double upper = std::numeric_limits< double >::infinity() )
{
    const auto m = static_cast< std::size_t >( a.rows() );
    auto variables = unknowns( static_cast< std::size_t >( a.cols() ) );
    variables[0].upper = upper;
    return pr::DenseProblem{ .variables = std::move( variables ),
                             .constraints = constraints( b, tolerance ),
                             .evaluate = pr::by_ad(
                                 [a]( const std::vector< pr::AdScalar >& z )
                                 {
                                     std::vector< pr::AdScalar > g;
                                     for ( Eigen::Index i = 0; i < a.rows(); ++i )
                                     {
                                         pr::AdScalar s{ 0.0 };
                                         for ( Eigen::Index j = 0; j < a.cols(); ++j )
                                         {
                                             s = s + a( i, j ) * z[static_cast< std::size_t >( j )];
                                         }
                                         g.push_back( s );
                                     }
                                     return g;
                                 },
                                 m ) };
}

} // namespace

TEST_CASE( "Dense solver: Newton on a square problem with a known root (25)", "[problem]" )
{
    // A circle of radius 2 and the diagonal: the root ( sqrt 2, sqrt 2 ).
    const pr::DenseProblem p{
        .variables = unknowns( 2 ),
        .constraints = constraints( VectorXd::Zero( 2 ) ),
        .evaluate = pr::by_ad(
            []( const std::vector< pr::AdScalar >& z )
            { return std::vector< pr::AdScalar >{ z[0] * z[0] + z[1] * z[1] - 4.0, z[0] - z[1] }; }, 2 )
    };
    const auto s = pr::solve( p, VectorXd{ { 1.0, 0.5 } } );
    REQUIRE( s );
    CHECK( s->method == pr::Method::Newton );
    CHECK( s->converged );
    CHECK( s->met );
    CHECK( s->within_bounds );
    CHECK( std::fabs( s->z[0] - std::numbers::sqrt2 ) < 1e-12 );
    CHECK( std::fabs( s->z[1] - std::numbers::sqrt2 ) < 1e-12 );
    CHECK( s->iterations <= 6 ); // quadratic convergence
}

TEST_CASE( "Dense solver: least norm against the closed form of a linear problem (26)", "[problem]" )
{
    const MatrixXd a{ { 1.0, 2.0, -1.0, 0.5 }, { 0.3, -1.0, 2.0, 1.0 } };
    const VectorXd b{ { 3.0, -1.0 } };
    const pr::DenseProblem p = linear( a, b );
    // The defaults: the point of least norm, the pseudo-inverse's.
    const auto plain = pr::solve( p, VectorXd::Zero( 4 ) );
    REQUIRE( plain );
    CHECK( plain->method == pr::Method::LeastNorm );
    CHECK( plain->converged );
    const VectorXd least = a.transpose() * ( a * a.transpose() ).ldlt().solve( b );
    CHECK( ( plain->z - least ).cwiseAbs().maxCoeff() < 1e-12 );
    // With weights and a reference: z0 + W^-1 A^T ( A W^-1 A^T )^-1 ( b - A z0 ).
    const VectorXd w{ { 1.0, 4.0, 0.5, 2.0 } };
    const VectorXd z0{ { 0.2, -0.1, 0.4, 1.0 } };
    const auto weighted = pr::solve( p, VectorXd::Ones( 4 ), pr::SolveOptions{ .weights = w, .reference = z0 } );
    REQUIRE( weighted );
    const MatrixXd wi = w.cwiseInverse().asDiagonal();
    const VectorXd expected =
        z0 + wi * a.transpose() * ( a * wi * a.transpose() ).ldlt().solve( VectorXd{ b - a * z0 } );
    CHECK( ( weighted->z - expected ).cwiseAbs().maxCoeff() < 1e-12 );
    CHECK( weighted->met );
}

TEST_CASE( "Dense solver: least norm meets the Lagrange conditions on a non-linear problem (26)", "[problem]" )
{
    const pr::DenseProblem p{
        .variables = unknowns( 3 ),
        .constraints = constraints( VectorXd{ { 1.0, 0.5 } } ),
        .evaluate = pr::by_ad(
            []( const std::vector< pr::AdScalar >& z )
            { return std::vector< pr::AdScalar >{ z[0] * z[0] + z[1] + z[2] * z[2] * z[2], sin( z[1] ) + z[2] }; }, 2 )
    };
    const VectorXd w{ { 1.0, 2.0, 3.0 } };
    const VectorXd z0{ { 0.1, 0.0, -0.2 } };
    const auto s = pr::solve( p, VectorXd{ { 1.0, 1.0, 1.0 } }, pr::SolveOptions{ .weights = w, .reference = z0 } );
    REQUIRE( s );
    CHECK( s->converged );
    CHECK( s->met );
    // At the nearest point on the constraints, W ( z - z0 ) lies in the range of J^T: its part outside is zero.
    const MatrixXd j = p.evaluate( s->z )->jacobian;
    const VectorXd gradient = w.asDiagonal() * ( s->z - z0 );
    const VectorXd outside = gradient - j.transpose() * ( j * j.transpose() ).ldlt().solve( VectorXd{ j * gradient } );
    CHECK( outside.cwiseAbs().maxCoeff() < 1e-9 * gradient.cwiseAbs().maxCoeff() );
}

TEST_CASE( "Dense solver: weighted least squares against a QR solution (27)", "[problem]" )
{
    const MatrixXd a{ { 1.0, 0.5 }, { 0.2, -1.0 }, { 2.0, 1.0 }, { -0.4, 0.3 }, { 1.5, 2.5 } };
    const VectorXd b{ { 1.0, 0.0, 2.5, 0.2, -1.0 } }; // inconsistent: no z meets all five
    pr::DenseProblem p = linear( a, b );
    const VectorXd tolerance{ { 1e-3, 2e-3, 1e-3, 5e-3, 1e-3 } };
    for ( Eigen::Index i = 0; i < 5; ++i )
    {
        p.constraints[static_cast< std::size_t >( i )].tolerance = tolerance[i];
    }
    const auto s = pr::solve( p, VectorXd::Zero( 2 ) );
    REQUIRE( s );
    CHECK( s->method == pr::Method::LeastSquares );
    CHECK( s->converged );
    CHECK_FALSE( s->met ); // the residuals say how far
    const MatrixXd sa = tolerance.cwiseInverse().asDiagonal() * a;
    const VectorXd expected = sa.householderQr().solve( VectorXd{ b.cwiseQuotient( tolerance ) } );
    CHECK( ( s->z - expected ).cwiseAbs().maxCoeff() < 1e-12 );
    CHECK( ( s->residual - ( a * expected - b ) ).cwiseAbs().maxCoeff() < 1e-12 );
}

TEST_CASE( "Derivative checker: an exact Jacobian passes, a wrong entry is found", "[problem]" )
{
    const auto f = []( const VectorXd& z, bool wrong ) -> std::expected< pr::Evaluation, lunopt::Error >
    {
        pr::Evaluation e{ .g = VectorXd{ { std::exp( z[0] ) * z[1], z[1] * z[2] + std::sin( z[0] ) } },
                          .jacobian = MatrixXd{ { std::exp( z[0] ) * z[1], std::exp( z[0] ), 0.0 },
                                                { std::cos( z[0] ), z[2], z[1] } } };
        if ( wrong )
        {
            e.jacobian( 1, 2 ) *= 1.01; // one entry 1 % off
        }
        return e;
    };
    pr::DenseProblem p{ .variables = unknowns( 3 ), .constraints = constraints( VectorXd::Zero( 2 ) ) };
    const VectorXd z{ { 0.3, -1.2, 2.0 } };
    p.evaluate = [&]( const VectorXd& x ) { return f( x, false ); };
    const auto good = pr::check_derivatives( p, z );
    REQUIRE( good );
    CHECK( good->passed() );
    CHECK( good->worst.error < 1e-8 );
    p.evaluate = [&]( const VectorXd& x ) { return f( x, true ); };
    const auto bad = pr::check_derivatives( p, z );
    REQUIRE( bad );
    REQUIRE( bad->wrong.size() == 1 );
    CHECK( bad->wrong[0].row == 1 );
    CHECK( bad->wrong[0].column == 2 );
    CHECK( std::fabs( bad->wrong[0].given / bad->wrong[0].difference - 1.01 ) < 1e-8 );
}

TEST_CASE( "Dense solver: steps are halved where Newton alone diverges", "[problem]" )
{
    // atan( z ) = 0 from z = 2: undamped Newton runs away (|z| > 1.39); halving brings it to 0.
    const pr::DenseProblem p{ .variables = unknowns( 1 ),
                              .constraints = constraints( VectorXd::Zero( 1 ) ),
                              .evaluate = pr::by_ad(
                                  []( const std::vector< pr::AdScalar >& z )
                                  { return std::vector< pr::AdScalar >{ atan( z[0] ) }; }, 1 ) };
    const auto s = pr::solve( p, VectorXd{ { 2.0 } } );
    REQUIRE( s );
    CHECK( s->converged );
    CHECK( std::fabs( s->z[0] ) < 1e-12 );
    CHECK( s->evaluations > s->iterations + 1 ); // some steps were halved
}

TEST_CASE( "Dense solver: a singular Jacobian is an error naming its rank", "[problem]" )
{
    // Two constraints that are one.
    const MatrixXd a{ { 1.0, 1.0 }, { 2.0, 2.0 } };
    const auto singular = pr::solve( linear( a, VectorXd{ { 1.0, 2.0 } } ), VectorXd::Zero( 2 ) );
    REQUIRE_FALSE( singular );
    CHECK_THAT( singular.error().message, ContainsSubstring( "rank 1 of 2" ) );
}

TEST_CASE( "Dense solver: a function with the wrong number of values is an error", "[problem]" )
{
    const pr::DenseProblem wrong{
        .variables = unknowns( 1 ),
        .constraints = constraints( VectorXd::Zero( 2 ) ),
        .evaluate =
            pr::by_ad( []( const std::vector< pr::AdScalar >& z ) { return std::vector< pr::AdScalar >{ z[0] }; }, 2 )
    };
    const auto e = pr::solve( wrong, VectorXd::Zero( 1 ) );
    REQUIRE_FALSE( e );
    CHECK_THAT( e.error().message, ContainsSubstring( "1 values for 2 constraints" ) );
}

TEST_CASE( "Dense solver: a start of the wrong size is an error", "[problem]" )
{
    const auto e = pr::solve( linear( MatrixXd::Identity( 2, 2 ), VectorXd::Ones( 2 ) ), VectorXd::Zero( 3 ) );
    REQUIRE_FALSE( e );
    CHECK_THAT( e.error().message, ContainsSubstring( "a start of 3 values" ) );
}

TEST_CASE( "Dense solver: bounds are reported, not enforced", "[problem]" )
{
    const auto s =
        pr::solve( linear( MatrixXd::Identity( 2, 2 ), VectorXd{ { 3.0, 0.5 } }, 1e-12, 2.0 ), VectorXd::Zero( 2 ) );
    REQUIRE( s );
    CHECK( s->met );
    CHECK_FALSE( s->within_bounds );
}
