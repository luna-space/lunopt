// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The dual numbers (dual.hpp) against derivatives in closed form, first and second order; the problems by automatic
// differentiation (ad.hpp) against them; the error type made from and converted to a caller's own (error.hpp).
#include <cmath>
#include <cstddef>
#include <expected>
#include <format>
#include <functional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>

#include "lunopt/ad.hpp"
#include "lunopt/dual.hpp"
#include "lunopt/error.hpp"

using Eigen::VectorXd;
using D1 = lunopt::Dual< double >;
using D2 = lunopt::Dual< D1 >;

namespace
{

// A function of two unknowns using every operation and function of dual.hpp.
template< class T >
T mixed( const T& x, const T& y )
{
    using std::atan2;
    using std::cos;
    using std::exp;
    using std::log;
    using std::sin;
    using std::sqrt;
    using std::tanh;
    return sqrt( x * x + y * y ) + exp( 0.5 * x ) * sin( y ) - log( x ) / ( 2.0 + cos( x * y ) ) + atan2( y, x ) +
           tanh( x - y ) * ( 3.0 - y ) - x / y;
}

// Central differences of `f` in its unknown j, of step h.
template< class F >
double difference( const F& f, std::vector< double > x, std::size_t j, double h )
{
    std::vector< double > lo = x;
    lo[j] -= h;
    x[j] += h;
    return ( f( x ) - f( lo ) ) / ( 2.0 * h );
}

// A caller's own error type, as an application's: more members, designated initialisers.
// NOLINTBEGIN(readability-redundant-member-init)
struct TheirError
{
    std::string component;
    std::string message;
    std::string path{};
};
// NOLINTEND(readability-redundant-member-init)

} // namespace

TEST_CASE( "Dual numbers: first derivatives against differences, values bitwise", "[ad]" )
{
    const std::vector< double > at{ 1.3, -0.7 };
    const auto plain = []( const std::vector< double >& x ) { return mixed( x[0], x[1] ); };
    const D1 r = mixed( D1::variable( at[0], 0, 2 ), D1::variable( at[1], 1, 2 ) );
    CHECK( r.v == plain( at ) );
    for ( std::size_t j = 0; j < 2; ++j )
    {
        CHECK( std::fabs( r.d.get( j ) - difference( plain, at, j, 1e-5 ) ) < 1e-8 );
    }
}

TEST_CASE( "Dual numbers: second derivatives by nesting against differences of the first", "[ad]" )
{
    const std::vector< double > at{ 0.9, 1.6 };
    const D2 x = D2::variable( D1::variable( at[0], 0, 2 ), 0, 2 );
    const D2 y = D2::variable( D1::variable( at[1], 1, 2 ), 1, 2 );
    const D2 r = mixed( x, y );
    for ( std::size_t j = 0; j < 2; ++j )
    {
        // The first derivative j as a function of the unknowns, by first-order duals.
        const auto first = [j]( const std::vector< double >& v )
        { return mixed( D1::variable( v[0], 0, 2 ), D1::variable( v[1], 1, 2 ) ).d.get( j ); };
        CHECK( r.d.get( j ).v == first( at ) );
        for ( std::size_t k = 0; k < 2; ++k )
        {
            CHECK( std::fabs( r.d.get( j ).d.get( k ) - difference( first, at, k, 1e-5 ) ) < 1e-7 );
        }
    }
    CHECK( r.d.get( 0 ).d.get( 1 ) == r.d.get( 1 ).d.get( 0 ) );
}

TEST_CASE( "Dual numbers: the remaining functions in closed form, comparisons by value", "[ad]" )
{
    const D1 x = D1::variable( 0.4, 0, 1 );
    CHECK( std::fabs( tan( x ).d.get( 0 ) - 1.0 / ( std::cos( 0.4 ) * std::cos( 0.4 ) ) ) < 1e-15 );
    CHECK( std::fabs( asin( x ).d.get( 0 ) - 1.0 / std::sqrt( 1.0 - 0.16 ) ) < 1e-15 );
    CHECK( std::fabs( acos( x ).d.get( 0 ) + 1.0 / std::sqrt( 1.0 - 0.16 ) ) < 1e-15 );
    CHECK( std::fabs( atan( x ).d.get( 0 ) - 1.0 / 1.16 ) < 1e-15 );
    CHECK( std::fabs( sinh( x ).d.get( 0 ) - std::cosh( 0.4 ) ) < 1e-15 );
    CHECK( std::fabs( cosh( x ).d.get( 0 ) - std::sinh( 0.4 ) ) < 1e-15 );
    CHECK( std::fabs( pow( x, 2.5 ).d.get( 0 ) - 2.5 * std::pow( 0.4, 1.5 ) ) < 1e-15 );
    const D1 p = pow( x, x );
    CHECK( p.v == std::pow( 0.4, 0.4 ) );
    CHECK( std::fabs( p.d.get( 0 ) - p.v * ( std::log( 0.4 ) + 1.0 ) ) < 1e-15 );
    CHECK( abs( -x ).d.get( 0 ) == 1.0 );
    CHECK( abs( x ).d.get( 0 ) == 1.0 );
    CHECK( x < 0.5 );
    CHECK( 0.5 > x );
    CHECK( x == 0.4 );
    CHECK( D2{ x } <= 0.4 );
    D1 y = x;
    y *= x;
    y += 1.0;
    y /= x;
    y -= x;
    CHECK( std::fabs( y.v - 2.5 ) < 1e-15 );
    CHECK( std::fabs( y.d.get( 0 ) + 1.0 / 0.16 ) < 1e-13 );
}

TEST_CASE( "Problems by automatic differentiation: the Jacobian and the Lagrangian's Hessian in closed form", "[ad]" )
{
    // g( x ) = ( x0 x1 - 1, x0^2 + sin x1 ), f( x ) = x0^2 x1.
    const auto g = []( const auto& x ) { return std::vector{ x[0] * x[1] - 1.0, x[0] * x[0] + sin( x[1] ) }; };
    const auto f = []( const auto& x ) { return x[0] * x[0] * x[1]; };
    const auto p = lunopt::sparse_by_ad(
        { lunopt::Variable{ .name = "a" }, lunopt::Variable{ .name = "b" } },
        { lunopt::Constraint{ .name = "c" }, lunopt::Constraint{ .name = "d" } }, g, f );
    const VectorXd z{ { 1.5, 0.3 } };
    const auto j = p.derivatives( z );
    REQUIRE( j );
    CHECK( j->jacobian.coeff( 0, 0 ) == 0.3 );
    CHECK( j->jacobian.coeff( 1, 1 ) == std::cos( 0.3 ) );
    const auto o = p.objective( z );
    REQUIRE( o );
    CHECK( o->gradient[0] == 2.0 * 1.5 * 0.3 );
    // W = sigma [ 2 x1, 2 x0; 2 x0, 0 ] + y0 [ 0, 1; 1, 0 ] + y1 [ 2, 0; 0, -sin x1 ], the lower triangle.
    const auto w = p.hessian( z, 2.0, VectorXd{ { 0.5, -1.0 } } );
    REQUIRE( w );
    CHECK( w->coeff( 0, 0 ) == 2.0 * 2.0 * 0.3 - 2.0 );
    CHECK( w->coeff( 1, 0 ) == 2.0 * 2.0 * 1.5 + 0.5 );
    CHECK( w->coeff( 0, 1 ) == 0.0 );
    CHECK( std::fabs( w->coeff( 1, 1 ) - std::sin( 0.3 ) ) < 1e-16 );
}

TEST_CASE( "The error type: made from a caller's own, and returned as one", "[error]" )
{
    // A problem's function returning the caller's error type fits the problem's std::function.
    const lunopt::Evaluate evaluate = []( const VectorXd& ) -> std::expected< lunopt::Evaluation, TheirError >
    { return std::unexpected{ TheirError{ .component = "model", .message = "refused", .path = "x" } }; };
    const auto e = evaluate( VectorXd::Zero( 1 ) );
    REQUIRE( !e );
    CHECK( e.error().component == "model" );
    CHECK( std::format( "{}", e.error() ) == "model: refused" );
    // LUNOPT's error carried on as the caller's.
    const auto carried = [&]() -> std::expected< int, TheirError >
    {
        if ( !e )
        {
            return std::unexpected{ e.error() };
        }
        return 0;
    }();
    REQUIRE( !carried );
    CHECK( carried.error().message == "refused" );
    CHECK( carried.error().path.empty() );
}

TEST_CASE( "The error type: a vector's result with a caller's error, through with_error", "[error]" )
{
    // std::expected< VectorXd, TheirError > does not convert (Eigen's vector takes anything in a constructor).
    const auto theirs = []( const VectorXd& z ) -> std::expected< VectorXd, TheirError >
    {
        if ( z[0] < 0.0 )
        {
            return std::unexpected{ TheirError{ .component = "model", .message = "below" } };
        }
        return VectorXd{ 2.0 * z };
    };
    const lunopt::SparseValues values = [&]( const VectorXd& z ) { return lunopt::with_error( theirs( z ) ); };
    const auto good = values( VectorXd::Ones( 2 ) );
    REQUIRE( good );
    CHECK( ( *good )[1] == 2.0 );
    const auto bad = values( -VectorXd::Ones( 2 ) );
    REQUIRE( !bad );
    CHECK( std::format( "{}", bad.error() ) == "model: below" );
}
