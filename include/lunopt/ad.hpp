// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// Problems by automatic differentiation: the dense evaluation (`by_ad`), the objective (`objective_by_ad`) and the
// whole sparse problem (`sparse_by_ad`) from functions generic over the scalar type, called with dual numbers of one
// column per unknown (dense inside: for small problems and tests). Optional: the solvers do not need it.
//
// The dual types are a family (`Duals`, lunad's of dual.hpp by default): First, made by First::variable( value, j, n ),
// with its value .v and its derivatives .d.get( j ); Second, a dual of First's (the Hessian's). A caller whose
// functions are written for dual numbers of its own gives their family instead.
#include <concepts>
#include <cstddef>
#include <expected>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "lunopt/dense.hpp"
#include "lunopt/dual.hpp"
#include "lunopt/error.hpp"
#include "lunopt/sparse.hpp"
#include "lunopt/sqp.hpp"

namespace lunopt
{

// lunad's dual numbers, any number of columns (dual.hpp).
struct Duals
{
    using First = Dual< double >;
    using Second = Dual< Dual< double > >;
};

// The first-order dual `by_ad` and `objective_by_ad` call a function with by default.
using AdScalar = Duals::First;

namespace detail::ad_impl
{

[[nodiscard]] inline Error error( std::string message )
{
    return Error{ "lunopt.ad", std::move( message ) };
}

// The unknowns as doubles, Ds::First or Ds::Second.
template< class Ds, class T >
[[nodiscard]] std::vector< T > unknowns_as( const Eigen::VectorXd& z )
{
    using First = Ds::First;
    const auto n = static_cast< std::size_t >( z.size() );
    std::vector< T > x;
    x.reserve( n );
    for ( std::size_t j = 0; j < n; ++j )
    {
        const double v = z[static_cast< Eigen::Index >( j )];
        if constexpr ( std::same_as< T, double > )
        {
            x.push_back( v );
        }
        else if constexpr ( std::same_as< T, First > )
        {
            x.push_back( First::variable( v, j, n ) );
        }
        else
        {
            x.push_back( T::variable( First::variable( v, j, n ), j, n ) );
        }
    }
    return x;
}

// The function's values: a std::vector< T >, or a std::expected of one, of m values.
template< class G, class T >
[[nodiscard]] std::expected< std::vector< T >, Error > constraints_at(
    const G& g, const std::vector< T >& x, std::size_t m )
{
    auto result = g( x );
    std::vector< T > y;
    if constexpr ( requires { result.has_value(); } )
    {
        if ( !result )
        {
            return std::unexpected{ Error( result.error() ) };
        }
        y = std::move( *result );
    }
    else
    {
        y = std::move( result );
    }
    if ( y.size() != m )
    {
        return std::unexpected{ error( std::format( "the function gave {} values for {} constraints", y.size(), m ) ) };
    }
    return y;
}

// The Jacobian of g at z by first-order duals.
template< class Ds, class G >
[[nodiscard]] std::expected< SparseEvaluation, Error > jacobian_by_ad(
    const G& g, std::size_t m, const Eigen::VectorXd& z )
{
    auto y = constraints_at( g, unknowns_as< Ds, typename Ds::First >( z ), m );
    if ( !y )
    {
        return std::unexpected{ y.error() };
    }
    const auto n = static_cast< std::size_t >( z.size() );
    SparseEvaluation out{ .g = Eigen::VectorXd( static_cast< Eigen::Index >( m ) ),
                          .jacobian =
                              SparseMatrix( static_cast< Eigen::Index >( m ), static_cast< Eigen::Index >( n ) ) };
    std::vector< Eigen::Triplet< double > > entries;
    for ( std::size_t i = 0; i < m; ++i )
    {
        out.g[static_cast< Eigen::Index >( i )] = ( *y )[i].v;
        for ( std::size_t j = 0; j < n; ++j )
        {
            if ( const double d = ( *y )[i].d.get( j ); d != 0.0 )
            {
                entries.emplace_back( static_cast< int >( i ), static_cast< int >( j ), d );
            }
        }
    }
    out.jacobian.setFromTriplets( entries.begin(), entries.end() );
    return out;
}

// W (docs/algorithm.md (5)) at z by nested duals of the Lagrangian sigma f + w^T g; the lower triangle.
template< class Ds, class G, class F >
[[nodiscard]] std::expected< SparseMatrix, Error > hessian_by_ad(
    const G& g, const F& f, std::size_t m, const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& w )
{
    using Second = Ds::Second;
    const auto x = unknowns_as< Ds, Second >( z );
    auto y = constraints_at( g, x, m );
    if ( !y )
    {
        return std::unexpected{ y.error() };
    }
    Second lagrangian = sigma * f( x );
    for ( std::size_t i = 0; i < m; ++i )
    {
        lagrangian = lagrangian + w[static_cast< Eigen::Index >( i )] * ( *y )[i];
    }
    const auto n = static_cast< std::size_t >( z.size() );
    SparseMatrix out( static_cast< Eigen::Index >( n ), static_cast< Eigen::Index >( n ) );
    std::vector< Eigen::Triplet< double > > entries;
    for ( std::size_t j = 0; j < n; ++j )
    {
        const typename Ds::First column = lagrangian.d.get( j );
        for ( std::size_t k = j; k < n; ++k )
        {
            if ( const double h = column.d.get( k ); h != 0.0 )
            {
                entries.emplace_back( static_cast< int >( k ), static_cast< int >( j ), h );
            }
        }
    }
    out.setFromTriplets( entries.begin(), entries.end() );
    return out;
}

} // namespace detail::ad_impl

// An evaluation by automatic differentiation of `f`, which takes the unknowns as a std::vector< T > and returns the m
// constraint functions as a std::vector< T >, for T = double and T = Ds::First; it may also return
// std::expected< std::vector< T >, E > (E Error or an error type like it, error.hpp).
template< class Ds = Duals, class F >
[[nodiscard]] Evaluate by_ad( F f, std::size_t m )
{
    return [f = std::move( f ), m]( const Eigen::VectorXd& z ) -> std::expected< Evaluation, Error >
    {
        namespace impl = detail::ad_impl;
        auto y = impl::constraints_at( f, impl::unknowns_as< Ds, typename Ds::First >( z ), m );
        if ( !y )
        {
            return std::unexpected{ y.error() };
        }
        const auto n = static_cast< std::size_t >( z.size() );
        Evaluation out{ .g = Eigen::VectorXd( static_cast< Eigen::Index >( m ) ),
                        .jacobian = Eigen::MatrixXd::Zero(
                            static_cast< Eigen::Index >( m ), static_cast< Eigen::Index >( n ) ) };
        for ( std::size_t i = 0; i < m; ++i )
        {
            const auto row = static_cast< Eigen::Index >( i );
            out.g[row] = ( *y )[i].v;
            for ( std::size_t j = 0; j < n; ++j )
            {
                out.jacobian( row, static_cast< Eigen::Index >( j ) ) = ( *y )[i].d.get( j );
            }
        }
        return out;
    };
}

// An objective by automatic differentiation of `f`, which takes the unknowns as a std::vector< T > and returns T, for
// T = Ds::First.
template< class Ds = Duals, class F >
[[nodiscard]] Objective objective_by_ad( F f )
{
    return [f = std::move( f )]( const Eigen::VectorXd& z ) -> std::expected< ObjectiveValue, Error >
    {
        using First = Ds::First;
        const auto n = static_cast< std::size_t >( z.size() );
        const std::vector< First > x = detail::ad_impl::unknowns_as< Ds, First >( z );
        const First y = f( x );
        ObjectiveValue out{ .f = y.v, .gradient = Eigen::VectorXd( z.size() ) };
        for ( std::size_t j = 0; j < n; ++j )
        {
            out.gradient[static_cast< Eigen::Index >( j )] = y.d.get( j );
        }
        return out;
    };
}

// A sparse problem by automatic differentiation of `g` (the m constraint functions) and `f` (the objective), both
// taking the unknowns as a std::vector< T > for T = double, Ds::First and Ds::Second: the Jacobian by first-order
// duals, the Hessian (5) by nested duals of the Lagrangian. Dense inside: for small problems and tests.
template< class Ds = Duals, class G, class F >
[[nodiscard]] SparseProblem sparse_by_ad(
    std::vector< Variable > variables, std::vector< Constraint > constraints, G g, F f )
{
    namespace impl = detail::ad_impl;
    const std::size_t m = constraints.size();
    SparseProblem p{ .variables = std::move( variables ), .constraints = std::move( constraints ) };
    p.objective = objective_by_ad< Ds >( f );
    p.values = [g, m]( const Eigen::VectorXd& z ) -> std::expected< Eigen::VectorXd, Error >
    {
        auto y = impl::constraints_at( g, impl::unknowns_as< Ds, double >( z ), m );
        if ( !y )
        {
            return std::unexpected{ y.error() };
        }
        return Eigen::Map< const Eigen::VectorXd >( y->data(), static_cast< Eigen::Index >( m ) );
    };
    p.derivatives = [g, m]( const Eigen::VectorXd& z ) { return impl::jacobian_by_ad< Ds >( g, m, z ); };
    p.hessian = [g, f, m]( const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& w )
    { return impl::hessian_by_ad< Ds >( g, f, m, z, sigma, w ); };
    return p;
}

} // namespace lunopt
