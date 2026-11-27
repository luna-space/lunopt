// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The small dense solver for equations alone (docs/algorithm.md section 6, (24) to (27)). With n unknowns and m
// constraints, J = dg / dz, r = g( z ) - g*:
//
//   n = m   Newton                 z <- z - J^-1 r                                                       (25)
//   n > m   least norm             z <- z_0 + W^-1 J^T ( J W^-1 J^T )^-1 ( g* - g - J ( z_0 - z ) )       (26)
//   n < m   weighted least squares z <- z - ( J^T S J )^-1 J^T S r,   S = diag( 1 / tolerance^2 )         (27)
//
// W is diagonal (the options' weights, 1 by default), z_0 the options' reference (0 by default), so that (26) with
// the defaults is the point of least sum of squares on the linearised constraints. A step is halved while the
// violation sum( ( r_i / tolerance_i )^2 ) does not fall; least norm also accepts a step that keeps every
// constraint met, since it moves along them towards z_0. Converged: Newton when every constraint is met; least
// norm when, besides, its full step is below `stationary` in units of the unknowns' scales; least squares when its
// step is that small, whether or not the constraints are met (the residuals say how far they are not).
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <string>
#include <utility>

#include <Eigen/Core>
#include <Eigen/QR>

#include "lunopt/dense.hpp"
#include "lunopt/error.hpp"

namespace lunopt
{

enum class Method : std::uint8_t
{
    Newton,
    LeastNorm,
    LeastSquares,
};

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct SolveOptions
{
    int max_iterations{ 30 };
    int max_halvings{ 20 };
    double stationary{ 1e-10 };  // a step this small, in units of the unknowns' scales, is no step
    Eigen::VectorXd weights{};   // W's diagonal, (26); empty: 1
    Eigen::VectorXd reference{}; // z_0, (26); empty: 0
};

struct SolveResult
{
    Eigen::VectorXd z{};
    Eigen::VectorXd g{};
    Eigen::VectorXd residual{}; // g - target
    Method method{ Method::Newton };
    int iterations{ 0 };
    int evaluations{ 0 };
    bool met{ false };       // every constraint within its tolerance
    bool converged{ false }; // as the header says, by method
    bool within_bounds{ false };
};
// NOLINTEND(readability-redundant-member-init)

namespace detail::dense_solver_impl
{

[[nodiscard]] inline Error error( std::string message )
{
    return Error{ "lunopt.dense_solver", std::move( message ) };
}

struct Columns
{
    Eigen::VectorXd target;
    Eigen::VectorXd tolerance;
    Eigen::VectorXd scale;
};

[[nodiscard]] inline Columns columns( const DenseProblem& p )
{
    const auto m = static_cast< Eigen::Index >( p.equations() );
    const auto n = static_cast< Eigen::Index >( p.unknowns() );
    Columns c{ .target = Eigen::VectorXd( m ), .tolerance = Eigen::VectorXd( m ), .scale = Eigen::VectorXd( n ) };
    for ( Eigen::Index i = 0; i < m; ++i )
    {
        c.target[i] = p.constraints[static_cast< std::size_t >( i )].target;
        c.tolerance[i] = p.constraints[static_cast< std::size_t >( i )].tolerance;
    }
    for ( Eigen::Index j = 0; j < n; ++j )
    {
        c.scale[j] = p.variables[static_cast< std::size_t >( j )].scale;
    }
    return c;
}

[[nodiscard]] inline double violation( const Eigen::VectorXd& residual, const Eigen::VectorXd& tolerance )
{
    return residual.cwiseQuotient( tolerance ).squaredNorm();
}

[[nodiscard]] inline bool met( const Eigen::VectorXd& residual, const Eigen::VectorXd& tolerance )
{
    return ( residual.cwiseAbs().array() <= tolerance.array() ).all();
}

// The full step from z by the method; an error when J lacks the rank the method needs.
[[nodiscard]] inline std::expected< Eigen::VectorXd, Error > step(
    Method method, const Eigen::MatrixXd& j, const Eigen::VectorXd& r, const Eigen::VectorXd& z, const Columns& c,
    const Eigen::VectorXd& w, const Eigen::VectorXd& z0 )
{
    const Eigen::Index m = j.rows();
    const Eigen::Index n = j.cols();
    if ( method == Method::Newton )
    {
        const Eigen::ColPivHouseholderQR< Eigen::MatrixXd > qr( j );
        if ( qr.rank() < n )
        {
            return std::unexpected{ error(
                std::format(
                    "the Jacobian has rank {} of {}: the unknowns cannot move the constraints independently", qr.rank(),
                    n ) ) };
        }
        return Eigen::VectorXd{ -qr.solve( r ) };
    }
    if ( method == Method::LeastNorm )
    {
        const Eigen::MatrixXd jw = j * w.cwiseInverse().asDiagonal(); // J W^-1
        const Eigen::MatrixXd a = jw * j.transpose();                 // J W^-1 J^T, m x m
        const Eigen::ColPivHouseholderQR< Eigen::MatrixXd > qr( a );
        if ( qr.rank() < m )
        {
            return std::unexpected{ error(
                std::format(
                    "the Jacobian has rank {} of {} constraints: some cannot be met by these unknowns", qr.rank(),
                    m ) ) };
        }
        const Eigen::VectorXd y = qr.solve( Eigen::VectorXd{ -r - j * ( z0 - z ) } );
        return Eigen::VectorXd{ z0 + jw.transpose() * y - z };
    }
    // Least squares on S^1/2 J, by QR.
    const Eigen::MatrixXd sj = c.tolerance.cwiseInverse().asDiagonal() * j;
    const Eigen::ColPivHouseholderQR< Eigen::MatrixXd > qr( sj );
    if ( qr.rank() < n )
    {
        return std::unexpected{ error(
            std::format(
                "the Jacobian has rank {} of {} unknowns: the constraints do not determine them", qr.rank(), n ) ) };
    }
    return Eigen::VectorXd{ -qr.solve( Eigen::VectorXd{ r.cwiseQuotient( c.tolerance ) } ) };
}

[[nodiscard]] inline Method method_of( Eigen::Index n, Eigen::Index m ) noexcept
{
    if ( n == m )
    {
        return Method::Newton;
    }
    return n > m ? Method::LeastNorm : Method::LeastSquares;
}

// The step from z along `full`, halved while the violation does not fall (least norm also takes a step that keeps
// every constraint met); the evaluation there, or nothing when no step is taken.
[[nodiscard]] inline std::expected< std::optional< std::pair< Eigen::VectorXd, Evaluation > >, Error > line_search(
    const DenseProblem& p, const Eigen::VectorXd& z, const Eigen::VectorXd& full, const Eigen::VectorXd& r,
    Method method, bool small, const Columns& c, const SolveOptions& options, int& evaluations )
{
    const double before = violation( r, c.tolerance );
    double alpha = 1.0;
    for ( int h = 0; h <= options.max_halvings; ++h, alpha /= 2.0 )
    {
        Eigen::VectorXd trial = z + alpha * full;
        auto next = p.evaluate( trial );
        ++evaluations;
        if ( !next )
        {
            return std::unexpected{ next.error() };
        }
        const Eigen::VectorXd r_next = next->g - c.target;
        const double after = violation( r_next, c.tolerance );
        const bool keeps = method == Method::LeastNorm && met( r_next, c.tolerance );
        if ( after < before || keeps || ( small && after <= before ) )
        {
            return std::optional{ std::pair{ std::move( trial ), std::move( *next ) } };
        }
    }
    return std::optional< std::pair< Eigen::VectorXd, Evaluation > >{};
}

[[nodiscard]] inline bool within_bounds( const DenseProblem& p, const Eigen::VectorXd& z ) noexcept
{
    for ( Eigen::Index j = 0; j < z.size(); ++j )
    {
        const Variable& v = p.variables[static_cast< std::size_t >( j )];
        if ( z[j] < v.lower || z[j] > v.upper )
        {
            return false;
        }
    }
    return true;
}

} // namespace detail::dense_solver_impl

// Solves the problem from z by (25), (26) or (27); the method follows from n and m.
[[nodiscard]] inline std::expected< SolveResult, Error > solve(
    const DenseProblem& p, Eigen::VectorXd z, const SolveOptions& options = {} )
{
    namespace impl = detail::dense_solver_impl;
    const auto n = static_cast< Eigen::Index >( p.unknowns() );
    const auto m = static_cast< Eigen::Index >( p.equations() );
    if ( n == 0 || m == 0 || z.size() != n )
    {
        return std::unexpected{ impl::error(
            std::format( "{} unknowns, {} constraints and a start of {} values", n, m, z.size() ) ) };
    }
    const impl::Columns c = impl::columns( p );
    const Eigen::VectorXd w = options.weights.size() == n ? options.weights : Eigen::VectorXd::Ones( n );
    const Eigen::VectorXd z0 = options.reference.size() == n ? options.reference : Eigen::VectorXd::Zero( n );
    if ( ( c.tolerance.array() <= 0.0 ).any() || ( w.array() <= 0.0 ).any() || ( c.scale.array() <= 0.0 ).any() )
    {
        return std::unexpected{ impl::error( "tolerances, weights and scales must be positive" ) };
    }
    SolveResult out{ .method = impl::method_of( n, m ), .evaluations = 1 };
    auto at = p.evaluate( z );
    if ( !at )
    {
        return std::unexpected{ at.error() };
    }
    while ( out.iterations < options.max_iterations )
    {
        const Eigen::VectorXd r = at->g - c.target;
        const bool is_met = impl::met( r, c.tolerance );
        if ( out.method == Method::Newton && is_met )
        {
            out.converged = true;
            break;
        }
        const auto full = impl::step( out.method, at->jacobian, r, z, c, w, z0 );
        if ( !full )
        {
            return std::unexpected{ full.error() };
        }
        const bool small = full->cwiseQuotient( c.scale ).cwiseAbs().maxCoeff() <= options.stationary;
        if ( small && ( out.method == Method::LeastSquares || is_met ) )
        {
            out.converged = true;
            break;
        }
        ++out.iterations;
        auto next = impl::line_search( p, z, *full, r, out.method, small, c, options, out.evaluations );
        if ( !next )
        {
            return std::unexpected{ next.error() };
        }
        if ( !next->has_value() )
        {
            break; // no step lowers the violation: a local minimum of it, or a wrong Jacobian
        }
        z = std::move( ( *next )->first );
        at = std::move( ( *next )->second );
    }
    out.converged = out.converged || ( out.method == Method::Newton && impl::met( at->g - c.target, c.tolerance ) );
    out.z = z;
    out.g = at->g;
    out.residual = at->g - c.target;
    out.met = impl::met( out.residual, c.tolerance );
    out.within_bounds = impl::within_bounds( p, z );
    return out;
}

} // namespace lunopt
