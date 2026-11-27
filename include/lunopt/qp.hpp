// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The dense convex quadratic programme of the dense SQP (docs/algorithm.md section 5; the QP (6) with B for W):
//
//   min  g^T p + 1/2 p^T H p    subject to   A p = b,   lo <= p <= hi
//
// with H positive definite (semi-definite where the equality constraints and the bounds leave no direction in which
// it is singular), by a primal active-set method on the bounds. The start is the point of least violation,
// min || A p - b ||^2 within the bounds (the same method with H = A^T A and no equality constraints, from the bounds'
// projection of 0); where A p = b cannot be met within the bounds, that point is the answer (`feasible` false), the
// dense SQP's least-violation step. Each iteration solves the problem on the free variables with the equality
// constraints by a complete orthogonal decomposition of its KKT matrix (the minimum-norm solution where the equality
// constraints are dependent), then either moves to the first bound in the way (added to the working set) or, at a
// stationary point, releases the bound whose multiplier has the wrong sign. KKT conditions of the answer (23):
//
//   H p + g + A^T lambda - nu = 0,   nu_j >= 0 at a lower bound, nu_j <= 0 at an upper one, nu_j = 0 when free.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/QR>

namespace lunopt
{

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct QpOptions
{
    int max_iterations{ 500 };
    double feasibility{ 1e-9 }; // A p = b is met within feasibility ( |b| + |A| |p| ), row by row at most
};

struct QpResult
{
    Eigen::VectorXd p{};
    Eigen::VectorXd lambda{}; // the equality constraints' multipliers
    Eigen::VectorXd nu{};     // the bounds' multipliers
    bool feasible{ true };    // false: p is the point of least violation
    bool converged{ true };   // false: the iteration limit was reached
    double violation{ 0.0 };  // || A p - b ||_inf
    int iterations{ 0 };
};
// NOLINTEND(readability-redundant-member-init)

namespace detail::qp_impl
{

enum class Side : std::int8_t
{
    Lower = -1,
    Free = 0,
    Upper = 1,
};

// A view of one call's arguments.
// NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
struct Data
{
    const Eigen::MatrixXd& h;
    const Eigen::VectorXd& g;
    const Eigen::MatrixXd& a;
    const Eigen::VectorXd& b;
    const Eigen::VectorXd& lo;
    const Eigen::VectorXd& hi;
};
// NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

// The bounds a point lies on.
[[nodiscard]] inline std::vector< Side > sides_at( const Eigen::VectorXd& p, const Data& d )
{
    std::vector< Side > out( static_cast< std::size_t >( p.size() ), Side::Free );
    for ( Eigen::Index j = 0; j < p.size(); ++j )
    {
        if ( p[j] <= d.lo[j] )
        {
            out[static_cast< std::size_t >( j )] = Side::Lower;
        }
        else if ( p[j] >= d.hi[j] )
        {
            out[static_cast< std::size_t >( j )] = Side::Upper;
        }
    }
    return out;
}

// The step d on the free variables (fixed ones 0) and the equality multipliers: the KKT system
// [ H_FF  A_F^T ; A_F  0 ] [ d_F ; lambda ] = [ -( H p + g )_F ; b - A p ], by a complete orthogonal decomposition.
inline void free_step(
    const Data& d, const Eigen::VectorXd& p, const std::vector< Side >& side, Eigen::VectorXd& step,
    Eigen::VectorXd& lambda )
{
    std::vector< Eigen::Index > free;
    for ( std::size_t j = 0; j < side.size(); ++j )
    {
        if ( side[j] == Side::Free )
        {
            free.push_back( static_cast< Eigen::Index >( j ) );
        }
    }
    const auto nf = static_cast< Eigen::Index >( free.size() );
    const Eigen::Index m = d.a.rows();
    const Eigen::VectorXd r = d.h * p + d.g;
    Eigen::MatrixXd kkt = Eigen::MatrixXd::Zero( nf + m, nf + m );
    Eigen::VectorXd rhs( nf + m );
    for ( Eigen::Index i = 0; i < nf; ++i )
    {
        for ( Eigen::Index k = 0; k < nf; ++k )
        {
            kkt( i, k ) = d.h( free[static_cast< std::size_t >( i )], free[static_cast< std::size_t >( k )] );
        }
        for ( Eigen::Index c = 0; c < m; ++c )
        {
            kkt( i, nf + c ) = d.a( c, free[static_cast< std::size_t >( i )] );
            kkt( nf + c, i ) = d.a( c, free[static_cast< std::size_t >( i )] );
        }
        rhs[i] = -r[free[static_cast< std::size_t >( i )]];
    }
    if ( m > 0 )
    {
        rhs.tail( m ) = d.b - d.a * p;
    }
    step = Eigen::VectorXd::Zero( p.size() );
    if ( nf + m == 0 )
    {
        lambda = Eigen::VectorXd( 0 );
        return; // every variable on a bound and no equality constraint: no step
    }
    const Eigen::VectorXd x = Eigen::CompleteOrthogonalDecomposition< Eigen::MatrixXd >( kkt ).solve( rhs );
    for ( Eigen::Index i = 0; i < nf; ++i )
    {
        step[free[static_cast< std::size_t >( i )]] = x[i];
    }
    lambda = x.tail( m );
}

// The bound with the multiplier of the wrong sign furthest from zero, or -1.
[[nodiscard]] inline Eigen::Index released(
    const std::vector< Side >& side, const Eigen::VectorXd& nu, double tolerance )
{
    Eigen::Index worst = -1;
    double size = tolerance;
    for ( std::size_t j = 0; j < side.size(); ++j )
    {
        double wrong = 0.0;
        if ( side[j] == Side::Lower )
        {
            wrong = -nu[static_cast< Eigen::Index >( j )];
        }
        else if ( side[j] == Side::Upper )
        {
            wrong = nu[static_cast< Eigen::Index >( j )];
        }
        if ( wrong > size )
        {
            size = wrong;
            worst = static_cast< Eigen::Index >( j );
        }
    }
    return worst;
}

// How far along the step p stays within the bounds (at most 1), and the bound in the way (-1: none).
[[nodiscard]] inline std::pair< double, Eigen::Index > ratio_test(
    const Data& d, const Eigen::VectorXd& p, const Eigen::VectorXd& step )
{
    double alpha = 1.0;
    Eigen::Index blocking = -1;
    for ( Eigen::Index j = 0; j < p.size(); ++j )
    {
        if ( step[j] < 0.0 && p[j] + alpha * step[j] < d.lo[j] )
        {
            alpha = std::max( 0.0, ( d.lo[j] - p[j] ) / step[j] );
            blocking = j;
        }
        else if ( step[j] > 0.0 && p[j] + alpha * step[j] > d.hi[j] )
        {
            alpha = std::max( 0.0, ( d.hi[j] - p[j] ) / step[j] );
            blocking = j;
        }
    }
    return { alpha, blocking };
}

// The primal active-set iteration from p (within the bounds, A p = b where there are equality constraints): the
// minimiser on the working set, or the first bound in the way, which joins the set; at the working set's minimiser,
// the bound whose multiplier has the wrong sign leaves it, until none has. No step is judged small: a full step ends
// on the set's minimiser, whatever its size (the constraints are scaled by their tolerances, so that a step of
// 1e-16 may be the one that meets them).
inline void active_set( const Data& d, Eigen::VectorXd& p, QpResult& out, const QpOptions& options )
{
    std::vector< Side > side = sides_at( p, d );
    Eigen::VectorXd step;
    Eigen::VectorXd lambda;
    const double scale = 1.0 + d.g.cwiseAbs().maxCoeff() + d.h.cwiseAbs().maxCoeff();
    for ( ; out.iterations < options.max_iterations; ++out.iterations )
    {
        free_step( d, p, side, step, lambda );
        const auto [alpha, blocking] = ratio_test( d, p, step );
        p += alpha * step;
        if ( blocking >= 0 )
        {
            const bool lower = step[blocking] < 0.0;
            p[blocking] = lower ? d.lo[blocking] : d.hi[blocking];
            side[static_cast< std::size_t >( blocking )] = lower ? Side::Lower : Side::Upper;
            continue;
        }
        // The working set's minimiser: its multipliers, lambda that of the step's solution.
        Eigen::VectorXd nu = d.h * p + d.g;
        if ( d.a.rows() > 0 )
        {
            nu += d.a.transpose() * lambda;
        }
        const Eigen::Index j = released( side, nu, 1e-12 * scale );
        if ( j < 0 )
        {
            for ( std::size_t k = 0; k < side.size(); ++k )
            {
                if ( side[k] == Side::Free )
                {
                    nu[static_cast< Eigen::Index >( k )] = 0.0;
                }
            }
            out.lambda = lambda;
            out.nu = nu;
            return;
        }
        side[static_cast< std::size_t >( j )] = Side::Free;
    }
    out.converged = false;
    out.lambda = lambda;
    out.nu = Eigen::VectorXd::Zero( p.size() );
}

} // namespace detail::qp_impl

// Solves the QP; lo <= 0 <= hi is not required (the start is the bounds' projection of 0).
[[nodiscard]] inline QpResult solve_qp(
    const Eigen::MatrixXd& h, const Eigen::VectorXd& g, const Eigen::MatrixXd& a, const Eigen::VectorXd& b,
    const Eigen::VectorXd& lo, const Eigen::VectorXd& hi, const QpOptions& options = {} )
{
    namespace impl = detail::qp_impl;
    QpResult out;
    Eigen::VectorXd p = Eigen::VectorXd::Zero( g.size() ).cwiseMax( lo ).cwiseMin( hi );
    // A p = b is met to the rounding of its terms.
    const auto limit = [&]( const Eigen::VectorXd& at )
    {
        if ( a.rows() == 0 )
        {
            return 0.0;
        }
        const double size = b.cwiseAbs().maxCoeff() + ( a.cwiseAbs() * at.cwiseAbs() ).maxCoeff();
        return options.feasibility * ( std::numeric_limits< double >::min() + size );
    };
    if ( a.rows() > 0 && ( a * p - b ).cwiseAbs().maxCoeff() > limit( p ) )
    {
        // The point of least violation: min 1/2 p^T A^T A p - ( A^T b )^T p within the bounds.
        const Eigen::MatrixXd ata = a.transpose() * a;
        const Eigen::VectorXd atb = -a.transpose() * b;
        const Eigen::MatrixXd none( 0, g.size() );
        const Eigen::VectorXd zero( 0 );
        const impl::Data least{ .h = ata, .g = atb, .a = none, .b = zero, .lo = lo, .hi = hi };
        QpResult first;
        impl::active_set( least, p, first, options );
        out.iterations = first.iterations;
    }
    out.violation = a.rows() > 0 ? ( a * p - b ).cwiseAbs().maxCoeff() : 0.0;
    if ( out.violation > limit( p ) )
    {
        out.feasible = false;
        out.p = p;
        out.lambda = Eigen::VectorXd::Zero( a.rows() );
        out.nu = Eigen::VectorXd::Zero( g.size() );
        return out;
    }
    const impl::Data data{ .h = h, .g = g, .a = a, .b = b, .lo = lo, .hi = hi };
    impl::active_set( data, p, out, options );
    out.p = p;
    out.violation = a.rows() > 0 ? ( a * p - b ).cwiseAbs().maxCoeff() : 0.0;
    return out;
}

} // namespace lunopt
