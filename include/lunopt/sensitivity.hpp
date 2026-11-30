// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// An optimum's parametric sensitivity (after Fiacco (1983) and Büskens and Maurer (2001); docs/algorithm.md section 8).
// At a converged answer z* with multipliers lambda (grad f + J^T lambda - nu = 0, nu the bounds'), the derivatives of
// the answer, its multipliers and its objective with respect to the problem's parameters q, by the KKT system on the
// active set: the held unknowns H on their bounds (dz_H / dq the bounds' own partials, 0 where the bounds do not depend
// on q), the free unknowns F and the multipliers from
//
//   [ W_FF  J_F^T ] [ dz_F / dq      ]     [ d( grad L )_F / dq + W_FH dz_H / dq ]
//   [ J_F   0     ] [ dlambda / dq   ] = - [ dc / dq + J_H dz_H / dq             ],                              (S1)
//
// one factor for every parameter, and the held bounds' multipliers' from the stationarity's held rows
//
//   dnu_H / dq = W_H dz / dq + J_H^T dlambda / dq + d( grad L )_H / dq.                                          (S2)
//
// The objective's first derivative needs no solve (the envelope theorem), and its second follows from the first-order
// solution and the second derivatives in q:
//
//   df* / dq = dL / dq = df / dq + lambda^T dc / dq + nu_H^T db_H / dq,                                         (S3)
//   d2f* / dq2 = d2L / dq2 + ( d( grad L ) / dq )^T dz / dq + ( dc / dq )^T dlambda / dq + ( db_H / dq )^T dnu_H / dq,
//                                                                                                                 (S4)
// b_H the held bounds (taken linear in q).
//
// The linear map holds while the active set does: along +e_k and -e_k, the step to the first free unknown that reaches
// a bound ( z_i + t dz_i / dq_k ) or the first held bound whose multiplier reaches zero ( nu_i + t dnu_i / dq_k ) is
// that parameter's range either way, with the unknown that limits it (S5; a bound that moves with q, relative to it). A
// weakly active bound (held, its multiplier within `weak` of the gradient's size of zero: a burn at zero Delta-v on its
// bound) leaves the active set at once one way: there the derivatives are one-sided, found along each direction by
// holding or releasing the weak bounds alone until the signs agree (a weak bound released where its multiplier would
// turn, held again where its unknown would leave its bound), and the range along a direction is that direction's active
// set's (S6).
//
// W is the Lagrangian's Hessian at the answer: the problem's, exact or by differences (differences.hpp); never a
// quasi-Newton's, which is right along the steps taken only. The parameters' partials are the user's, or by central
// differences of the problem made at q +- h (partials_by_differences). The system is scaled by the unknowns' scales
// and the Jacobian's rows' largest entries, solved by a sparse LU and refined once.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/OrderingMethods>
#include <Eigen/SparseCore>
#include <Eigen/SparseLU>

#include "lunopt/error.hpp"
#include "lunopt/sparse.hpp"
#include "lunopt/sqp.hpp"

namespace lunopt
{

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
// The parameters' partials at the answer, k parameters: of the Lagrangian's gradient grad f + J^T lambda (the answer's
// lambda held), of the constraints g - target, of the objective, and, for (S4), the Lagrangian's second ones; of the
// unknowns' bounds where they depend on q (a range of a constraint, its slack's bounds).
struct ParameterPartials
{
    Eigen::MatrixXd gradient{};    // n x k
    Eigen::MatrixXd constraints{}; // m x k
    Eigen::VectorXd objective{};   // k
    Eigen::MatrixXd second{};      // k x k, d2L / dq2; empty: no second order
    Eigen::MatrixXd lower{};       // n x k, the lower bounds'; empty: none depends on q
    Eigen::MatrixXd upper{};       // n x k, the upper bounds'; empty: none depends on q
};

struct SensitivityOptions
{
    // A bound is held where the unknown is within `at_bound` of its scale of it.
    double at_bound{ 1e-8 };
    // A held bound is weak where | nu_i | scale_i is within `weak` of the gradient's largest scaled entry (at least 1).
    double weak{ 1e-6 };
    // (S6): the weak bounds' changes along a direction, at most.
    int changes{ 20 };
};

// One direction's side of the map: the derivative along it, its range and what limits it (S5, S6).
struct SensitivitySide
{
    Eigen::MatrixXd z{};                 // dz / dq one-sided (n x k): z( q + t d e_k ) ~ z* + t d z.col( k )
    Eigen::VectorXd range{};             // the step t >= 0 to the first change of the active set (inf: none)
    std::vector< Eigen::Index > limit{}; // the unknown whose bound or multiplier limits it (-1: none)
};

struct Sensitivity
{
    Eigen::MatrixXd z{};                // dz* / dq (n x k), the active set the answer's (weak bounds held)
    Eigen::MatrixXd multipliers{};      // dlambda / dq (m x k)
    Eigen::MatrixXd bounds{};           // dnu / dq (n x k): the held bounds' rows, 0 elsewhere
    Eigen::VectorXd objective{};        // df* / dq (S3)
    Eigen::MatrixXd second{};           // d2f* / dq2 (S4) where the partials have d2L / dq2; empty otherwise
    std::vector< Eigen::Index > held{}; // the bounds held at the answer, by unknown
    std::vector< Eigen::Index > weak{}; // those held weakly (S6)
    Eigen::VectorXd nu{};               // the bounds' multipliers at the answer, grad f + J^T lambda (0 where free)
    SensitivitySide ahead{};            // along +e_k
    SensitivitySide behind{};           // along -e_k: z( q - t e_k ) ~ z* - t behind.z.col( k )
    double residual{ 0.0 };             // (S1)'s relative residual, the base active set's
};
// NOLINTEND(readability-redundant-member-init)

namespace detail::sensitivity_impl
{

[[nodiscard]] inline Error error( std::string message )
{
    return Error{ "lunopt.sensitivity", std::move( message ) };
}

using Triplet = Eigen::Triplet< double >;
using Lu = Eigen::SparseLU< SparseMatrix, Eigen::COLAMDOrdering< int > >;

// The answer's derivatives and the system's parts that do not change with the active set.
struct Base
{
    Eigen::Index n{ 0 };
    Eigen::Index m{ 0 };
    Eigen::VectorXd scale; // the unknowns'
    Eigen::VectorXd row;   // the constraints' rows' factors
    SparseMatrix w;        // both triangles
    SparseMatrix j;
    Eigen::VectorXd nu;
    double reference{ 1.0 }; // the gradient's largest scaled entry, at least 1: the weak bounds' measure
    std::vector< int > side; // per unknown: 0 free, -1 at its lower bound, +1 at its upper
};

// One active set's factor: the free unknowns' places in the system and the LU of (S1), scaled.
struct Factor
{
    std::vector< Eigen::Index > place; // per unknown: its row in the system, -1 where held
    Eigen::Index size{ 0 };
    Lu lu;
};

[[nodiscard]] inline std::expected< std::unique_ptr< Factor >, Error > factor(
    const Base& b, const std::vector< bool >& held )
{
    auto f = std::make_unique< Factor >();
    f->place.assign( static_cast< std::size_t >( b.n ), -1 );
    Eigen::Index free = 0;
    for ( Eigen::Index i = 0; i < b.n; ++i )
    {
        if ( !held[static_cast< std::size_t >( i )] )
        {
            f->place[static_cast< std::size_t >( i )] = free++;
        }
    }
    f->size = free + b.m;
    std::vector< Triplet > t;
    for ( Eigen::Index c = 0; c < b.w.outerSize(); ++c )
    {
        for ( SparseMatrix::InnerIterator it( b.w, c ); it; ++it )
        {
            const Eigen::Index r = f->place[static_cast< std::size_t >( it.row() )];
            const Eigen::Index k = f->place[static_cast< std::size_t >( it.col() )];
            if ( r >= 0 && k >= 0 )
            {
                t.emplace_back( r, k, b.scale[it.row()] * it.value() * b.scale[it.col()] );
            }
        }
    }
    for ( Eigen::Index c = 0; c < b.j.outerSize(); ++c )
    {
        for ( SparseMatrix::InnerIterator it( b.j, c ); it; ++it )
        {
            const Eigen::Index k = f->place[static_cast< std::size_t >( it.col() )];
            if ( k >= 0 )
            {
                const double v = b.row[it.row()] * it.value() * b.scale[it.col()];
                t.emplace_back( free + it.row(), k, v );
                t.emplace_back( k, free + it.row(), v );
            }
        }
    }
    SparseMatrix k( f->size, f->size );
    k.setFromTriplets( t.begin(), t.end() );
    k.makeCompressed();
    f->lu.compute( k );
    if ( f->lu.info() != Eigen::Success )
    {
        return std::unexpected{ error(
            "the KKT system at the answer is singular (the multipliers not unique, or the answer not a strict minimum "
            "on its active set)" ) };
    }
    return f;
}

// One parameter's solution of (S1) and (S2) on a factor: dz (n), dlambda (m), dnu (n, the held rows), the relative
// residual. `a` and `c` the partials of the Lagrangian's gradient and of the constraints, `moved` the held unknowns'
// dz (0 elsewhere), unscaled.
struct Solution
{
    Eigen::VectorXd z;
    Eigen::VectorXd lambda;
    Eigen::VectorXd nu;
    double residual{ 0.0 };
};

[[nodiscard]] inline Solution solve(
    const Base& b, const Factor& f, const Eigen::VectorXd& a, const Eigen::VectorXd& c, const Eigen::VectorXd& moved )
{
    const Eigen::VectorXd given = a + b.w * moved;
    Eigen::VectorXd rhs( f.size );
    for ( Eigen::Index i = 0; i < b.n; ++i )
    {
        const Eigen::Index r = f.place[static_cast< std::size_t >( i )];
        if ( r >= 0 )
        {
            rhs[r] = -b.scale[i] * given[i];
        }
    }
    rhs.tail( b.m ) = -b.row.cwiseProduct( c + b.j * moved );
    // The scaled system's product, for the refinement and the residual.
    const auto product = [&b, &f]( const Eigen::VectorXd& x )
    {
        Eigen::VectorXd z = Eigen::VectorXd::Zero( b.n );
        for ( Eigen::Index i = 0; i < b.n; ++i )
        {
            const Eigen::Index r = f.place[static_cast< std::size_t >( i )];
            if ( r >= 0 )
            {
                z[i] = b.scale[i] * x[r];
            }
        }
        const Eigen::VectorXd lambda = b.row.cwiseProduct( x.tail( b.m ) );
        const Eigen::VectorXd top = b.w * z + b.j.transpose() * lambda;
        Eigen::VectorXd out( f.size );
        for ( Eigen::Index i = 0; i < b.n; ++i )
        {
            const Eigen::Index r = f.place[static_cast< std::size_t >( i )];
            if ( r >= 0 )
            {
                out[r] = b.scale[i] * top[i];
            }
        }
        out.tail( b.m ) = b.row.cwiseProduct( b.j * z );
        return out;
    };
    Eigen::VectorXd x = f.lu.solve( rhs );
    x += f.lu.solve( Eigen::VectorXd( rhs - product( x ) ) );
    Solution s;
    s.residual = ( product( x ) - rhs ).norm() / std::max( rhs.norm(), std::numeric_limits< double >::min() );
    s.z = moved;
    for ( Eigen::Index i = 0; i < b.n; ++i )
    {
        const Eigen::Index r = f.place[static_cast< std::size_t >( i )];
        if ( r >= 0 )
        {
            s.z[i] = b.scale[i] * x[r];
        }
    }
    s.lambda = b.row.cwiseProduct( x.tail( b.m ) );
    // (S2) on the held rows.
    const Eigen::VectorXd stationarity = b.w * s.z + b.j.transpose() * s.lambda + a;
    s.nu = Eigen::VectorXd::Zero( b.n );
    for ( Eigen::Index i = 0; i < b.n; ++i )
    {
        if ( f.place[static_cast< std::size_t >( i )] < 0 )
        {
            s.nu[i] = stationarity[i];
        }
    }
    return s;
}

// (S5): along direction d (+1, -1) with the derivatives dz, dnu on the active set `held` and the bounds' own (dl, du),
// the step to the first change and the unknown that makes it.
[[nodiscard]] inline std::pair< double, Eigen::Index > range(
    const Base& b, const SparseProblem& p, const Eigen::VectorXd& z, const std::vector< bool >& held,
    const Eigen::VectorXd& dz, const Eigen::VectorXd& dnu, const Eigen::VectorXd& dl, const Eigen::VectorXd& du,
    double d )
{
    double t = std::numeric_limits< double >::infinity();
    Eigen::Index limit = -1;
    for ( Eigen::Index i = 0; i < b.n; ++i )
    {
        const Variable& v = p.variables[static_cast< std::size_t >( i )];
        double here = std::numeric_limits< double >::infinity();
        if ( held[static_cast< std::size_t >( i )] )
        {
            // The multiplier's sign: positive at a lower bound, negative at an upper one.
            const double rate = d * dnu[i] * static_cast< double >( -b.side[static_cast< std::size_t >( i )] );
            if ( rate < 0.0 )
            {
                here = std::max( 0.0, std::abs( b.nu[i] ) ) / -rate;
            }
        }
        else
        {
            const double up = d * ( dz[i] - du[i] );
            const double down = d * ( dz[i] - dl[i] );
            if ( up > 0.0 && std::isfinite( v.upper ) )
            {
                here = std::max( 0.0, v.upper - z[i] ) / up;
            }
            if ( down < 0.0 && std::isfinite( v.lower ) )
            {
                here = std::min( here, std::max( 0.0, z[i] - v.lower ) / -down );
            }
        }
        if ( here < t )
        {
            t = here;
            limit = i;
        }
    }
    return { t, limit };
}

// The answer's sizes against the problem's and the partials'.
[[nodiscard]] inline std::expected< void, Error > check_sizes(
    Eigen::Index n, Eigen::Index m, const SqpResult& r, const ParameterPartials& d )
{
    const Eigen::Index k = d.objective.size();
    const auto fits = []( const Eigen::MatrixXd& a, Eigen::Index rows, Eigen::Index columns )
    { return a.size() == 0 || ( a.rows() == rows && a.cols() == columns ); };
    if ( r.z.size() != n || r.multipliers.size() != m )
    {
        return std::unexpected{ error( "an answer not of this problem's sizes" ) };
    }
    if ( d.gradient.rows() != n || d.gradient.cols() != k || d.constraints.rows() != m || d.constraints.cols() != k ||
         !fits( d.second, k, k ) || !fits( d.lower, n, k ) || !fits( d.upper, n, k ) )
    {
        return std::unexpected{ error(
            std::format(
                "partials for {} parameters: the gradient's {} x {}, the constraints' {} x {}, the second {} x {}", k,
                d.gradient.rows(), d.gradient.cols(), d.constraints.rows(), d.constraints.cols(), d.second.rows(),
                d.second.cols() ) ) };
    }
    return {};
}

// The answer's derivatives, the Lagrangian's Hessian (both triangles), the scales, the rows' factors (their largest
// scaled entries' reciprocals, 1 where a row is empty) and the bounds' multipliers nu = grad f + J^T lambda.
[[nodiscard]] inline std::expected< Base, Error > base_of( const SparseProblem& p, const SqpResult& r )
{
    Base b;
    b.n = static_cast< Eigen::Index >( p.unknowns() );
    b.m = static_cast< Eigen::Index >( p.equations() );
    auto f = p.objective( r.z );
    if ( !f )
    {
        return std::unexpected{ f.error() };
    }
    b.j = SparseMatrix( b.m, b.n );
    if ( b.m > 0 )
    {
        auto e = p.derivatives( r.z );
        if ( !e )
        {
            return std::unexpected{ e.error() };
        }
        b.j = e->jacobian;
    }
    auto w = p.hessian( r.z, 1.0, r.multipliers );
    if ( !w )
    {
        return std::unexpected{ w.error() };
    }
    if ( w->rows() != b.n || w->cols() != b.n || b.j.rows() != b.m || b.j.cols() != b.n || f->gradient.size() != b.n )
    {
        return std::unexpected{ error( "a gradient, a Hessian or a Jacobian not of the problem's sizes" ) };
    }
    const SparseMatrix lower = w->triangularView< Eigen::Lower >();
    const SparseMatrix strict = w->triangularView< Eigen::StrictlyLower >();
    b.w = SparseMatrix( lower + SparseMatrix( strict.transpose() ) );
    b.scale.resize( b.n );
    for ( Eigen::Index i = 0; i < b.n; ++i )
    {
        b.scale[i] = p.variables[static_cast< std::size_t >( i )].scale;
    }
    b.row = Eigen::VectorXd::Zero( b.m );
    for ( Eigen::Index c = 0; c < b.j.outerSize(); ++c )
    {
        for ( SparseMatrix::InnerIterator it( b.j, c ); it; ++it )
        {
            b.row[it.row()] = std::max( b.row[it.row()], std::abs( it.value() * b.scale[it.col()] ) );
        }
    }
    b.row = ( b.row.array() > 0.0 ).select( b.row.cwiseInverse(), 1.0 );
    const Eigen::VectorXd pull = b.j.transpose() * r.multipliers;
    b.nu = f->gradient + pull;
    b.reference = std::max(
        { f->gradient.cwiseProduct( b.scale ).cwiseAbs().maxCoeff(),
          pull.size() > 0 ? pull.cwiseProduct( b.scale ).cwiseAbs().maxCoeff() : 0.0, 1.0 } );
    return b;
}

// The side of a bound the unknown is on (within `near`): -1 the lower, +1 the upper, 0 none.
[[nodiscard]] inline int side_of( const Variable& v, double z, double near )
{
    if ( z - v.lower <= near )
    {
        return -1;
    }
    return v.upper - z <= near ? 1 : 0;
}

// The active set at the answer: a bound held where the unknown is on it and its multiplier pulls the right way or is
// about zero (weak); b.side, out.held, out.weak and out.nu set.
inline void hold(
    Base& b, const SparseProblem& p, const Eigen::VectorXd& z, const SensitivityOptions& options,
    std::vector< bool >& held, Sensitivity& out )
{
    const auto n = static_cast< std::size_t >( b.n );
    b.side.assign( n, 0 );
    held.assign( n, false );
    out.nu = Eigen::VectorXd::Zero( b.n );
    for ( Eigen::Index i = 0; i < b.n; ++i )
    {
        const Variable& v = p.variables[static_cast< std::size_t >( i )];
        const int side = side_of( v, z[i], options.at_bound * v.scale );
        const bool right = side < 0 ? b.nu[i] > 0.0 : b.nu[i] < 0.0;
        const bool weak = side != 0 && std::abs( b.nu[i] ) * v.scale <= options.weak * b.reference;
        if ( side == 0 || !( right || weak ) )
        {
            continue;
        }
        const auto iu = static_cast< std::size_t >( i );
        b.side[iu] = side;
        held[iu] = true;
        out.held.push_back( i );
        out.nu[i] = b.nu[i];
        if ( weak )
        {
            out.weak.push_back( i );
        }
    }
}

// The bounds' partials (n x k, 0 where a bound does not depend on q).
struct Bounds
{
    Eigen::MatrixXd lower;
    Eigen::MatrixXd upper;

    // The held unknowns' moves with their bounds on `set`, for parameter q.
    [[nodiscard]] Eigen::VectorXd moves( const Base& b, const std::vector< bool >& set, Eigen::Index q ) const
    {
        Eigen::VectorXd out = Eigen::VectorXd::Zero( b.n );
        for ( Eigen::Index i = 0; i < b.n; ++i )
        {
            const auto iu = static_cast< std::size_t >( i );
            if ( set[iu] )
            {
                out[i] = b.side[iu] < 0 ? lower( i, q ) : upper( i, q );
            }
        }
        return out;
    }
};

using Factors = std::map< std::vector< bool >, std::unique_ptr< Factor > >;

// The factor of an active set, made once.
[[nodiscard]] inline std::expected< const Factor*, Error > factor_for(
    const Base& b, const std::vector< bool >& set, Factors& factors )
{
    auto& stored = factors[set];
    if ( !stored )
    {
        auto made = factor( b, set );
        if ( !made )
        {
            return std::unexpected{ made.error() };
        }
        stored = std::move( *made );
    }
    return stored.get();
}

// (S6): the weak bounds' changes along direction `sign` from solution s on `set`: a held one released where its
// multiplier would turn, a released one held again where its unknown would leave its bound; true where any changed.
[[nodiscard]] inline bool flip(
    const Base& b, const Bounds& db, const std::vector< Eigen::Index >& weak, std::vector< bool >& set,
    const Solution& s, Eigen::Index q, double sign )
{
    bool changed = false;
    for ( const Eigen::Index i : weak )
    {
        const auto iu = static_cast< std::size_t >( i );
        const auto toward = static_cast< double >( -b.side[iu] ); // into the feasible side
        const double bound = b.side[iu] < 0 ? db.lower( i, q ) : db.upper( i, q );
        if ( set[iu] && sign * s.nu[i] * toward < 0.0 )
        {
            set[iu] = false;
            changed = true;
        }
        else if ( !set[iu] && sign * ( s.z[i] - bound ) * toward < 0.0 )
        {
            set[iu] = true;
            changed = true;
        }
    }
    return changed;
}

// (S5), (S6) for parameter q along direction `sign`: from the answer's active set and its solution s, the weak bounds
// changed until the signs agree; the one-sided derivative and the range into `side`.
[[nodiscard]] inline std::expected< void, Error > one_side(
    const Base& b, const SparseProblem& p, const Eigen::VectorXd& z, const ParameterPartials& d, const Bounds& db,
    const std::vector< bool >& held, const std::vector< Eigen::Index >& weak, Solution s, Eigen::Index q, double sign,
    int changes, Factors& factors, SensitivitySide& side )
{
    std::vector< bool > set = held;
    for ( int change = 0; change < changes && flip( b, db, weak, set, s, q, sign ); ++change )
    {
        auto f = factor_for( b, set, factors );
        if ( !f )
        {
            return std::unexpected{ f.error() };
        }
        s = solve( b, **f, d.gradient.col( q ), d.constraints.col( q ), db.moves( b, set, q ) );
    }
    side.z.col( q ) = s.z;
    const auto [t, limit] = range( b, p, z, set, s.z, s.nu, db.lower.col( q ), db.upper.col( q ), sign );
    side.range[q] = t;
    side.limit[static_cast< std::size_t >( q )] = limit;
    return {};
}

} // namespace detail::sensitivity_impl

// The sensitivity of the answer r of the problem p (its Hessian the problem's, see above) to the parameters whose
// partials at r are `d`: (S1) to (S6).
[[nodiscard]] inline std::expected< Sensitivity, Error > sensitivity(
    const SparseProblem& p, const SqpResult& r, const ParameterPartials& d, const SensitivityOptions& options = {} )
{
    using namespace detail::sensitivity_impl;
    const auto n = static_cast< Eigen::Index >( p.unknowns() );
    const auto m = static_cast< Eigen::Index >( p.equations() );
    if ( auto sized = check_sizes( n, m, r, d ); !sized )
    {
        return std::unexpected{ sized.error() };
    }
    if ( !p.hessian || !p.objective || !p.derivatives )
    {
        return std::unexpected{ error( "the problem needs its objective, derivatives and Hessian" ) };
    }
    if ( p.low_rank )
    {
        return std::unexpected{ error(
            "the sensitivity needs the Hessian itself, not a quasi-Newton's low-rank form" ) };
    }
    auto base = base_of( p, r );
    if ( !base )
    {
        return std::unexpected{ base.error() };
    }
    Base& b = *base;
    const Eigen::Index k = d.objective.size();
    Sensitivity out;
    std::vector< bool > held;
    hold( b, p, r.z, options, held, out );
    const Bounds db{ .lower = d.lower.size() > 0 ? d.lower : Eigen::MatrixXd::Zero( n, k ),
                     .upper = d.upper.size() > 0 ? d.upper : Eigen::MatrixXd::Zero( n, k ) };
    // (S1), (S2) on the answer's active set.
    Factors factors;
    auto first = factor_for( b, held, factors );
    if ( !first )
    {
        return std::unexpected{ first.error() };
    }
    out.z.resize( n, k );
    out.multipliers.resize( m, k );
    out.bounds.resize( n, k );
    Eigen::MatrixXd moved( n, k );
    std::vector< Solution > solutions;
    for ( Eigen::Index q = 0; q < k; ++q )
    {
        moved.col( q ) = db.moves( b, held, q );
        solutions.push_back( solve( b, **first, d.gradient.col( q ), d.constraints.col( q ), moved.col( q ) ) );
        out.z.col( q ) = solutions.back().z;
        out.multipliers.col( q ) = solutions.back().lambda;
        out.bounds.col( q ) = solutions.back().nu;
        out.residual = std::max( out.residual, solutions.back().residual );
    }
    // (S3), (S4): the held bounds' partials are the held unknowns' moves.
    out.objective = d.objective + d.constraints.transpose() * r.multipliers + moved.transpose() * out.nu;
    if ( d.second.size() > 0 )
    {
        const Eigen::MatrixXd h = d.second + d.gradient.transpose() * out.z +
                                  d.constraints.transpose() * out.multipliers + moved.transpose() * out.bounds;
        out.second = 0.5 * ( h + h.transpose() );
    }
    // (S5), (S6): each direction's active set.
    for ( SensitivitySide* side : { &out.ahead, &out.behind } )
    {
        side->z.resize( n, k );
        side->range.resize( k );
        side->limit.assign( static_cast< std::size_t >( k ), -1 );
        const double sign = side == &out.ahead ? 1.0 : -1.0;
        for ( Eigen::Index q = 0; q < k; ++q )
        {
            auto done = one_side(
                b, p, r.z, d, db, held, out.weak, solutions[static_cast< std::size_t >( q )], q, sign, options.changes,
                factors, *side );
            if ( !done )
            {
                return std::unexpected{ done.error() };
            }
        }
    }
    return out;
}

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct DifferenceSteps
{
    Eigen::VectorXd steps{};        // h_k per parameter; empty: the cube root of epsilon times max( | q_k |, 1 )
    bool second{ false };           // d2L / dq2 too, for (S4): 2 k^2 more evaluations of the values
    Eigen::VectorXd second_steps{}; // their steps; empty: the fourth root of epsilon times max( | q_k |, 1 )
};
// NOLINTEND(readability-redundant-member-init)

namespace detail::sensitivity_impl
{

using ProblemAt = std::function< std::expected< SparseProblem, Error >( const Eigen::VectorXd& q ) >;

// The problem at q: its objective, gradient, constraints c = g - target (and Jacobian where `derivatives`) at z, and
// its unknowns' bounds.
struct Values
{
    double f{ 0.0 };
    Eigen::VectorXd gradient;
    Eigen::VectorXd c;
    SparseMatrix j;
    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
};

[[nodiscard]] inline std::expected< Values, Error > values_at(
    const ProblemAt& at, const Eigen::VectorXd& q, const Eigen::VectorXd& z, Eigen::Index m, bool derivatives )
{
    auto p = at( q );
    if ( !p )
    {
        return std::unexpected{ p.error() };
    }
    const Eigen::Index n = z.size();
    if ( std::cmp_not_equal( p->unknowns(), n ) || std::cmp_not_equal( p->equations(), m ) )
    {
        return std::unexpected{ error( "the problem's sizes change with its parameters" ) };
    }
    auto f = p->objective( z );
    if ( !f )
    {
        return std::unexpected{ f.error() };
    }
    Values v{ .f = f->f,
              .gradient = f->gradient,
              .c = Eigen::VectorXd( m ),
              .j = SparseMatrix( m, n ),
              .lower = Eigen::VectorXd( n ),
              .upper = Eigen::VectorXd( n ) };
    for ( Eigen::Index i = 0; i < n; ++i )
    {
        v.lower[i] = p->variables[static_cast< std::size_t >( i )].lower;
        v.upper[i] = p->variables[static_cast< std::size_t >( i )].upper;
    }
    if ( m == 0 )
    {
        return v;
    }
    if ( derivatives )
    {
        auto e = p->derivatives( z );
        if ( !e )
        {
            return std::unexpected{ e.error() };
        }
        v.c = e->g;
        v.j = e->jacobian;
    }
    else
    {
        auto g = p->values( z );
        if ( !g )
        {
            return std::unexpected{ g.error() };
        }
        v.c = *g;
    }
    for ( Eigen::Index i = 0; i < m; ++i )
    {
        v.c[i] -= p->constraints[static_cast< std::size_t >( i )].target;
    }
    return v;
}

[[nodiscard]] inline double lagrangian( const Values& v, const Eigen::VectorXd& lambda )
{
    return v.f + lambda.dot( v.c );
}

// A bound's column by the difference of a and b over `span`, where it moves (an infinite bound does not).
inline void bound_column(
    const Eigen::VectorXd& a, const Eigen::VectorXd& b, double span, Eigen::Index c, Eigen::Index k,
    Eigen::MatrixXd& out )
{
    for ( Eigen::Index i = 0; i < a.size(); ++i )
    {
        if ( a[i] != b[i] && std::isfinite( a[i] ) && std::isfinite( b[i] ) )
        {
            if ( out.size() == 0 )
            {
                out = Eigen::MatrixXd::Zero( a.size(), k );
            }
            out( i, c ) = ( a[i] - b[i] ) / span;
        }
    }
}

// Parameter c's first partials by central differences over h.
[[nodiscard]] inline std::expected< void, Error > first_column(
    const ProblemAt& at, const Eigen::VectorXd& q, const Eigen::VectorXd& z, const Eigen::VectorXd& lambda, double h,
    Eigen::Index c, ParameterPartials& out )
{
    Eigen::VectorXd up = q;
    Eigen::VectorXd down = q;
    up[c] += h;
    down[c] -= h;
    const double span = up[c] - down[c];
    auto a = values_at( at, up, z, lambda.size(), true );
    auto b = values_at( at, down, z, lambda.size(), true );
    if ( !a || !b )
    {
        return std::unexpected{ !a ? a.error() : b.error() };
    }
    out.gradient.col( c ) =
        ( a->gradient - b->gradient + a->j.transpose() * lambda - b->j.transpose() * lambda ) / span;
    out.constraints.col( c ) = ( a->c - b->c ) / span;
    out.objective[c] = ( a->f - b->f ) / span;
    bound_column( a->lower, b->lower, span, c, q.size(), out.lower );
    bound_column( a->upper, b->upper, span, c, q.size(), out.upper );
    return {};
}

using LagrangianAt = std::function< std::expected< double, Error >( const Eigen::VectorXd& moved ) >;

// One entry of d2L / dq2 by a second difference over hh: the diagonal from q +- hh_i e_i and L at q (`centre`), the
// rest from the four corners q +- hh_i e_i +- hh_j e_j.
[[nodiscard]] inline std::expected< double, Error > second_entry(
    const LagrangianAt& lagrangian_at, const Eigen::VectorXd& q, const Eigen::VectorXd& hh, Eigen::Index i,
    Eigen::Index j, double centre )
{
    using Corners = std::vector< std::pair< double, double > >;
    const Corners corners = i == j ? Corners{ { 1.0, 0.0 }, { -1.0, 0.0 } }
                                   : Corners{ { 1.0, 1.0 }, { 1.0, -1.0 }, { -1.0, 1.0 }, { -1.0, -1.0 } };
    double sum = i == j ? -2.0 * centre : 0.0;
    for ( const auto& [si, sj] : corners )
    {
        Eigen::VectorXd moved = q;
        moved[i] += si * hh[i];
        moved[j] += sj * hh[j];
        auto l = lagrangian_at( moved );
        if ( !l )
        {
            return std::unexpected{ l.error() };
        }
        sum += i == j ? *l : si * sj * *l;
    }
    return i == j ? sum / ( hh[i] * hh[i] ) : sum / ( 4.0 * hh[i] * hh[j] );
}

// d2L / dq2 by second differences over hh.
[[nodiscard]] inline std::expected< Eigen::MatrixXd, Error > second_partials(
    const ProblemAt& at, const Eigen::VectorXd& q, const Eigen::VectorXd& z, const Eigen::VectorXd& lambda,
    const Eigen::VectorXd& hh )
{
    const Eigen::Index k = q.size();
    const LagrangianAt lagrangian_at = [&]( const Eigen::VectorXd& moved ) -> std::expected< double, Error >
    {
        auto v = values_at( at, moved, z, lambda.size(), false );
        if ( !v )
        {
            return std::unexpected{ v.error() };
        }
        return lagrangian( *v, lambda );
    };
    auto centre = lagrangian_at( q );
    if ( !centre )
    {
        return std::unexpected{ centre.error() };
    }
    Eigen::MatrixXd out( k, k );
    for ( Eigen::Index i = 0; i < k; ++i )
    {
        for ( Eigen::Index j = 0; j <= i; ++j )
        {
            auto entry = second_entry( lagrangian_at, q, hh, i, j, *centre );
            if ( !entry )
            {
                return std::unexpected{ entry.error() };
            }
            out( i, j ) = out( j, i ) = *entry;
        }
    }
    return out;
}

} // namespace detail::sensitivity_impl

// The partials of ParameterPartials at the answer z with multipliers lambda by central differences of the problem
// `at( q )` (the same unknowns and constraints at every q; their targets and bounds may depend on q): its objective
// and derivatives at q +- h_k e_k, its values at q, q +- H_k e_k and q +- H_i e_i +- H_j e_j for the second ones (a
// second difference's own, longer steps H: its rounding error eps / H^2).
[[nodiscard]] inline std::expected< ParameterPartials, Error > partials_by_differences(
    const std::function< std::expected< SparseProblem, Error >( const Eigen::VectorXd& q ) >& at,
    const Eigen::VectorXd& q, const Eigen::VectorXd& z, const Eigen::VectorXd& lambda, const DifferenceSteps& d = {} )
{
    using namespace detail::sensitivity_impl;
    const Eigen::Index k = q.size();
    const Eigen::VectorXd h = d.steps.size() > 0 ? d.steps : 6.0554544523933395e-6 * q.cwiseAbs().cwiseMax( 1.0 );
    const Eigen::VectorXd hh =
        d.second_steps.size() > 0 ? d.second_steps : 1.220703125e-4 * q.cwiseAbs().cwiseMax( 1.0 );
    if ( h.size() != k || hh.size() != k || !( h.array() > 0.0 ).all() || !( hh.array() > 0.0 ).all() )
    {
        return std::unexpected{ error( "one positive step a parameter" ) };
    }
    ParameterPartials out{ .gradient = Eigen::MatrixXd( z.size(), k ),
                           .constraints = Eigen::MatrixXd( lambda.size(), k ),
                           .objective = Eigen::VectorXd( k ) };
    for ( Eigen::Index c = 0; c < k; ++c )
    {
        if ( auto done = first_column( at, q, z, lambda, h[c], c, out ); !done )
        {
            return std::unexpected{ done.error() };
        }
    }
    if ( d.second )
    {
        auto second = second_partials( at, q, z, lambda, hh );
        if ( !second )
        {
            return std::unexpected{ second.error() };
        }
        out.second = std::move( *second );
    }
    return out;
}

} // namespace lunopt
