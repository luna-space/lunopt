// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The Lagrangian's Hessian (5) by differences of its gradient (docs/algorithm.md section 7): for a sparse problem with
// exact first derivatives and no second ones. The gradient of the Lagrangian
//
//   grad L( z ) = sigma grad f( z ) + J( z )^T y                                                                 (D1)
//
// changes along a step h e_j by h times the Hessian's column j, to first order in h; along a sum of such steps, by the
// sum of their columns, from which an entry W_ij can be read in row i where no other column of the sum has an entry in
// that row. So the unknowns are grouped, and a group costs one objective and one Jacobian however many unknowns it
// holds: for a collocation's or a multiple shooting's banded blocks, about the width of a block's band.
//
// The grouping is Powell and Toint's direct symmetric estimate (SIAM J. Numer. Anal. 16, 1979): the unknowns taken in
// turn, the densest first, and an entry W_ij = W_ji read only in the column of i and j taken first,
//
//   R_j = { i : P_ij != 0, i not taken before j },   j and k apart where no i in R_j has P_ik != 0, nor i in R_k P_ij
//   (D2)
//
// so an unknown on which every other one depends (a transfer's duration) takes a group of its own and leaves the
// others' groups as they were, where grouping the columns alone (Curtis, Powell and Reid) would need a group for every
// unknown.
//
// The steps are central ones by default, h_j = the cube root of epsilon x max( | z_j |, the unknown's scale ), two
// gradients a group, or forward ones of the square root, one a group (central: about 1e-11 of the entries, forward
// 1e-8; on CUTEst's optimal control problems the forward ones took ten times the iterations on OPTCDEG3 and lost
// CORKSCRW); a forward step is turned back where z_j + h_j is above the unknown's upper bound, and a side the problem
// refuses gives way to the other.
//
// A pattern from the first derivatives' structure (D3) is dense wherever the objective involves many unknowns (a
// quadrature of the controls over the path), so the objective's curvature may be assumed to lie where the constraints'
// does and on the diagonal (a path's quadrature, a final state, a duration all do), and checked: the first Hessian
// is tried by one more difference, along all the unknowns at once, against its product,
//
//   | d_i - ( W h )_i | <= 1e-3 max( | d_i |, ( |W| |h| )_i ) + 1e-6 | d |_inf + 64 eps ( | grad L_i | at both ), (D4)
//
// and where a row fails, the wider pattern's groups are taken from then on.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "lunopt/error.hpp"
#include "lunopt/sparse.hpp"
#include "lunopt/sqp.hpp"

namespace lunopt
{

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
// The unknowns' groups (D2): a difference of (D1) each. An unknown with no entry in the pattern is in none (-1).
struct HessianGroups
{
    std::vector< Eigen::Index > group{};
    std::vector< std::vector< Eigen::Index > > members{};
    // The rows R_j read in unknown j's group's difference: rows[start[j]] to rows[start[j + 1]].
    std::vector< Eigen::Index > start{};
    std::vector< Eigen::Index > rows{};

    [[nodiscard]] Eigen::Index count() const noexcept { return static_cast< Eigen::Index >( members.size() ); }
};

struct DifferenceOptions
{
    // About the square root of the machine's epsilon: forward differences' best.
    double relative_step{ 1.4901161193847656e-8 };
    // Central differences, two gradients a group, their step about the cube root of epsilon: an error of about 1e-11 of
    // the entries where the forward ones have 1e-8 (a side refused: the other one, forward).
    bool central{ true };
    double central_step{ 6.0554544523933395e-6 };
};
// NOLINTEND(readability-redundant-member-init)

[[nodiscard]] inline HessianGroups group_columns( const SparseMatrix& pattern );

namespace detail::differences_impl
{

[[nodiscard]] inline Error error( std::string message )
{
    return Error{ "lunopt.differences", std::move( message ) };
}

using Triplet = Eigen::Triplet< double >;

// The pattern's both triangles, ones.
[[nodiscard]] inline SparseMatrix symmetric( const SparseMatrix& pattern )
{
    std::vector< Triplet > t;
    t.reserve( static_cast< std::size_t >( 2 * pattern.nonZeros() ) );
    for ( Eigen::Index k = 0; k < pattern.outerSize(); ++k )
    {
        for ( SparseMatrix::InnerIterator it( pattern, k ); it; ++it )
        {
            t.emplace_back( it.row(), it.col(), 1.0 );
            if ( it.row() != it.col() )
            {
                t.emplace_back( it.col(), it.row(), 1.0 );
            }
        }
    }
    SparseMatrix out( pattern.rows(), pattern.cols() );
    out.setFromTriplets( t.begin(), t.end(), []( double a, double /*b*/ ) { return a; } );
    out.makeCompressed();
    return out;
}

// The problem's own functions, and the last values the solver asked for: the Hessian at an accepted point follows its
// Jacobian there and the objective at it as a trial, so (D1) at the point itself costs nothing more.
// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct State
{
    SparseProblem inner;
    HessianGroups groups;
    DifferenceOptions options;
    std::function< SparseMatrix() > widen{}; // (D4)'s wider pattern, until the check
    bool widened{ false };
    std::optional< Eigen::VectorXd > objective_at{};
    Eigen::VectorXd gradient{};
    std::optional< Eigen::VectorXd > derivatives_at{};
    SparseMatrix jacobian{};
};
// NOLINTEND(readability-redundant-member-init)

[[nodiscard]] inline bool same( const std::optional< Eigen::VectorXd >& a, const Eigen::VectorXd& b )
{
    return a && a->size() == b.size() && *a == b;
}

// (D1) at z, from the problem's objective and Jacobian there (sizes and finiteness checked).
[[nodiscard]] inline std::expected< Eigen::VectorXd, Error > lagrangian_gradient(
    const SparseProblem& p, const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y )
{
    auto f = p.objective( z );
    if ( !f )
    {
        return std::unexpected{ f.error() };
    }
    if ( f->gradient.size() != z.size() || !f->gradient.allFinite() )
    {
        return std::unexpected{ error( "the objective's gradient is not of the unknowns' size, or not finite" ) };
    }
    Eigen::VectorXd out = sigma * f->gradient;
    if ( y.size() > 0 )
    {
        auto e = p.derivatives( z );
        if ( !e )
        {
            return std::unexpected{ e.error() };
        }
        if ( e->jacobian.rows() != y.size() || e->jacobian.cols() != z.size() )
        {
            return std::unexpected{ error( "a Jacobian not of the constraints' and the unknowns' sizes" ) };
        }
        out.noalias() += e->jacobian.transpose() * y;
    }
    if ( !out.allFinite() )
    {
        return std::unexpected{ error( "the Lagrangian's gradient is not finite" ) };
    }
    return out;
}

// (D1) at the point itself: the values kept where the solver asked for them there.
[[nodiscard]] inline std::expected< Eigen::VectorXd, Error > lagrangian_gradient_at(
    const State& s, const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y )
{
    if ( !same( s.objective_at, z ) || ( y.size() > 0 && !same( s.derivatives_at, z ) ) )
    {
        return lagrangian_gradient( s.inner, z, sigma, y );
    }
    Eigen::VectorXd out = sigma * s.gradient;
    if ( y.size() > 0 )
    {
        out.noalias() += s.jacobian.transpose() * y;
    }
    return out;
}

// A group's steps as represented: forward, turned back below an upper bound; and the other side's, their opposite.
inline void group_steps(
    const State& s, const Eigen::VectorXd& z, const std::vector< Eigen::Index >& members, std::vector< double >& ahead,
    std::vector< double >& behind )
{
    const double relative = s.options.central ? s.options.central_step : s.options.relative_step;
    ahead.clear();
    behind.clear();
    for ( const Eigen::Index j : members )
    {
        const Variable& v = s.inner.variables[static_cast< std::size_t >( j )];
        double h = relative * std::max( std::abs( z[j] ), v.scale );
        if ( z[j] + h > v.upper )
        {
            h = -h;
        }
        ahead.push_back( ( z[j] + h ) - z[j] );
        behind.push_back( ( z[j] - h ) - z[j] );
    }
}

// (D1) at z moved by `by` along the group's unknowns (`trial` z elsewhere, and again afterwards).
[[nodiscard]] inline std::expected< Eigen::VectorXd, Error > moved(
    const State& s, Eigen::VectorXd& trial, const Eigen::VectorXd& z, const std::vector< Eigen::Index >& members,
    const std::vector< double >& by, double sigma, const Eigen::VectorXd& y )
{
    for ( std::size_t k = 0; k < members.size(); ++k )
    {
        trial[members[k]] = z[members[k]] + by[k];
    }
    auto out = lagrangian_gradient( s.inner, trial, sigma, y );
    for ( const Eigen::Index j : members )
    {
        trial[j] = z[j];
    }
    return out;
}

// A group's difference of (D1) and the steps it is over: central where both sides are taken, else the side the problem
// does not refuse against the point itself.
[[nodiscard]] inline std::expected< Eigen::VectorXd, Error > group_difference(
    const State& s, Eigen::VectorXd& trial, const Eigen::VectorXd& z, const std::vector< Eigen::Index >& members,
    double sigma, const Eigen::VectorXd& y, const Eigen::VectorXd& base, std::vector< double >& steps,
    std::vector< double >& back )
{
    group_steps( s, z, members, steps, back );
    auto ahead = moved( s, trial, z, members, steps, sigma, y );
    auto behind = s.options.central || !ahead
                      ? moved( s, trial, z, members, back, sigma, y )
                      : std::expected< Eigen::VectorXd, Error >{ std::unexpected{ error( "not tried" ) } };
    if ( ahead && behind && s.options.central )
    {
        for ( std::size_t k = 0; k < steps.size(); ++k )
        {
            steps[k] -= back[k];
        }
        return Eigen::VectorXd{ *ahead - *behind };
    }
    if ( ahead )
    {
        return Eigen::VectorXd{ *ahead - base };
    }
    if ( behind )
    {
        steps = back;
        return Eigen::VectorXd{ *behind - base };
    }
    return std::unexpected{ error(
        std::format(
            "the problem refused the points either side of {} along a group of {} unknowns: {}",
            s.inner.variables[static_cast< std::size_t >( members.front() )].name, members.size(),
            behind.error().message ) ) };
}

// A group's entries of the lower triangle from its difference. An entry exactly zero (the unknowns linear there: the
// two gradients equal to the bit) is left out, so that a pattern wider than the Hessian's gives the KKT system the
// exact one's structure.
inline void read_out(
    const HessianGroups& g, const std::vector< Eigen::Index >& members, const Eigen::VectorXd& difference,
    const std::vector< double >& steps, std::vector< Triplet >& entries )
{
    for ( std::size_t k = 0; k < members.size(); ++k )
    {
        const Eigen::Index j = members[k];
        const auto ju = static_cast< std::size_t >( j );
        for ( Eigen::Index r = g.start[ju]; r < g.start[ju + 1]; ++r )
        {
            const Eigen::Index i = g.rows[static_cast< std::size_t >( r )];
            if ( difference[i] != 0.0 )
            {
                entries.emplace_back( std::max( i, j ), std::min( i, j ), difference[i] / steps[k] );
            }
        }
    }
}

// The lower triangle of W at z by (D1)'s differences, a group each, from (D1) at z itself.
[[nodiscard]] inline std::expected< SparseMatrix, Error > estimate(
    const State& s, const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y, const Eigen::VectorXd& base )
{
    std::vector< Triplet > entries;
    entries.reserve( s.groups.rows.size() );
    Eigen::VectorXd trial = z;
    std::vector< double > steps;
    std::vector< double > back;
    for ( const auto& members : s.groups.members )
    {
        auto difference = group_difference( s, trial, z, members, sigma, y, base, steps, back );
        if ( !difference )
        {
            return std::unexpected{ difference.error() };
        }
        read_out( s.groups, members, *difference, steps, entries );
    }
    SparseMatrix out( z.size(), z.size() );
    out.setFromTriplets( entries.begin(), entries.end() );
    return out;
}

// (D4): whether W meets one more difference along all the unknowns (signs by a hash of the index), true where the
// problem refuses both sides of it (nothing to check against).
[[nodiscard]] inline bool meets(
    const State& s, const SparseMatrix& w, const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y,
    const Eigen::VectorXd& base )
{
    const Eigen::Index n = z.size();
    // The forward step whatever the differences' form: a central one's step, moving all the unknowns at once, leaves a
    // second-order error above (D4)'s tolerance (on CUTEst's optimal control problems: false failures, patterns widened
    // to dense).
    const double relative = s.options.relative_step;
    Eigen::VectorXd step( n );
    for ( Eigen::Index j = 0; j < n; ++j )
    {
        const Variable& v = s.inner.variables[static_cast< std::size_t >( j )];
        const auto hash = ( static_cast< std::uint64_t >( j ) + 1 ) * 0x9e3779b97f4a7c15ULL;
        double h = ( ( hash >> 40U ) & 1U ) != 0 ? 1.0 : -1.0;
        h *= relative * std::max( std::abs( z[j] ), v.scale );
        if ( z[j] + h > v.upper || z[j] + h < v.lower )
        {
            h = -h;
        }
        step[j] = ( z[j] + h ) - z[j];
    }
    auto moved = lagrangian_gradient( s.inner, Eigen::VectorXd{ z + step }, sigma, y );
    if ( !moved )
    {
        step = -step;
        moved = lagrangian_gradient( s.inner, Eigen::VectorXd{ z + step }, sigma, y );
        if ( !moved )
        {
            return true;
        }
    }
    const Eigen::VectorXd d = *moved - base;
    const Eigen::VectorXd product = w.selfadjointView< Eigen::Lower >() * step;
    const SparseMatrix size = w.cwiseAbs();
    const Eigen::VectorXd scale = size.selfadjointView< Eigen::Lower >() * step.cwiseAbs();
    const double largest = d.cwiseAbs().maxCoeff();
    constexpr double epsilon = std::numeric_limits< double >::epsilon();
    for ( Eigen::Index i = 0; i < n; ++i )
    {
        const double allowed = 1e-3 * std::max( std::abs( d[i] ), scale[i] ) + 1e-6 * largest +
                               64.0 * epsilon * ( std::abs( base[i] ) + std::abs( ( *moved )[i] ) );
        if ( std::abs( d[i] - product[i] ) > allowed )
        {
            return false;
        }
    }
    return true;
}

// W at z, the first one checked (D4) where a wider pattern waits.
[[nodiscard]] inline std::expected< SparseMatrix, Error > hessian(
    State& s, const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y )
{
    auto base = lagrangian_gradient_at( s, z, sigma, y );
    if ( !base )
    {
        return std::unexpected{ base.error() };
    }
    auto w = estimate( s, z, sigma, y, *base );
    if ( !w || !s.widen )
    {
        return w;
    }
    const std::function< SparseMatrix() > widen = std::move( s.widen );
    s.widen = nullptr;
    if ( meets( s, *w, z, sigma, y, *base ) )
    {
        return w;
    }
    const SparseMatrix wider = widen();
    if ( wider.rows() != z.size() || wider.cols() != z.size() )
    {
        return std::unexpected{ error( "the wider pattern is not of the unknowns' size" ) };
    }
    s.groups = group_columns( wider );
    s.widened = true;
    return estimate( s, z, sigma, y, *base );
}

} // namespace detail::differences_impl

// How the objective's curvature enters (D3): among all of its unknowns, or on their diagonal alone (beyond the
// constraints' pattern: (D4)'s assumption, to be checked against the full form).
enum class ObjectiveCurvature : std::uint8_t
{
    Full,
    Diagonal
};

namespace detail::differences_impl
{

// The lower triangle's places among `held` (all their pairs), as ones.
inline void pairs( const std::vector< Eigen::Index >& held, std::vector< Triplet >& t )
{
    for ( const Eigen::Index a : held )
    {
        for ( const Eigen::Index b : held )
        {
            if ( a >= b )
            {
                t.emplace_back( a, b, 1.0 );
            }
        }
    }
}

// The unknowns in the order (D2) takes them, the densest first, ties in the unknowns' order (a band's natural order):
// each unknown's position.
[[nodiscard]] inline std::vector< Eigen::Index > positions( const SparseMatrix& full )
{
    std::vector< Eigen::Index > order( static_cast< std::size_t >( full.cols() ) );
    std::ranges::iota( order, Eigen::Index{ 0 } );
    std::ranges::stable_sort(
        order, [&full]( Eigen::Index a, Eigen::Index b )
        { return full.innerVector( a ).nonZeros() > full.innerVector( b ).nonZeros(); } );
    std::vector< Eigen::Index > position( order.size() );
    for ( std::size_t k = 0; k < order.size(); ++k )
    {
        position[static_cast< std::size_t >( order[k] )] = static_cast< Eigen::Index >( k );
    }
    return position;
}

// The pattern with its unknowns at their positions, each column's rows ascending.
[[nodiscard]] inline SparseMatrix permuted( const SparseMatrix& full, const std::vector< Eigen::Index >& position )
{
    std::vector< Triplet > t;
    t.reserve( static_cast< std::size_t >( full.nonZeros() ) );
    for ( Eigen::Index k = 0; k < full.outerSize(); ++k )
    {
        for ( SparseMatrix::InnerIterator it( full, k ); it; ++it )
        {
            t.emplace_back(
                position[static_cast< std::size_t >( it.row() )], position[static_cast< std::size_t >( it.col() )],
                1.0 );
        }
    }
    SparseMatrix q( full.rows(), full.cols() );
    q.setFromTriplets( t.begin(), t.end() );
    q.makeCompressed();
    return q;
}

// The groups excluded for column k of the permuted pattern q: those of the earlier columns kk sharing a row i >= kk
// with it (D2: i in R_kk, or in R_k, which is later still), stamped k. The rows from the last: a row at or below k
// holds every earlier neighbour, so that a dense column's groups are all excluded at once and the search ends (a dense
// pattern in n^2, not n^3).
inline void exclude(
    const SparseMatrix& q, Eigen::Index k, const std::vector< Eigen::Index >& group_at,
    std::vector< Eigen::Index >& stamp )
{
    std::size_t excluded = 0;
    for ( SparseMatrix::ReverseInnerIterator it( q, k ); it && excluded < stamp.size(); --it )
    {
        const Eigen::Index i = it.row();
        for ( SparseMatrix::InnerIterator jt( q, i ); jt && jt.row() < k && jt.row() <= i; ++jt )
        {
            const Eigen::Index other = group_at[static_cast< std::size_t >( jt.row() )];
            if ( other >= 0 && stamp[static_cast< std::size_t >( other )] != k )
            {
                stamp[static_cast< std::size_t >( other )] = k;
                ++excluded;
            }
        }
    }
}

// Greedy (D2) on the permuted pattern: each column's group (-1 where it has no entry), and the number of groups.
[[nodiscard]] inline std::pair< std::vector< Eigen::Index >, std::size_t > greedy( const SparseMatrix& q )
{
    std::vector< Eigen::Index > group_at( static_cast< std::size_t >( q.cols() ), -1 );
    std::vector< Eigen::Index > stamp;
    for ( Eigen::Index k = 0; k < q.cols(); ++k )
    {
        if ( q.innerVector( k ).nonZeros() == 0 )
        {
            continue;
        }
        exclude( q, k, group_at, stamp );
        const auto free = static_cast< std::size_t >(
            std::ranges::find_if( stamp, [k]( Eigen::Index v ) { return v != k; } ) - stamp.begin() );
        if ( free == stamp.size() )
        {
            stamp.push_back( -1 );
        }
        group_at[static_cast< std::size_t >( k )] = static_cast< Eigen::Index >( free );
    }
    return { std::move( group_at ), stamp.size() };
}

} // namespace detail::differences_impl

// The lower triangle of the Lagrangian's Hessian's pattern (ones) from the first derivatives' structure: each
// constraint's curvature among the unknowns its Jacobian's row holds (its stored entries, structural zeros too), the
// objective's among the unknowns listed in `objective` (or on their diagonal), and the diagonal of the unknowns in
// either:
//
//   P = | J |^T | J | + e e^T,   e_j = 1 for the objective's unknowns                                            (D3)
//
// An objective of many unknowns makes the full form dense there: the diagonal form, checked (D4), or the problem's own
// pattern.
[[nodiscard]] inline SparseMatrix hessian_pattern(
    const SparseMatrix& jacobian, const std::vector< Eigen::Index >& objective,
    ObjectiveCurvature curvature = ObjectiveCurvature::Full )
{
    using detail::differences_impl::Triplet;
    const Eigen::Index n = jacobian.cols();
    // Row by row: each constraint's unknowns' pairs (the rows' pairs are | J |^T | J |'s places).
    const Eigen::SparseMatrix< double, Eigen::RowMajor > rows = jacobian;
    std::vector< Triplet > t;
    std::vector< Eigen::Index > held;
    for ( Eigen::Index i = 0; i < rows.outerSize(); ++i )
    {
        held.clear();
        for ( Eigen::SparseMatrix< double, Eigen::RowMajor >::InnerIterator it( rows, i ); it; ++it )
        {
            held.push_back( it.col() );
        }
        detail::differences_impl::pairs( held, t );
    }
    if ( curvature == ObjectiveCurvature::Full )
    {
        detail::differences_impl::pairs( objective, t );
    }
    else
    {
        for ( const Eigen::Index a : objective )
        {
            t.emplace_back( a, a, 1.0 );
        }
    }
    SparseMatrix out( n, n );
    out.setFromTriplets( t.begin(), t.end(), []( double a, double /*b*/ ) { return a; } );
    out.makeCompressed();
    return out;
}

// (D2) for a pattern (its lower triangle, or both: read as symmetric).
[[nodiscard]] inline HessianGroups group_columns( const SparseMatrix& pattern )
{
    namespace impl = detail::differences_impl;
    const Eigen::Index n = pattern.cols();
    const SparseMatrix full = impl::symmetric( pattern );
    const std::vector< Eigen::Index > position = impl::positions( full );
    const auto [group_at, count] = impl::greedy( impl::permuted( full, position ) );
    HessianGroups out;
    out.group.assign( static_cast< std::size_t >( n ), -1 );
    out.members.resize( count );
    out.start.reserve( static_cast< std::size_t >( n ) + 1 );
    out.start.push_back( 0 );
    for ( Eigen::Index j = 0; j < n; ++j )
    {
        const auto ju = static_cast< std::size_t >( j );
        const Eigen::Index g = group_at[static_cast< std::size_t >( position[ju] )];
        out.group[ju] = g;
        if ( g >= 0 )
        {
            out.members[static_cast< std::size_t >( g )].push_back( j );
            for ( SparseMatrix::InnerIterator it( full, j ); it; ++it )
            {
                if ( position[static_cast< std::size_t >( it.row() )] >= position[ju] )
                {
                    out.rows.push_back( it.row() );
                }
            }
        }
        out.start.push_back( static_cast< Eigen::Index >( out.rows.size() ) );
    }
    return out;
}

// The problem with its Hessian by (D1)'s differences on `pattern`'s groups (D2), in place of any it had. Its objective
// and derivatives are the problem's, keeping their last values for the Hessian at the same point. With `widen` (a
// wider pattern, made only where needed: (D3)'s full form where `pattern` is its diagonal one), the first Hessian is
// checked (D4) and the wider pattern's groups taken from then on where it fails.
[[nodiscard]] inline std::expected< SparseProblem, Error > with_hessian_by_differences(
    SparseProblem p, const SparseMatrix& pattern, DifferenceOptions options = {},
    std::function< SparseMatrix() > widen = {} )
{
    using namespace detail::differences_impl;
    const auto n = static_cast< Eigen::Index >( p.unknowns() );
    if ( pattern.rows() != n || pattern.cols() != n )
    {
        return std::unexpected{ error(
            std::format( "a pattern of {} x {} for {} unknowns", pattern.rows(), pattern.cols(), n ) ) };
    }
    if ( !p.objective || !p.values || !p.derivatives )
    {
        return std::unexpected{ error( "the problem needs its objective, values and derivatives" ) };
    }
    if ( !( options.relative_step > 0.0 ) )
    {
        return std::unexpected{ error( "the relative step must be positive" ) };
    }
    auto s = std::make_shared< State >(
        State{ .inner = p, .groups = group_columns( pattern ), .options = options, .widen = std::move( widen ) } );
    p.objective = [s]( const Eigen::VectorXd& z ) -> std::expected< ObjectiveValue, Error >
    {
        auto f = s->inner.objective( z );
        if ( f )
        {
            s->objective_at = z;
            s->gradient = f->gradient;
        }
        else
        {
            s->objective_at.reset();
        }
        return f;
    };
    p.derivatives = [s]( const Eigen::VectorXd& z ) -> std::expected< SparseEvaluation, Error >
    {
        auto e = s->inner.derivatives( z );
        if ( e )
        {
            s->derivatives_at = z;
            s->jacobian = e->jacobian;
        }
        else
        {
            s->derivatives_at.reset();
        }
        return e;
    };
    p.hessian = [s]( const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y )
    { return detail::differences_impl::hessian( *s, z, sigma, y ); };
    return p;
}

} // namespace lunopt
