// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The Lagrangian's Hessian (5) by quasi-Newton updates on the problem's own functions (docs/algorithm.md section 7):
// for a sparse problem with exact first derivatives and no second ones whose evaluations are dear (a propagation each,
// as in single and multiple shooting), where the Hessian by differences (differences.hpp) costs a gradient and a
// Jacobian a group of unknowns at every iteration. The updates cost none. Each function, the objective and every
// constraint, is an element of its own (Griewank and Toint's partitioned updating, Numer. Math. 39, 1982), its Hessian
// B_e a dense matrix over the unknowns its derivatives involve, updated from one point to the next by the symmetric
// rank-one formula on its own gradient's change,
//
//   s = ( z+ - z )_e,   r = ( grad g_e( z+ ) - grad g_e( z ) )_e - B_e s,   B_e += r r^T / ( r^T s ),          (Q1)
//
// skipped where | r^T s | < 1e-8 | r | | s | (the update undefined or unbounded: Nocedal and Wright's rule), and the
// Lagrangian's for the solver's weights
//
//   W = sigma B_f + sum_i y_i B_i                                                                                (Q2)
//
// Rank one, not BFGS: a constraint's curvature has either sign, and the solver corrects the inertia of the whole as it
// does an exact Hessian's. An element learns its own function's curvature whatever the multipliers, so that W is right
// for any weights (the restoration's, the fallback's least-squares ones); a linear function's element stays zero; on a
// quadratic function an element is exact once the steps span its unknowns. An element's unknowns are those at which its
// gradient ever had an entry (a constraint's: its Jacobian row's stored entries, structural zeros too; the objective's:
// its gradient's entries not zero), grown where a new one appears. An element is dense up to `largest` unknowns: the
// objective beyond them (a quadrature over every control of a path, which rank-one updates would take as many steps
// to learn) is the one function that can be evaluated alone, and its Hessian is then by differences of its own
// gradient at every new point, on (D2)'s groups of the pattern (the one given, or (D3)'s diagonal form from the
// Jacobian's structure there, checked by (D4) at its first Hessian and widened to the full form where it fails): a few
// evaluations of the objective, no Jacobian. A constraint beyond `largest` unknowns
// keeps its diagonal alone, by the least change that meets the secant condition along s (Zhu, Nazareth and
// Wolkowicz, SIAM J. Optim. 9, 1999):
//
//   D += ( s^T y - s^T D s ) / ( sum_j s_j^4 ) diag( s_j^2 )                                                     (Q3)
//
// The elements start at zero, or (QuasiNewtonStart::Differences) at their functions' Hessians by one round of
// differences of the gradient and the Jacobian at the first point, on the groups (D2) of a pattern: (D2) reads each
// function's entries as it reads the Lagrangian's, a function's pattern lying within the Lagrangian's. The pattern the
// one given, or (D3)'s from the first Jacobian's structure with the objective's curvature on its diagonal (its other
// entries then left to the updates).
//
// QuasiNewtonUpdate::DampedBfgs keeps W positive definite instead, for problems whose Lagrangian's Hessian is so
// indefinite on the constraints' null space that the inertia correction's shifts make the steps short: the whole
// Lagrangian's, one dense matrix over the unknowns, by the BFGS formula with Powell's damping on its gradient's change
// for the solver's weights at the new point (sigma, y: its call's there),
//
//   s = z+ - z,  y = grad L( z+ ) - grad L( z ),  grad L = sigma grad f + J^T y,  theta = 1 where s^T y >= 0.2 s^T B s,
//   else 0.8 s^T B s / ( s^T B s - s^T y ),  r = theta y + ( 1 - theta ) B s,
//   B += r r^T / ( s^T r ) - B s s^T B / ( s^T B s )                                                            (Q4)
//
// (Powell, 1978; Nocedal and Wright, Numerical Optimization, procedure 18.2), s^T r >= 0.2 s^T B s > 0, in the
// unknowns' scales the problem gives (s / scale, y scale: W = diag( 1 / scale ) B diag( 1 / scale )). B starts at
// its first update as the scaled identity ( y^T y / | s^T y | ) I there (Shanno and Phua's scaling; | y | / | s | where
// s^T y is 0), and is W whatever weights are asked (a metric for the restoration's and the fallback's subproblems too).
// Dense: for the problems that need it, whose functions are propagations (single and multiple shooting, an arc's
// adjoints), of hundreds of unknowns; refused beyond `dense_limit`. Not per function: positive definite blocks lose the
// curvature one function cancels in another (each function's damped BFGS took 138 iterations on a single shooting
// problem the rank-one updates solve in 10, and did not converge on its multiple shooting form). The start by
// differences is the symmetric rank-one update's only.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <format>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/LU>
#include <Eigen/SparseCore>

#include "lunopt/differences.hpp"
#include "lunopt/error.hpp"
#include "lunopt/sparse.hpp"

namespace lunopt
{

enum class QuasiNewtonStart : std::uint8_t
{
    Zero,        // every element zero: the first step's curvature the solver's inertia correction alone
    Differences, // every element its function's Hessian by differences at the first point
};

enum class QuasiNewtonUpdate : std::uint8_t
{
    SymmetricRankOne, // (Q1): each function's own curvature, of either sign; W for any weights
    DampedBfgs,       // (Q4): the Lagrangian's, dense and positive definite
    LimitedBfgs,      // (Q5): (Q4) from the last `memory` pairs, in the compact form: no dense matrix
};

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct QuasiNewtonOptions
{
    QuasiNewtonStart start{ QuasiNewtonStart::Zero };
    QuasiNewtonUpdate update{ QuasiNewtonUpdate::SymmetricRankOne };
    double skip{ 1e-8 };        // (Q1): the update skipped where | r^T s | < skip | r | | s |
    std::size_t largest{ 200 }; // the objective beyond it by differences, a constraint by its diagonal (Q3)
    // (Q4): the most unknowns (the solver's, slacks included). The dense block's factor costs their cube: on CUTEst's
    // control problems 4 s an iteration at 600, 18 s at 1000, 150 s at 2000.
    std::size_t dense_limit{ 1000 };
    std::size_t memory{ 6 };         // (Q5): the pairs kept
    DifferenceOptions differences{}; // the start's steps
};

// What the updates did, for a record: the elements' updates made and skipped (an element whose r is zero, a linear
// function's, neither), the Hessians by differences at the start, the objective's Hessians by differences (a large
// objective's) and their groups.
struct QuasiNewtonCounts
{
    int updates{ 0 };
    int skipped{ 0 };
    int starts{ 0 };
    int objectives{ 0 };
    int objective_groups{ 0 };
};
// NOLINTEND(readability-redundant-member-init)

namespace detail::quasi_newton_impl
{

using RowMatrix = Eigen::SparseMatrix< double, Eigen::RowMajor >;
using Triplet = Eigen::Triplet< double >;

[[nodiscard]] inline Error error( std::string message )
{
    return Error{ "lunopt.quasi_newton", std::move( message ) };
}

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct Element
{
    std::vector< Eigen::Index > unknowns{}; // ascending
    Eigen::MatrixXd b{};                    // over the unknowns; where diagonal, one column: the diagonal
    bool diagonal{ false };
};

// The problem's own functions, the last values the solver asked for (the Hessian at an accepted point follows its
// Jacobian there and its objective as a trial), and the elements with the point and the derivatives of their last
// update.
struct State
{
    SparseProblem inner;
    QuasiNewtonOptions options;
    SparseMatrix pattern{}; // the start's, where given
    std::shared_ptr< QuasiNewtonCounts > counts{};
    std::optional< Eigen::VectorXd > objective_at{};
    Eigen::VectorXd gradient{};
    std::optional< Eigen::VectorXd > derivatives_at{};
    SparseMatrix jacobian{};
    std::optional< Eigen::VectorXd > last{};
    Eigen::VectorXd last_gradient{};
    RowMatrix last_jacobian{};
    std::vector< Element > elements{}; // the objective's, then the constraints' in their order
    Eigen::MatrixXd lagrangian{};      // (Q4)'s B
    std::deque< std::pair< Eigen::VectorXd, Eigen::VectorXd > > pairs{}; // (Q5): ( s, y ), scaled, oldest first
    double gamma{ 0.0 };                                                 // (Q5)'s B_0 = gamma I (0: none yet)
    LowRank low{};                                                       // (Q5)'s u c u^T, scaled
    // A large objective's Hessian by differences: its groups, and its lower triangle at the last point.
    std::optional< HessianGroups > objective_groups{};
    std::vector< Triplet > objective_entries{};
    std::vector< Eigen::Index > objective_unknowns{};
    SparseMatrix objective_jacobian{}; // the structure the derived pattern came from, for its widening
    bool objective_checked{ false };   // (D4) done, or the pattern the problem's
};
// NOLINTEND(readability-redundant-member-init)

[[nodiscard]] inline bool same( const std::optional< Eigen::VectorXd >& a, const Eigen::VectorXd& b )
{
    return a && a->size() == b.size() && *a == b;
}

// Unknown j's place in the element (it must hold j).
[[nodiscard]] inline Eigen::Index local( const Element& e, Eigen::Index j )
{
    return static_cast< Eigen::Index >( std::ranges::lower_bound( e.unknowns, j ) - e.unknowns.begin() );
}

// The element grown by `more` (ascending; those it holds already ignored), its entries kept at their unknowns; its
// diagonal alone from beyond `largest` unknowns on.
inline void grow( Element& e, const std::vector< Eigen::Index >& more, std::size_t largest )
{
    std::vector< Eigen::Index > merged;
    merged.reserve( e.unknowns.size() + more.size() );
    std::ranges::set_union( e.unknowns, more, std::back_inserter( merged ) );
    if ( merged.size() == e.unknowns.size() )
    {
        return;
    }
    const auto n = static_cast< Eigen::Index >( merged.size() );
    const bool diagonal = e.diagonal || merged.size() > largest;
    Eigen::MatrixXd b = Eigen::MatrixXd::Zero( n, diagonal ? 1 : n );
    std::vector< Eigen::Index > at( e.unknowns.size() );
    for ( std::size_t k = 0; k < e.unknowns.size(); ++k )
    {
        at[k] = static_cast< Eigen::Index >( std::ranges::lower_bound( merged, e.unknowns[k] ) - merged.begin() );
    }
    const auto old = static_cast< Eigen::Index >( e.unknowns.size() );
    for ( Eigen::Index a = 0; a < old; ++a )
    {
        const Eigen::Index to = at[static_cast< std::size_t >( a )];
        if ( diagonal )
        {
            b( to, 0 ) = e.diagonal ? e.b( a, 0 ) : e.b( a, a );
            continue;
        }
        for ( Eigen::Index c = 0; c < old; ++c )
        {
            b( to, at[static_cast< std::size_t >( c )] ) = e.b( a, c );
        }
    }
    e.unknowns = std::move( merged );
    e.b = std::move( b );
    e.diagonal = diagonal;
}

// The unknowns of the gradient's entries not zero, ascending.
[[nodiscard]] inline std::vector< Eigen::Index > entries_of( const Eigen::VectorXd& gradient )
{
    std::vector< Eigen::Index > out;
    for ( Eigen::Index j = 0; j < gradient.size(); ++j )
    {
        if ( gradient[j] != 0.0 )
        {
            out.push_back( j );
        }
    }
    return out;
}

// The unknowns of row i's stored entries, ascending.
[[nodiscard]] inline std::vector< Eigen::Index > entries_of( const RowMatrix& j, Eigen::Index i )
{
    std::vector< Eigen::Index > out;
    for ( RowMatrix::InnerIterator it( j, i ); it; ++it )
    {
        out.push_back( it.col() );
    }
    std::ranges::sort( out );
    return out;
}

// Every element grown by the functions' entries at a point; an objective grown beyond `largest` taken by differences
// from then on, on the groups of the pattern given or of (D3)'s diagonal form from the Jacobian's structure here.
inline void grow_all( State& s, const Eigen::VectorXd& gradient, const RowMatrix& jacobian )
{
    const std::size_t largest = s.options.largest;
    if ( !s.objective_groups )
    {
        grow( s.elements[0], entries_of( gradient ), largest );
        if ( s.elements[0].diagonal )
        {
            const SparseMatrix pattern =
                s.pattern.size() > 0
                    ? s.pattern
                    : hessian_pattern( SparseMatrix( jacobian ), s.elements[0].unknowns, ObjectiveCurvature::Diagonal );
            HessianGroups groups = group_columns( pattern );
            s.counts->objective_groups = static_cast< int >( groups.count() );
            s.objective_groups = std::move( groups );
            s.objective_unknowns = s.elements[0].unknowns;
            s.objective_jacobian = SparseMatrix( jacobian );
            s.objective_checked = s.pattern.size() > 0;
            s.elements[0] = Element{};
        }
    }
    for ( Eigen::Index i = 0; i < jacobian.rows(); ++i )
    {
        grow( s.elements[static_cast< std::size_t >( i ) + 1], entries_of( jacobian, i ), largest );
    }
}

// Element e's gradient: the objective's (e = 0) or constraint e - 1's row, on the element's unknowns.
[[nodiscard]] inline Eigen::VectorXd local_gradient(
    const Element& element, std::size_t e, const Eigen::VectorXd& gradient, const RowMatrix& jacobian )
{
    const auto n = static_cast< Eigen::Index >( element.unknowns.size() );
    Eigen::VectorXd out = Eigen::VectorXd::Zero( n );
    if ( e == 0 )
    {
        for ( Eigen::Index a = 0; a < n; ++a )
        {
            out[a] = gradient[element.unknowns[static_cast< std::size_t >( a )]];
        }
        return out;
    }
    for ( RowMatrix::InnerIterator it( jacobian, static_cast< Eigen::Index >( e ) - 1 ); it; ++it )
    {
        out[local( element, it.col() )] = it.value();
    }
    return out;
}

// (Q1), or (Q3) for a diagonal element; true where it changed the element.
[[nodiscard]] inline bool update( Element& e, const Eigen::VectorXd& s, const Eigen::VectorXd& y, double skip )
{
    if ( e.diagonal )
    {
        const Eigen::ArrayXd s2 = s.array().square();
        const double q = s2.square().sum();
        const double change = s.dot( y ) - ( e.b.col( 0 ).array() * s2 ).sum();
        if ( !( q > 0.0 ) || change == 0.0 || !std::isfinite( change / q ) )
        {
            return false;
        }
        e.b.col( 0 ).array() += ( change / q ) * s2;
        return true;
    }
    const Eigen::VectorXd r = y - e.b * s;
    const double rs = r.dot( s );
    if ( std::abs( rs ) < skip * r.norm() * s.norm() || rs == 0.0 )
    {
        return false;
    }
    e.b.noalias() += ( r / rs ) * r.transpose();
    return true;
}

// (Q4) on B; true where it changed it.
[[nodiscard]] inline bool update_bfgs( Eigen::MatrixXd& b, const Eigen::VectorXd& s, const Eigen::VectorXd& y )
{
    const double ss = s.squaredNorm();
    if ( !( ss > 0.0 ) || !y.allFinite() || y.isZero( 0.0 ) )
    {
        return false;
    }
    const double sy = s.dot( y );
    if ( b.isZero( 0.0 ) ) // its first update: the scaled identity
    {
        const double scale = sy != 0.0 ? y.squaredNorm() / std::abs( sy ) : std::sqrt( y.squaredNorm() / ss );
        if ( !( scale > 0.0 ) || !std::isfinite( scale ) )
        {
            return false;
        }
        b.diagonal().setConstant( scale );
    }
    const Eigen::VectorXd bs = b * s;
    const double sbs = s.dot( bs );
    if ( !( sbs > 0.0 ) )
    {
        return false;
    }
    const double theta = sy >= 0.2 * sbs ? 1.0 : 0.8 * sbs / ( sbs - sy );
    const Eigen::VectorXd r = theta * y + ( 1.0 - theta ) * bs;
    const double sr = s.dot( r );
    if ( !( sr > 0.0 ) || !std::isfinite( sr ) )
    {
        return false;
    }
    b.noalias() += ( r / sr ) * r.transpose() - ( bs / sbs ) * bs.transpose();
    b = 0.5 * ( b + b.transpose() ).eval(); // symmetric to the last bit
    return true;
}

// Every element updated from the last point `from` to z, whose gradient and Jacobian these are.
inline void update_all(
    State& s, const Eigen::VectorXd& from, const Eigen::VectorXd& z, const Eigen::VectorXd& gradient,
    const RowMatrix& jacobian )
{
    grow_all( s, gradient, jacobian );
    const Eigen::VectorXd step = z - from;
    for ( std::size_t e = 0; e < s.elements.size(); ++e )
    {
        Element& element = s.elements[e];
        const auto n = static_cast< Eigen::Index >( element.unknowns.size() );
        if ( n == 0 )
        {
            continue;
        }
        Eigen::VectorXd local_step( n );
        for ( Eigen::Index a = 0; a < n; ++a )
        {
            local_step[a] = step[element.unknowns[static_cast< std::size_t >( a )]];
        }
        const Eigen::VectorXd y = local_gradient( element, e, gradient, jacobian ) -
                                  local_gradient( element, e, s.last_gradient, s.last_jacobian );
        if ( y.isZero( 0.0 ) && ( element.diagonal || element.b.isZero( 0.0 ) ) )
        {
            continue; // linear so far: nothing to learn
        }
        if ( update( element, local_step, y, s.options.skip ) )
        {
            ++s.counts->updates;
        }
        else
        {
            ++s.counts->skipped;
        }
    }
}

// The objective's gradient and the Jacobian at z: the solver's last values where they were at z, else evaluated.
[[nodiscard]] inline std::expected< std::pair< Eigen::VectorXd, RowMatrix >, Error > derivatives_at(
    State& s, const Eigen::VectorXd& z )
{
    const Eigen::Index n = z.size();
    const auto m = static_cast< Eigen::Index >( s.inner.equations() );
    Eigen::VectorXd gradient;
    if ( same( s.objective_at, z ) )
    {
        gradient = s.gradient;
    }
    else
    {
        auto f = s.inner.objective( z );
        if ( !f )
        {
            return std::unexpected{ f.error() };
        }
        gradient = f->gradient;
    }
    if ( gradient.size() != n || !gradient.allFinite() )
    {
        return std::unexpected{ error( "the objective's gradient is not of the unknowns' size, or not finite" ) };
    }
    RowMatrix jacobian( m, n );
    if ( m > 0 )
    {
        if ( same( s.derivatives_at, z ) )
        {
            jacobian = s.jacobian;
        }
        else
        {
            auto e = s.inner.derivatives( z );
            if ( !e )
            {
                return std::unexpected{ e.error() };
            }
            jacobian = e->jacobian;
        }
        if ( jacobian.rows() != m || jacobian.cols() != n )
        {
            return std::unexpected{ error( "a Jacobian not of the constraints' and the unknowns' sizes" ) };
        }
        if ( !Eigen::Map< const Eigen::VectorXd >( jacobian.valuePtr(), jacobian.nonZeros() ).allFinite() )
        {
            return std::unexpected{ error( "the problem gave a Jacobian that is not finite" ) };
        }
    }
    jacobian.makeCompressed();
    return std::pair{ std::move( gradient ), std::move( jacobian ) };
}

// The functions' derivatives at z moved by `by` along the members (`trial` z elsewhere, and again afterwards).
[[nodiscard]] inline std::expected< std::pair< Eigen::VectorXd, RowMatrix >, Error > moved(
    State& s, Eigen::VectorXd& trial, const Eigen::VectorXd& z, const std::vector< Eigen::Index >& members,
    const std::vector< double >& by )
{
    for ( std::size_t k = 0; k < members.size(); ++k )
    {
        trial[members[k]] = z[members[k]] + by[k];
    }
    auto out = derivatives_at( s, trial );
    for ( const Eigen::Index j : members )
    {
        trial[j] = z[j];
    }
    return out;
}

// A group's steps, as differences.hpp takes them: forward, turned back below an upper bound; the other side's their
// opposite.
inline void group_steps(
    const State& s, const Eigen::VectorXd& z, const std::vector< Eigen::Index >& members, std::vector< double >& ahead,
    std::vector< double >& behind )
{
    const DifferenceOptions& o = s.options.differences;
    const double relative = o.central ? o.central_step : o.relative_step;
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

// Which sides a group's difference is over: both where central and both were taken, else the one the problem did not
// refuse (against the point itself); none where it refused both.
enum class Sides : std::uint8_t
{
    Both,
    Ahead,
    Behind,
    None
};

template< class A, class B >
[[nodiscard]] Sides sides_of( const A& ahead, const B& behind, bool central )
{
    if ( ahead && behind && central )
    {
        return Sides::Both;
    }
    if ( ahead )
    {
        return Sides::Ahead;
    }
    return behind ? Sides::Behind : Sides::None;
}

// The steps a difference over `sides` is over: the two sides' span where both, the other side's where behind.
inline void steps_over( Sides sides, std::vector< double >& steps, const std::vector< double >& back )
{
    if ( sides == Sides::Both )
    {
        for ( std::size_t k = 0; k < steps.size(); ++k )
        {
            steps[k] -= back[k];
        }
    }
    else if ( sides == Sides::Behind )
    {
        steps = back;
    }
}

// One entry of a function's Hessian read by the start's differences.
struct Read
{
    std::size_t element;
    Eigen::Index i;
    Eigen::Index j;
    double value;
};

// The entries of a group's differences read in rows R_j (D2): the objective's (unless it is by its own differences)
// and each constraint's.
inline void read_out(
    const HessianGroups& groups, const std::vector< Eigen::Index >& members, const std::vector< double >& steps,
    const Eigen::VectorXd& dg, const SparseMatrix& dj, bool objective, std::vector< Read >& out )
{
    for ( std::size_t k = 0; k < members.size(); ++k )
    {
        const Eigen::Index j = members[k];
        const auto ju = static_cast< std::size_t >( j );
        for ( Eigen::Index r = groups.start[ju]; r < groups.start[ju + 1]; ++r )
        {
            const Eigen::Index i = groups.rows[static_cast< std::size_t >( r )];
            if ( objective && dg[i] != 0.0 )
            {
                out.push_back( { .element = 0, .i = i, .j = j, .value = dg[i] / steps[k] } );
            }
            for ( SparseMatrix::InnerIterator it( dj, i ); it; ++it )
            {
                if ( it.value() != 0.0 )
                {
                    out.push_back(
                        { .element = static_cast< std::size_t >( it.row() ) + 1,
                          .i = i,
                          .j = j,
                          .value = it.value() / steps[k] } );
                }
            }
        }
    }
}

// A group's differences of the functions' derivatives over the sides `sides_of` gives; their entries read in each
// function's rows R_j (D2).
[[nodiscard]] inline std::expected< void, Error > read_group(
    State& s, const HessianGroups& groups, const std::vector< Eigen::Index >& members, const Eigen::VectorXd& z,
    Eigen::VectorXd& trial, const std::pair< Eigen::VectorXd, RowMatrix >& base, std::vector< Read >& out )
{
    std::vector< double > steps;
    std::vector< double > back;
    group_steps( s, z, members, steps, back );
    const bool central = s.options.differences.central;
    auto ahead = moved( s, trial, z, members, steps );
    auto behind = central || !ahead ? moved( s, trial, z, members, back )
                                    : std::expected< std::pair< Eigen::VectorXd, RowMatrix >, Error >{ std::unexpected{
                                          error( "not tried" ) } };
    const Sides sides = sides_of( ahead, behind, central );
    if ( sides == Sides::None )
    {
        return std::unexpected{ error(
            std::format(
                "the problem refused the points either side of {} along a group of {} unknowns: {}",
                s.inner.variables[static_cast< std::size_t >( members.front() )].name, members.size(),
                behind.error().message ) ) };
    }
    steps_over( sides, steps, back );
    const auto& a = sides == Sides::Behind ? *behind : *ahead;
    const auto& b = sides == Sides::Both ? *behind : base;
    const Eigen::VectorXd dg = a.first - b.first;
    const SparseMatrix dj( a.second - b.second ); // column-major: a column's functions
    read_out( groups, members, steps, dg, dj, !s.objective_groups, out );
    return {};
}

// The objective's gradient at z moved by `by` along the members (`trial` z elsewhere, and again afterwards).
[[nodiscard]] inline std::expected< ObjectiveValue, Error > objective_moved(
    State& s, Eigen::VectorXd& trial, const Eigen::VectorXd& z, const std::vector< Eigen::Index >& members,
    const std::vector< double >& by )
{
    for ( std::size_t k = 0; k < members.size(); ++k )
    {
        trial[members[k]] = z[members[k]] + by[k];
    }
    auto f = s.inner.objective( trial );
    for ( const Eigen::Index j : members )
    {
        trial[j] = z[j];
    }
    return f;
}

// A group's entries of the objective's lower triangle from its gradient's difference dg.
inline void read_objective(
    const HessianGroups& groups, const std::vector< Eigen::Index >& members, const std::vector< double >& steps,
    const Eigen::VectorXd& dg, std::vector< Triplet >& entries )
{
    for ( std::size_t k = 0; k < members.size(); ++k )
    {
        const Eigen::Index j = members[k];
        const auto ju = static_cast< std::size_t >( j );
        for ( Eigen::Index r = groups.start[ju]; r < groups.start[ju + 1]; ++r )
        {
            const Eigen::Index i = groups.rows[static_cast< std::size_t >( r )];
            if ( dg[i] != 0.0 )
            {
                entries.emplace_back( std::max( i, j ), std::min( i, j ), dg[i] / steps[k] );
            }
        }
    }
}

// A large objective's Hessian at z by differences of its gradient (its value there `gradient`) on its groups, over the
// sides `sides_of` gives.
[[nodiscard]] inline std::expected< void, Error > objective_by_differences(
    State& s, const HessianGroups& groups, const Eigen::VectorXd& z, const Eigen::VectorXd& gradient )
{
    std::vector< Triplet > entries;
    Eigen::VectorXd trial = z;
    std::vector< double > steps;
    std::vector< double > back;
    const bool central = s.options.differences.central;
    for ( const auto& members : groups.members )
    {
        group_steps( s, z, members, steps, back );
        auto ahead = objective_moved( s, trial, z, members, steps );
        auto behind = central || !ahead
                          ? objective_moved( s, trial, z, members, back )
                          : std::expected< ObjectiveValue, Error >{ std::unexpected{ error( "not tried" ) } };
        const Sides sides = sides_of( ahead, behind, central );
        if ( sides == Sides::None )
        {
            return std::unexpected{ error(
                std::format(
                    "the problem refused the objective either side of {} along a group of {} unknowns: {}",
                    s.inner.variables[static_cast< std::size_t >( members.front() )].name, members.size(),
                    behind.error().message ) ) };
        }
        steps_over( sides, steps, back );
        const Eigen::VectorXd& a = sides == Sides::Behind ? behind->gradient : ahead->gradient;
        const Eigen::VectorXd& b = sides == Sides::Both ? behind->gradient : gradient;
        if ( a.size() != z.size() || !a.allFinite() )
        {
            return std::unexpected{ error( "the objective's gradient is not of the unknowns' size, or not finite" ) };
        }
        read_objective( groups, members, steps, Eigen::VectorXd{ a - b }, entries );
    }
    s.objective_entries = std::move( entries );
    ++s.counts->objectives;
    return {};
}

// (D4) for a large objective's first Hessian by differences on (D3)'s diagonal form: whether it meets one more forward
// difference of the gradient along all of its unknowns at once, true where the problem refuses it. Each step's sign by
// a hash of its index and its size by its rank in its group (1 to 1.5 of the group's step): a step in proportion to
// the groups' own would meet a misread entry wherever two members of a group got the same sign (HS 40).
[[nodiscard]] inline bool objective_meets(
    State& s, const HessianGroups& groups, const Eigen::VectorXd& z, const Eigen::VectorXd& gradient )
{
    const Eigen::Index n = z.size();
    Eigen::VectorXd factor = Eigen::VectorXd::Ones( n );
    for ( const auto& members : groups.members )
    {
        for ( std::size_t k = 0; k < members.size(); ++k )
        {
            const double golden = static_cast< double >( k ) * 0.6180339887498949;
            factor[members[k]] = 1.0 + ( 0.5 * ( golden - std::floor( golden ) ) );
        }
    }
    Eigen::VectorXd h = Eigen::VectorXd::Zero( n );
    for ( const Eigen::Index j : s.objective_unknowns )
    {
        const Variable& v = s.inner.variables[static_cast< std::size_t >( j )];
        const auto hash = ( static_cast< std::uint64_t >( j ) + 1 ) * 0x9e3779b97f4a7c15ULL;
        double step = ( ( hash >> 40U ) & 1U ) != 0 ? factor[j] : -factor[j];
        step *= s.options.differences.relative_step * std::max( std::abs( z[j] ), v.scale );
        if ( z[j] + step > v.upper || z[j] + step < v.lower )
        {
            step = -step;
        }
        h[j] = ( z[j] + step ) - z[j];
    }
    auto f = s.inner.objective( z + h );
    if ( !f || f->gradient.size() != n || !f->gradient.allFinite() )
    {
        return true;
    }
    const Eigen::VectorXd d = f->gradient - gradient;
    Eigen::VectorXd product = Eigen::VectorXd::Zero( n );
    Eigen::VectorXd size = Eigen::VectorXd::Zero( n );
    for ( const Triplet& e : s.objective_entries )
    {
        product[e.row()] += e.value() * h[e.col()];
        size[e.row()] += std::abs( e.value() * h[e.col()] );
        if ( e.row() != e.col() )
        {
            product[e.col()] += e.value() * h[e.row()];
            size[e.col()] += std::abs( e.value() * h[e.row()] );
        }
    }
    const double largest = d.cwiseAbs().maxCoeff();
    constexpr double eps = std::numeric_limits< double >::epsilon();
    for ( Eigen::Index i = 0; i < n; ++i )
    {
        const double allowed = ( 1e-3 * std::max( std::abs( d[i] ), size[i] ) ) + ( 1e-6 * largest ) +
                               ( 64.0 * eps * ( std::abs( gradient[i] ) + std::abs( f->gradient[i] ) ) );
        if ( std::abs( d[i] - product[i] ) > allowed )
        {
            return false;
        }
    }
    return true;
}

// The start (QuasiNewtonStart::Differences): every element its function's Hessian by differences at z.
[[nodiscard]] inline std::expected< void, Error > start_by_differences(
    State& s, const Eigen::VectorXd& z, const std::pair< Eigen::VectorXd, RowMatrix >& base )
{
    const SparseMatrix pattern =
        s.pattern.size() > 0
            ? s.pattern
            : hessian_pattern( SparseMatrix( base.second ), entries_of( base.first ), ObjectiveCurvature::Diagonal );
    const HessianGroups groups = group_columns( pattern );
    std::vector< Read > reads;
    Eigen::VectorXd trial = z;
    for ( const auto& members : groups.members )
    {
        auto read = read_group( s, groups, members, z, trial, base, reads );
        if ( !read )
        {
            return std::unexpected{ read.error() };
        }
    }
    std::vector< std::vector< Eigen::Index > > more( s.elements.size() );
    for ( const Read& r : reads )
    {
        more[r.element].push_back( r.i );
        more[r.element].push_back( r.j );
    }
    for ( std::size_t e = 0; e < s.elements.size(); ++e )
    {
        std::ranges::sort( more[e] );
        const auto [first, last] = std::ranges::unique( more[e] );
        more[e].erase( first, last );
        grow( s.elements[e], more[e], s.options.largest );
    }
    for ( const Read& r : reads )
    {
        Element& e = s.elements[r.element];
        const Eigen::Index a = local( e, r.i );
        const Eigen::Index b = local( e, r.j );
        if ( e.diagonal )
        {
            if ( a == b )
            {
                e.b( a, 0 ) = r.value;
            }
            continue;
        }
        e.b( a, b ) = r.value;
        e.b( b, a ) = r.value;
    }
    ++s.counts->starts;
    return {};
}

// (Q2)'s lower triangle, the entries exactly zero left out.
[[nodiscard]] inline SparseMatrix assemble( const State& s, Eigen::Index n, double sigma, const Eigen::VectorXd& y )
{
    std::vector< Triplet > t;
    for ( std::size_t e = 0; e < s.elements.size(); ++e )
    {
        const double w = e == 0 ? sigma : y[static_cast< Eigen::Index >( e ) - 1];
        const Element& element = s.elements[e];
        if ( w == 0.0 || element.unknowns.empty() )
        {
            continue;
        }
        const auto size = static_cast< Eigen::Index >( element.unknowns.size() );
        for ( Eigen::Index a = 0; a < size; ++a )
        {
            const Eigen::Index ua = element.unknowns[static_cast< std::size_t >( a )];
            if ( element.diagonal )
            {
                t.emplace_back( ua, ua, w * element.b( a, 0 ) );
                continue;
            }
            for ( Eigen::Index c = 0; c <= a; ++c )
            {
                t.emplace_back( ua, element.unknowns[static_cast< std::size_t >( c )], w * element.b( a, c ) );
            }
        }
    }
    if ( sigma != 0.0 )
    {
        for ( const Triplet& e : s.objective_entries )
        {
            t.emplace_back( e.row(), e.col(), sigma * e.value() );
        }
    }
    SparseMatrix out( n, n );
    out.setFromTriplets( t.begin(), t.end() );
    out.prune( []( Eigen::Index, Eigen::Index, double v ) { return v != 0.0; } );
    out.makeCompressed();
    return out;
}

// The first point: every element grown by its function's entries there, and started by differences where asked.
[[nodiscard]] inline std::expected< void, Error > first_point(
    State& s, const Eigen::VectorXd& z, const std::pair< Eigen::VectorXd, RowMatrix >& at )
{
    grow_all( s, at.first, at.second );
    if ( s.options.start == QuasiNewtonStart::Differences )
    {
        return start_by_differences( s, z, at );
    }
    return {};
}

// A large objective's Hessian at z by its differences; at its first, (D4) and the full form's groups where it fails.
[[nodiscard]] inline std::expected< void, Error > objective_curvature(
    State& s, const HessianGroups& groups, const Eigen::VectorXd& z, const Eigen::VectorXd& gradient )
{
    auto curved = objective_by_differences( s, groups, z, gradient );
    if ( !curved || s.objective_checked )
    {
        return curved;
    }
    s.objective_checked = true;
    if ( objective_meets( s, groups, z, gradient ) )
    {
        return {};
    }
    HessianGroups wider = group_columns( hessian_pattern( s.objective_jacobian, s.objective_unknowns ) );
    s.counts->objective_groups = static_cast< int >( wider.count() );
    s.objective_groups = std::move( wider );
    return objective_by_differences( s, *s.objective_groups, z, gradient );
}

// (Q4)'s W = diag( 1 / scale ) B diag( 1 / scale ), its lower triangle as a sparse matrix (the entries exactly zero
// left out).
[[nodiscard]] inline SparseMatrix lower_of( const Eigen::MatrixXd& b, const Eigen::VectorXd& scale )
{
    std::vector< Triplet > t;
    for ( Eigen::Index c = 0; c < b.cols(); ++c )
    {
        for ( Eigen::Index r = c; r < b.rows(); ++r )
        {
            if ( b( r, c ) != 0.0 )
            {
                t.emplace_back( r, c, b( r, c ) / ( scale[r] * scale[c] ) );
            }
        }
    }
    SparseMatrix out( b.rows(), b.cols() );
    out.setFromTriplets( t.begin(), t.end() );
    out.makeCompressed();
    return out;
}

// W at z by (Q4): B updated where z is a new one, on the Lagrangian's gradient's change for the weights of this call,
// in the unknowns' scales.
[[nodiscard]] inline std::expected< SparseMatrix, Error > bfgs_hessian(
    State& s, const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y )
{
    Eigen::VectorXd scale( z.size() );
    for ( Eigen::Index j = 0; j < z.size(); ++j )
    {
        const double v = s.inner.variables[static_cast< std::size_t >( j )].scale;
        scale[j] = v > 0.0 && std::isfinite( v ) ? v : 1.0;
    }
    if ( s.last && same( s.last, z ) )
    {
        return lower_of( s.lagrangian, scale );
    }
    auto at = derivatives_at( s, z );
    if ( !at )
    {
        return std::unexpected{ at.error() };
    }
    if ( !s.last )
    {
        s.lagrangian = Eigen::MatrixXd::Zero( z.size(), z.size() );
    }
    else
    {
        const Eigen::VectorXd step = z - *s.last;
        Eigen::VectorXd change = sigma * ( at->first - s.last_gradient );
        if ( y.size() > 0 )
        {
            change += at->second.transpose() * y - s.last_jacobian.transpose() * y;
        }
        if ( update_bfgs(
                 s.lagrangian, Eigen::VectorXd{ step.cwiseQuotient( scale ) },
                 Eigen::VectorXd{ change.cwiseProduct( scale ) } ) )
        {
            ++s.counts->updates;
        }
        else
        {
            ++s.counts->skipped;
        }
    }
    s.last = z;
    s.last_gradient = std::move( at->first );
    s.last_jacobian = std::move( at->second );
    return lower_of( s.lagrangian, scale );
}

// The unknowns' scales the problem gives (1 where none).
[[nodiscard]] inline Eigen::VectorXd scales_of( const State& s, Eigen::Index n )
{
    Eigen::VectorXd scale( n );
    for ( Eigen::Index j = 0; j < n; ++j )
    {
        const double v = s.inner.variables[static_cast< std::size_t >( j )].scale;
        scale[j] = v > 0.0 && std::isfinite( v ) ? v : 1.0;
    }
    return scale;
}

// (Q5)'s compact form of the pairs ( s_i, r_i ) on gamma I: B = gamma I + u c u^T, u = [ gamma S, R ], c = -M^-1,
// M = [ gamma S^T S, L; L^T, -D ], L the strictly lower triangle of S^T R, D its diagonal (Byrd, Nocedal and Schnabel
// 1994; Nocedal and Wright (7.24)); none where M is singular to the rounding.
[[nodiscard]] inline std::expected< LowRank, Error > compact_form(
    const std::vector< Eigen::VectorXd >& steps, const std::vector< Eigen::VectorXd >& changes, double gamma )
{
    const auto k = static_cast< Eigen::Index >( steps.size() );
    if ( k == 0 )
    {
        return LowRank{};
    }
    const Eigen::Index n = steps.front().size();
    Eigen::MatrixXd big_s( n, k );
    Eigen::MatrixXd big_r( n, k );
    for ( Eigen::Index i = 0; i < k; ++i )
    {
        big_s.col( i ) = steps[static_cast< std::size_t >( i )];
        big_r.col( i ) = changes[static_cast< std::size_t >( i )];
    }
    const Eigen::MatrixXd sr = big_s.transpose() * big_r;
    Eigen::MatrixXd m = Eigen::MatrixXd::Zero( 2 * k, 2 * k );
    m.topLeftCorner( k, k ) = gamma * big_s.transpose() * big_s;
    Eigen::MatrixXd lower = sr.triangularView< Eigen::StrictlyLower >();
    m.topRightCorner( k, k ) = lower;
    m.bottomLeftCorner( k, k ) = lower.transpose();
    m.bottomRightCorner( k, k ).diagonal() = -sr.diagonal();
    const Eigen::FullPivLU< Eigen::MatrixXd > lu( m );
    if ( !lu.isInvertible() )
    {
        return std::unexpected{ error( "the compact form's middle matrix is singular" ) };
    }
    LowRank out;
    out.u.resize( n, 2 * k );
    out.u.leftCols( k ) = gamma * big_s;
    out.u.rightCols( k ) = big_r;
    out.c = -lu.inverse();
    out.c = 0.5 * ( out.c + out.c.transpose() ).eval();
    if ( !out.c.allFinite() )
    {
        return std::unexpected{ error( "the compact form's middle matrix is singular" ) };
    }
    return out;
}

// (Q5): the pair ( s, y ) of this step kept (the oldest dropped beyond `memory`), and B made anew from the pairs kept
// on gamma I, gamma = | y | / | s | of the newest pair whose curvature is positive (else the newest pair's), each
// pair's y damped (Q4) on the B of the pairs before it; a pair whose damped curvature is not positive dropped (M is
// nonsingular where every pair's is: Byrd, Nocedal and Schnabel, theorem 2.3; one that the rounding makes singular is
// dropped too). In the unknowns' scales; true where the step's pair was kept.
[[nodiscard]] inline bool limited_update( State& s, const Eigen::VectorXd& step, const Eigen::VectorXd& change )
{
    if ( !( step.squaredNorm() > 0.0 ) || !change.allFinite() || change.isZero( 0.0 ) )
    {
        return false;
    }
    s.pairs.emplace_back( step, change );
    while ( s.pairs.size() > std::max< std::size_t >( s.options.memory, 1 ) )
    {
        s.pairs.pop_front();
    }
    double gamma = 0.0;
    for ( auto it = s.pairs.rbegin(); it != s.pairs.rend() && !( gamma > 0.0 ); ++it )
    {
        gamma = it->first.dot( it->second ) > 0.0 ? it->second.norm() / it->first.norm() : 0.0;
    }
    if ( !( gamma > 0.0 ) || !std::isfinite( gamma ) )
    {
        gamma = change.norm() / step.norm();
    }
    std::vector< Eigen::VectorXd > steps;
    std::vector< Eigen::VectorXd > damped;
    LowRank b;
    bool kept = true;
    for ( std::size_t i = 0; i < s.pairs.size(); ++i )
    {
        const auto& [si, yi] = s.pairs[i];
        Eigen::VectorXd bs = gamma * si;
        if ( b.u.cols() > 0 )
        {
            bs += b.u * ( b.c * ( b.u.transpose() * si ) );
        }
        const double sbs = si.dot( bs );
        const double sy = si.dot( yi );
        const double theta = sy >= 0.2 * sbs ? 1.0 : 0.8 * sbs / ( sbs - sy );
        Eigen::VectorXd r = theta * yi + ( 1.0 - theta ) * bs;
        std::optional< LowRank > next;
        if ( si.dot( r ) > 0.0 && r.allFinite() )
        {
            steps.push_back( si );
            damped.push_back( std::move( r ) );
            if ( auto formed = compact_form( steps, damped, gamma ) )
            {
                next = std::move( *formed );
            }
            else
            {
                steps.pop_back();
                damped.pop_back();
            }
        }
        if ( next )
        {
            b = std::move( *next );
        }
        else if ( i + 1 == s.pairs.size() )
        {
            kept = false;
        }
    }
    s.gamma = gamma;
    s.low = std::move( b );
    if ( !kept )
    {
        s.pairs.pop_back();
    }
    return kept;
}

// W at z by (Q5): the pairs and the compact form updated where z is a new one; W's diagonal gamma / scale^2 as the
// sparse Hessian, its low-rank part diag( 1 / scale ) u c u^T diag( 1 / scale ) by `low_rank_at` (zero at the first
// point: the solver's regularisation makes the first step).
[[nodiscard]] inline std::expected< SparseMatrix, Error > limited_hessian(
    State& s, const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y )
{
    const Eigen::VectorXd scale = scales_of( s, z.size() );
    if ( !( s.last && same( s.last, z ) ) )
    {
        auto at = derivatives_at( s, z );
        if ( !at )
        {
            return std::unexpected{ at.error() };
        }
        if ( s.last )
        {
            Eigen::VectorXd change = sigma * ( at->first - s.last_gradient );
            if ( y.size() > 0 )
            {
                change += at->second.transpose() * y - s.last_jacobian.transpose() * y;
            }
            if ( limited_update(
                     s, Eigen::VectorXd{ ( z - *s.last ).cwiseQuotient( scale ) },
                     Eigen::VectorXd{ change.cwiseProduct( scale ) } ) )
            {
                ++s.counts->updates;
            }
            else
            {
                ++s.counts->skipped;
            }
        }
        s.last = z;
        s.last_gradient = std::move( at->first );
        s.last_jacobian = std::move( at->second );
    }
    SparseMatrix out( z.size(), z.size() );
    if ( s.gamma > 0.0 )
    {
        std::vector< Triplet > t;
        t.reserve( static_cast< std::size_t >( z.size() ) );
        for ( Eigen::Index j = 0; j < z.size(); ++j )
        {
            t.emplace_back( j, j, s.gamma / ( scale[j] * scale[j] ) );
        }
        out.setFromTriplets( t.begin(), t.end() );
    }
    out.makeCompressed();
    return out;
}

// W's low-rank part at z (after its `limited_hessian` there).
[[nodiscard]] inline std::expected< LowRank, Error > low_rank_at(
    State& s, const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y )
{
    if ( !( s.last && same( s.last, z ) ) )
    {
        if ( auto w = limited_hessian( s, z, sigma, y ); !w )
        {
            return std::unexpected{ w.error() };
        }
    }
    if ( s.low.u.cols() == 0 )
    {
        return LowRank{};
    }
    const Eigen::VectorXd scale = scales_of( s, z.size() );
    return LowRank{ .u = scale.cwiseInverse().asDiagonal() * s.low.u, .c = s.low.c };
}

// W at z: the elements started at the first point, updated where z is a new one (Q1, Q3), assembled (Q2).
[[nodiscard]] inline std::expected< SparseMatrix, Error > hessian(
    State& s, const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y )
{
    const Eigen::Index n = z.size();
    if ( y.size() != static_cast< Eigen::Index >( s.inner.equations() ) )
    {
        return std::unexpected{ error(
            std::format( "{} weights for {} constraints", y.size(), s.inner.equations() ) ) };
    }
    if ( s.options.update == QuasiNewtonUpdate::DampedBfgs )
    {
        return bfgs_hessian( s, z, sigma, y );
    }
    if ( s.options.update == QuasiNewtonUpdate::LimitedBfgs )
    {
        return limited_hessian( s, z, sigma, y );
    }
    if ( s.last && same( s.last, z ) )
    {
        return assemble( s, n, sigma, y );
    }
    auto at = derivatives_at( s, z );
    if ( !at )
    {
        return std::unexpected{ at.error() };
    }
    if ( s.last )
    {
        update_all( s, *s.last, z, at->first, at->second );
    }
    else if ( auto started = first_point( s, z, *at ); !started )
    {
        return std::unexpected{ started.error() };
    }
    if ( s.objective_groups )
    {
        auto curved = objective_curvature( s, *s.objective_groups, z, at->first );
        if ( !curved )
        {
            return std::unexpected{ curved.error() };
        }
    }
    s.last = z;
    s.last_gradient = std::move( at->first );
    s.last_jacobian = std::move( at->second );
    return assemble( s, n, sigma, y );
}

} // namespace detail::quasi_newton_impl

// The problem with its Hessian by the updates (Q1) to (Q3) in place of any it had: its objective and derivatives the
// problem's, their last values kept for the Hessian at the same point. `pattern` (the Lagrangian Hessian's, lower
// triangle or both) is the start's by differences where given; `counts`, where given, receives what the updates did.
[[nodiscard]] inline std::expected< SparseProblem, Error > with_hessian_by_updates(
    SparseProblem p, QuasiNewtonOptions options = {}, const SparseMatrix& pattern = {},
    std::shared_ptr< QuasiNewtonCounts > counts = {} )
{
    using namespace detail::quasi_newton_impl;
    const auto n = static_cast< Eigen::Index >( p.unknowns() );
    if ( pattern.size() > 0 && ( pattern.rows() != n || pattern.cols() != n ) )
    {
        return std::unexpected{ error(
            std::format( "a pattern of {} x {} for {} unknowns", pattern.rows(), pattern.cols(), n ) ) };
    }
    if ( !p.objective || !p.values || !p.derivatives )
    {
        return std::unexpected{ error( "the problem needs its objective, values and derivatives" ) };
    }
    if ( !( options.skip >= 0.0 ) || !( options.differences.relative_step > 0.0 ) ||
         !( options.differences.central_step > 0.0 ) )
    {
        return std::unexpected{ error( "the skipping threshold must be at least 0 and the steps positive" ) };
    }
    const bool bfgs =
        options.update == QuasiNewtonUpdate::DampedBfgs || options.update == QuasiNewtonUpdate::LimitedBfgs;
    if ( bfgs && options.start == QuasiNewtonStart::Differences )
    {
        return std::unexpected{ error( "the start by differences is the symmetric rank-one update's only" ) };
    }
    if ( options.update == QuasiNewtonUpdate::DampedBfgs && p.unknowns() > options.dense_limit )
    {
        return std::unexpected{ error(
            std::format(
                "the damped BFGS update is dense: at most {} unknowns, not {} (the rank-one update's or the "
                "differences' Hessian for larger problems)",
                options.dense_limit, p.unknowns() ) ) };
    }
    auto s = std::make_shared< State >(
        State{ .inner = p,
               .options = options,
               .pattern = pattern,
               .counts = counts ? std::move( counts ) : std::make_shared< QuasiNewtonCounts >(),
               .elements = std::vector< Element >( p.equations() + 1 ) } );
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
    { return detail::quasi_newton_impl::hessian( *s, z, sigma, y ); };
    if ( options.update == QuasiNewtonUpdate::LimitedBfgs )
    {
        p.low_rank = [s]( const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y )
        { return detail::quasi_newton_impl::low_rank_at( *s, z, sigma, y ); };
    }
    // (Q5)'s pairs keep the weights they were asked with: the least-squares multipliers (docs/algorithm.md section 7).
    if ( options.update == QuasiNewtonUpdate::LimitedBfgs )
    {
        p.weights = HessianWeights::LeastSquares;
    }
    return p;
}

} // namespace lunopt
