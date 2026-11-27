// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// What holds an optimisation back (docs/algorithm.md (28)): at a sparse problem's point and multipliers (an
// SqpResult's), the constraints furthest from their tolerance; the constraints' prices, | lambda | times the tolerance
// (the objective's change were the constraint's target moved by its tolerance: d f* / d target = -lambda), the highest
// first, the prohibitive ones; the unknowns held at a bound, with the bound's multiplier; the unknowns where the
// stationarity (17) fails most; the constraints the Jacobian's rank finds dependent (a rank-revealing QR of its
// transpose, the rows equilibrated); the unknowns nothing depends on. Every item by the problem's names, and each
// family of them (the name without its indices: phase.simpson for phase[1].simpson[3][2]) in brief. The multipliers the
// result's, or the least-squares ones (min | grad f + J^T lambda |) where those are not finite (a solve that stopped).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <format>
#include <iterator>
#include <numeric>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/OrderingMethods>
#include <Eigen/SparseCore>
#include <Eigen/SparseLU>
#include <Eigen/SparseQR>

#include "lunopt/error.hpp"
#include "lunopt/sparse.hpp"
#include "lunopt/sqp.hpp"

namespace lunopt
{

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
// A constraint in the diagnosis: its violation (( g - target ) / tolerance, signed: 1 or less in size is met), its
// multiplier (d f* / d target = -lambda) and its price ( | lambda | tolerance ).
struct SqpConstraintReport
{
    std::string name{};
    double violation{ 0.0 };
    double multiplier{ 0.0 };
    double price{ 0.0 };
};

// An unknown in the diagnosis: its value, its stationarity residual ( grad f + J^T lambda )_j in its scale, relative to
// the scaled gradient's size (a bound's multiplier where it is held at one), and the bound it is held at ("lower",
// "upper"; empty: none).
struct SqpUnknownReport
{
    std::string name{};
    double value{ 0.0 };
    double residual{ 0.0 };
    std::string bound{};
};

// A family of constraints (their names without indices): how many, the worst violation and the highest price, and
// which.
struct SqpConstraintFamily
{
    std::string family{};
    std::size_t count{ 0 };
    double violation{ 0.0 };
    std::string worst{};
    double price{ 0.0 };
    std::string priciest{};
};

// A family of unknowns: how many, how many at a bound, the largest stationarity residual and which.
struct SqpUnknownFamily
{
    std::string family{};
    std::size_t count{ 0 };
    std::size_t at_bounds{ 0 };
    double residual{ 0.0 };
    std::string unsettled{};
};

struct SqpDiagnosis
{
    std::vector< SqpConstraintFamily > constraint_families{};
    std::vector< SqpUnknownFamily > unknown_families{};
    bool least_squares{ false }; // the multipliers the least-squares ones (the result's were not finite)
    std::vector< SqpConstraintReport > violated{}; // beyond their tolerance, the worst first
    std::vector< SqpConstraintReport > priced{};   // the highest prices first
    std::vector< SqpUnknownReport > at_bounds{};   // held at a bound
    std::vector< SqpUnknownReport > unsettled{};   // free unknowns, the largest residuals first
    std::size_t constraints{ 0 };
    std::size_t rank{ 0 };                  // the constraints' Jacobian's
    std::vector< std::string > dependent{}; // constraints the rank leaves over
    std::vector< std::string > unused{};    // unknowns neither the objective nor a constraint depends on
};
// NOLINTEND(readability-redundant-member-init)

namespace detail::sqp_diagnosis_impl
{

[[nodiscard]] inline Error error( std::string message )
{
    return Error{ "lunopt.sqp_diagnosis", std::move( message ) };
}

// A name's family: the name without its indices ("phase[1].simpson[3][2]" is "phase.simpson").
[[nodiscard]] inline std::string family_of( const std::string& name )
{
    std::string out;
    int depth = 0;
    for ( const char c : name )
    {
        if ( c == '[' )
        {
            ++depth;
        }
        else if ( c == ']' )
        {
            --depth;
        }
        else if ( depth == 0 )
        {
            out += c;
        }
    }
    return out;
}

// The least-squares multipliers: ( J J^T ) lambda = -J grad f.
[[nodiscard]] inline std::expected< Eigen::VectorXd, Error > least_squares(
    const SparseMatrix& j, const Eigen::VectorXd& grad )
{
    SparseMatrix normal = j * j.transpose();
    normal.makeCompressed();
    Eigen::SparseLU< SparseMatrix, Eigen::COLAMDOrdering< int > > lu;
    lu.compute( normal );
    if ( lu.info() != Eigen::Success )
    {
        return std::unexpected{ error( "the least-squares multipliers: J J^T is singular" ) };
    }
    return Eigen::VectorXd{ lu.solve( Eigen::VectorXd{ -( j * grad ) } ) };
}

// The indices of v's `count` largest values, largest first, among those where `keep`.
template< class Keep >
[[nodiscard]] std::vector< Eigen::Index > largest( const Eigen::VectorXd& v, std::size_t count, const Keep& keep )
{
    std::vector< Eigen::Index > order;
    for ( Eigen::Index i = 0; i < v.size(); ++i )
    {
        if ( keep( i ) )
        {
            order.push_back( i );
        }
    }
    const auto n = std::min( count, order.size() );
    std::partial_sort(
        order.begin(), order.begin() + static_cast< std::ptrdiff_t >( n ), order.end(),
        [&]( Eigen::Index a, Eigen::Index b ) { return v[a] > v[b]; } );
    order.resize( n );
    return order;
}

// A family's entry in a diagnosis's list, added where it is not there yet.
template< class Family >
[[nodiscard]] Family& family_entry( std::vector< Family >& families, const std::string& name )
{
    const std::string family = family_of( name );
    auto f = std::ranges::find( families, family, &Family::family );
    if ( f == families.end() )
    {
        families.push_back( Family{ .family = family } );
        return families.back();
    }
    return *f;
}

// The constraints' part of (28): the violations and the prices, the violated and the priced, by family.
inline void constraints_part(
    const SparseProblem& p, const Eigen::VectorXd& g, const Eigen::VectorXd& lambda, std::size_t count,
    SqpDiagnosis& out )
{
    const auto m = static_cast< Eigen::Index >( p.equations() );
    Eigen::VectorXd violation( m );
    Eigen::VectorXd price( m );
    for ( Eigen::Index i = 0; i < m; ++i )
    {
        const auto& c = p.constraints[static_cast< std::size_t >( i )];
        violation[i] = ( g[i] - c.target ) / c.tolerance;
        price[i] = std::fabs( lambda[i] ) * c.tolerance;
    }
    const auto report = [&]( Eigen::Index i )
    {
        return SqpConstraintReport{ .name = p.constraints[static_cast< std::size_t >( i )].name,
                                    .violation = violation[i],
                                    .multiplier = -lambda[i],
                                    .price = price[i] };
    };
    const Eigen::VectorXd size = violation.cwiseAbs();
    for ( const Eigen::Index i : largest( size, count, [&]( Eigen::Index k ) { return size[k] > 1.0; } ) )
    {
        out.violated.push_back( report( i ) );
    }
    for ( const Eigen::Index i : largest( price, count, [&]( Eigen::Index k ) { return price[k] > 0.0; } ) )
    {
        out.priced.push_back( report( i ) );
    }
    for ( Eigen::Index i = 0; i < m; ++i )
    {
        const auto& name = p.constraints[static_cast< std::size_t >( i )].name;
        SqpConstraintFamily& f = family_entry( out.constraint_families, name );
        ++f.count;
        if ( size[i] > std::fabs( f.violation ) || f.worst.empty() )
        {
            f.violation = violation[i];
            f.worst = name;
        }
        if ( price[i] > f.price || f.priciest.empty() )
        {
            f.price = price[i];
            f.priciest = name;
        }
    }
}

// The bound an unknown is held at ("lower", "upper"; empty: none), within 1e-9 of its size or scale.
[[nodiscard]] inline std::string held_at( const Variable& v, double z )
{
    const double reach = 1e-9 * std::max( std::fabs( z ), v.scale );
    if ( std::isfinite( v.lower ) && z <= v.lower + reach )
    {
        return "lower";
    }
    if ( std::isfinite( v.upper ) && z >= v.upper - reach )
    {
        return "upper";
    }
    return {};
}

// The unknowns' part of (28): the stationarity's residual, each unknown in its scale, relative to the scaled
// gradient's size (17); the bounds held; the unsettled, by family.
inline void unknowns_part(
    const SparseProblem& p, const Eigen::VectorXd& z, const Eigen::VectorXd& gradient, const SparseMatrix& jacobian,
    const Eigen::VectorXd& lambda, std::size_t count, SqpDiagnosis& out )
{
    const auto n = static_cast< Eigen::Index >( p.unknowns() );
    Eigen::VectorXd scale( n );
    std::vector< std::string > bound( static_cast< std::size_t >( n ) );
    for ( Eigen::Index j = 0; j < n; ++j )
    {
        const auto& v = p.variables[static_cast< std::size_t >( j )];
        scale[j] = v.scale;
        bound[static_cast< std::size_t >( j )] = held_at( v, z[j] );
    }
    const Eigen::VectorXd residual = ( gradient + jacobian.transpose() * lambda ).cwiseProduct( scale ) /
                                     std::max( gradient.cwiseProduct( scale ).cwiseAbs().maxCoeff(), 1e-12 );
    const auto unknown = [&]( Eigen::Index j )
    {
        return SqpUnknownReport{ .name = p.variables[static_cast< std::size_t >( j )].name,
                                 .value = z[j],
                                 .residual = residual[j],
                                 .bound = bound[static_cast< std::size_t >( j )] };
    };
    const Eigen::VectorXd unsettled = residual.cwiseAbs();
    for ( Eigen::Index j = 0; j < n; ++j )
    {
        const auto& name = p.variables[static_cast< std::size_t >( j )].name;
        const bool held = !bound[static_cast< std::size_t >( j )].empty();
        if ( held )
        {
            out.at_bounds.push_back( unknown( j ) );
        }
        SqpUnknownFamily& f = family_entry( out.unknown_families, name );
        ++f.count;
        f.at_bounds += held ? 1 : 0;
        if ( !held && ( unsettled[j] > std::fabs( f.residual ) || f.unsettled.empty() ) )
        {
            f.residual = residual[j];
            f.unsettled = name;
        }
    }
    for ( const Eigen::Index j : largest(
              unsettled, count, [&]( Eigen::Index k ) { return bound[static_cast< std::size_t >( k )].empty(); } ) )
    {
        out.unsettled.push_back( unknown( j ) );
    }
}

// The Jacobian's part of (28): the unknowns nothing depends on; the rank of J (its rows equilibrated by their largest
// entries) by a rank-revealing QR of its transpose, the constraints beyond the rank in the pivots' order the dependent.
[[nodiscard]] inline std::expected< void, Error > rank_part(
    const SparseProblem& p, const SparseMatrix& jacobian, const Eigen::VectorXd& gradient, SqpDiagnosis& out )
{
    const auto n = static_cast< Eigen::Index >( p.unknowns() );
    const auto m = static_cast< Eigen::Index >( p.equations() );
    Eigen::VectorXd row = Eigen::VectorXd::Zero( m );
    Eigen::VectorXd column = Eigen::VectorXd::Zero( n );
    for ( Eigen::Index k = 0; k < jacobian.outerSize(); ++k )
    {
        for ( SparseMatrix::InnerIterator it( jacobian, k ); it; ++it )
        {
            row[it.row()] = std::max( row[it.row()], std::fabs( it.value() ) );
            column[it.col()] = std::max( column[it.col()], std::fabs( it.value() ) );
        }
    }
    for ( Eigen::Index j = 0; j < n; ++j )
    {
        if ( column[j] == 0.0 && gradient[j] == 0.0 )
        {
            out.unused.push_back( p.variables[static_cast< std::size_t >( j )].name );
        }
    }
    const Eigen::VectorXd inverse = row.unaryExpr( []( double v ) { return v > 0.0 ? 1.0 / v : 0.0; } );
    SparseMatrix transposed = ( inverse.asDiagonal() * jacobian ).transpose();
    transposed.makeCompressed();
    Eigen::SparseQR< SparseMatrix, Eigen::COLAMDOrdering< int > > qr;
    qr.setPivotThreshold( 1e-10 );
    qr.compute( transposed );
    if ( qr.info() != Eigen::Success )
    {
        return std::unexpected{ error( "the Jacobian's QR failed" ) };
    }
    out.rank = static_cast< std::size_t >( qr.rank() );
    const auto& pivots = qr.colsPermutation().indices();
    for ( Eigen::Index k = qr.rank(); k < m; ++k )
    {
        out.dependent.push_back( p.constraints[static_cast< std::size_t >( pivots[k] )].name );
    }
    return {};
}

} // namespace detail::sqp_diagnosis_impl

// (28): the diagnosis of the problem at the result's point and multipliers, each list at most `count` long (the
// dependent constraints and the unused unknowns: all).
[[nodiscard]] inline std::expected< SqpDiagnosis, Error > diagnose(
    const SparseProblem& p, const SqpResult& r, std::size_t count = 10 )
{
    namespace impl = detail::sqp_diagnosis_impl;
    const auto n = static_cast< Eigen::Index >( p.unknowns() );
    const auto m = static_cast< Eigen::Index >( p.equations() );
    if ( r.z.size() != n )
    {
        return std::unexpected{ impl::error( "a result of this problem" ) };
    }
    auto at = p.derivatives( r.z );
    if ( !at )
    {
        return std::unexpected{ at.error() };
    }
    auto objective = p.objective( r.z );
    if ( !objective )
    {
        return std::unexpected{ objective.error() };
    }
    Eigen::VectorXd lambda = r.multipliers;
    SqpDiagnosis out{ .constraints = static_cast< std::size_t >( m ) };
    if ( lambda.size() != m || !lambda.allFinite() )
    {
        auto fitted = impl::least_squares( at->jacobian, objective->gradient );
        lambda = fitted ? *fitted : Eigen::VectorXd::Zero( m );
        out.least_squares = true;
    }
    impl::constraints_part( p, at->g, lambda, count, out );
    impl::unknowns_part( p, r.z, objective->gradient, at->jacobian, lambda, count, out );
    if ( auto ranked = impl::rank_part( p, at->jacobian, objective->gradient, out ); !ranked )
    {
        return std::unexpected{ ranked.error() };
    }
    return out;
}

// The diagnosis as text, for a solver's log.
[[nodiscard]] inline std::string describe( const SqpDiagnosis& d )
{
    std::string out;
    out += "constraints by family (violation in tolerances; price | lambda | x tolerance):\n";
    for ( const auto& f : d.constraint_families )
    {
        out += std::format(
            "  {:20} {:6}  worst {:+10.2e} ({})  price {:10.2e} ({})\n", f.family, f.count, f.violation, f.worst,
            f.price, f.priciest );
    }
    out += "unknowns by family (the largest stationarity residual, relative):\n";
    for ( const auto& f : d.unknown_families )
    {
        out += std::format(
            "  {:20} {:6}  at a bound {:4}  residual {:+10.2e} ({})\n", f.family, f.count, f.at_bounds, f.residual,
            f.unsettled );
    }
    if ( d.least_squares )
    {
        out += "(the multipliers the least-squares ones: the solver's were not finite)\n";
    }
    out += std::format(
        "the constraints' Jacobian: rank {} of {} constraints{}\n", d.rank, d.constraints,
        d.dependent.empty() ? "" : std::format( " ({} dependent)", d.dependent.size() ) );
    for ( const auto& name : d.dependent )
    {
        out += std::format( "  dependent: {}\n", name );
    }
    out += d.violated.empty() ? "every constraint within its tolerance\n" : "violated (in tolerances):\n";
    for ( const auto& c : d.violated )
    {
        out += std::format( "  {:24} {:+11.3e}\n", c.name, c.violation );
    }
    out += "the highest prices (| lambda | x tolerance; d f / d target = -lambda):\n";
    for ( const auto& c : d.priced )
    {
        out += std::format( "  {:24} {:11.3e}   d f / d target {:+11.3e}\n", c.name, c.price, c.multiplier );
    }
    if ( !d.at_bounds.empty() )
    {
        out += "at a bound (the residual: the bound's multiplier):\n";
    }
    for ( const auto& u : d.at_bounds )
    {
        out += std::format( "  {:24} {:+13.6e}  {:5}  {:+10.2e}\n", u.name, u.value, u.bound, u.residual );
    }
    out += "the largest stationarity residuals (relative):\n";
    for ( const auto& u : d.unsettled )
    {
        out += std::format( "  {:24} {:+13.6e}  {:+10.2e}\n", u.name, u.value, u.residual );
    }
    if ( !d.unused.empty() )
    {
        out += std::format( "unknowns nothing depends on: {}\n", d.unused.size() );
    }
    return out;
}

} // namespace lunopt
