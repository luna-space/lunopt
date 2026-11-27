// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// A CUTEst problem as LUNOPT's sparse problem (docs/benchmarks.md): CUTEst's cl <= c( x ) <= cu, bl <= x <= bu. An
// equation (cl = cu) is a constraint with that target; an inequality is c( x ) - s = 0 with a slack s bounded by
// [ cl, cu ]; x's bounds stay bounds, and an unknown fixed by its bounds (bl = bu) is left out at its value (LUNOPT
// refuses one). The unknowns z = ( x without the fixed ones, the slacks ). The multipliers' sign is CUTEst's and
// LUNOPT's alike: grad f + J^T y - nu = 0, the Lagrangian f + y^T c.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "lunopt/differences.hpp"
#include "lunopt/sparse.hpp"

#include "cutest.hpp"

namespace bench
{

class LunoptForm
{
public:
    explicit LunoptForm( Cutest& problem, double tolerance )
        : p_{ &problem }
    {
        const Integer n = problem.n();
        const Integer m = problem.m();
        column_.assign( static_cast< std::size_t >( n ), -1 );
        slack_.assign( static_cast< std::size_t >( m ), -1 );
        x_ = problem.start();
        for ( Integer j = 0; j < n; ++j )
        {
            const double lo = problem.lower()[j];
            const double hi = problem.upper()[j];
            if ( lo == hi )
            {
                x_[j] = lo;
                ++fixed_;
                continue;
            }
            column_[static_cast< std::size_t >( j )] = static_cast< Integer >( free_.size() );
            free_.push_back( j );
        }
        const auto nx = static_cast< Integer >( free_.size() );
        Integer next = nx;
        for ( Integer i = 0; i < m; ++i )
        {
            const double lo = problem.constraint_lower()[i];
            const double hi = problem.constraint_upper()[i];
            if ( !( problem.equation( i ) || lo == hi ) )
            {
                slack_[static_cast< std::size_t >( i )] = next++;
                slacks_.push_back( i );
            }
        }
        const auto bound = []( double b ) { return std::fabs( b ) >= cutest_infinity ? std::copysign( inf, b ) : b; };
        for ( const Integer j : free_ )
        {
            problem_.variables.push_back(
                lunopt::Variable{ .name = std::format( "x{}", j ),
                                  .lower = bound( problem.lower()[j] ),
                                  .upper = bound( problem.upper()[j] ) } );
        }
        for ( const Integer i : slacks_ )
        {
            problem_.variables.push_back(
                lunopt::Variable{ .name = std::format( "s{}", i ),
                                  .lower = bound( problem.constraint_lower()[i] ),
                                  .upper = bound( problem.constraint_upper()[i] ) } );
        }
        for ( Integer i = 0; i < m; ++i )
        {
            const bool slack = slack_[static_cast< std::size_t >( i )] >= 0;
            problem_.constraints.push_back(
                lunopt::Constraint{ .name = std::format( "c{}", i ),
                                    .target = slack ? 0.0 : problem.constraint_lower()[i],
                                    .tolerance = tolerance } );
        }
        c_.resize( m );
        g_.resize( n );
        problem_.objective =
            [this]( const Eigen::VectorXd& z ) -> std::expected< lunopt::ObjectiveValue, lunopt::Error >
        {
            const Eigen::VectorXd& x = full( z );
            auto f = p_->objective( x.data(), g_.data() );
            if ( !f )
            {
                return std::unexpected{ lunopt::Error{ "cutest", f.error() } };
            }
            Eigen::VectorXd gradient = Eigen::VectorXd::Zero( z.size() );
            for ( std::size_t k = 0; k < free_.size(); ++k )
            {
                gradient[static_cast< Eigen::Index >( k )] = g_[free_[k]];
            }
            return lunopt::ObjectiveValue{ .f = *f, .gradient = std::move( gradient ) };
        };
        problem_.values = [this]( const Eigen::VectorXd& z ) -> std::expected< Eigen::VectorXd, lunopt::Error >
        { return constraints( z ); };
        problem_.derivatives =
            [this]( const Eigen::VectorXd& z ) -> std::expected< lunopt::SparseEvaluation, lunopt::Error >
        {
            auto g = constraints( z );
            if ( !g )
            {
                return std::unexpected{ g.error() };
            }
            const Eigen::VectorXd& x = full( z );
            if ( auto j = p_->jacobian( x.data(), entries_ ); !j )
            {
                return std::unexpected{ lunopt::Error{ "cutest", j.error() } };
            }
            std::vector< Eigen::Triplet< double > > t;
            t.reserve( entries_.value.size() + slacks_.size() );
            for ( std::size_t k = 0; k < entries_.value.size(); ++k )
            {
                const Integer col = column_[static_cast< std::size_t >( entries_.col[k] )];
                if ( col >= 0 )
                {
                    t.emplace_back( entries_.row[k], col, entries_.value[k] );
                }
            }
            for ( const Integer i : slacks_ )
            {
                t.emplace_back( i, slack_[static_cast< std::size_t >( i )], -1.0 );
            }
            lunopt::SparseMatrix jacobian( static_cast< Eigen::Index >( slack_.size() ), z.size() );
            jacobian.setFromTriplets( t.begin(), t.end() );
            return lunopt::SparseEvaluation{ .g = std::move( *g ), .jacobian = std::move( jacobian ) };
        };
        problem_.hessian = [this](
                               const Eigen::VectorXd& z, double sigma,
                               const Eigen::VectorXd& y ) -> std::expected< lunopt::SparseMatrix, lunopt::Error >
        {
            const Eigen::VectorXd& x = full( z );
            if ( auto h = p_->hessian( x.data(), sigma, y.data(), entries_ ); !h )
            {
                return std::unexpected{ lunopt::Error{ "cutest", h.error() } };
            }
            std::vector< Eigen::Triplet< double > > t;
            t.reserve( entries_.value.size() );
            for ( std::size_t k = 0; k < entries_.value.size(); ++k )
            {
                const Integer r = column_[static_cast< std::size_t >( entries_.row[k] )];
                const Integer c = column_[static_cast< std::size_t >( entries_.col[k] )];
                if ( r >= 0 && c >= 0 )
                {
                    t.emplace_back( std::max( r, c ), std::min( r, c ), entries_.value[k] );
                }
            }
            lunopt::SparseMatrix w( z.size(), z.size() );
            w.setFromTriplets( t.begin(), t.end() );
            return w;
        };
    }

    // The problem's functions hold this object: it stays where it is made.
    LunoptForm( const LunoptForm& ) = delete;
    LunoptForm& operator=( const LunoptForm& ) = delete;
    LunoptForm( LunoptForm&& ) = delete;
    LunoptForm& operator=( LunoptForm&& ) = delete;
    ~LunoptForm() = default;

    [[nodiscard]] const lunopt::SparseProblem& problem() const noexcept { return problem_; }
    [[nodiscard]] int fixed() const noexcept { return fixed_; }
    [[nodiscard]] int slacks() const noexcept { return static_cast< int >( slacks_.size() ); }

    // The start: x's free part, the slacks at c( x0 ) within their bounds.
    [[nodiscard]] std::expected< Eigen::VectorXd, std::string > start()
    {
        Eigen::VectorXd z( static_cast< Eigen::Index >( problem_.variables.size() ) );
        for ( std::size_t k = 0; k < free_.size(); ++k )
        {
            z[static_cast< Eigen::Index >( k )] = x_[free_[k]];
        }
        if ( !slacks_.empty() )
        {
            if ( auto f = p_->values( x_.data(), c_.data() ); !f )
            {
                return std::unexpected{ f.error() };
            }
            for ( const Integer i : slacks_ )
            {
                const auto& v =
                    problem_.variables[static_cast< std::size_t >( slack_[static_cast< std::size_t >( i )] )];
                z[slack_[static_cast< std::size_t >( i )]] = std::clamp( c_[i], v.lower, v.upper );
            }
        }
        return z;
    }

    // The Lagrangian's Hessian's pattern in z, its lower triangle (ones): CUTEst's own, or (`derived`) LUNOPT's (D3)
    // from the structure of the first derivatives alone (csgrp: the objective's gradient and the Jacobian, the slacks'
    // columns left out: linear), as a problem without second derivatives knows it, with the objective's curvature in
    // the form given.
    [[nodiscard]] lunopt::SparseMatrix hessian_pattern(
        bool derived, lunopt::ObjectiveCurvature curvature = lunopt::ObjectiveCurvature::Full )
    {
        const auto n = static_cast< Eigen::Index >( problem_.variables.size() );
        std::vector< Eigen::Triplet< double > > t;
        if ( !derived )
        {
            const Entries h = p_->hessian_pattern();
            for ( std::size_t k = 0; k < h.row.size(); ++k )
            {
                const Integer r = column_[static_cast< std::size_t >( h.row[k] )];
                const Integer c = column_[static_cast< std::size_t >( h.col[k] )];
                if ( r >= 0 && c >= 0 )
                {
                    t.emplace_back( std::max( r, c ), std::min( r, c ), 1.0 );
                }
            }
            lunopt::SparseMatrix out( n, n );
            out.setFromTriplets( t.begin(), t.end(), []( double a, double /*b*/ ) { return a; } );
            return out;
        }
        const Entries g = p_->gradient_pattern();
        std::vector< Eigen::Index > objective;
        for ( std::size_t k = 0; k < g.row.size(); ++k )
        {
            const Integer c = column_[static_cast< std::size_t >( g.col[k] )];
            if ( c < 0 )
            {
                continue;
            }
            if ( g.row[k] < 0 )
            {
                objective.push_back( c );
            }
            else
            {
                t.emplace_back( g.row[k], c, 1.0 );
            }
        }
        lunopt::SparseMatrix jacobian( static_cast< Eigen::Index >( slack_.size() ), n );
        jacobian.setFromTriplets( t.begin(), t.end(), []( double a, double /*b*/ ) { return a; } );
        std::ranges::sort( objective );
        const auto [first, last] = std::ranges::unique( objective );
        objective.erase( first, last );
        return lunopt::hessian_pattern( jacobian, objective, curvature );
    }

    // CUTEst's x for LUNOPT's z.
    [[nodiscard]] const Eigen::VectorXd& full( const Eigen::VectorXd& z )
    {
        for ( std::size_t k = 0; k < free_.size(); ++k )
        {
            x_[free_[k]] = z[static_cast< Eigen::Index >( k )];
        }
        return x_;
    }

private:
    static constexpr double inf = std::numeric_limits< double >::infinity();

    [[nodiscard]] std::expected< Eigen::VectorXd, lunopt::Error > constraints( const Eigen::VectorXd& z )
    {
        const Eigen::VectorXd& x = full( z );
        if ( auto f = p_->values( x.data(), c_.data() ); !f )
        {
            return std::unexpected{ lunopt::Error{ "cutest", f.error() } };
        }
        Eigen::VectorXd g = c_;
        for ( const Integer i : slacks_ )
        {
            g[i] -= z[slack_[static_cast< std::size_t >( i )]];
        }
        return g;
    }

    Cutest* p_;
    lunopt::SparseProblem problem_;
    std::vector< Integer > free_;   // CUTEst's index of each free unknown
    std::vector< Integer > column_; // z's column of each CUTEst unknown, -1 where fixed
    std::vector< Integer > slacks_; // the inequalities
    std::vector< Integer > slack_;  // z's column of each constraint's slack, -1 for an equation
    int fixed_{ 0 };
    Eigen::VectorXd x_;
    Eigen::VectorXd c_;
    Eigen::VectorXd g_;
    Entries entries_;
};

} // namespace bench
