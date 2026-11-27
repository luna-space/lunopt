// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// IPOPT 3.13 or later (EPL-2.0, the user's own installation) on a CUTEst problem as CUTEst states it: cl <= c( x ) <=
// cu, bl <= x <= bu, the exact Hessian of the Lagrangian by cshj. IPOPT's options are its defaults but for the limits,
// the tolerance and one: its answer is the point it converged at (honor_original_bounds no), which may be outside the
// bounds by its relaxation of them (1e-8 of their size), not that point moved onto them afterwards, which breaks the
// constraints (HS109: an equation by 7.8e-4, where IPOPT reports 8.6e-12). Loaded at run time after the problem, so
// that the problem's gfortran runtime (the system's, newer) is the one both use.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <IpStdCInterface.h>
#include <dlfcn.h>

#include "cutest.hpp"

namespace bench
{

struct IpoptOutcome
{
    int status{ 0 };
    std::string stop;
    int iterations{ 0 };
    Eigen::VectorXd x;
    Eigen::VectorXd y;
    double f{ 0.0 };
    double dual_infeasibility{ 0.0 }; // IPOPT's last, scaled
};

[[nodiscard]] inline std::string ipopt_status_name( int status )
{
    switch ( status )
    {
    case Solve_Succeeded:
        return "Solve_Succeeded";
    case Solved_To_Acceptable_Level:
        return "Solved_To_Acceptable_Level";
    case Infeasible_Problem_Detected:
        return "Infeasible_Problem_Detected";
    case Search_Direction_Becomes_Too_Small:
        return "Search_Direction_Becomes_Too_Small";
    case Diverging_Iterates:
        return "Diverging_Iterates";
    case User_Requested_Stop:
        return "User_Requested_Stop";
    case Feasible_Point_Found:
        return "Feasible_Point_Found";
    case Maximum_Iterations_Exceeded:
        return "Maximum_Iterations_Exceeded";
    case Restoration_Failed:
        return "Restoration_Failed";
    case Error_In_Step_Computation:
        return "Error_In_Step_Computation";
    case Maximum_CpuTime_Exceeded:
        return "Maximum_CpuTime_Exceeded";
    case Not_Enough_Degrees_Of_Freedom:
        return "Not_Enough_Degrees_Of_Freedom";
    case Invalid_Problem_Definition:
        return "Invalid_Problem_Definition";
    case Invalid_Option:
        return "Invalid_Option";
    case Invalid_Number_Detected:
        return "Invalid_Number_Detected";
    default:
        return std::format( "status {}", status );
    }
}

namespace detail::ipopt_run
{

// The positions of a pattern's entries, by ( row, column ).
class Positions
{
public:
    Positions() = default;
    explicit Positions( const Entries& pattern )
    {
        for ( std::size_t k = 0; k < pattern.row.size(); ++k )
        {
            at_.emplace( key( pattern.row[k], pattern.col[k] ), static_cast< Index >( k ) );
        }
    }

    [[nodiscard]] Index find( Integer row, Integer col ) const
    {
        const auto it = at_.find( key( row, col ) );
        return it == at_.end() ? -1 : it->second;
    }

private:
    [[nodiscard]] static std::uint64_t key( Integer row, Integer col )
    {
        return ( static_cast< std::uint64_t >( static_cast< std::uint32_t >( row ) ) << 32U ) |
               static_cast< std::uint32_t >( col );
    }

    std::unordered_map< std::uint64_t, Index > at_;
};

struct Context
{
    Cutest* p{ nullptr };
    Entries jacobian{};
    Entries hessian{}; // upper triangle as CUTEst gives it; IPOPT is handed the lower ( col, row )
    Positions jacobian_at{};
    Positions hessian_at{};
    Entries scratch{};
    Eigen::VectorXd c{};
    Eigen::VectorXd g{};
    std::string failure{};
    std::atomic< int >* iterations{ nullptr };
    double dual_infeasibility{ 0.0 };
};

inline Bool eval_f( Index /*n*/, Number* x, Bool /*fresh*/, Number* f, UserDataPtr data )
{
    auto& c = *static_cast< Context* >( data );
    auto r = c.p->values( x, c.c.data() );
    if ( !r )
    {
        c.failure = r.error();
        return FALSE;
    }
    *f = *r;
    return TRUE;
}

inline Bool eval_g( Index /*n*/, Number* x, Bool /*fresh*/, Index m, Number* g, UserDataPtr data )
{
    auto& c = *static_cast< Context* >( data );
    auto r = c.p->values( x, c.c.data() );
    if ( !r )
    {
        c.failure = r.error();
        return FALSE;
    }
    for ( Index i = 0; i < m; ++i )
    {
        g[i] = c.c[i];
    }
    return TRUE;
}

inline Bool eval_grad_f( Index n, Number* x, Bool /*fresh*/, Number* grad, UserDataPtr data )
{
    auto& c = *static_cast< Context* >( data );
    auto r = c.p->objective( x, c.g.data() );
    if ( !r )
    {
        c.failure = r.error();
        return FALSE;
    }
    for ( Index j = 0; j < n; ++j )
    {
        grad[j] = c.g[j];
    }
    return TRUE;
}

inline Bool eval_jac_g(
    Index /*n*/, Number* x, Bool /*fresh*/, Index /*m*/, Index nele, Index* rows, Index* cols, Number* values,
    UserDataPtr data )
{
    auto& c = *static_cast< Context* >( data );
    if ( values == nullptr )
    {
        for ( Index k = 0; k < nele; ++k )
        {
            rows[k] = c.jacobian.row[static_cast< std::size_t >( k )];
            cols[k] = c.jacobian.col[static_cast< std::size_t >( k )];
        }
        return TRUE;
    }
    if ( auto r = c.p->jacobian( x, c.scratch ); !r )
    {
        c.failure = r.error();
        return FALSE;
    }
    std::fill( values, values + nele, 0.0 );
    for ( std::size_t k = 0; k < c.scratch.value.size(); ++k )
    {
        const Index at = c.jacobian_at.find( c.scratch.row[k], c.scratch.col[k] );
        if ( at < 0 )
        {
            c.failure = "a Jacobian entry outside csjp's pattern";
            return FALSE;
        }
        values[at] += c.scratch.value[k];
    }
    return TRUE;
}

inline Bool eval_h(
    Index /*n*/, Number* x, Bool /*fresh*/, Number sigma, Index /*m*/, Number* lambda, Bool /*fresh_lambda*/,
    Index nele, Index* rows, Index* cols, Number* values, UserDataPtr data )
{
    auto& c = *static_cast< Context* >( data );
    if ( values == nullptr )
    {
        for ( Index k = 0; k < nele; ++k )
        {
            // CUTEst's upper triangle ( r <= c ) as IPOPT's lower one.
            rows[k] = c.hessian.col[static_cast< std::size_t >( k )];
            cols[k] = c.hessian.row[static_cast< std::size_t >( k )];
        }
        return TRUE;
    }
    if ( auto r = c.p->hessian( x, sigma, lambda, c.scratch ); !r )
    {
        c.failure = r.error();
        return FALSE;
    }
    std::fill( values, values + nele, 0.0 );
    for ( std::size_t k = 0; k < c.scratch.value.size(); ++k )
    {
        const Integer r = std::min( c.scratch.row[k], c.scratch.col[k] );
        const Integer q = std::max( c.scratch.row[k], c.scratch.col[k] );
        const Index at = c.hessian_at.find( r, q );
        if ( at < 0 )
        {
            c.failure = "a Hessian entry outside cshp's pattern";
            return FALSE;
        }
        values[at] += c.scratch.value[k];
    }
    return TRUE;
}

inline Bool intermediate(
    Index /*mode*/, Index iteration, Number /*f*/, Number /*primal*/, Number dual, Number /*mu*/, Number /*d*/,
    Number /*regularisation*/, Number /*alpha_dual*/, Number /*alpha_primal*/, Index /*trials*/, UserDataPtr data )
{
    auto& c = *static_cast< Context* >( data );
    c.iterations->store( iteration );
    c.dual_infeasibility = dual;
    return TRUE;
}

} // namespace detail::ipopt_run

// IPOPT's C interface, loaded from `library`.
class Ipopt
{
public:
    [[nodiscard]] static std::expected< Ipopt, std::string > load( const std::string& library )
    {
        Ipopt out;
        void* h = dlopen( library.c_str(), RTLD_NOW | RTLD_LOCAL );
        if ( h == nullptr )
        {
            return std::unexpected{ std::format( "dlopen {}: {}", library, dlerror() ) };
        }
        std::string missing;
        const auto load = [&]( auto& f, const char* name )
        {
            f = reinterpret_cast< std::remove_reference_t< decltype( f ) > >( dlsym( h, name ) );
            if ( f == nullptr )
            {
                missing += std::format( " {}", name );
            }
        };
        load( out.create, "CreateIpoptProblem" );
        load( out.free, "FreeIpoptProblem" );
        load( out.str, "AddIpoptStrOption" );
        load( out.num, "AddIpoptNumOption" );
        load( out.integer, "AddIpoptIntOption" );
        load( out.callback, "SetIntermediateCallback" );
        load( out.solve, "IpoptSolve" );
        if ( !missing.empty() )
        {
            return std::unexpected{ std::format( "{} lacks{}", library, missing ) };
        }
        return out;
    }

    decltype( &CreateIpoptProblem ) create{ nullptr };
    decltype( &FreeIpoptProblem ) free{ nullptr };
    decltype( &AddIpoptStrOption ) str{ nullptr };
    decltype( &AddIpoptNumOption ) num{ nullptr };
    decltype( &AddIpoptIntOption ) integer{ nullptr };
    decltype( &SetIntermediateCallback ) callback{ nullptr };
    decltype( &IpoptSolve ) solve{ nullptr };
};

struct IpoptSettings
{
    int max_iterations{ 3000 };
    double tolerance{ 1e-8 };
    double max_seconds{ 300.0 };
};

[[nodiscard]] inline std::expected< IpoptOutcome, std::string > run_ipopt(
    const Ipopt& api, Cutest& p, const IpoptSettings& settings, std::atomic< int >& iterations )
{
    namespace impl = detail::ipopt_run;
    impl::Context c{ .p = &p, .iterations = &iterations };
    c.jacobian = p.jacobian_pattern();
    c.hessian = p.hessian_pattern();
    c.jacobian_at = impl::Positions{ c.jacobian };
    c.hessian_at = impl::Positions{ c.hessian };
    c.c.resize( p.m() );
    c.g.resize( p.n() );
    Eigen::VectorXd bl = p.lower();
    Eigen::VectorXd bu = p.upper();
    Eigen::VectorXd cl = p.constraint_lower();
    Eigen::VectorXd cu = p.constraint_upper();
    IpoptProblem problem = api.create(
        p.n(), bl.data(), bu.data(), p.m(), p.m() > 0 ? cl.data() : nullptr, p.m() > 0 ? cu.data() : nullptr,
        static_cast< Index >( c.jacobian.row.size() ), static_cast< Index >( c.hessian.row.size() ), 0, &impl::eval_f,
        &impl::eval_g, &impl::eval_grad_f, &impl::eval_jac_g, &impl::eval_h );
    if ( problem == nullptr )
    {
        return std::unexpected{ "IPOPT refused the problem" };
    }
    // The C interface takes non-const strings.
    std::string key = "sb";
    std::string value = "yes";
    api.str( problem, key.data(), value.data() );
    key = "print_level";
    api.integer( problem, key.data(), 0 );
    key = "max_iter";
    api.integer( problem, key.data(), settings.max_iterations );
    key = "tol";
    api.num( problem, key.data(), settings.tolerance );
    key = "honor_original_bounds";
    value = "no";
    api.str( problem, key.data(), value.data() );
    key = "max_cpu_time";
    api.num( problem, key.data(), settings.max_seconds );
    api.callback( problem, &impl::intermediate );
    IpoptOutcome out;
    out.x = p.start();
    out.y = Eigen::VectorXd::Zero( p.m() );
    Eigen::VectorXd g( std::max( p.m(), 1 ) );
    Eigen::VectorXd zl( p.n() );
    Eigen::VectorXd zu( p.n() );
    Number f = 0.0;
    out.status =
        api.solve( problem, out.x.data(), g.data(), &f, p.m() > 0 ? out.y.data() : nullptr, zl.data(), zu.data(), &c );
    api.free( problem );
    out.f = f;
    out.stop = ipopt_status_name( out.status );
    if ( !c.failure.empty() )
    {
        out.stop += ": " + c.failure;
    }
    out.iterations = iterations.load();
    out.dual_infeasibility = c.dual_infeasibility;
    return out;
}

} // namespace bench
