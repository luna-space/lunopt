// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// A CUTEst problem in a shared library of its own, loaded at run time (docs/benchmarks.md): run.py decodes the SIF file
// and links the generated Fortran with CUTEst's double library (LGPL-3.0), on the user's machine: neither the library
// nor CUTEst is ever in a package of LUNOPT's. The library's routines are CUTEst's Fortran ones, 1-based; this side is
// 0-based. Every evaluation is counted and timed, so that the time the solvers spend in the problem is taken out of
// theirs.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <dlfcn.h>

namespace bench
{

using Integer = int;

// CUTEst's infinite bound.
constexpr double cutest_infinity = 1e20;

// A sparse matrix's entries, 0-based.
struct Entries
{
    std::vector< Integer > row;
    std::vector< Integer > col;
    std::vector< double > value;
};

// The calls made to the problem and the seconds spent in them.
struct Calls
{
    int f{ 0 }; // f and its gradient (cofg)
    int c{ 0 }; // f and c (cfn)
    int j{ 0 }; // the Jacobian with f's gradient (csgr)
    int h{ 0 }; // the Hessian of the Lagrangian (cshj)
    double seconds{ 0.0 };
};

class Cutest
{
public:
    Cutest( const Cutest& ) = delete;
    Cutest& operator=( const Cutest& ) = delete;
    Cutest( Cutest&& ) = delete;
    Cutest& operator=( Cutest&& ) = delete;

    ~Cutest()
    {
        if ( terminate_ != nullptr )
        {
            Integer status = 0;
            terminate_( &status );
        }
        if ( close_ != nullptr )
        {
            Integer status = 0;
            close_( &unit, &status );
        }
        // The library stays loaded: gfortran's runtime registers handlers that outlive it.
    }

    // The problem in `dir`: libproblem.so and OUTSDIF.d, as run.py leaves them.
    [[nodiscard]] static std::expected< std::unique_ptr< Cutest >, std::string > open(
        const std::filesystem::path& dir )
    {
        std::unique_ptr< Cutest > p{ new Cutest };
        const std::string library = ( dir / "libproblem.so" ).string();
        p->handle_ = dlopen( library.c_str(), RTLD_NOW | RTLD_LOCAL );
        if ( p->handle_ == nullptr )
        {
            return std::unexpected{ std::format( "dlopen {}: {}", library, dlerror() ) };
        }
        std::string missing;
        const auto load = [&]( auto& f, const char* name )
        {
            f = reinterpret_cast< std::remove_reference_t< decltype( f ) > >( dlsym( p->handle_, name ) );
            if ( f == nullptr )
            {
                missing += std::format( " {}", name );
            }
        };
        load( p->dimen_, "cutest_cdimen_" );
        load( p->setup_, "cutest_cint_csetup_" );
        load( p->fn_, "cutest_cfn_" );
        load( p->ofg_, "cutest_cint_cofg_" );
        load( p->sgr_, "cutest_cint_csgr_" );
        load( p->dimsj_, "cutest_cdimsj_" );
        load( p->dimsh_, "cutest_cdimsh_" );
        load( p->shj_, "cutest_cshj_" );
        load( p->sjp_, "cutest_csjp_" );
        load( p->shp_, "cutest_cshp_" );
        load( p->sgrp_, "cutest_csgrp_" );
        load( p->probname_, "cutest_cint_probname_" );
        load( p->fopen_, "fortran_open_" );
        load( p->close_, "fortran_close_" );
        load( p->terminate_, "cutest_cterminate_" );
        if ( !missing.empty() )
        {
            p->terminate_ = nullptr;
            p->close_ = nullptr;
            return std::unexpected{ std::format( "{} lacks{}", library, missing ) };
        }
        const std::string outsdif = ( dir / "OUTSDIF.d" ).string();
        Integer status = 0;
        p->fopen_( &unit, outsdif.c_str(), &status );
        if ( status != 0 )
        {
            p->terminate_ = nullptr;
            p->close_ = nullptr;
            return std::unexpected{ std::format( "{}: Fortran open status {}", outsdif, status ) };
        }
        p->dimen_( &status, &unit, &p->n_, &p->m_ );
        if ( status != 0 )
        {
            p->terminate_ = nullptr;
            return std::unexpected{ std::format( "cdimen status {}", status ) };
        }
        const auto n = static_cast< std::size_t >( p->n_ );
        const auto m = static_cast< std::size_t >( p->m_ );
        p->x0_.resize( p->n_ );
        p->bl_.resize( p->n_ );
        p->bu_.resize( p->n_ );
        p->y0_.resize( p->m_ );
        p->cl_.resize( p->m_ );
        p->cu_.resize( p->m_ );
        // bool, not std::vector< bool >: the routines write C logicals.
        auto equation = std::make_unique< bool[] >( std::max< std::size_t >( m, 1 ) );
        auto linear = std::make_unique< bool[] >( std::max< std::size_t >( m, 1 ) );
        const Integer out = 6;
        const Integer buffer = 11;
        const Integer no_order = 0;
        p->setup_(
            &status, &unit, &out, &buffer, &p->n_, &p->m_, p->x0_.data(), p->bl_.data(), p->bu_.data(), p->y0_.data(),
            p->cl_.data(), p->cu_.data(), equation.get(), linear.get(), &no_order, &no_order, &no_order );
        if ( status != 0 )
        {
            return std::unexpected{ std::format( "csetup status {}", status ) };
        }
        p->equation_.assign( equation.get(), equation.get() + m );
        p->linear_.assign( linear.get(), linear.get() + m );
        std::array< char, 11 > name{};
        p->probname_( &status, name.data() );
        p->name_ = std::string( name.data(), 10 );
        p->name_.erase( p->name_.find_last_not_of( ' ' ) + 1 );
        p->dimsj_( &status, &p->lj_ );
        p->dimsh_( &status, &p->lh_ );
        (void)n;
        // CUTEst 2.7.1's cshj leaves out the objective's weight y0 where there are no general constraints (HS1 at y0 =
        // 0.5 and at y0 = 0: the objective's Hessian unweighted; HS71 weighs it): found by asking for y0 = 0.
        if ( p->m_ == 0 )
        {
            Entries h;
            if ( p->hessian( p->x0_.data(), 0.0, nullptr, h ) )
            {
                for ( const double v : h.value )
                {
                    p->unweighted_ = p->unweighted_ || v != 0.0;
                }
            }
            p->calls_ = {};
        }
        return p;
    }

    [[nodiscard]] Integer n() const noexcept { return n_; }
    [[nodiscard]] Integer m() const noexcept { return m_; }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    [[nodiscard]] const Eigen::VectorXd& start() const noexcept { return x0_; }
    // Another start in place of CUTEst's (another solver's answer: --start).
    void start_at( const Eigen::VectorXd& x ) { x0_ = x; }
    [[nodiscard]] const Eigen::VectorXd& lower() const noexcept { return bl_; }
    [[nodiscard]] const Eigen::VectorXd& upper() const noexcept { return bu_; }
    [[nodiscard]] const Eigen::VectorXd& constraint_lower() const noexcept { return cl_; }
    [[nodiscard]] const Eigen::VectorXd& constraint_upper() const noexcept { return cu_; }
    [[nodiscard]] bool equation( Integer i ) const { return equation_[static_cast< std::size_t >( i )]; }
    [[nodiscard]] const Calls& calls() const noexcept { return calls_; }
    // Whether cshj leaves out the objective's weight (no general constraints, CUTEst 2.7.1) and this class applies it.
    [[nodiscard]] bool unweighted() const noexcept { return unweighted_; }

    // f and c at x (c of size m). The last point's are kept: IPOPT asks for f and c one by one at the same point,
    // LUNOPT for both at once, and a point is counted once for either.
    [[nodiscard]] std::expected< double, std::string > values( const double* x, double* c )
    {
        const auto n = static_cast< std::size_t >( n_ );
        const auto m = static_cast< std::size_t >( m_ );
        if ( last_x_.size() == n && std::equal( x, x + n, last_x_.begin() ) )
        {
            std::copy( last_c_.begin(), last_c_.end(), c );
            return last_f_;
        }
        const Clock clock{ calls_ };
        ++calls_.c;
        Integer status = 0;
        double f = 0.0;
        double none = 0.0;
        fn_( &status, &n_, &m_, x, &f, m_ > 0 ? c : &none );
        if ( status != 0 )
        {
            last_x_.clear();
            return checked( status, "cfn", f );
        }
        last_x_.assign( x, x + n );
        last_c_.assign( c, c + m );
        last_f_ = f;
        return f;
    }

    // f and its gradient at x (g of size n).
    [[nodiscard]] std::expected< double, std::string > objective( const double* x, double* g )
    {
        const Clock clock{ calls_ };
        ++calls_.f;
        Integer status = 0;
        double f = 0.0;
        const bool gradient = true;
        ofg_( &status, &n_, x, &f, g, &gradient );
        return checked( status, "cofg", f );
    }

    // The constraints' Jacobian at x (f's gradient left out), 0-based.
    [[nodiscard]] std::expected< void, std::string > jacobian( const double* x, Entries& out )
    {
        const Clock clock{ calls_ };
        ++calls_.j;
        Integer status = 0;
        Integer nnz = 0;
        value_.resize( static_cast< std::size_t >( lj_ ) );
        var_.resize( static_cast< std::size_t >( lj_ ) );
        fun_.resize( static_cast< std::size_t >( lj_ ) );
        const bool lagrangian = false;
        double none = 0.0;
        sgr_(
            &status, &n_, &m_, x, m_ > 0 ? y0_.data() : &none, &lagrangian, &nnz, &lj_, value_.data(), var_.data(),
            fun_.data() );
        if ( status != 0 )
        {
            return std::unexpected{ std::format( "csgr status {}", status ) };
        }
        out.row.clear();
        out.col.clear();
        out.value.clear();
        for ( std::size_t k = 0; k < static_cast< std::size_t >( nnz ); ++k )
        {
            if ( fun_[k] > 0 )
            {
                out.row.push_back( fun_[k] - 1 );
                out.col.push_back( var_[k] - 1 );
                out.value.push_back( value_[k] );
            }
        }
        return {};
    }

    // The Hessian of sigma f + y^T c at x, its upper triangle, 0-based (sigma applied here where cshj leaves it out).
    [[nodiscard]] std::expected< void, std::string > hessian(
        const double* x, double sigma, const double* y, Entries& out )
    {
        const Clock clock{ calls_ };
        ++calls_.h;
        Integer status = 0;
        Integer nnz = 0;
        out.row.resize( static_cast< std::size_t >( lh_ ) );
        out.col.resize( static_cast< std::size_t >( lh_ ) );
        out.value.resize( static_cast< std::size_t >( lh_ ) );
        double none = 0.0;
        shj_(
            &status, &n_, &m_, x, &sigma, m_ > 0 ? y : &none, &nnz, &lh_, out.value.data(), out.row.data(),
            out.col.data() );
        if ( status != 0 )
        {
            return std::unexpected{ std::format( "cshj status {}", status ) };
        }
        const auto k = static_cast< std::size_t >( nnz );
        out.row.resize( k );
        out.col.resize( k );
        out.value.resize( k );
        for ( std::size_t i = 0; i < k; ++i )
        {
            --out.row[i];
            --out.col[i];
            if ( unweighted_ )
            {
                out.value[i] *= sigma;
            }
        }
        return {};
    }

    // The patterns, 0-based: the constraints' Jacobian, the Hessian's upper triangle.
    [[nodiscard]] Entries jacobian_pattern()
    {
        Entries out;
        Integer status = 0;
        Integer nnz = 0;
        out.row.resize( static_cast< std::size_t >( lj_ ) );
        out.col.resize( static_cast< std::size_t >( lj_ ) );
        sjp_( &status, &nnz, &lj_, out.col.data(), out.row.data() );
        out.row.resize( static_cast< std::size_t >( nnz ) );
        out.col.resize( static_cast< std::size_t >( nnz ) );
        for ( std::size_t i = 0; i < out.row.size(); ++i )
        {
            --out.row[i];
            --out.col[i];
        }
        return out;
    }

    // The first derivatives' pattern (csgrp), 0-based: row -1 the objective's gradient, i the constraint i's row.
    [[nodiscard]] Entries gradient_pattern()
    {
        Entries out;
        Integer status = 0;
        Integer nnz = 0;
        out.row.resize( static_cast< std::size_t >( lj_ ) );
        out.col.resize( static_cast< std::size_t >( lj_ ) );
        sgrp_( &status, &n_, &nnz, &lj_, out.col.data(), out.row.data() );
        out.row.resize( static_cast< std::size_t >( nnz ) );
        out.col.resize( static_cast< std::size_t >( nnz ) );
        for ( std::size_t i = 0; i < out.row.size(); ++i )
        {
            --out.row[i];
            --out.col[i];
        }
        return out;
    }

    [[nodiscard]] Entries hessian_pattern()
    {
        Entries out;
        Integer status = 0;
        Integer nnz = 0;
        out.row.resize( static_cast< std::size_t >( lh_ ) );
        out.col.resize( static_cast< std::size_t >( lh_ ) );
        shp_( &status, &n_, &nnz, &lh_, out.row.data(), out.col.data() );
        out.row.resize( static_cast< std::size_t >( nnz ) );
        out.col.resize( static_cast< std::size_t >( nnz ) );
        for ( std::size_t i = 0; i < out.row.size(); ++i )
        {
            --out.row[i];
            --out.col[i];
        }
        return out;
    }

private:
    Cutest() = default;

    // Times a call into the problem.
    struct Clock
    {
        explicit Clock( Calls& c )
            : calls{ c }
        {
        }
        Calls& calls;
        std::chrono::steady_clock::time_point begun{ std::chrono::steady_clock::now() };
        Clock( const Clock& ) = delete;
        Clock& operator=( const Clock& ) = delete;
        Clock( Clock&& ) = delete;
        Clock& operator=( Clock&& ) = delete;
        ~Clock()
        {
            calls.seconds += std::chrono::duration< double >( std::chrono::steady_clock::now() - begun ).count();
        }
    };

    [[nodiscard]] static std::expected< double, std::string > checked( Integer status, const char* what, double f )
    {
        if ( status != 0 )
        {
            return std::unexpected{ std::format( "{} status {}", what, status ) };
        }
        return f;
    }

    using Dimen = void ( * )( Integer*, const Integer*, Integer*, Integer* );
    using Setup = void ( * )(
        Integer*, const Integer*, const Integer*, const Integer*, Integer*, Integer*, double*, double*, double*,
        double*, double*, double*, bool*, bool*, const Integer*, const Integer*, const Integer* );
    using Fn = void ( * )( Integer*, const Integer*, const Integer*, const double*, double*, double* );
    using Ofg = void ( * )( Integer*, const Integer*, const double*, double*, double*, const bool* );
    using Sgr = void ( * )(
        Integer*, const Integer*, const Integer*, const double*, const double*, const bool*, Integer*, const Integer*,
        double*, Integer*, Integer* );
    using Dims = void ( * )( Integer*, Integer* );
    using Shj = void ( * )(
        Integer*, const Integer*, const Integer*, const double*, const double*, const double*, Integer*, const Integer*,
        double*, Integer*, Integer* );
    using Sjp = void ( * )( Integer*, Integer*, const Integer*, Integer*, Integer* );
    using Shp = void ( * )( Integer*, const Integer*, Integer*, const Integer*, Integer*, Integer* );
    using Sgrp = void ( * )( Integer*, const Integer*, Integer*, const Integer*, Integer*, Integer* );
    using Probname = void ( * )( Integer*, char* );
    using Open = void ( * )( const Integer*, const char*, Integer* );
    using Close = void ( * )( const Integer*, Integer* );
    using Terminate = void ( * )( Integer* );

    static constexpr Integer unit = 42;

    void* handle_{ nullptr };
    Dimen dimen_{ nullptr };
    Setup setup_{ nullptr };
    Fn fn_{ nullptr };
    Ofg ofg_{ nullptr };
    Sgr sgr_{ nullptr };
    Dims dimsj_{ nullptr };
    Dims dimsh_{ nullptr };
    Shj shj_{ nullptr };
    Sjp sjp_{ nullptr };
    Shp shp_{ nullptr };
    Sgrp sgrp_{ nullptr };
    Probname probname_{ nullptr };
    Open fopen_{ nullptr };
    Close close_{ nullptr };
    Terminate terminate_{ nullptr };

    Integer n_{ 0 };
    Integer m_{ 0 };
    bool unweighted_{ false };
    Integer lj_{ 0 };
    Integer lh_{ 0 };
    std::string name_;
    Eigen::VectorXd x0_;
    Eigen::VectorXd bl_;
    Eigen::VectorXd bu_;
    Eigen::VectorXd y0_;
    Eigen::VectorXd cl_;
    Eigen::VectorXd cu_;
    std::vector< bool > equation_;
    std::vector< bool > linear_;
    std::vector< double > last_x_;
    std::vector< double > last_c_;
    double last_f_{ 0.0 };
    std::vector< double > value_;
    std::vector< Integer > var_;
    std::vector< Integer > fun_;
    Calls calls_;
};

} // namespace bench
