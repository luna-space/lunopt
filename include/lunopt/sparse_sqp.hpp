// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The sparse SQP (docs/algorithm.md sections 1 to 4, with the Lagrangian's Hessian (5) and the KKT system (7)): the
// dense SQP's iterations (section 5: the problem (1), the QP (6), the convergence (17)) for problems of thousands of
// unknowns whose Jacobian and Hessian are sparse (a collocation's), with the changes of WORHP's published design
// (Büskens and Wassel 2013; rebuilt from the publication, never from its code):
//
// - the Lagrangian's Hessian W (5) exact, from the problem, in place of the damped BFGS matrix (21);
// - the QP (6) by the KKT system (7)
//
//     [ W + Sigma + delta_w I   J^T ] [ p      ]   [ -grad f ]
//     [ J                       0   ] [ lambda ] = [ -c      ]
//
//   by a sparse LDL^T (Eigen's SimplicialLDLT, approximate minimum degree ordering, no pivoting; the ordering once a
//   system) of the matrix with J's rows equilibrated (by their largest entries, which drift from the 1 of (3) at the
//   start) and the static regularisations delta_s = 1e-8 on the first block and -delta_s on the second, which
//   make it quasi-definite where W is positive definite and keep a factor without pivoting stable (Gill, Saunders and
//   Shinnerl 1996); iterative refinement against the matrix above takes them out. delta_w is 0 where the factor's
//   inertia is ( n, m, 0 ) (W positive definite on J's null space), else raised by IPOPT's rule (8) (from 1e-4, or a
//   third of the last, by 100 then 8 times) until it is. The bounds: the step of the equality-constrained QP where it
//   is within them (they are inactive), else the QP with the bounds the last answer held (9), else a primal-dual
//   interior point (10) on the same system with Sigma = nu_l / s_l + nu_u / s_u (Mehrotra's predictor and corrector);
// - the globalisation: a filter line search ((12), (13), after Wächter and Biegler, the violation held below twice the
//   least the iterations reached; the dense SQP's l1 merit (22) until LUNOPT 0.4.0) with up to four second-order
//   corrections ((14), by the same factor, with the right-hand side ( 0, -c( z_k ) )), then from a nearly feasible
//   point a projection by fresh Jacobians (15), but at most two halvings; where a quarter of the step is still refused,
//   the step is computed again with W + delta I, delta ten times larger: a trust region by regularisation (11)
//   (Levenberg and Marquardt's), which turns and shortens an exact Newton step that is long along a direction of small
//   curvature (on a transfer's duration, a step thousands of days long) where halving it alone barely moves. delta
//   starts at the objective gradient's size (the first steps about a scale long, as the dense SQP's B_0 = beta I in
//   (21)); a full step lowers it ten times (0 below 1e-3 of its start), a refused one raises it ten times. (Rules by
//   the ratio of the l1 merit's fall to the QP model's, and raising it after a halved step, were tried and took more
//   iterations: near feasibility the merit's fall is below its rounding, and the ratio says nothing.) Where the trust
//   region reaches its limit at a point that does not meet the constraints, the feasibility restoration (16). Values
//   alone at trial points, the Jacobian and W once a point is accepted;
// - the constraints scaled for the algorithm by their gradients (3), as IPOPT and WORHP scale them: c_i = r_i ( g_i -
//   target_i ) with r_i the reciprocal of the largest entry of row i of dg / dz^ at the start (the dense SQP's c = ( g
//   - target ) / tolerance weighs a defect of a collocation 1e-8 off as 100, and the l1 penalty then refuses every step
//   whose second-order change of the defects is larger than the targets' gain); the tolerances say when a constraint is
//   met;
// - convergence (17) with the QP's multipliers lambda and the bounds' the point implies: every constraint within its
//   tolerance, the stationarity || grad f + J^T lambda - nu ||_inf relative to || grad f ||_inf, and the
//   complementarity, each bound's multiplier times its unknown's distance from it; where the iterations end without
//   it, the feasibility fallback (19), (20).
//
// Multipliers as (4): grad f + J^T lambda - nu = 0, nu the bounds' (>= 0 at a lower bound, <= 0 at an upper).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/OrderingMethods>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

#include "lunopt/error.hpp"
#include "lunopt/sparse.hpp"
#include "lunopt/sparse_ldlt.hpp"
#include "lunopt/sqp.hpp"

// A benchmark's hook: a build that defines LUNOPT_BENCH_SOLVER (never a product build) and has lunopt_bench_solver.hpp
// on its include path has minimise_sparse give its problem to that header's lunopt_bench::solve first (LUNOPT solves
// it where that declines), so that an application's own problems can be measured with another solver.
#ifdef LUNOPT_BENCH_SOLVER
#include "lunopt_bench_solver.hpp"
#endif

namespace lunopt
{

namespace detail::sparse_sqp_impl
{

[[nodiscard]] inline Error error( std::string message )
{
    return Error{ "lunopt.sparse_sqp", std::move( message ) };
}

using Scales = sqp_impl::Scales;
using Triplet = Eigen::Triplet< double >;

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
// The scales with the constraints' factors r (above).
struct Scaling
{
    Scales s;
    Eigen::VectorXd row{};
};

// One point: the scaled unknowns with the problem's values there, and the derivatives once accepted.
struct Point
{
    Eigen::VectorXd z;    // scaled
    double f{ 0.0 };      // scaled
    Eigen::VectorXd grad; // scaled; empty until accepted where the problem gives the objective's value alone
    Eigen::VectorXd c;    // r ( g - target )
    Eigen::VectorXd g;    // unscaled
    SparseMatrix j{};     // dc / dz^, once accepted
};
// NOLINTEND(readability-redundant-member-init)

[[nodiscard]] inline std::expected< Point, Error > values_at(
    const SparseProblem& p, const Scaling& scaling, Eigen::VectorXd z, int& evaluations )
{
    const Scales& s = scaling.s;
    ++evaluations;
    const Eigen::VectorXd x = z.cwiseProduct( s.variable );
    auto g = p.values( x );
    if ( !g )
    {
        return std::unexpected{ g.error() };
    }
    // The objective's value alone where the problem gives it (its gradient then once the point is accepted, by
    // add_jacobian): a trial point refused costs no gradient.
    ObjectiveValue f;
    if ( p.objective_value )
    {
        auto value = p.objective_value( x );
        if ( !value )
        {
            return std::unexpected{ value.error() };
        }
        f.f = *value;
    }
    else
    {
        auto value = p.objective( x );
        if ( !value )
        {
            return std::unexpected{ value.error() };
        }
        f = std::move( *value );
        if ( f.gradient.size() != z.size() )
        {
            return std::unexpected{ error(
                std::format( "a gradient of {} for {} unknowns", f.gradient.size(), z.size() ) ) };
        }
    }
    if ( g->size() != s.target.size() )
    {
        return std::unexpected{ error(
            std::format( "{} constraint values for {} constraints", g->size(), s.target.size() ) ) };
    }
    // A value that is not finite refuses the point, as the dense SQP's does: at the start the solve's error, at a trial
    // point a shorter step (the Python bindings' tests: a NaN objective at the start "converged" in no iteration).
    if ( !g->allFinite() || !std::isfinite( f.f ) || !f.gradient.allFinite() )
    {
        return std::unexpected{ error( "the problem gave a value that is not finite" ) };
    }
    Point out{ .z = std::move( z ),
               .f = f.f / s.objective,
               .grad = {},
               .c = ( *g - s.target ).cwiseProduct( scaling.row ),
               .g = std::move( *g ) };
    if ( f.gradient.size() > 0 )
    {
        out.grad = f.gradient.cwiseProduct( s.variable ) / s.objective;
    }
    return out;
}

// The objective's gradient at a point whose values came without it (the problem's objective_value).
[[nodiscard]] inline std::expected< void, Error > add_gradient(
    const SparseProblem& p, const Scaling& scaling, Point& at )
{
    if ( at.grad.size() == at.z.size() )
    {
        return {};
    }
    const Scales& s = scaling.s;
    auto f = p.objective( at.z.cwiseProduct( s.variable ) );
    if ( !f )
    {
        return std::unexpected{ f.error() };
    }
    if ( f->gradient.size() != at.z.size() || !f->gradient.allFinite() )
    {
        return std::unexpected{ error(
            std::format(
                "the objective's gradient of {} for {} unknowns, or not finite", f->gradient.size(), at.z.size() ) ) };
    }
    at.grad = f->gradient.cwiseProduct( s.variable ) / s.objective;
    return {};
}

// The scaled Jacobian diag( r ) J diag( scale ) alone (a projection's, which needs no objective).
[[nodiscard]] inline std::expected< void, Error > add_constraint_jacobian(
    const SparseProblem& p, const Scaling& scaling, Point& at )
{
    const Scales& s = scaling.s;
    auto e = p.derivatives( at.z.cwiseProduct( s.variable ) );
    if ( !e )
    {
        return std::unexpected{ e.error() };
    }
    if ( e->jacobian.rows() != s.target.size() || e->jacobian.cols() != at.z.size() )
    {
        return std::unexpected{ error(
            std::format(
                "a Jacobian of {} x {} for {} constraints and {} unknowns", e->jacobian.rows(), e->jacobian.cols(),
                s.target.size(), at.z.size() ) ) };
    }
    if ( !Eigen::Map< const Eigen::VectorXd >( e->jacobian.valuePtr(), e->jacobian.nonZeros() ).allFinite() )
    {
        return std::unexpected{ error( "the problem gave a Jacobian that is not finite" ) };
    }
    at.j = scaling.row.asDiagonal() * e->jacobian * s.variable.asDiagonal();
    at.j.makeCompressed();
    return {};
}

// An accepted point's derivatives: the objective's gradient where it has none yet, and the scaled Jacobian.
[[nodiscard]] inline std::expected< void, Error > add_jacobian(
    const SparseProblem& p, const Scaling& scaling, Point& at )
{
    if ( auto gradient = add_gradient( p, scaling, at ); !gradient )
    {
        return gradient;
    }
    return add_constraint_jacobian( p, scaling, at );
}

// (5) in the scaled unknowns for the scaled multipliers lambda: diag( scale ) W diag( scale ), W for sigma = 1 /
// objective scale and y = r lambda; the lower triangle.
// The scaled Lagrangian's Hessian: its sparse lower triangle, and its low-rank part where the problem has one.
// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct Curvature
{
    SparseMatrix lower{};
    LowRank low{};
};
// NOLINTEND(readability-redundant-member-init)

[[nodiscard]] inline std::expected< Curvature, Error > hessian_at(
    const SparseProblem& p, const Scaling& scaling, const Point& at, const Eigen::VectorXd& lambda )
{
    const Scales& s = scaling.s;
    const Eigen::VectorXd x = at.z.cwiseProduct( s.variable );
    const Eigen::VectorXd weights = lambda.cwiseProduct( scaling.row );
    auto w = p.hessian( x, 1.0 / s.objective, weights );
    if ( !w )
    {
        return std::unexpected{ w.error() };
    }
    if ( w->rows() != at.z.size() || w->cols() != at.z.size() )
    {
        return std::unexpected{ error(
            std::format( "a Hessian of {} x {} for {} unknowns", w->rows(), w->cols(), at.z.size() ) ) };
    }
    const SparseMatrix lower = w->triangularView< Eigen::Lower >();
    Curvature out{ .lower = s.variable.asDiagonal() * lower * s.variable.asDiagonal() };
    out.lower.makeCompressed();
    if ( p.low_rank )
    {
        auto low = p.low_rank( x, 1.0 / s.objective, weights );
        if ( !low )
        {
            return std::unexpected{ low.error() };
        }
        if ( low->u.cols() > 0 && ( low->u.rows() != at.z.size() || low->c.rows() != low->u.cols() ||
                                    low->c.cols() != low->u.cols() || !low->u.allFinite() || !low->c.allFinite() ) )
        {
            return std::unexpected{ error(
                std::format(
                    "a low-rank part u of {} x {} and c of {} x {} for {} unknowns, or not finite", low->u.rows(),
                    low->u.cols(), low->c.rows(), low->c.cols(), at.z.size() ) ) };
        }
        if ( low->u.cols() > 0 )
        {
            out.low = LowRank{ .u = s.variable.asDiagonal() * low->u, .c = low->c };
        }
    }
    return out;
}

// The factors r_i: the reciprocals of the largest entries of the rows of dg / dz^ = diag( 1 / row ) J^ (1 where a
// row is empty).
[[nodiscard]] inline Eigen::VectorXd row_factors( const SparseMatrix& j, const Eigen::VectorXd& row )
{
    Eigen::VectorXd largest = Eigen::VectorXd::Zero( j.rows() );
    for ( Eigen::Index k = 0; k < j.outerSize(); ++k )
    {
        for ( SparseMatrix::InnerIterator it( j, k ); it; ++it )
        {
            largest[it.row()] = std::max( largest[it.row()], std::abs( it.value() / row[it.row()] ) );
        }
    }
    return ( largest.array() > 0.0 ).select( largest.cwiseInverse(), 1.0 );
}

// The problem's scales, the constraints' factors their tolerances' reciprocals until the start's Jacobian is known.
template< class Problem >
[[nodiscard]] std::expected< Scaling, Error > scaling_of( const Problem& p )
{
    auto scales = sqp_impl::scales_of( p );
    if ( !scales )
    {
        return std::unexpected{ scales.error() };
    }
    if ( ( scales->lower.array() >= scales->upper.array() ).any() )
    {
        return std::unexpected{ error( "an unknown fixed by its bounds: leave it out of the problem" ) };
    }
    Scaling out{ .s = std::move( *scales ) };
    out.row = out.s.tolerance.cwiseInverse();
    return out;
}

// The constraints' factors (3) from the start's Jacobian, fixed for the solve; the start's c and J rescaled.
inline void rescale( Scaling& scaling, Point& at )
{
    const Eigen::VectorXd row = row_factors( at.j, scaling.row );
    // Evaluated first: Eigen's product of an expression's diagonal and a sparse matrix evaluates the expression again
    // for every column, a cost of rows x columns (seconds at 10^5 of each).
    const Eigen::VectorXd factor = row.cwiseQuotient( scaling.row );
    at.j = factor.asDiagonal() * at.j;
    at.c = ( at.g - scaling.s.target ).cwiseProduct( row );
    scaling.row = row;
}

// Every constraint within its tolerance.
[[nodiscard]] inline bool met( const Point& at, const Scales& s )
{
    return ( ( at.g - s.target ).cwiseAbs().array() <= s.tolerance.array() ).all();
}

// The KKT systems' factors of a solve (SqpOptions::kkt_factor Supernodal, or Auto for a system of at least `large`
// rows): LUNOPT's supernodal LDL^T on the solve's threads (made at the first such system), the analyses of the last
// few patterns kept (a solve's systems share one or two patterns: (7)'s and the projection's). A Kkt made while a
// solve's factors are current on its thread takes them where they are for its size, else Eigen's SimplicialLDLT.
class KktFactors
{
public:
    static constexpr Eigen::Index large = 20'000;

    KktFactors( int threads, KktFactor kind )
        : threads_{ threads > 0 ? threads : std::max( 1, static_cast< int >( std::thread::hardware_concurrency() ) ) }
        , kind_{ kind }
    {
    }

    // Whether a system of `rows` rows takes the supernodal factor.
    [[nodiscard]] bool supernodal_for( Eigen::Index rows ) const noexcept
    {
        return kind_ == KktFactor::Supernodal || ( kind_ == KktFactor::Auto && rows >= large );
    }

    // The threads' helpers, made at the first need (none on one thread).
    [[nodiscard]] SparseLdlt::Workers* workers()
    {
        if ( !workers_ && threads_ > 1 )
        {
            workers_ = std::make_shared< SparseLdlt::Workers >( threads_ - 1 );
        }
        return workers_.get();
    }

    // A factor for the matrix, the matrix padded to the pattern analysed (explicit zeros): an analysis kept whose
    // pattern holds the matrix's, else a new one of the union of the matrix's pattern and the last analysis's of its
    // size (a problem that leaves out the entries that are zero at a point moves the pattern a little at every
    // iteration).
    [[nodiscard]] SparseLdlt factor_for( LowerMatrix& k )
    {
        for ( auto it = analyses_.begin(); it != analyses_.end(); ++it )
        {
            if ( auto padded = ( *it )->padded( k ) )
            {
                k = std::move( *padded );
                std::rotate( analyses_.begin(), it, it + 1 );
                (void)workers();
                return SparseLdlt{ analyses_.front(), workers_ };
            }
        }
        const auto same = std::ranges::find_if( analyses_, [&]( const auto& a ) { return a->size() == k.rows(); } );
        auto analysis = std::make_shared< const SparseLdlt::Analysis >(
            same != analyses_.end() ? ( *same )->joined( k ) : k, threads_ );
        // The analysed pattern holds k's (the union with it); k's own where it should not.
        if ( auto padded = analysis->padded( k ) )
        {
            k = std::move( *padded );
        }
        else
        {
            analysis = std::make_shared< const SparseLdlt::Analysis >( k, threads_ );
        }
        analyses_.insert( analyses_.begin(), std::move( analysis ) );
        if ( analyses_.size() > 4 )
        {
            analyses_.pop_back();
        }
        (void)workers();
        return SparseLdlt{ analyses_.front(), workers_ };
    }

    [[nodiscard]] int threads() const noexcept { return threads_; }

private:
    int threads_;
    KktFactor kind_;
    std::shared_ptr< SparseLdlt::Workers > workers_;
    std::vector< std::shared_ptr< const SparseLdlt::Analysis > > analyses_;
};

// The factors of the solve under way on this thread (none: Eigen's SimplicialLDLT): minimise_sparse's, through every
// KKT system its iterations, restoration and fallback make.
[[nodiscard]] inline KktFactors*& current_factors() noexcept
{
    thread_local KktFactors* factors = nullptr;
    return factors;
}

// The solve's factors current on this thread while it lasts (an inner solve, the restoration's, keeps its outer's).
class FactorsScope
{
public:
    explicit FactorsScope( const SqpOptions& options )
        : saved_{ current_factors() }
    {
        if ( saved_ == nullptr && options.kkt_factor != KktFactor::Simplicial )
        {
            own_.emplace( options.threads, options.kkt_factor );
            current_factors() = &*own_;
        }
    }
    FactorsScope( const FactorsScope& ) = delete;
    FactorsScope& operator=( const FactorsScope& ) = delete;
    FactorsScope( FactorsScope&& ) = delete;
    FactorsScope& operator=( FactorsScope&& ) = delete;
    ~FactorsScope() { current_factors() = saved_; }

private:
    KktFactors* saved_;
    std::optional< KktFactors > own_;
};

// The KKT system (7) and its factor. J's rows are equilibrated inside (by the reciprocals of their largest
// entries): the equations solved and the multipliers returned are the unscaled system's.
class Kkt
{
public:
    static constexpr double delta_s = 1e-8;

    // The second block's static regularisation for multipliers of the size `multipliers` (their largest): 1e-8 over
    // that size (at least 1), within 1e-10 and 1e-8. Where the constraints' rows are dependent (a degenerate active
    // set), refinement cannot take it out, and the step leaves delta_c lambda in them: with multipliers of 1e2 to 1e4,
    // CUTEst's MPC QPs kept their linear constraints 1e-6 off (IPOPT meets them to 1e-8) and ran out of time. At 1e-10
    // for every system the factor without pivoting lost others (ACOPP300, GAUSSELM, LEAKNET); for multipliers of 1 or
    // less it stays 1e-8, and for a size that is not finite (a QP's answer that failed: a NaN here had no factor of any
    // inertia, and the solve ended with an error on CUTEst's ROCKET at NH = 200 and LUKVLI7 at N = 10^4).
    [[nodiscard]] static double delta_c_for( double multipliers ) noexcept
    {
        return std::isfinite( multipliers ) ? std::clamp( 1e-8 / std::max( multipliers, 1.0 ), 1e-10, 1e-8 ) : delta_s;
    }

    // The second block's regularisation beside a positive diagonal W of the size `curvature` (the least of its
    // entries, curvature_size below): `base` over it where it is above 1. The factor's stability is that of the system
    // scaled to a first block of unit size, [ H / h, J^T; J, -delta_c h ] (a diagonal scaling changes no pivot of a
    // factor without pivoting), and so is what refinement must take out: its contraction along a constraint direction
    // is delta_c / ( delta_c + mu ), mu that direction's eigenvalue of J H^-1 J^T, of the size sigma^2 / h for J's
    // singular value sigma. With delta_c the same beside any W, a diagonal W of 1e8 left every direction of sigma
    // below 1 in the step's linearised constraints, and a convex QP took hundreds of iterations (the tests' chain); a
    // limited-memory quasi-Newton W of 20 on a multiple shooting problem of 129 segments left half of the defects'
    // part that is smooth over the segments. A positive diagonal W alone (a limited-memory quasi-Newton's sparse part
    // with its low-rank part's diagonal, a separable objective's): its least entry bounds H from below. Beside a W
    // with entries off the diagonal the least diagonal entry bounds nothing (an indefinite Lagrangian's is large
    // where H has directions of no curvature): scaled to it, a collocated low-thrust transfer that converges in 11
    // iterations ran 265 without, its multipliers at 1e8. Nor for the regularisations delta_w: those are a trust
    // region, and with them the constraints' directions of small sigma are damped as the step is (scaled down with
    // delta_w too, CUTEst's problems with dependent rows took steps of any length there: DISCS, HVYCRASH, VANDERM1,
    // VANDERM2 and ZIGZAG ended without a factor, nine more were lost and four gained).
    [[nodiscard]] static double delta_c_beside( double base, double curvature ) noexcept
    {
        return curvature > 1.0 ? base / curvature : base; // NaN: base
    }

    // counters: where the factors are counted and timed (none: not); multipliers: the size of the multipliers expected
    // (delta_c_for; 0: 1e-8); low: W's low-rank part u c u^T beside w (none: no such part); balanced: the second
    // block's regularisation scaled to a positive diagonal W's size (delta_c_beside; false: the same beside any W).
    Kkt( const SparseMatrix& w, const SparseMatrix& j, SqpCounters* counters = nullptr, double multipliers = 0.0,
         const LowRank* low = nullptr, bool balanced = true )
        : w_{ &w }
        , j_{ &j }
        , n_{ w.rows() }
        , m_{ j.rows() }
        , counters_{ counters }
        , delta_c_{ delta_c_for( multipliers ) }
    {
        if ( low != nullptr && low->u.cols() > 0 )
        {
            reduce( *low );
        }
        if ( balanced )
        {
            const double base = delta_c_;
            delta_c_ = delta_c_beside( base, curvature_size() );
            balanced_down_ = delta_c_ < base;
        }
        rows_ = Eigen::VectorXd::Ones( m_ );
        Eigen::VectorXd largest = Eigen::VectorXd::Zero( m_ );
        for ( Eigen::Index k = 0; k < j.outerSize(); ++k )
        {
            for ( SparseMatrix::InnerIterator it( j, k ); it; ++it )
            {
                largest[it.row()] = std::max( largest[it.row()], std::abs( it.value() ) );
            }
        }
        for ( Eigen::Index i = 0; i < m_; ++i )
        {
            rows_[i] = largest[i] > 0.0 ? 1.0 / largest[i] : 1.0;
        }
        equilibrated_ = rows_.asDiagonal() * j;
    }

    // Factors the regularised matrix with Sigma and delta_w; true where its inertia is ( n, m, 0 ).
    [[nodiscard]] bool factor( const Eigen::VectorXd& sigma, double delta_w )
    {
        const auto begun = std::chrono::steady_clock::now();
        const bool right = factor_now( sigma, delta_w );
        if ( counters_ != nullptr )
        {
            ++counters_->factors;
            counters_->factor_seconds +=
                std::chrono::duration< double >( std::chrono::steady_clock::now() - begun ).count();
        }
        return right;
    }

    // The solution ( p, lambda ) of the unregularised system for the right-hand side ( a, b ), by iterative
    // refinement on the regularised factor, until the residual stops falling; NaN where the last factor broke down
    // (Eigen's solve then writes nothing: the corrections read uninitialised memory after the interior point's
    // refactor, and a run's result depended on the process's memory layout).
    [[nodiscard]] Eigen::VectorXd solve( const Eigen::VectorXd& rhs ) const
    {
        if ( !factored_ )
        {
            return Eigen::VectorXd::Constant( n_ + m_, std::numeric_limits< double >::quiet_NaN() );
        }
        Eigen::VectorXd scaled = rhs;
        scaled.tail( m_ ) = rows_.cwiseProduct( rhs.tail( m_ ) );
        const double size = std::max( scaled.cwiseAbs().maxCoeff(), 1e-300 );
        Eigen::VectorXd x = base_solve( scaled );
        double before = std::numeric_limits< double >::infinity();
        for ( int r = 0; r < 20; ++r )
        {
            const Eigen::VectorXd residual = scaled - product( x );
            const double now = residual.cwiseAbs().maxCoeff();
            if ( now <= 1e-15 * size || !( now < 0.5 * before ) )
            {
                break;
            }
            before = now;
            x += base_solve( residual );
        }
        x.tail( m_ ) = rows_.cwiseProduct( x.tail( m_ ) );
        return x;
    }

    // ( W + delta_w I ) p, the QP's matrix without Sigma (W's low-rank part u' diag( l ) u'^T too).
    [[nodiscard]] Eigen::VectorXd curvature( const Eigen::VectorXd& p, double delta_w ) const
    {
        Eigen::VectorXd out = w_->selfadjointView< Eigen::Lower >() * p;
        out += delta_w * p;
        add_low_rank( out, p );
        return out;
    }

    // Whether the last factor exists (its inertia right or not).
    [[nodiscard]] bool factored() const noexcept { return factored_; }
    // The delta_w of the last factor.
    [[nodiscard]] double delta() const noexcept { return delta_w_; }
    [[nodiscard]] const SparseMatrix& jacobian() const noexcept { return *j_; }
    // The rows' equilibrating factors: a constraint's residual in units of its row's largest entry.
    [[nodiscard]] const Eigen::VectorXd& rows() const noexcept { return rows_; }
    // Whether the second block's regularisation is below its base beside W's size.
    [[nodiscard]] bool balanced_down() const noexcept { return balanced_down_; }
    [[nodiscard]] Eigen::Index unknowns() const noexcept { return n_; }
    [[nodiscard]] Eigen::Index equations() const noexcept { return m_; }

private:
    [[nodiscard]] bool factor_now( const Eigen::VectorXd& sigma, double delta_w )
    {
        if ( assembled_ )
        {
            return refactor( sigma, delta_w );
        }
        sigma_ = sigma;
        delta_w_ = delta_w;
        std::vector< Triplet > entries;
        entries.reserve( static_cast< std::size_t >( w_->nonZeros() + equilibrated_.nonZeros() + n_ + m_ ) );
        for ( Eigen::Index k = 0; k < w_->outerSize(); ++k )
        {
            for ( SparseMatrix::InnerIterator it( *w_, k ); it; ++it )
            {
                if ( it.row() >= it.col() )
                {
                    entries.emplace_back( it.row(), it.col(), it.value() );
                }
            }
        }
        for ( Eigen::Index i = 0; i < n_; ++i )
        {
            entries.emplace_back( i, i, sigma[i] + delta_w + delta_s );
        }
        for ( Eigen::Index k = 0; k < equilibrated_.outerSize(); ++k )
        {
            for ( SparseMatrix::InnerIterator it( equilibrated_, k ); it; ++it )
            {
                entries.emplace_back( n_ + it.row(), it.col(), it.value() );
            }
        }
        for ( Eigen::Index i = 0; i < m_; ++i )
        {
            entries.emplace_back( n_ + i, n_ + i, -delta_c_ );
        }
        k_.resize( n_ + m_, n_ + m_ );
        k_.setFromTriplets( entries.begin(), entries.end() );
        if ( current_factors() != nullptr && current_factors()->supernodal_for( n_ + m_ ) )
        {
            supernodal_.emplace( current_factors()->factor_for( k_ ) );
            workers_ = current_factors()->workers();
        }
        else
        {
            ldlt_.analyzePattern( k_ );
        }
        numeric();
        assembled_ = true;
        diagonal_.resize( static_cast< std::size_t >( n_ ) );
        w_diagonal_ = Eigen::VectorXd::Zero( n_ );
        for ( Eigen::Index k = 0; k < w_->outerSize(); ++k )
        {
            for ( SparseMatrix::InnerIterator it( *w_, k ); it; ++it )
            {
                if ( it.row() == it.col() )
                {
                    w_diagonal_[it.row()] = it.value();
                }
            }
        }
        for ( Eigen::Index i = 0; i < n_; ++i )
        {
            // The diagonal entry of column i in k_ (lower, column-major: the first of its column).
            Eigen::Index at = k_.outerIndexPtr()[i];
            while ( k_.innerIndexPtr()[at] != i )
            {
                ++at;
            }
            diagonal_[static_cast< std::size_t >( i )] = at;
        }
        return inertia();
    }

    // (7): the matrix's pattern is the same at every factor of one KKT system (W and J fixed, Sigma and delta_w on the
    // diagonal): its ordering and elimination tree once, then the values of the diagonal and the numeric factor alone.
    // The diagonal's sum as setFromTriplets forms it (W's entry first), so that the factor is the same to the bit.
    [[nodiscard]] bool refactor( const Eigen::VectorXd& sigma, double delta_w )
    {
        sigma_ = sigma;
        delta_w_ = delta_w;
        double* values = k_.valuePtr();
        for ( Eigen::Index i = 0; i < n_; ++i )
        {
            values[diagonal_[static_cast< std::size_t >( i )]] = w_diagonal_[i] + ( sigma[i] + delta_w + delta_s );
        }
        numeric();
        return inertia();
    }

    // W's size for delta_c_beside: where W is diagonal and positive, the least of its entries, its low-rank part's
    // diagonal with them (a limited-memory quasi-Newton W's sparse part is its gamma on the diagonal; an entry not
    // stored counts 0); else 0 (no scaling).
    [[nodiscard]] double curvature_size() const
    {
        if ( n_ == 0 )
        {
            return 0.0;
        }
        Eigen::VectorXd d = Eigen::VectorXd::Zero( n_ );
        for ( Eigen::Index k = 0; k < w_->outerSize(); ++k )
        {
            for ( SparseMatrix::InnerIterator it( *w_, k ); it; ++it )
            {
                if ( it.row() == it.col() )
                {
                    d[it.row()] += it.value();
                }
                else if ( it.value() != 0.0 )
                {
                    return 0.0;
                }
            }
        }
        if ( low_u_.cols() > 0 )
        {
            d += low_u_.cwiseAbs2() * low_l_;
        }
        const double least = d.minCoeff();
        return std::isfinite( least ) && least > 0.0 ? least : 0.0;
    }

    // The numeric factor of k_, by the solve's supernodal factor or Eigen's.
    void numeric()
    {
        if ( supernodal_ )
        {
            (void)supernodal_->factor( k_ );
        }
        else
        {
            ldlt_.factorize( k_ );
        }
    }

    // W's low-rank part u c u^T as u' diag( l ) u'^T, l the nonzero eigenvalues of c (those within 1e-14 of the largest
    // dropped) and u' = u q their eigenvectors' combinations: a diagonal for the formulas below.
    void reduce( const LowRank& low )
    {
        const Eigen::MatrixXd c = 0.5 * ( low.c + low.c.transpose() );
        const Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > eigen( c );
        const Eigen::VectorXd& l = eigen.eigenvalues();
        const double largest = l.cwiseAbs().maxCoeff();
        std::vector< Eigen::Index > kept;
        for ( Eigen::Index i = 0; i < l.size(); ++i )
        {
            if ( std::abs( l[i] ) > 1e-14 * largest )
            {
                kept.push_back( i );
            }
        }
        low_u_.resize( n_, static_cast< Eigen::Index >( kept.size() ) );
        low_l_.resize( static_cast< Eigen::Index >( kept.size() ) );
        for ( std::size_t k = 0; k < kept.size(); ++k )
        {
            const auto at = static_cast< Eigen::Index >( k );
            low_u_.col( at ) = low.u * eigen.eigenvectors().col( kept[k] );
            low_l_[at] = l[kept[k]];
        }
    }

    // After a factor of the sparse part K0: Z = K0^-1 [ u'; 0 ] and the capacitance T = diag( 1 / l ) + u'^T Z_1 (its
    // first block), for the Sherman-Morrison-Woodbury solve
    //
    //   ( K0 + [ u'; 0 ] diag( l ) [ u'; 0 ]^T )^-1 r = x0 - Z T^-1 ( u'^T x0_1 ),   x0 = K0^-1 r,
    //
    // and the inertia by Haynsworth's formula on the bordered matrix [ K0, U; U^T, -diag( 1 / l ) ]:
    // In( K ) = In( K0 ) + In( -T ) - In( -diag( 1 / l ) ). False where T is singular.
    [[nodiscard]] bool capacitance()
    {
        const Eigen::Index q = low_u_.cols();
        Eigen::MatrixXd border = Eigen::MatrixXd::Zero( n_ + m_, q );
        border.topRows( n_ ) = low_u_;
        low_z_.resize( n_ + m_, q );
        for ( Eigen::Index k = 0; k < q; ++k )
        {
            low_z_.col( k ) = sparse_solve( border.col( k ) );
        }
        Eigen::MatrixXd t = low_u_.transpose() * low_z_.topRows( n_ );
        t = 0.5 * ( t + t.transpose() ).eval();
        t.diagonal() += low_l_.cwiseInverse();
        if ( !t.allFinite() )
        {
            return false;
        }
        low_t_.compute( t );
        const Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > eigen( t, Eigen::EigenvaluesOnly );
        const Eigen::VectorXd& e = eigen.eigenvalues();
        // -T's signs are T's reversed; -diag( 1 / l )'s are l's reversed.
        low_positive_ = static_cast< Eigen::Index >( ( e.array() < 0.0 ).count() ) -
                        static_cast< Eigen::Index >( ( low_l_.array() < 0.0 ).count() );
        low_negative_ = static_cast< Eigen::Index >( ( e.array() > 0.0 ).count() ) -
                        static_cast< Eigen::Index >( ( low_l_.array() > 0.0 ).count() );
        return ( e.array() != 0.0 ).all() && low_t_.isInvertible();
    }

    [[nodiscard]] Eigen::VectorXd sparse_solve( const Eigen::VectorXd& rhs ) const
    {
        if ( supernodal_ )
        {
            return supernodal_->solve( rhs );
        }
        return ldlt_.solve( rhs );
    }

    [[nodiscard]] Eigen::VectorXd base_solve( const Eigen::VectorXd& rhs ) const
    {
        Eigen::VectorXd x = sparse_solve( rhs );
        if ( low_u_.cols() > 0 )
        {
            const Eigen::VectorXd v = low_u_.transpose() * x.head( n_ );
            x -= low_z_ * low_t_.solve( v );
        }
        return x;
    }

    // Whether the factor exists, and its inertia ( n, m, 0 ): the sparse part's, with the low-rank part's by
    // capacitance() where W has one.
    [[nodiscard]] bool inertia()
    {
        Eigen::Index positive = 0;
        Eigen::Index negative = 0;
        if ( supernodal_ )
        {
            factored_ = supernodal_->factored();
            if ( !factored_ )
            {
                return false;
            }
            const Inertia signs = supernodal_->inertia();
            positive = signs.positive;
            negative = signs.negative;
        }
        else
        {
            factored_ = ldlt_.info() == Eigen::Success && ldlt_.vectorD().allFinite();
            if ( !factored_ )
            {
                return false;
            }
            const Eigen::VectorXd& d = ldlt_.vectorD();
            positive = static_cast< Eigen::Index >( ( d.array() > 0.0 ).count() );
            negative = static_cast< Eigen::Index >( ( d.array() < 0.0 ).count() );
        }
        if ( low_u_.cols() > 0 )
        {
            factored_ = capacitance();
            if ( !factored_ )
            {
                return false;
            }
            positive += low_positive_;
            negative += low_negative_;
        }
        return positive == n_ && negative == m_;
    }

    // The unregularised, equilibrated matrix times x.
    [[nodiscard]] Eigen::VectorXd product( const Eigen::VectorXd& x ) const
    {
        if ( supernodal_ )
        {
            return rows_product( x );
        }
        Eigen::VectorXd out( n_ + m_ );
        out.head( n_ ) = curvature( x.head( n_ ), delta_w_ ) + sigma_.cwiseProduct( x.head( n_ ) ) +
                         equilibrated_.transpose() * x.tail( m_ );
        out.tail( m_ ) = equilibrated_ * x.head( n_ );
        return out;
    }

    // The product by the unregularised, equilibrated matrix row by row (the supernodal factor's, on its threads where
    // it has them): [ W, J^T; J, 0 ] by rows (made at the first product), its rows' sums in their order whichever
    // thread forms them, then Sigma + delta_w on the first block's diagonal: the same bits for any number of threads.
    [[nodiscard]] Eigen::VectorXd rows_product( const Eigen::VectorXd& x ) const
    {
        if ( full_.rows() == 0 )
        {
            std::vector< Eigen::Triplet< double, std::int64_t > > entries;
            entries.reserve( static_cast< std::size_t >( 2 * ( w_->nonZeros() + equilibrated_.nonZeros() ) ) );
            for ( Eigen::Index k = 0; k < w_->outerSize(); ++k )
            {
                for ( SparseMatrix::InnerIterator it( *w_, k ); it; ++it )
                {
                    if ( it.row() > it.col() )
                    {
                        entries.emplace_back( it.row(), it.col(), it.value() );
                        entries.emplace_back( it.col(), it.row(), it.value() );
                    }
                    else if ( it.row() == it.col() )
                    {
                        entries.emplace_back( it.row(), it.col(), it.value() );
                    }
                }
            }
            for ( Eigen::Index k = 0; k < equilibrated_.outerSize(); ++k )
            {
                for ( SparseMatrix::InnerIterator it( equilibrated_, k ); it; ++it )
                {
                    entries.emplace_back( n_ + it.row(), it.col(), it.value() );
                    entries.emplace_back( it.col(), n_ + it.row(), it.value() );
                }
            }
            full_.resize( n_ + m_, n_ + m_ );
            full_.setFromTriplets( entries.begin(), entries.end() );
        }
        Eigen::VectorXd out( n_ + m_ );
        const Eigen::Index size = n_ + m_;
        constexpr Eigen::Index blocks = 64;
        const std::function< void( std::int64_t ) > block = [&]( std::int64_t b )
        {
            const Eigen::Index first = size * b / blocks;
            const Eigen::Index last = size * ( b + 1 ) / blocks;
            const std::int64_t* outer = full_.outerIndexPtr();
            const std::int64_t* inner = full_.innerIndexPtr();
            const double* values = full_.valuePtr();
            for ( Eigen::Index i = first; i < last; ++i )
            {
                double sum = 0.0;
                for ( std::int64_t k = outer[i]; k < outer[i + 1]; ++k )
                {
                    sum += values[k] * x[inner[k]];
                }
                out[i] = sum;
            }
        };
        if ( workers_ != nullptr )
        {
            workers_->for_each( blocks, block );
        }
        else
        {
            for ( Eigen::Index b = 0; b < blocks; ++b )
            {
                block( b );
            }
        }
        out.head( n_ ) += ( sigma_.array() + delta_w_ ).matrix().cwiseProduct( x.head( n_ ) );
        add_low_rank( out.head( n_ ), x.head( n_ ) );
        return out;
    }

    // out += u' diag( l ) u'^T x, W's low-rank part (nothing where it has none).
    void add_low_rank( Eigen::Ref< Eigen::VectorXd > out, const Eigen::Ref< const Eigen::VectorXd >& x ) const
    {
        if ( low_u_.cols() > 0 )
        {
            out += low_u_ * low_l_.cwiseProduct( low_u_.transpose() * x ).eval();
        }
    }

    const SparseMatrix* w_;
    const SparseMatrix* j_;
    Eigen::Index n_;
    Eigen::Index m_;
    SqpCounters* counters_;
    double delta_c_;
    bool balanced_down_{ false };
    Eigen::VectorXd rows_;
    SparseMatrix equilibrated_;
    Eigen::VectorXd sigma_;
    double delta_w_{ 0.0 };
    bool factored_{ false };
    bool assembled_{ false };
    std::vector< Eigen::Index > diagonal_;
    Eigen::VectorXd w_diagonal_;
    // W's low-rank part (reduce) and, at each factor, the Sherman-Morrison-Woodbury solve's (capacitance).
    Eigen::MatrixXd low_u_;
    Eigen::VectorXd low_l_;
    Eigen::MatrixXd low_z_;
    Eigen::FullPivLU< Eigen::MatrixXd > low_t_;
    Eigen::Index low_positive_{ 0 };
    Eigen::Index low_negative_{ 0 };
    // The KKT matrix and its factor with 64-bit indices: Eigen's minimum degree ordering sums a column's row indices
    // for its hash in the matrix's index type, which overflows a 32-bit int at a column of a few thousand entries in a
    // system of some 10^5 rows (undefined behaviour, and a crash at 6 10^5 rows); where the 32-bit sum does not
    // overflow, the ordering and the factor are the same.
    using Kkt64 = Eigen::SparseMatrix< double, Eigen::ColMajor, std::int64_t >;
    Kkt64 k_;
    Eigen::SimplicialLDLT< Kkt64, Eigen::Lower, Eigen::AMDOrdering< std::int64_t > > ldlt_;
    std::optional< SparseLdlt > supernodal_;
    SparseLdlt::Workers* workers_{ nullptr };
    mutable Eigen::SparseMatrix< double, Eigen::RowMajor, std::int64_t > full_;
};

// IPOPT's inertia correction (8): delta_w = 0 if that factor is right, else from 1e-4 (or a third of the last) by 100
// (then 8) times; where that first trial is right, ten times smaller while the factor stays right (a third a time took
// ten iterations to come down after a spike, the steps held short by a correction a hundred times larger than the
// Hessian needed; the factors cost little against the Hessian's evaluation). The delta_w used, or an error.
[[nodiscard]] inline std::expected< double, Error > regularise( Kkt& kkt, double& last )
{
    const Eigen::VectorXd none = Eigen::VectorXd::Zero( kkt.unknowns() );
    if ( kkt.factor( none, 0.0 ) )
    {
        return 0.0;
    }
    double delta = last > 0.0 ? std::max( 1e-20, last / 3.0 ) : 1e-4;
    const double growth = last > 0.0 ? 8.0 : 100.0;
    for ( int k = 0; k < 64 && delta < 1e40; ++k )
    {
        if ( kkt.factor( none, delta ) )
        {
            if ( k == 0 )
            {
                for ( int decade = 0; decade < 40 && delta > 1e-19 && kkt.factor( none, delta / 10.0 ); ++decade )
                {
                    delta /= 10.0;
                }
                if ( !kkt.factor( none, delta ) ) // the last factor tried was the refused one
                {
                    return std::unexpected{ error( "a KKT factor lost on its second computation" ) };
                }
            }
            last = delta;
            return delta;
        }
        delta *= growth;
    }
    return std::unexpected{ error( "the KKT system has no factor of the right inertia (J rank deficient?)" ) };
}

// The KKT system of W and J factored with the inertia correction (8), its second block's regularisation for
// multipliers of the size `multipliers` (Kkt::delta_c_for) and W's size (Kkt::delta_c_beside); where that
// finds no factor of the right inertia, 1e-8 again, beside any W (a Jacobian short of rank needs it:
// CUTEst's LUKVLI14 at 1e-10). The inertia correction used, or an error.
[[nodiscard]] inline std::expected< double, Error > factor_system(
    std::optional< Kkt >& system, const Curvature& w, const SparseMatrix& j, SqpCounters* counters, double multipliers,
    double& last )
{
    system.emplace( w.lower, j, counters, multipliers, &w.low );
    auto inertia = regularise( *system, last );
    if ( !inertia && ( Kkt::delta_c_for( multipliers ) < Kkt::delta_s || system->balanced_down() ) )
    {
        system.emplace( w.lower, j, counters, 0.0, &w.low, false );
        inertia = regularise( *system, last );
    }
    return inertia;
}

// The QP's answer.
// The bounds a QP's answer holds (9), one an unknown: -1 its lower, +1 its upper, 0 neither (empty: none known).
using Sides = Eigen::Array< signed char, Eigen::Dynamic, 1 >;

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct Step
{
    Eigen::VectorXd p;
    Eigen::VectorXd lambda;
    Eigen::VectorXd nu; // the bounds', nu_l - nu_u
    bool converged{ true };
    // The bounds the QP's answer holds (empty: none), which its corrections (14), (15) keep.
    Sides held{};
};
// NOLINTEND(readability-redundant-member-init)

// The bounds held at an interior point's answer: where a bound's slack is below its multiplier (s / nu goes to 0 for an
// active bound, to infinity for an inactive one).
[[nodiscard]] inline Sides held_sides(
    const Eigen::VectorXd& p, const Eigen::VectorXd& nu, const Eigen::VectorXd& lo, const Eigen::VectorXd& hi )
{
    Sides sides = Sides::Zero( p.size() );
    for ( Eigen::Index j = 0; j < p.size(); ++j )
    {
        if ( std::isfinite( lo[j] ) && nu[j] > 0.0 && p[j] - lo[j] < nu[j] )
        {
            sides[j] = -1;
        }
        else if ( std::isfinite( hi[j] ) && nu[j] < 0.0 && hi[j] - p[j] < -nu[j] )
        {
            sides[j] = 1;
        }
    }
    return sides;
}

// Of the bounds `sides` held, those the step p leaves within 1e-6 of it (relative to 1 + its size), for the
// corrections (14), (15) to keep; empty where none.
[[nodiscard]] inline Sides still_held(
    const Sides& sides, const Eigen::VectorXd& p, const Eigen::VectorXd& lo, const Eigen::VectorXd& hi )
{
    if ( sides.size() != p.size() )
    {
        return {};
    }
    Sides out = Sides::Zero( p.size() );
    for ( Eigen::Index j = 0; j < p.size(); ++j )
    {
        if ( sides[j] < 0 && p[j] - lo[j] <= 1e-6 * ( 1.0 + std::fabs( lo[j] ) ) )
        {
            out[j] = -1;
        }
        else if ( sides[j] > 0 && hi[j] - p[j] <= 1e-6 * ( 1.0 + std::fabs( hi[j] ) ) )
        {
            out[j] = 1;
        }
    }
    return out;
}

// (9): the held unknowns set on their bounds, the free ones clamped into theirs; false where a free one is beyond its
// bound by more than the rounding.
[[nodiscard]] inline bool on_bounds(
    Eigen::VectorXd& p, const Eigen::VectorXd& bound, const Eigen::VectorXd& lo, const Eigen::VectorXd& hi,
    const Sides& sides )
{
    for ( Eigen::Index j = 0; j < p.size(); ++j )
    {
        if ( sides[j] != 0 )
        {
            p[j] = bound[j];
            continue;
        }
        if ( p[j] < lo[j] - 1e-10 * ( 1.0 + std::fabs( lo[j] ) ) ||
             p[j] > hi[j] + 1e-10 * ( 1.0 + std::fabs( hi[j] ) ) )
        {
            return false;
        }
        p[j] = std::clamp( p[j], lo[j], hi[j] );
    }
    return true;
}

// (9): the held bounds' multipliers, the stationarity's residual on their rows (nu_l - nu_u: a lower bound's at least
// 0, an upper's at most); false where one has the wrong sign beyond the tolerance.
[[nodiscard]] inline bool held_multipliers(
    const Eigen::VectorXd& residual, const Sides& sides, double tolerance, Eigen::VectorXd& nu )
{
    for ( Eigen::Index j = 0; j < residual.size(); ++j )
    {
        if ( sides[j] < 0 )
        {
            if ( residual[j] < -tolerance )
            {
                return false;
            }
            nu[j] = std::max( residual[j], 0.0 );
        }
        else if ( sides[j] > 0 )
        {
            if ( residual[j] > tolerance )
            {
                return false;
            }
            nu[j] = std::min( residual[j], 0.0 );
        }
    }
    return true;
}

// (9): the QP min grad^T p + 1/2 p^T ( W + delta I ) p, J p = -c, lo <= p <= hi with the bounds of `sides` held and
// the others left free, by one factor: p = b + q, b the held bounds (0 elsewhere), so that the right-hand side carries
// no large entry, and Sigma large on the held unknowns holds their q at 0 (then set so exactly); the held bounds'
// multipliers from the stationarity's rows. The QP's answer where the factor's inertia is right (W + delta I positive
// definite on the directions the held bounds and J leave free), the free unknowns within their bounds and the held
// ones' multipliers of their sign; else none (the interior point then solves it).
[[nodiscard]] inline std::optional< Step > on_sides(
    Kkt& kkt, double delta_w, const Eigen::VectorXd& grad, const Eigen::VectorXd& c, const Eigen::VectorXd& lo,
    const Eigen::VectorXd& hi, const Sides& sides )
{
    const Eigen::Index n = kkt.unknowns();
    const Eigen::Index m = kkt.equations();
    const double size = 1.0 + grad.cwiseAbs().maxCoeff();
    Eigen::VectorXd sigma = Eigen::VectorXd::Zero( n );
    Eigen::VectorXd bound = Eigen::VectorXd::Zero( n );
    for ( Eigen::Index j = 0; j < n; ++j )
    {
        if ( sides[j] != 0 )
        {
            sigma[j] = 1e10 * size;
            bound[j] = sides[j] < 0 ? lo[j] : hi[j];
        }
    }
    if ( !kkt.factor( sigma, delta_w ) )
    {
        return std::nullopt;
    }
    Eigen::VectorXd rhs( n + m );
    rhs.head( n ) = -grad - kkt.curvature( bound, delta_w );
    rhs.tail( m ) = -c - kkt.jacobian() * bound;
    Eigen::VectorXd x = kkt.solve( rhs );
    // Sigma holds q at -nu / Sigma, not 0, and the free unknowns take that error through J: the held rows' multipliers
    // as estimated (-Sigma q) added to their right-hand side, twice (an augmented Lagrangian's update; by solves, not
    // factors), take q to rounding.
    for ( int r = 0; r < 2 && x.allFinite(); ++r )
    {
        for ( Eigen::Index j = 0; j < n; ++j )
        {
            rhs[j] -= sigma[j] * x[j];
        }
        x = kkt.solve( rhs );
    }
    if ( !x.allFinite() )
    {
        return std::nullopt;
    }
    Step step{ .p = bound + x.head( n ), .lambda = x.tail( m ), .nu = Eigen::VectorXd::Zero( n ), .held = sides };
    if ( !on_bounds( step.p, bound, lo, hi, sides ) )
    {
        return std::nullopt; // a free unknown beyond its bound: the active set has changed
    }
    const Eigen::VectorXd residual = kkt.curvature( step.p, delta_w ) + grad + kkt.jacobian().transpose() * step.lambda;
    if ( !held_multipliers( residual, sides, 1e-10 * size, step.nu ) ) // the interior point's tolerance
    {
        return std::nullopt; // a held bound pulls the wrong way: it is to be released
    }
    return step;
}

// The bounds' interior point (10): min grad^T p + 1/2 p^T ( W + delta I ) p, J p = -c, lo <= p <= hi, from the
// equality-constrained step pushed inside the bounds; Mehrotra's predictor and corrector, one factor an iteration.
// Sides without a bound have a slack of 1 and a multiplier of 0, so that they drop out of every sum. Its own inertia
// correction: delta from `floor`, raised by IPOPT's rule (8) where a factor with Sigma has the wrong inertia (W need be
// positive definite only on the directions the active bounds leave free, which Sigma's large entries close). The
// floor (docs/algorithm.md, after (10), and (16)'s last paragraph) is the trust region's regularisation (11) on a retry
// after a refused step at a point that does not meet the constraints once a restoration has failed, else 0: from 0
// always, raising the trust region did not shorten a step with active bounds or slacks, and the iterations stalled
// there and went to the restoration (16); from the trust region's on every retry, the end games of feasible points lost
// (a full step refused in the rounding of f raised the trust region, the next steps shrank to 1e-10, and the
// short-step test (17) never passed: CUTEst's HOLMES, NONDIANE); from it on every attempt, CUTEst's HS106 was lost.
class InteriorPoint
{
public:
    static constexpr double mu_start = 0.1;

    InteriorPoint( Kkt& kkt, const Eigen::VectorXd& lo, const Eigen::VectorXd& hi, double floor = 0.0 )
        : kkt_{ &kkt }
        , delta_w_{ floor }
        , lo_{ &lo }
        , hi_{ &hi }
        , has_lo_{ lo.array().isFinite().cast< double >() }
        , has_hi_{ hi.array().isFinite().cast< double >() }
        , count_{ has_lo_.sum() + has_hi_.sum() }
    {
    }

    [[nodiscard]] Step solve( const Eigen::VectorXd& grad, const Eigen::VectorXd& c, Step start )
    {
        p_ = inside( std::move( start.p ) );
        lambda_ = std::move( start.lambda );
        // (10): centred, every bound's multiplier mu_start over its slack, so that every product s nu starts at
        // mu_start (IPOPT's 0.1). From 1 on every bound, the slacks from 1e-2 to the far bounds' 1e10 gave mu an
        // average of 1e10, the corrector asked the near bounds for multipliers of mu / s, 1e12, and the steps were
        // 1e-12 for twenty iterations (CMPC1: a hundred factors a QP, never converged).
        const Eigen::ArrayXd s_l = ( has_lo_ > 0.0 ).select( p_.array() - lo_->array(), 1.0 );
        const Eigen::ArrayXd s_u = ( has_hi_ > 0.0 ).select( hi_->array() - p_.array(), 1.0 );
        nu_l_ = has_lo_ * mu_start / s_l;
        nu_u_ = has_hi_ * mu_start / s_u;
        const double tolerance_d = 1e-10 * ( 1.0 + grad.cwiseAbs().maxCoeff() );
        const Eigen::VectorXd c_rows = kkt_->rows().cwiseProduct( c );
        const double tolerance_p = 1e-10 * ( 1.0 + ( c.size() > 0 ? c_rows.cwiseAbs().maxCoeff() : 0.0 ) );
        bool converged = false;
        for ( int iteration = 0; iteration < 200; ++iteration )
        {
            s_l_ = ( has_lo_ > 0.0 ).select( p_.array() - lo_->array(), 1.0 );
            s_u_ = ( has_hi_ > 0.0 ).select( hi_->array() - p_.array(), 1.0 );
            r_d_ = kkt_->curvature( p_, delta_w_ ) + grad + kkt_->jacobian().transpose() * lambda_;
            r_d_ -= Eigen::VectorXd{ nu_l_ - nu_u_ };
            r_p_ = kkt_->jacobian() * p_ + c;
            const double mu = ( ( s_l_ * nu_l_ ).sum() + ( s_u_ * nu_u_ ).sum() ) / count_;
            if ( r_d_.cwiseAbs().maxCoeff() <= tolerance_d &&
                 ( r_p_.size() == 0 || kkt_->rows().cwiseProduct( r_p_ ).cwiseAbs().maxCoeff() <= tolerance_p ) &&
                 mu <= 1e-10 )
            {
                converged = true;
                break;
            }
            if ( auto held = cross( grad, c ) )
            {
                return *held;
            }
            const Eigen::VectorXd sigma = has_lo_ * nu_l_ / s_l_ + has_hi_ * nu_u_ / s_u_;
            if ( !factor( sigma ) )
            {
                break;
            }
            // The predictor (the affine step), then the corrector centred by ( mu_aff / mu )^3.
            const Direction affine = direction( s_l_ * nu_l_, s_u_ * nu_u_ );
            const double alpha_affine = std::min( 1.0, largest( affine ) );
            const double mu_affine =
                ( ( s_l_ + alpha_affine * affine.dp.array() ) * ( nu_l_ + alpha_affine * affine.dnu_l ) * has_lo_ )
                        .sum() /
                    count_ +
                ( ( s_u_ - alpha_affine * affine.dp.array() ) * ( nu_u_ + alpha_affine * affine.dnu_u ) * has_hi_ )
                        .sum() /
                    count_;
            const double centring = std::pow( mu_affine / mu, 3.0 );
            const Direction step = direction(
                has_lo_ * ( s_l_ * nu_l_ + affine.dp.array() * affine.dnu_l - centring * mu ),
                has_hi_ * ( s_u_ * nu_u_ - affine.dp.array() * affine.dnu_u - centring * mu ) );
            const double alpha = std::min( 1.0, 0.995 * largest( step ) );
            p_ += alpha * step.dp;
            lambda_ += alpha * step.dlambda;
            nu_l_ += alpha * step.dnu_l;
            nu_u_ += alpha * step.dnu_u;
        }
        return Step{ .p = p_, .lambda = lambda_, .nu = Eigen::VectorXd{ nu_l_ - nu_u_ }, .converged = converged };
    }

    // The delta the last factor took.
    [[nodiscard]] double delta() const noexcept { return delta_w_; }
    // Whether the answer is the step (9) on the bounds it had found (its end at its active set, (10)).
    [[nodiscard]] bool crossed() const noexcept { return crossed_; }

private:
    // (10)'s end: where the bounds the iterate holds (a slack below its multiplier) are those of the iteration before,
    // and not a set tried already, the QP's step on them ((9), one factor); its answer where it is the QP's (the free
    // unknowns within their bounds, the held ones' multipliers of their sign), exact, without the iterations that drive
    // mu to 1e-10.
    [[nodiscard]] std::optional< Step > cross( const Eigen::VectorXd& grad, const Eigen::VectorXd& c )
    {
        Sides now = Sides::Zero( p_.size() );
        for ( Eigen::Index j = 0; j < p_.size(); ++j )
        {
            if ( has_lo_[j] > 0.0 && s_l_[j] < nu_l_[j] )
            {
                now[j] = -1;
            }
            else if ( has_hi_[j] > 0.0 && s_u_[j] < nu_u_[j] )
            {
                now[j] = 1;
            }
        }
        const bool same = before_.size() == now.size() && ( before_ == now ).all();
        const bool tried = tried_.size() == now.size() && ( tried_ == now ).all();
        before_ = now;
        if ( !same || tried || !( now != 0 ).any() )
        {
            return std::nullopt;
        }
        tried_ = now;
        auto held = on_sides( *kkt_, delta_w_, grad, c, *lo_, *hi_, now );
        crossed_ = held.has_value();
        return held;
    }

    // The factor with Sigma, delta raised until its inertia is right; false where none is.
    [[nodiscard]] bool factor( const Eigen::VectorXd& sigma )
    {
        if ( kkt_->factor( sigma, delta_w_ ) )
        {
            return true;
        }
        double delta = delta_w_ > 0.0 ? 8.0 * delta_w_ : 1e-4;
        const double growth = delta_w_ > 0.0 ? 8.0 : 100.0;
        for ( int k = 0; k < 64 && delta < 1e40; ++k )
        {
            if ( kkt_->factor( sigma, delta ) )
            {
                // r_d was formed with the old delta: the new one's term enters it.
                r_d_ += ( delta - delta_w_ ) * p_;
                delta_w_ = delta;
                return true;
            }
            delta *= growth;
        }
        return false;
    }

    // NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
    struct Direction
    {
        Eigen::VectorXd dp{};
        Eigen::VectorXd dlambda{};
        Eigen::ArrayXd dnu_l{};
        Eigen::ArrayXd dnu_u{};
    };
    // NOLINTEND(readability-redundant-member-init)

    // The start pushed inside the bounds by 1e-2 (a quarter of a narrower range).
    [[nodiscard]] Eigen::VectorXd inside( Eigen::VectorXd p ) const
    {
        for ( Eigen::Index j = 0; j < p.size(); ++j )
        {
            const bool lower = has_lo_[j] > 0.0;
            const bool upper = has_hi_[j] > 0.0;
            const double range = lower && upper ? ( *hi_ )[j] - ( *lo_ )[j] : 1.0;
            const double margin = std::min( 1e-2, 0.25 * range );
            if ( lower )
            {
                p[j] = std::max( p[j], ( *lo_ )[j] + margin );
            }
            if ( upper )
            {
                p[j] = std::min( p[j], ( *hi_ )[j] - margin );
            }
        }
        return p;
    }

    // The Newton direction for the complementarity residuals r_l = s_l nu_l - ..., r_u = s_u nu_u - ...
    [[nodiscard]] Direction direction( const Eigen::ArrayXd& r_l, const Eigen::ArrayXd& r_u ) const
    {
        const Eigen::Index n = kkt_->unknowns();
        Eigen::VectorXd rhs( n + kkt_->equations() );
        rhs.head( n ) = -r_d_ - Eigen::VectorXd{ r_l / s_l_ } + Eigen::VectorXd{ r_u / s_u_ };
        rhs.tail( kkt_->equations() ) = -r_p_;
        const Eigen::VectorXd x = kkt_->solve( rhs );
        Direction out{ .dp = x.head( n ), .dlambda = x.tail( kkt_->equations() ) };
        out.dnu_l = has_lo_ * ( -r_l - nu_l_ * out.dp.array() ) / s_l_;
        out.dnu_u = has_hi_ * ( -r_u + nu_u_ * out.dp.array() ) / s_u_;
        return out;
    }

    // The largest step keeping the slacks and the multipliers positive (unbounded: infinity).
    [[nodiscard]] double largest( const Direction& d ) const
    {
        double alpha = std::numeric_limits< double >::infinity();
        const auto limit = [&alpha]( const Eigen::ArrayXd& v, const Eigen::ArrayXd& dv, const Eigen::ArrayXd& mask )
        {
            for ( Eigen::Index j = 0; j < v.size(); ++j )
            {
                if ( mask[j] > 0.0 && dv[j] < 0.0 )
                {
                    alpha = std::min( alpha, -v[j] / dv[j] );
                }
            }
        };
        limit( s_l_, d.dp.array(), has_lo_ );
        limit( s_u_, -d.dp.array(), has_hi_ );
        limit( nu_l_, d.dnu_l, has_lo_ );
        limit( nu_u_, d.dnu_u, has_hi_ );
        return alpha;
    }

    Kkt* kkt_;
    double delta_w_;
    const Eigen::VectorXd* lo_;
    const Eigen::VectorXd* hi_;
    Eigen::ArrayXd has_lo_;
    Eigen::ArrayXd has_hi_;
    double count_;
    Eigen::VectorXd p_;
    Eigen::VectorXd lambda_;
    Eigen::ArrayXd nu_l_;
    Eigen::ArrayXd nu_u_;
    Eigen::ArrayXd s_l_;
    Eigen::ArrayXd s_u_;
    Eigen::VectorXd r_d_;
    Eigen::VectorXd r_p_;
    Sides before_;
    Sides tried_;
    bool crossed_{ false };
};

// The QP (6): the equality-constrained step; where it leaves the bounds, the step on the bounds the last QP held
// (9), else the interior point (10), its regularisation from `floor`, whose answer's held bounds are kept for the next.
// The factor is the one of Sigma = 0 afterwards (the second-order correction's).
[[nodiscard]] inline Step qp_step(
    Kkt& kkt, double& delta_w, double floor, const Point& at, const Scales& s, SqpCounters& counters, Sides& sides )
{
    const Eigen::Index n = kkt.unknowns();
    Eigen::VectorXd rhs( n + kkt.equations() );
    rhs.head( n ) = -at.grad;
    rhs.tail( kkt.equations() ) = -at.c;
    const Eigen::VectorXd x = kkt.solve( rhs );
    Step step{ .p = x.head( n ), .lambda = x.tail( kkt.equations() ), .nu = Eigen::VectorXd::Zero( n ) };
    const Eigen::VectorXd lo = s.lower - at.z;
    const Eigen::VectorXd hi = s.upper - at.z;
    if ( ( step.p.array() >= lo.array() ).all() && ( step.p.array() <= hi.array() ).all() )
    {
        // No bound in this QP, but those the last one held that the step leaves within 1e-6 of it are kept by the
        // step's corrections (14), (15) (CUTEst's READING3: the controls 1e-7 off their bounds, a step of 1e-8, and a
        // correction that lifted them broke the constraints a thousandfold).
        step.held = still_held( sides, step.p, lo, hi );
        return step;
    }
    if ( sides.size() == n && ( sides != 0 ).any() )
    {
        if ( auto held = on_sides( kkt, floor, at.grad, at.c, lo, hi, sides ) )
        {
            ++counters.predicted;
            delta_w = floor;
            (void)kkt.factor( Eigen::VectorXd::Zero( n ), delta_w );
            return *held;
        }
    }
    ++counters.interior;
    InteriorPoint ip{ kkt, lo, hi, floor };
    step = ip.solve( at.grad, at.c, std::move( step ) );
    counters.crossed += static_cast< int >( ip.crossed() );
    delta_w = ip.delta();
    sides = step.converged ? held_sides( step.p, step.nu, lo, hi ) : Sides{};
    if ( step.held.size() == 0 )
    {
        step.held = held_sides( step.p, step.nu, lo, hi );
    }
    (void)kkt.factor( Eigen::VectorXd::Zero( n ), delta_w );
    return step;
}

// The filter line search (12), (13) of Wächter and Biegler (2005; 2006, section 2.3; rebuilt from the publications)
// on the pair ( theta, f ): theta = || c ||_1, the violation of the scaled constraints (the restoration's objective),
// f the scaled objective. Their constants: the margins of the violation and of the objective, the switching condition
// alpha ( -grad f^T p )^s_phi > delta theta^s_theta, f's Armijo condition, alpha_min's safety factor.
constexpr double gamma_theta = 1e-5;
constexpr double gamma_phi = 1e-8;
constexpr double switching_delta = 1.0;
constexpr double s_theta = 1.1;
constexpr double s_phi = 2.3;
constexpr double eta_phi = 1e-8;
constexpr double gamma_alpha = 0.05;

[[nodiscard]] inline double violation( const Point& x )
{
    return x.c.lpNorm< 1 >();
}

// theta_max (13), the violation no trial point may reach: twice the least violation the iterations have reached (the
// start's at first), and at least 1e-2. The publication's 1e4 max( 1, theta_0 ) (IPOPT's) let low-thrust transfers
// raise the violation twentyfold in a few steps for a few per cent of the objective, at points whose multipliers took
// the inertia correction to 1e8: the steps then crawled for 200 iterations, a fall of f below 1e-6 each enough for the
// filter (four transfers of ten lost). Twice the start's alone still let a step from a nearly feasible point take the
// violation from 2e-6 to 0.17 for 13 % of the objective, 80 iterations to recover; the floor keeps the room a step
// near feasibility needs (10^-4: CUTEst's HS93 crawled; 10^-1: a low-thrust transfer lost).
[[nodiscard]] inline double ceiling( double theta )
{
    return std::max( 2.0 * theta, 1e-2 );
}

// The pairs ( theta, f ) a trial point must not be dominated by, and theta_max above which none is taken.
class Filter
{
public:
    Filter() = default;
    explicit Filter( double theta_max )
        : theta_max_{ theta_max }
    {
    }

    [[nodiscard]] bool acceptable( double theta, double f ) const
    {
        return theta < theta_max_ &&
               std::ranges::none_of( pairs_, [&]( const Pair& e ) { return theta >= e.theta && f >= e.f; } );
    }

    // A point's pair with the margins, ( ( 1 - gamma_theta ) theta, f - gamma_phi theta ); the pairs it dominates go.
    void add( double theta, double f )
    {
        const Pair pair{ .theta = ( 1.0 - gamma_theta ) * theta, .f = f - gamma_phi * theta };
        std::erase_if( pairs_, [&]( const Pair& e ) { return e.theta >= pair.theta && e.f >= pair.f; } );
        pairs_.push_back( pair );
    }

    void clear() noexcept { pairs_.clear(); }
    // theta_max lowered to this, where it is higher.
    void cap( double theta_max ) noexcept { theta_max_ = std::min( theta_max_, theta_max ); }
    [[nodiscard]] std::size_t size() const noexcept { return pairs_.size(); }

private:
    struct Pair
    {
        double theta;
        double f;
    };
    std::vector< Pair > pairs_;
    double theta_max_{ std::numeric_limits< double >::infinity() };
};

// The point a step leaves, for the filter: its pair, theta_min, and the step's descent grad f^T p.
struct Here
{
    double theta{ 0.0 };
    double f{ 0.0 };
    double theta_min{ 0.0 };
    double descent{ 0.0 };
};

// How a trial point is taken: refused; for the objective (the switching condition held and f's Armijo condition: the
// filter stays as it was); or for the violation (theta or f lowered enough: the filter gains the point's pair).
enum class Taken : std::uint8_t
{
    Refused,
    Objective,
    Violation
};

// The switching condition at alpha: a nearly feasible point, and a step whose fall of f outweighs the violation.
[[nodiscard]] inline bool switching( const Here& here, double alpha )
{
    return here.theta <= here.theta_min && here.descent < 0.0 &&
           alpha * std::pow( -here.descent, s_phi ) > switching_delta * std::pow( here.theta, s_theta );
}

// A trial point's pair ( theta, f ) at alpha of the step from `here`.
[[nodiscard]] inline Taken take( const Filter& filter, const Here& here, double theta, double f, double alpha )
{
    if ( !std::isfinite( f ) || !std::isfinite( theta ) || !filter.acceptable( theta, f ) )
    {
        return Taken::Refused;
    }
    if ( switching( here, alpha ) )
    {
        return f <= here.f + eta_phi * alpha * here.descent ? Taken::Objective : Taken::Refused;
    }
    // At a feasible point only a fall of f counts: a violation of 0 kept is no fall of it (the publication's steps
    // there always descend on f, ours need not where the bounds' interior point takes them; HS70 took an uphill step,
    // and the pair ( 0, f ) it left in the filter refused every later point).
    const bool lower =
        ( here.theta > 0.0 && theta <= ( 1.0 - gamma_theta ) * here.theta ) || f <= here.f - gamma_phi * here.theta;
    return lower ? Taken::Violation : Taken::Refused;
}

// alpha_min: below it, by the linear models, no step is acceptable.
[[nodiscard]] inline double smallest_step( const Here& here )
{
    if ( !( here.descent < 0.0 ) )
    {
        return gamma_alpha * gamma_theta;
    }
    const double d = -here.descent;
    double alpha = std::min( gamma_theta, gamma_phi * here.theta / d );
    if ( here.theta <= here.theta_min )
    {
        alpha = std::min( alpha, switching_delta * std::pow( here.theta, s_theta ) / std::pow( d, s_phi ) );
    }
    return gamma_alpha * alpha;
}

// What a search along the step needs besides the point: the filter and the point's place for it.
// NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
struct Search
{
    const SparseProblem& problem;
    const Scaling& scaling;
    Kkt& kkt;
    SqpCounters& counters;
    const Filter& filter;
    Here here{};
    int max_halvings{ 30 };
};
// NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

[[nodiscard]] inline Taken judge( const Search& search, const Point& trial, double alpha )
{
    return take( search.filter, search.here, violation( trial ), trial.f, alpha );
}

// A point accepted, whether at the full step, the share of the step taken (a corrected full step: 1), and how.
struct Accepted
{
    Point point;
    bool full{ false };
    double alpha{ 1.0 };
    Taken taken{ Taken::Violation };
};

// Sigma holding the unknowns the QP's answer holds at a bound (on_sides's 1e10 the gradient's size), so that a
// correction of the step keeps them there ((14), (15), (20)); empty where the answer holds none. The corrections (14)
// and the projection (15) solved without the bounds, their least-norm corrections spread over every unknown, and the
// box kept only those that would leave it: from the stall point of CUTEst's READING3 the QP's step held its 3590
// bounds and the corrected point the filter took lifted 760 controls held at theirs by up to 3.2e-3, broke the
// constraints and went below the optimum (one of the filter's excursions near a bang-bang solution).
[[nodiscard]] inline Eigen::VectorXd holding( const Sides& held, Eigen::Index n, double size )
{
    if ( held.size() != n || !( held != 0 ).any() )
    {
        return {};
    }
    return ( held != 0 ).cast< double >().matrix() * ( 1e10 * size );
}

// The correction q with the held unknowns' entries exactly 0 (Sigma leaves them -nu / Sigma).
inline void keep_held( Eigen::VectorXd& q, const Eigen::VectorXd& sigma )
{
    if ( sigma.size() == q.size() )
    {
        q = ( sigma.array() > 0.0 ).select( 0.0, q.array() ).matrix();
    }
}

// docs/algorithm.md (14): the full step's second-order corrections, IPOPT's (up to four): each a Newton step on the
// constraints from the last corrected point by the step's KKT factor, while each cuts the violation by 1 %; the first
// corrected point the filter takes (judged as the full step), or none. One correction (the dense SQP's, (22)) leaves a
// long step's violation second order in its own length: along a direction where the constraints' curvatures cancel in
// the Lagrangian (on a low-thrust transfer, a step 0.36 long) one cut the violation tenfold where the merit needed a
// thousandfold, the step was refused, and the trust region held the steps at a tenth of Newton's (85 iterations).
[[nodiscard]] inline std::optional< Accepted > correct(
    const Search& search, const Point& trial, const Eigen::VectorXd& sigma, int& evaluations )
{
    constexpr int max_corrections = 4;
    const Eigen::Index n = trial.z.size();
    const Point* last = &trial;
    std::optional< Point > corrected;
    for ( int k = 0; k < max_corrections; ++k )
    {
        ++search.counters.corrections;
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero( n + last->c.size() );
        rhs.tail( last->c.size() ) = -last->c;
        Eigen::VectorXd q = search.kkt.solve( rhs ).head( n );
        keep_held( q, sigma );
        Eigen::VectorXd z = ( last->z + q ).cwiseMax( search.scaling.s.lower ).cwiseMin( search.scaling.s.upper );
        auto next = values_at( search.problem, search.scaling, std::move( z ), evaluations );
        if ( !next )
        {
            return std::nullopt;
        }
        if ( const Taken taken = judge( search, *next, 1.0 ); taken != Taken::Refused )
        {
            ++search.counters.corrected;
            return Accepted{ .point = std::move( *next ), .full = true, .taken = taken };
        }
        if ( !( next->c.lpNorm< 1 >() < 0.99 * last->c.lpNorm< 1 >() ) )
        {
            return std::nullopt;
        }
        corrected = std::move( *next );
        last = &*corrected;
    }
    return std::nullopt;
}

// The corrections (14), the held unknowns kept by Sigma's factor and the iteration's ( Sigma 0 ) factored again
// afterwards: the next attempt's QP solves with it.
[[nodiscard]] inline std::optional< Accepted > corrections(
    const Search& search, const Point& trial, const Eigen::VectorXd& sigma, int& evaluations )
{
    if ( !search.kkt.factored() )
    {
        return std::nullopt; // the interior point's refactor broke down
    }
    const Eigen::Index n = trial.z.size();
    if ( sigma.size() != n )
    {
        return correct( search, trial, sigma, evaluations );
    }
    const double delta = search.kkt.delta();
    std::optional< Accepted > out;
    if ( search.kkt.factor( sigma, delta ) )
    {
        out = correct( search, trial, sigma, evaluations );
    }
    (void)search.kkt.factor( Eigen::VectorXd::Zero( n ), delta );
    return out;
}

// docs/algorithm.md (15): the full step projected back onto the constraints by Gauss-Newton, each correction the
// least-norm one by the Jacobian at its point, up to three, while each halves the violation; the first point the
// filter takes (judged as the full step), or none. The step's own corrections (14) solve with the Jacobian where the
// step starts: along a long step of strongly curved constraints they cut the violation by a third each (on a
// low-thrust transfer for the least propellant: 0.063 to 0.013 in four, the merit refusing the step), where a fresh
// Jacobian cuts it quadratically (8.3e-3 to 2.3e-5 in one).
[[nodiscard]] inline std::optional< Accepted > projection(
    const Search& search, const Point& trial, const Eigen::VectorXd& sigma, int& evaluations )
{
    constexpr int max_projections = 3;
    const Eigen::Index n = trial.z.size();
    SparseMatrix identity( n, n );
    identity.setIdentity();
    Point x = trial;
    for ( int k = 0; k < max_projections; ++k )
    {
        ++search.counters.projections;
        ++search.counters.jacobians;
        if ( !add_constraint_jacobian( search.problem, search.scaling, x ) )
        {
            return std::nullopt;
        }
        Kkt kkt{ identity, x.j, &search.counters };
        if ( !kkt.factor( sigma.size() == n ? sigma : Eigen::VectorXd::Zero( n ), 0.0 ) )
        {
            return std::nullopt;
        }
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero( n + x.c.size() );
        rhs.tail( x.c.size() ) = -x.c;
        Eigen::VectorXd q = kkt.solve( rhs ).head( n );
        keep_held( q, sigma );
        Eigen::VectorXd z = ( x.z + q ).cwiseMax( search.scaling.s.lower ).cwiseMin( search.scaling.s.upper );
        auto next = values_at( search.problem, search.scaling, std::move( z ), evaluations );
        if ( !next )
        {
            return std::nullopt;
        }
        if ( const Taken taken = judge( search, *next, 1.0 ); taken != Taken::Refused )
        {
            ++search.counters.projected;
            return Accepted{ .point = std::move( *next ), .full = true, .taken = taken };
        }
        if ( !( next->c.lpNorm< 1 >() < 0.5 * x.c.lpNorm< 1 >() ) )
        {
            return std::nullopt;
        }
        x = std::move( *next );
    }
    return std::nullopt;
}

// (12): alpha halved from 1 until the filter takes the trial point, or below alpha_min, with second-order corrections
// (14) of the full step by the KKT factor and the projection (15); the point accepted, or none.
[[nodiscard]] inline std::optional< Accepted > line_search(
    const Search& search, const Point& at, const Step& qp, int& evaluations )
{
    const Eigen::VectorXd& step = qp.p;
    const double alpha_min = smallest_step( search.here );
    for ( int h = 0; h <= search.max_halvings; ++h )
    {
        const double alpha = std::ldexp( 1.0, -h );
        if ( h > 0 && alpha < alpha_min )
        {
            break;
        }
        auto trial = values_at( search.problem, search.scaling, Eigen::VectorXd{ at.z + alpha * step }, evaluations );
        if ( !trial )
        {
            continue; // a point the problem refuses: a shorter step
        }
        if ( const Taken taken = judge( search, *trial, alpha ); taken != Taken::Refused )
        {
            return Accepted{ .point = std::move( *trial ), .full = h == 0, .alpha = alpha, .taken = taken };
        }
        if ( h == 0 )
        {
            const Eigen::VectorXd sigma = holding( qp.held, step.size(), 1.0 + at.grad.cwiseAbs().maxCoeff() );
            if ( auto corrected = corrections( search, *trial, sigma, evaluations ) )
            {
                return corrected;
            }
            // (15): only from a nearly feasible point, whose step's violation is the constraints' curvature along it (a
            // hundred times the point's); far from feasibility a least-norm projection ignores the objective (on a
            // transfer to a range of eccentricities, the penalty ran away).
            if ( violation( at ) < 0.01 * violation( *trial ) )
            {
                if ( auto projected = projection( search, *trial, sigma, evaluations ) )
                {
                    return projected;
                }
            }
        }
    }
    return std::nullopt;
}

// What the iterations carry: the last inertia correction, the trust region's regularisation and its start (the
// objective gradient's size), the filter and theta_min (12), (13).
struct Progress
{
    double last_delta{ 0.0 };
    double proximal{ 0.0 };
    double beta{ 1.0 };
    // (18): a warm start keeps its Hessian over a full step only while the stationarity falls at least twofold an
    // iteration; a Hessian kept longer is a stale one, and the steps crawl.
    double stationarity{ std::numeric_limits< double >::infinity() }; // at the point before
    bool keep{ false };
    Filter
        filter{}; // NOLINT(readability-redundant-member-init): explicit {} so that designated initialisers may omit it
    double theta_min{ 0.0 };
    // The retries' interior point (10) from the trust region's regularisation (11), once a restoration has failed;
    // the failed restoration's stop, the stall's multipliers and stationarity, and whether a point has been accepted
    // since (where not, a second stall ends there with the stall's answer).
    bool floored{ false };
    SqpStop unrestored{ SqpStop::Stalled };
    Eigen::VectorXd stall_multipliers{}; // NOLINT(readability-redundant-member-init): explicit {} so that designated
                                         // initialisers may omit it
    double stall_stationarity{ 0.0 };
    bool moved{ false };
    // The violation where the last restoration (16) that succeeded left the iterations, and the futile cycles in a row
    // since (futile).
    double restored{ std::numeric_limits< double >::infinity() };
    int futile{ 0 };
    // Whether a step has left its linearised constraints unmet (the KKT system's second block's regularisation then
    // scaled to the multipliers from the next iteration on: Kkt::delta_c_for).
    bool unmet_steps{ false };
    // The bounds the last interior point's answer held, the next QP's first guess (9).
    Sides sides{}; // NOLINT(readability-redundant-member-init): explicit {} so that designated initialisers may omit it
};

// What one iteration ends with: the point accepted (or none), the step taken, or converged; for the report, the
// regularisation and the length of the step taken, and whether the Hessian was evaluated at the point reached.
// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct Outcome
{
    std::optional< Accepted > accepted{};
    Step step{};
    bool done{ false };
    double delta{ 0.0 };
    double length{ 0.0 };
    bool hessian{ false };
    double logged{ 0.0 }; // the log's stationarity at the point the step leaves (logged_stationarity)
};
// NOLINTEND(readability-redundant-member-init)

using Clock = std::chrono::steady_clock;

// The time limit's deadline (the option max_seconds) from a solve's start; none (the clock's end) where it is not
// finite or above a year.
[[nodiscard]] inline Clock::time_point deadline_of( Clock::time_point start, double max_seconds )
{
    if ( !( max_seconds < 3.2e7 ) )
    {
        return Clock::time_point::max();
    }
    return start + std::chrono::duration_cast< Clock::duration >(
                       std::chrono::duration< double >( std::max( max_seconds, 0.0 ) ) );
}

[[nodiscard]] inline bool past( Clock::time_point deadline )
{
    return deadline != Clock::time_point::max() && Clock::now() >= deadline;
}

// The seconds left to the deadline, for an inner solve's own max_seconds; infinity where there is none.
[[nodiscard]] inline double seconds_to( Clock::time_point deadline )
{
    if ( deadline == Clock::time_point::max() )
    {
        return std::numeric_limits< double >::infinity();
    }
    return std::max( std::chrono::duration< double >( deadline - Clock::now() ).count(), 0.0 );
}

// The problem, its scaling and the options, for one iteration.
// NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
struct Context
{
    const SparseProblem& problem;
    const Scaling& scaling;
    const SqpOptions& options;
    Clock::time_point deadline{ Clock::time_point::max() }; // the option max_seconds' (none: the clock's end)
};
// NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

// Whether the step leaves a tenth of a tolerance in its own linearised constraints: the KKT system's second block's
// regularisation was then too large for these multipliers (CUTEst's MPC QPs: 1e-6 left, the tolerance 1e-8), and the
// solve's later systems take it scaled to them (Kkt::delta_c_for).
[[nodiscard]] inline bool leaves_unmet( const Point& at, const Step& step, const Scaling& scaling )
{
    if ( at.c.size() == 0 )
    {
        return false;
    }
    const Eigen::VectorXd linear = at.j * step.p + at.c;
    return ( linear.cwiseAbs().array() > 0.1 * scaling.row.array() * scaling.s.tolerance.array() ).any();
}

// The size of the multipliers the next KKT system is regularised for: the last QP's, once a step has left its
// linearised constraints unmet (leaves_unmet), else none (its second block's 1e-8).
[[nodiscard]] inline double regularised_for( const Progress& progress, const SqpResult& out )
{
    return progress.unmet_steps && out.multipliers.size() > 0 ? out.multipliers.cwiseAbs().maxCoeff() : 0.0;
}

// The bounds' interior point's regularisation to start from (docs/algorithm.md, after (10)): the trust region's (11) on
// a retry at a point that does not meet the constraints, once a restoration (16) has failed (from the first stall on,
// as in LUNOPT 0.5.0, the shorter steps were taken where the restoration would have done better, and the iterations
// of two low-thrust transfers crawled), else none.
// The convergence test's (17) measures at a point with the constraints' multipliers lambda, the bounds' implied by the
// point itself: each row's residual r_j = ( grad f^ + J^T lambda )_j is held by the bound its sign names where that
// bound is finite (r_j > 0 the lower, r_j < 0 the upper), and then counts in the complementarity, r_j times the
// unknown's distance from that bound (the objective's change the bound could still make); else it counts in the
// stationarity, relative to the gradient's size. The verdict's measures in the solver's own unknowns: a slack's row
// carries its inequality's multiplier, so that a multiplier left on an inactive inequality counts there. With the QP's
// own bound multipliers (its answer's), a point was taken for converged where the answer held bounds the point was not
// on (CUTEst's SIPOW1 to 4, ELATTAR, OET4), and inequalities kept multipliers their slacks' rows no longer balanced
// (CUTEst's MPC and LEUVEN QPs: the verdict's complementarity 1e-4 to 6 at their optima).
struct Optimality
{
    double stationarity{ 0.0 };
    double complementarity{ 0.0 }; // on the rows whose unknown is off its bound
    double held{ 0.0 };            // on those whose unknown is on it, within 1e-6 (relative to 1 + its size)
};

[[nodiscard]] inline Optimality optimality_at( const Point& at, const Scales& s, const Eigen::VectorXd& lambda )
{
    const Eigen::VectorXd r = at.grad + at.j.transpose() * lambda;
    Optimality out;
    for ( Eigen::Index j = 0; j < r.size(); ++j )
    {
        const double bound = r[j] > 0.0 ? s.lower[j] : s.upper[j];
        if ( r[j] != 0.0 && std::isfinite( bound ) )
        {
            const double distance = std::fabs( at.z[j] - bound );
            double& into = distance <= 1e-6 * ( 1.0 + std::fabs( bound ) ) ? out.held : out.complementarity;
            into = std::max( into, std::fabs( r[j] ) * distance );
        }
        else
        {
            out.stationarity = std::max( out.stationarity, std::fabs( r[j] ) );
        }
    }
    out.stationarity /= std::max( at.grad.cwiseAbs().maxCoeff(), 1e-12 );
    return out;
}

// The complementarity below which (17) asks for no more on the rows whose unknown is on its bound, where it is what
// the bounds' interior point (10) leaves: ten times the s nu at which it ends; off a bound, relative to the objective's
// size (at most that). Relative to the gradient's size alone, the interior point's products of 1e-10 refused a KKT
// point whose scaled gradient is 5e-4 (CUTEst's LISWET3, ZAMB2); relative to the objective's size alone, a point whose
// objective had grown a millionfold from the start passed with the verdict's complementarity at 0.17 (CUTEst's MPC3).
// Off a bound at 1e-9 alone, a point far from its bounds passed where the objective had fallen 1e15 below its start
// (CUTEst's CHARDIS0); in the objective's own units, the optima of CUTEst's MPC QPs (objectives of 2e7) were refused.
constexpr double complementarity_floor = 1e-9;

// (17) but the constraints: stationary and complementary, by optimality_at.
[[nodiscard]] inline bool kkt_point( const Optimality& o, const Point& at, double optimality )
{
    const double size = optimality * at.grad.cwiseAbs().maxCoeff();
    return o.stationarity <= optimality &&
           o.complementarity <= std::max( size, complementarity_floor * std::min( 1.0, std::fabs( at.f ) ) ) &&
           o.held <= std::max( size, complementarity_floor );
}

// The log's stationarity (docs/algorithm.md section 9): the larger of the stationarity (17) and the complementarity,
// the latter in the former's units (over the gradient's size, or over the floor (17) allows where that is larger), so
// that a row reads at most `optimality` where (17) holds but for the constraints. The stationarity alone read 0
// throughout on a problem whose every unknown has two finite bounds, where (17) counts every residual in the
// complementarity.
[[nodiscard]] inline double logged_stationarity( const Optimality& o, const Point& at, double optimality )
{
    const double size = at.grad.size() > 0 ? at.grad.cwiseAbs().maxCoeff() : 0.0;
    const double off = optimality > 0.0 ? complementarity_floor * std::min( 1.0, std::fabs( at.f ) ) / optimality : 0.0;
    const double on = optimality > 0.0 ? complementarity_floor / optimality : 0.0;
    return std::max(
        { o.stationarity, o.complementarity / std::max( { size, off, 1e-12 } ),
          o.held / std::max( { size, on, 1e-12 } ) } );
}

[[nodiscard]] inline double interior_floor( int attempt, bool met, double proximal, bool floored ) noexcept
{
    return floored && attempt > 0 && !met ? proximal : 0.0;
}

// One iteration: the QP's step with W + max( inertia, proximal ) I, the convergence test (17), the line search; where
// it refuses even a quarter of the step, the regularisation ten times larger and the step again.
[[nodiscard]] inline std::expected< Outcome, Error > iterate(
    const Context& context, Kkt& kkt, double inertia, const Point& at, Progress& g, SqpResult& out )
{
    const Scales& s = context.scaling.s;
    const SqpOptions& options = context.options;
    const Eigen::VectorXd none = Eigen::VectorXd::Zero( at.z.size() );
    const bool met_now = met( at, s );
    Outcome outcome;
    double previous = 0.0; // the last attempt's step length
    for ( int attempt = 0;; ++attempt )
    {
        double delta = std::max( inertia, g.proximal );
        if ( delta > inertia && !kkt.factor( none, delta ) )
        {
            return std::unexpected{ error( "a regularised KKT system without a factor" ) };
        }
        outcome.step = qp_step(
            kkt, delta, interior_floor( attempt, met_now, g.proximal, g.floored ), at, s, out.counters, g.sides );
        outcome.delta = delta;
        const Step& step = outcome.step;
        if ( attempt == 0 )
        {
            const Optimality optimality = optimality_at( at, s, step.lambda );
            out.stationarity = optimality.stationarity;
            outcome.logged = logged_stationarity( optimality, at, options.optimality );
            g.unmet_steps = g.unmet_steps || leaves_unmet( at, step, context.scaling );
            out.multipliers = step.lambda;
            // A short step is convergence (17) only where nothing but the inertia correction shortened it: the trust
            // region's regularisation makes steps short far from an optimum (a low-thrust transfer turning the
            // inclination by 30 degrees).
            const bool short_step =
                std::max( g.proximal, inertia ) == 0.0 && step.p.cwiseAbs().maxCoeff() <= options.step_tolerance;
            outcome.done = met_now && ( short_step || kkt_point( optimality, at, options.optimality ) );
            if ( outcome.done )
            {
                return outcome;
            }
        }
        const double descent = at.grad.dot( step.p );
        // Only where the option is set: with 0 it would take a step that does not descend for convergence.
        if ( options.negligible > 0.0 && met_now &&
             std::fabs( descent ) <= options.negligible * std::max( std::fabs( at.f ), 1.0 ) )
        {
            outcome.done = true; // what the step promises is below the evaluations' resolution
            return outcome;
        }
        // Two halvings while the regularisation shortens the step (11); a full backtracking where it no longer does (a
        // step the linearised constraints ask for, which no regularisation shortens: a transfer from an eccentric
        // start).
        const double length = step.p.cwiseAbs().maxCoeff();
        outcome.length = length;
        const bool shortened = attempt == 0 || length < 0.5 * previous;
        previous = length;
        const Search search{
            .problem = context.problem,
            .scaling = context.scaling,
            .kkt = kkt,
            .counters = out.counters,
            .filter = g.filter,
            .here = { .theta = violation( at ), .f = at.f, .theta_min = g.theta_min, .descent = descent },
            .max_halvings = shortened ? 2 : options.max_halvings
        };
        outcome.accepted = line_search( search, at, step, out.evaluations );
        if ( outcome.accepted || g.proximal > 1e12 * g.beta )
        {
            return outcome;
        }
        // Ten times larger (from none: the objective gradient's size), (11): not at least that size, which skipped the
        // levels between; a step refused at one level and taken at the next lowered it again, and the steps alternated
        // between two lengths ten times apart (on a low-thrust transfer).
        g.proximal = g.proximal > 0.0 ? 10.0 * g.proximal : g.beta;
        ++out.counters.regularised;
    }
}

// The least-squares multipliers at a point: min || grad + J^T lambda ||, by the KKT system with W = I; `held` (the
// bounds a QP's answer holds, or none): over the unknowns it holds at no bound (Sigma large on the others, as the
// corrections (14) hold them: their rows of the stationarity are their bounds' multipliers').
[[nodiscard]] inline Eigen::VectorXd least_squares_multipliers(
    const Point& at, SqpCounters& counters, const Sides& held = {} )
{
    const Eigen::Index n = at.z.size();
    SparseMatrix identity( n, n );
    identity.setIdentity();
    Kkt kkt{ identity, at.j, &counters };
    const Eigen::VectorXd sigma = holding( held, n, 1.0 + at.grad.cwiseAbs().maxCoeff() );
    if ( !kkt.factor( sigma.size() == n ? sigma : Eigen::VectorXd::Zero( n ), 0.0 ) )
    {
        return Eigen::VectorXd::Zero( at.c.size() );
    }
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero( n + at.c.size() );
    rhs.head( n ) = -at.grad;
    return kkt.solve( rhs ).tail( at.c.size() );
}

// (17) with the least-squares multipliers: the point meets the constraints and is stationary with them (no bound's
// multiplier: a point held by a bound is left to the QP's); the stationarity and the multipliers recorded where so. A
// point found so is done without its Hessian (a warm start's second evaluation, half its time).
[[nodiscard]] inline bool stationary( const Point& at, const Scales& s, const SqpOptions& options, SqpResult& out )
{
    if ( !met( at, s ) )
    {
        return false;
    }
    const Eigen::VectorXd lambda = least_squares_multipliers( at, out.counters );
    const Eigen::VectorXd residual = at.grad + at.j.transpose() * lambda;
    const double stationarity = residual.cwiseAbs().maxCoeff() / std::max( at.grad.cwiseAbs().maxCoeff(), 1e-12 );
    if ( !( stationarity <= options.optimality ) )
    {
        return false;
    }
    out.stationarity = stationarity;
    out.multipliers = lambda;
    return true;
}

// After a step accepted: the trust region opened where the step was full; the point's Jacobian; the test (17) before
// the Hessian (true: done); the Hessian there, unless a warm start (18) keeps the start's while the steps are full (a
// replan's iterations at a third of their time).
[[nodiscard]] inline std::expected< bool, Error > advance(
    const SparseProblem& p, const Scaling& scaling, const SqpOptions& options, Outcome& outcome, Progress& progress,
    Curvature& w, SqpResult& out )
{
    if ( !outcome.accepted )
    {
        return std::unexpected{ error( "a step to advance without a point accepted" ) };
    }
    Accepted& accepted = *outcome.accepted;
    if ( accepted.full )
    {
        progress.proximal = progress.proximal < 1e-3 * progress.beta ? 0.0 : progress.proximal / 10.0;
    }
    ++out.counters.jacobians;
    if ( auto jacobian = add_jacobian( p, scaling, accepted.point ); !jacobian )
    {
        return std::unexpected{ jacobian.error() };
    }
    if ( stationary( accepted.point, scaling.s, options, out ) )
    {
        return true;
    }
    const bool falling = out.stationarity < 0.5 * progress.stationarity;
    progress.stationarity = out.stationarity;
    if ( !( progress.keep && accepted.full && falling ) )
    {
        // The weights: the step's QP's multipliers, or (a Hessian that keeps them, section 7) the least-squares ones.
        auto next = hessian_at(
            p, scaling, accepted.point,
            p.weights == HessianWeights::LeastSquares
                ? least_squares_multipliers( accepted.point, out.counters, outcome.step.held )
                : outcome.step.lambda );
        if ( !next )
        {
            return std::unexpected{ next.error() };
        }
        w = std::move( *next );
        outcome.hessian = true;
        ++out.counters.hessians;
    }
    return false;
}

// How a step was taken, in the report: IPOPT's letters.
[[nodiscard]] inline char letter( Taken taken ) noexcept
{
    return taken == Taken::Objective ? 'f' : 'h';
}

// An iteration reported (docs/algorithm.md section 9; into the history, and to the option's callback): the point with
// the step taken from it (none: the last row). NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
struct Report
{
    const SqpOptions& options;
    const Scales& s;
    std::chrono::steady_clock::time_point start;
    Clock::time_point deadline{ Clock::time_point::max() }; // the solve's (max_seconds)

    // `logged`: the log's stationarity of a row without a step (else the step's own; else the result's).
    void operator()(
        const Point& at, const Outcome* step, SqpResult& out, std::optional< double > logged = std::nullopt ) const
    {
        const bool taken = step != nullptr && step->accepted.has_value();
        const SqpIteration it{
            .iteration = out.iterations,
            .objective = at.f * s.objective,
            .infeasibility =
                at.g.size() > 0 ? ( at.g - s.target ).cwiseAbs().cwiseQuotient( s.tolerance ).maxCoeff() : 0.0,
            .stationarity = step != nullptr ? step->logged : logged.value_or( out.stationarity ),
            .step = taken ? step->length : 0.0,
            .alpha = taken ? step->accepted->alpha : 0.0,
            .regularisation = step != nullptr ? step->delta : 0.0,
            .taken = taken ? letter( step->accepted->taken ) : ' ',
            .hessian = taken && step->hessian,
            .evaluations = out.evaluations,
            .seconds = std::chrono::duration< double >( std::chrono::steady_clock::now() - start ).count()
        };
        out.history.push_back( it );
        if ( options.progress )
        {
            options.progress( it );
        }
    }
};
// NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

inline void finish( const Point& at, const Scaling& scaling, SqpResult& out )
{
    const Scales& s = scaling.s;
    out.z = at.z.cwiseProduct( s.variable );
    out.f = at.f * s.objective;
    out.g = at.g;
    out.residual = at.g - s.target;
    out.multipliers = out.multipliers.size() == s.tolerance.size()
                          ? Eigen::VectorXd{ s.objective * out.multipliers.cwiseProduct( scaling.row ) }
                          : Eigen::VectorXd::Zero( s.tolerance.size() );
    out.met = ( out.residual.cwiseAbs().array() <= s.tolerance.array() ).all();
    out.within_bounds = ( at.z.array() >= s.lower.array() ).all() && ( at.z.array() <= s.upper.array() ).all();
}

// How a solve runs: the main iterations, with the feasibility restoration (16); or a restoration's, without one (its
// linearisation is always consistent), which may end as soon as its point is `enough` for the main iterations
// (acceptable to their filter (12), the violation lowered by a tenth), and whose own violation stays below `theta_max`
// (a tenth of the main iterations' at the stall; above it the elastic constraints no longer hold the violation its
// objective counts, and its progress means nothing. With the filter's ceiling (13) alone its iterations, whose Hessian
// has none of the constraints' curvature, let those constraints go to 1e7 tolerances and stalled: a low-thrust
// transfer of three phases, up, a coast and down).
// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct Inner
{
    bool restorable{ true };
    std::function< bool( const Eigen::VectorXd& ) > enough{};
    double theta_max{ std::numeric_limits< double >::infinity() };
    // The feasibility search's (19): its iterations end, stalled, where this many accepted in a row lower its objective
    // by less than flat_fall of it (none where 0).
    int flat_steps{ 0 };
};

// The least fall of the objective, relative to it, that counts as progress for Inner::flat_steps: at a stationary point
// of the violation's least squares that does not meet the constraints, the search's steps went on being taken (each an
// Armijo fall below the objective's rounding, its trust region still on, so no short step ended it) until its budget
// was spent: 190 iterations of steps of 5e-15 on two contradictory equations.
constexpr double flat_fall = 1e-10;
// NOLINTEND(readability-redundant-member-init)

[[nodiscard]] inline std::expected< SqpResult, Error > solve(
    const SparseProblem& p, const Eigen::VectorXd& z, const SqpOptions& options, const Inner& inner );

// docs/algorithm.md (16): the elastic problem of the feasibility restoration, after IPOPT's (Wächter and Biegler 2006,
// section 3.3; rebuilt from the publication). The unknowns ( x, v, w ),
//
//   min  sum_i r_i ( v_i + w_i ) + zeta / 2 || ( x - x_r ) / scale ||^2   s.t.  g( x ) - v + w = target,  v, w >= 0,
//
// with the Hessian of its Lagrangian by Gauss and Newton (the proximity's alone; below); x's bounds the problem's, r
// the main iterations' constraint factors (so that the sum is the violation their filter counts), x_r the point where
// they stalled. Its linearisation is consistent where the problem's is not, and it starts feasible: v and w the start's
// violations, in units of 1 / r.
constexpr double restoration_proximity = 1e-3; // zeta

[[nodiscard]] inline SparseProblem restoration_problem(
    const SparseProblem& p, const Scaling& scaling, const Point& at )
{
    const Scales& s = scaling.s;
    const Eigen::Index n = at.z.size();
    const Eigen::Index m = at.g.size();
    const Eigen::VectorXd xr = at.z.cwiseProduct( s.variable );
    const Eigen::VectorXd row = scaling.row;
    const Eigen::VectorXd scale = s.variable;
    SparseProblem r{ .variables = p.variables, .constraints = p.constraints };
    r.variables.reserve( static_cast< std::size_t >( n + 2 * m ) );
    for ( const char* side : { "v", "w" } )
    {
        for ( Eigen::Index i = 0; i < m; ++i )
        {
            r.variables.push_back(
                Variable{ .name = std::format( "{}:{}", side, p.constraints[static_cast< std::size_t >( i )].name ),
                          .scale = 1.0 / row[i],
                          .lower = 0.0 } );
        }
    }
    r.objective = [n, m, xr, row, scale]( const Eigen::VectorXd& u ) -> std::expected< ObjectiveValue, Error >
    {
        const Eigen::VectorXd d = ( u.head( n ) - xr ).cwiseQuotient( scale );
        ObjectiveValue out{ .f = row.dot( u.segment( n, m ) + u.tail( m ) ) +
                                 0.5 * restoration_proximity * d.squaredNorm(),
                            .gradient = Eigen::VectorXd( n + 2 * m ) };
        out.gradient.head( n ) = restoration_proximity * d.cwiseQuotient( scale );
        out.gradient.segment( n, m ) = row;
        out.gradient.tail( m ) = row;
        return out;
    };
    r.values = [&p, n, m]( const Eigen::VectorXd& u ) -> std::expected< Eigen::VectorXd, Error >
    {
        auto g = p.values( Eigen::VectorXd{ u.head( n ) } );
        if ( !g )
        {
            return std::unexpected{ g.error() };
        }
        return Eigen::VectorXd{ *g - u.segment( n, m ) + u.tail( m ) };
    };
    r.derivatives = [&p, n, m]( const Eigen::VectorXd& u ) -> std::expected< SparseEvaluation, Error >
    {
        auto e = p.derivatives( Eigen::VectorXd{ u.head( n ) } );
        if ( !e )
        {
            return std::unexpected{ e.error() };
        }
        std::vector< Triplet > entries;
        entries.reserve( static_cast< std::size_t >( e->jacobian.nonZeros() + 2 * m ) );
        for ( Eigen::Index k = 0; k < e->jacobian.outerSize(); ++k )
        {
            for ( SparseMatrix::InnerIterator it( e->jacobian, k ); it; ++it )
            {
                entries.emplace_back( it.row(), it.col(), it.value() );
            }
        }
        for ( Eigen::Index i = 0; i < m; ++i )
        {
            entries.emplace_back( i, n + i, -1.0 );
            entries.emplace_back( i, n + m + i, 1.0 );
        }
        SparseMatrix jacobian( m, n + 2 * m );
        jacobian.setFromTriplets( entries.begin(), entries.end() );
        return SparseEvaluation{ .g = Eigen::VectorXd{ e->g - u.segment( n, m ) + u.tail( m ) },
                                 .jacobian = std::move( jacobian ) };
    };
    // The Gauss-Newton form: the proximity's curvature alone, without the constraints'. Every direction of x is free in
    // the elastic problem (v and w take up any change), so with the constraints' curvature, indefinite, it must be made
    // positive on all of x, and the inertia correction that did so held the steps at 1e-4 of a scale (CUTEst's HS97);
    // on the stalls of CUTEst's problems this form solves 13 where the exact one solves 10, with a third of its
    // time-outs.
    r.hessian = [n, m, scale](
                    const Eigen::VectorXd& /*u*/, double sigma,
                    const Eigen::VectorXd& /*y*/ ) -> std::expected< SparseMatrix, Error >
    {
        std::vector< Triplet > entries;
        entries.reserve( static_cast< std::size_t >( n ) );
        for ( Eigen::Index j = 0; j < n; ++j )
        {
            entries.emplace_back( j, j, sigma * restoration_proximity / ( scale[j] * scale[j] ) );
        }
        SparseMatrix out( n + 2 * m, n + 2 * m );
        out.setFromTriplets( entries.begin(), entries.end() );
        return out;
    };
    return r;
}

// What a restoration ends with: the point the main iterations resume from, or why they stop.
// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct Restored
{
    std::optional< Point > point{};
    SqpStop stop{ SqpStop::Stalled };
};
// NOLINTEND(readability-redundant-member-init)

inline void add_counters( SqpCounters& to, const SqpCounters& from )
{
    to.jacobians += from.jacobians;
    to.hessians += from.hessians;
    to.factors += from.factors;
    to.factor_seconds += from.factor_seconds;
    to.inertia += from.inertia;
    to.interior += from.interior;
    to.predicted += from.predicted;
    to.crossed += from.crossed;
    to.corrections += from.corrections;
    to.corrected += from.corrected;
    to.projections += from.projections;
    to.projected += from.projected;
    to.regularised += from.regularised;
    to.fallbacks += from.fallbacks;
    to.fallback_iterations += from.fallback_iterations;
}

// docs/algorithm.md (16): the restoration from the point where the main iterations stalled. Its iterations count
// against theirs and are reported with them (marked); its answer is theirs to resume from where it lowers the violation
// they count by a tenth at least, else they stop: infeasible where it converged (a stationary point of the violation),
// out of iterations where they ran out, stalled where it stalled or failed. The answer must be acceptable to the main
// iterations' filter (12) (which holds the stall's pair); where it is not, the filter is emptied but for that pair.
// NOLINTNEXTLINE(misc-no-recursion): one level deep, the restoration's own solve does not restore
[[nodiscard]] inline Restored restore(
    const SparseProblem& p, const Scaling& scaling, const Point& at, Filter& filter, const SqpOptions& options,
    Clock::time_point deadline, SqpResult& out )
{
    const Scales& s = scaling.s;
    const Eigen::Index n = at.z.size();
    const Eigen::Index m = at.g.size();
    const SparseProblem r = restoration_problem( p, scaling, at );
    Eigen::VectorXd u( n + 2 * m );
    u.head( n ) = at.z.cwiseProduct( s.variable );
    const Eigen::VectorXd defect = at.g - s.target;
    u.segment( n, m ) = defect.cwiseMax( 0.0 );
    u.tail( m ) = ( -defect ).cwiseMax( 0.0 );
    SqpOptions inner = options;
    inner.max_iterations = options.max_iterations - out.iterations;
    inner.max_seconds = seconds_to( deadline );
    inner.warm = false;
    inner.objective_scale = 0.0;
    const int base = out.iterations;
    inner.progress = [&options, base]( const SqpIteration& it )
    {
        if ( options.progress )
        {
            SqpIteration marked = it;
            marked.iteration += base;
            marked.restoration = true;
            options.progress( marked );
        }
    };
    ++out.counters.restorations;
    const double theta = violation( at );
    const auto enough = [&]( const Point& x ) { return violation( x ) <= 0.9 * theta; };
    // It returns as soon as its point is enough for the main iterations and their filter (12) takes it (IPOPT's rule;
    // run to its own convergence, it solved one CUTEst problem fewer).
    const Inner how{ .restorable = false,
                     .enough =
                         [&]( const Eigen::VectorXd& x )
                     {
                         Eigen::VectorXd y =
                             x.head( n ).cwiseQuotient( s.variable ).cwiseMax( s.lower ).cwiseMin( s.upper );
                         auto next = values_at( p, scaling, std::move( y ), out.evaluations );
                         return next && enough( *next ) && filter.acceptable( violation( *next ), next->f );
                     },
                     .theta_max = 0.1 * theta };
    auto result = solve( r, u, inner, how );
    if ( !result )
    {
        return {};
    }
    out.iterations += result->iterations;
    out.evaluations += result->evaluations;
    out.counters.restoration_iterations += result->iterations;
    add_counters( out.counters, result->counters );
    for ( SqpIteration it : result->history )
    {
        it.iteration += base;
        it.restoration = true;
        out.history.push_back( it );
    }
    Eigen::VectorXd z = result->z.head( n ).cwiseQuotient( s.variable ).cwiseMax( s.lower ).cwiseMin( s.upper );
    auto next = values_at( p, scaling, std::move( z ), out.evaluations );
    if ( next && enough( *next ) )
    {
        if ( !filter.acceptable( violation( *next ), next->f ) )
        {
            filter.clear();
            filter.add( theta, at.f );
        }
        return Restored{ .point = std::move( *next ) };
    }
    switch ( result->stop )
    {
    case SqpStop::Converged:
        return Restored{ .stop = SqpStop::Infeasible };
    case SqpStop::Iterations:
        return Restored{ .stop = SqpStop::Iterations };
    default:
        return Restored{ .stop = SqpStop::Stalled };
    }
}

// A futile cycle (16): the iterations stalled at a violation no lower than the last restoration left them (they gave
// back what it gained), and this restoration ends no more than a tenth below the last one's violation, nor a tenfold
// below the stall's. On an infeasible problem the iterations trade the violation for the objective after each
// restoration, and the restorations end where the last one did: on two equations without a real solution, five times
// from 1.42 to 0.995 and back, after which the solve ended stalled (281 iterations). On feasible problems that cycle
// the restorations end lower each time (CUTEst's CAMSHAPE, DISCS, by a sixth to a half) or close the stall's violation
// by orders of magnitude (SMMPSF, MESH: from the filter's ceiling 1e-2 to 1e-10, dozens of times, before they
// converge). True at the second futile cycle in a row: the solve is infeasible. The last restoration's violation
// updated.
[[nodiscard]] inline bool futile( Progress& progress, double stall, double restored ) noexcept
{
    const bool none = stall >= progress.restored && restored >= 0.9 * progress.restored && restored >= 0.1 * stall;
    progress.futile = none ? progress.futile + 1 : 0;
    progress.restored = restored;
    return progress.futile >= 2;
}

// An infeasible solve's answer: the restoration's (16) where its violation is lower than the stall's (with its
// Jacobian, and the least-squares multipliers there), else the stall's. False: the iterations stop.
[[nodiscard]] inline std::expected< bool, Error > infeasible_at(
    const SparseProblem& p, const Scaling& scaling, std::optional< Point > answer, Point& at, SqpResult& out )
{
    if ( !answer || !( violation( *answer ) < violation( at ) ) )
    {
        return false;
    }
    ++out.counters.jacobians;
    if ( auto jacobian = add_jacobian( p, scaling, *answer ); !jacobian )
    {
        return std::unexpected{ jacobian.error() };
    }
    at = std::move( *answer );
    out.multipliers = least_squares_multipliers( at, out.counters );
    out.stationarity = optimality_at( at, scaling.s, out.multipliers ).stationarity;
    return false;
}

// Where no step is acceptable: stalled where the constraints are met (or in a restoration, which does not restore);
// else the restoration (16), the point's pair in the filter (12) first, then the main iterations afresh from its
// answer (its Jacobian, its Hessian with the least-squares multipliers there, the trust region as at a cold start).
// Where the first restoration fails, the iterations go on from the stall instead, the interior point floored (10);
// where a later one fails, they stop.
// True: they go on from `at`; false: they stop, the reason in `out`.
// NOLINTNEXTLINE(misc-no-recursion): one level deep, the restoration's own solve does not restore
[[nodiscard]] inline std::expected< bool, Error > after_stall(
    const Context& context, bool restorable, Point& at, Curvature& w, Progress& progress, SqpResult& out )
{
    const SparseProblem& p = context.problem;
    const Scaling& scaling = context.scaling;
    if ( !restorable || met( at, scaling.s ) )
    {
        out.stop = SqpStop::Stalled; // no step acceptable
        return false;
    }
    if ( progress.floored && !progress.moved )
    {
        // Stalled again where the restoration failed (it would fail again): the stall's answer (the iterations from the
        // trust region's start left other multipliers; CUTEst's MSS2: the stationarity 3e-3 for 6e-7).
        out.stop = progress.unrestored;
        out.multipliers = progress.stall_multipliers;
        out.stationarity = progress.stall_stationarity;
        return false;
    }
    progress.filter.add( violation( at ), at.f );
    const double stall = violation( at );
    Restored restored = restore( p, scaling, at, progress.filter, context.options, context.deadline, out );
    if ( restored.point && futile( progress, stall, violation( *restored.point ) ) )
    {
        out.stop = SqpStop::Infeasible;
        return infeasible_at( p, scaling, std::move( restored.point ), at, out );
    }
    if ( !restored.point && ( progress.floored || restored.stop == SqpStop::Iterations ) )
    {
        out.stop = restored.stop;
        return false;
    }
    if ( !restored.point )
    {
        // Where the restoration fails, the iterations go on from the stall with the retries' interior point (10) from
        // the trust region's regularisation (11), which shortens a step with active bounds or slacks; the trust region
        // from its start (from the stalled iteration's own, one CUTEst problem fewer was solved). Where the restoration
        // succeeds, the iterations go on from its answer (below).
        progress.floored = true;
        progress.unrestored = restored.stop;
        progress.stall_multipliers = out.multipliers;
        progress.stall_stationarity = out.stationarity;
        progress.moved = false;
        progress.proximal = progress.beta;
        progress.keep = false;
        return true;
    }
    at = std::move( *restored.point );
    ++out.counters.jacobians;
    if ( auto jacobian = add_jacobian( p, scaling, at ); !jacobian )
    {
        return std::unexpected{ jacobian.error() };
    }
    ++out.counters.hessians;
    auto fresh = hessian_at( p, scaling, at, least_squares_multipliers( at, out.counters ) );
    if ( !fresh )
    {
        return std::unexpected{ fresh.error() };
    }
    w = std::move( *fresh );
    progress.proximal = progress.beta;
    progress.keep = false;
    progress.stationarity = std::numeric_limits< double >::infinity();
    return true;
}

// (13): the filter and theta_min from the start's violation.
inline void filter_from( Progress& progress, const Point& at, double theta_max )
{
    const double theta = violation( at );
    progress.filter = Filter{ std::min( ceiling( theta ), theta_max ) };
    progress.theta_min = 1e-4 * std::max( 1.0, theta );
}

// (12), (13): the point accepted becomes the iterations' (the filter gains the pair of the point left where the step
// was taken for the violation; theta_max follows the least violation reached).
inline void move_to( Progress& progress, Point& at, Accepted& accepted )
{
    if ( accepted.taken != Taken::Objective )
    {
        progress.filter.add( violation( at ), at.f );
    }
    at = std::move( accepted.point );
    progress.filter.cap( ceiling( violation( at ) ) );
    progress.moved = true;
}

// A restoration's point enough for its main iterations (16).
[[nodiscard]] inline bool enough_for( const Inner& inner, const Point& at, const Scales& s )
{
    return inner.enough && inner.enough( at.z.cwiseProduct( s.variable ) );
}

// How the iterations end at the point an accepted step reached (none: they go on): converged by (17), or (a
// restoration's, a search's) at a point enough for its caller; stalled after the search's flat steps
// (Inner::flat_steps: no feasible point within its reach), `flat` counting them (the objective `before` the step).
[[nodiscard]] inline std::optional< SqpStop > ended(
    bool done, const Inner& inner, const Point& at, const Scales& s, double before, int& flat )
{
    if ( done || enough_for( inner, at, s ) )
    {
        return SqpStop::Converged;
    }
    flat = at.f > before - ( flat_fall * std::fabs( before ) ) ? flat + 1 : 0;
    if ( inner.flat_steps > 0 && flat >= inner.flat_steps )
    {
        return SqpStop::Stalled;
    }
    return std::nullopt;
}

// The start: the problem's scaling (the objective's from z), the first point with its Jacobian and the constraints'
// factors (3), and the Hessian there with the least-squares multipliers.
struct Start
{
    Scaling scaling;
    Point at;
    Curvature w;
};

[[nodiscard]] inline std::expected< Start, Error > start(
    const SparseProblem& p, const Eigen::VectorXd& z, const SqpOptions& options, SqpResult& out )
{
    const auto n = static_cast< Eigen::Index >( p.unknowns() );
    if ( n == 0 || z.size() != n || !p.objective || !p.values || !p.derivatives || !p.hessian )
    {
        return std::unexpected{ error(
            std::format( "{} unknowns and a start of {} values, and every function of the problem", n, z.size() ) ) };
    }
    auto scaled = scaling_of( p );
    if ( !scaled )
    {
        return std::unexpected{ scaled.error() };
    }
    Scaling& scaling = *scaled;
    Scales& s = scaling.s;
    const Eigen::VectorXd zs = z.cwiseQuotient( s.variable ).cwiseMax( s.lower ).cwiseMin( s.upper );
    const auto scale = sqp_impl::objective_scale( p.objective, zs.cwiseProduct( s.variable ), options );
    if ( !scale )
    {
        return std::unexpected{ scale.error() };
    }
    s.objective = *scale;
    auto first = values_at( p, scaling, zs, out.evaluations );
    if ( !first )
    {
        return std::unexpected{ first.error() };
    }
    Point at = std::move( *first );
    ++out.counters.jacobians;
    if ( auto jacobian = add_jacobian( p, scaling, at ); !jacobian )
    {
        return std::unexpected{ jacobian.error() };
    }
    rescale( scaling, at );
    ++out.counters.hessians;
    auto w = hessian_at( p, scaling, at, least_squares_multipliers( at, out.counters ) );
    if ( !w )
    {
        return std::unexpected{ w.error() };
    }
    return Start{ .scaling = std::move( scaling ), .at = std::move( at ), .w = std::move( *w ) };
}

// NOLINTNEXTLINE(misc-no-recursion): one level deep, the restoration's own solve does not restore
// The feasibility fallback (docs/algorithm.md section 4, (19), (20)): a solve once feasible never ends worse than its
// best feasible point, and one that met none seeks a feasible point from the start, the objective ignored. Where the
// iterations end without converging: from the best feasible point they met, or else from a feasible point sought from
// the start alone, iterations that keep the constraints met, each trial point of the QP's step corrected back onto
// them and judged by the objective alone.

// The best feasible point met (scaled), with its stationarity and its QP's multipliers where known.
// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct Feasible
{
    Eigen::VectorXd z{};
    double f{ std::numeric_limits< double >::infinity() };
    double stationarity{ std::numeric_limits< double >::infinity() };
    Eigen::VectorXd lambda{}; // its QP's multipliers
};
// NOLINTEND(readability-redundant-member-init)

// Whether a feasible point with objective f and stationarity `stationarity` is better than `best`: a lower objective,
// or where the two differ by less than the optimality tolerance (relative to the objective's size, at least 1), the
// more stationary.
[[nodiscard]] inline bool better( double f, double stationarity, const Feasible& best, double optimality )
{
    const double tie = optimality * std::max( std::fabs( best.f ), 1.0 );
    return f < best.f - tie || ( f <= best.f + tie && stationarity < best.stationarity );
}

// The best feasible point met (better), with its stationarity and its QP's multipliers where known. By the objective
// alone, the iterations near CUTEst's LUKVLI17's optimum (moving along a flat face of its objective) left a point of
// stationarity 1e-7 for others 1e-9 lower whose stationarity was 1e-2.
inline void keep_best(
    std::optional< Feasible >& best, const Point& at, const Scales& s, double stationarity,
    const Eigen::VectorXd& lambda, double optimality )
{
    if ( met( at, s ) && ( !best || better( at.f, stationarity, *best, optimality ) ) )
    {
        best = Feasible{ .z = at.z, .f = at.f, .stationarity = stationarity, .lambda = lambda };
    }
}

// The violation's least squares (19), the objective ignored: min 1/2 || ( g( x ) - target ) / tolerance ||^2 within the
// bounds, by the problem's Jacobian (the Gauss-Newton Hessian J^T D^2 J, D the tolerances' reciprocals).
[[nodiscard]] inline SparseProblem feasibility_problem( const SparseProblem& p )
{
    const auto m = static_cast< Eigen::Index >( p.equations() );
    const auto n = static_cast< Eigen::Index >( p.unknowns() );
    Eigen::VectorXd target( m );
    Eigen::VectorXd weight( m );
    for ( Eigen::Index i = 0; i < m; ++i )
    {
        target[i] = p.constraints[static_cast< std::size_t >( i )].target;
        weight[i] = 1.0 / p.constraints[static_cast< std::size_t >( i )].tolerance;
    }
    SparseProblem out{ .variables = p.variables };
    out.objective = [&p, target, weight]( const Eigen::VectorXd& x ) -> std::expected< ObjectiveValue, Error >
    {
        auto e = p.derivatives( x );
        if ( !e )
        {
            return std::unexpected{ e.error() };
        }
        const Eigen::VectorXd r = ( e->g - target ).cwiseProduct( weight );
        return ObjectiveValue{ .f = 0.5 * r.squaredNorm(),
                               .gradient = e->jacobian.transpose() * r.cwiseProduct( weight ) };
    };
    out.values = []( const Eigen::VectorXd& ) -> std::expected< Eigen::VectorXd, Error >
    { return Eigen::VectorXd( 0 ); };
    out.derivatives = [n]( const Eigen::VectorXd& ) -> std::expected< SparseEvaluation, Error >
    { return SparseEvaluation{ .g = Eigen::VectorXd( 0 ), .jacobian = SparseMatrix( 0, n ) }; };
    out.hessian = [&p, weight,
                   n]( const Eigen::VectorXd& x, double sigma,
                       const Eigen::VectorXd& /*y*/ ) -> std::expected< SparseMatrix, Error >
    {
        auto e = p.derivatives( x );
        if ( !e )
        {
            return std::unexpected{ e.error() };
        }
        // J^T D^2 J's lower triangle, row by row.
        const Eigen::SparseMatrix< double, Eigen::RowMajor > rows = e->jacobian;
        std::vector< Triplet > t;
        std::vector< std::pair< Eigen::Index, double > > held;
        for ( Eigen::Index i = 0; i < rows.outerSize(); ++i )
        {
            held.clear();
            for ( Eigen::SparseMatrix< double, Eigen::RowMajor >::InnerIterator it( rows, i ); it; ++it )
            {
                held.emplace_back( it.col(), it.value() * weight[i] );
            }
            for ( const auto& [a, va] : held )
            {
                for ( const auto& [b, vb] : held )
                {
                    if ( a >= b )
                    {
                        t.emplace_back( a, b, sigma * va * vb );
                    }
                }
            }
        }
        SparseMatrix h( n, n );
        h.setFromTriplets( t.begin(), t.end() );
        return h;
    };
    return out;
}

// A point within its bounds pushed off them (19), as IPOPT pushes its start (Wachter and Biegler 2006, section 3.6):
// each unknown at least min( kappa max( 1, |bound| ), kappa ( upper - lower ) ) inside a finite bound, kappa = 10^-2;
// a fixed unknown as it is.
[[nodiscard]] inline Eigen::VectorXd pushed_inside(
    Eigen::VectorXd z, const Eigen::VectorXd& lower, const Eigen::VectorXd& upper )
{
    constexpr double kappa = 1e-2;
    for ( Eigen::Index j = 0; j < z.size(); ++j )
    {
        const double l = lower[j];
        const double u = upper[j];
        if ( !( l < u ) )
        {
            continue;
        }
        const double range = kappa * ( u - l ); // infinite where either bound is
        if ( std::isfinite( l ) )
        {
            z[j] = std::max( z[j], l + std::min( kappa * std::max( 1.0, std::abs( l ) ), range ) );
        }
        if ( std::isfinite( u ) )
        {
            z[j] = std::min( z[j], u - std::min( kappa * std::max( 1.0, std::abs( u ) ), range ) );
        }
    }
    return z;
}

// A feasibility search's iteration's violation, as the report has the main iterations' (the constraints' residuals over
// their tolerances): the search's own objective is half their squared Euclidean norm, which it has no constraints to
// report beside (its rows said 0); its root, an upper bound of their largest, which those rows hold.
[[nodiscard]] inline double search_violation( const SqpIteration& it ) noexcept
{
    return std::sqrt( 2.0 * std::max( it.objective, 0.0 ) );
}

// One search of the feasibility search (19) from a start (scaled) within a budget of iterations: its answer (scaled)
// where it meets the constraints, or none; its iterations counted and kept in the history.
// NOLINTNEXTLINE(misc-no-recursion): one level deep, the search's own solve has no fallback
[[nodiscard]] inline std::optional< Eigen::VectorXd > search_from(
    const SparseProblem& p, const SparseProblem& least, const Scaling& scaling, const SqpOptions& options,
    const Eigen::VectorXd& start, int budget, Clock::time_point deadline, SqpResult& out )
{
    const Scales& s = scaling.s;
    SqpOptions inner = options;
    inner.warm = false;
    inner.objective_scale = 0.0;
    inner.fallback = false;
    inner.max_iterations = budget;
    inner.max_seconds = seconds_to( deadline );
    // No short step ends it: near a zero violation the step that closes it is as short as the violation (HS 71: 1.2e-10
    // of a tolerance of 1e-10 left by a step below 1e-9); it ends where the constraints are met.
    inner.step_tolerance = 0.0;
    const int base = out.iterations;
    inner.progress = [&options, base]( const SqpIteration& it )
    {
        if ( options.progress )
        {
            SqpIteration marked = it;
            marked.iteration += base;
            marked.fallback = true;
            marked.infeasibility = search_violation( it );
            options.progress( marked );
        }
    };
    const auto meets = [&]( const Eigen::VectorXd& x )
    {
        auto g = p.values( x );
        return g && ( ( *g - s.target ).cwiseAbs().array() <= s.tolerance.array() ).all();
    };
    const Inner how{ .restorable = false, .enough = meets, .flat_steps = 5 };
    auto result = solve( least, start.cwiseProduct( s.variable ), inner, how );
    if ( !result )
    {
        return std::nullopt;
    }
    out.iterations += result->iterations;
    out.evaluations += result->evaluations;
    out.counters.fallback_iterations += result->iterations;
    add_counters( out.counters, result->counters );
    // Its iterations kept in the history as they were reported, marked and numbered on (they were reported and not
    // kept before 0.15).
    for ( SqpIteration it : result->history )
    {
        it.iteration += base;
        it.fallback = true;
        it.infeasibility = search_violation( it );
        out.history.push_back( it );
    }
    Eigen::VectorXd z = result->z.cwiseQuotient( s.variable ).cwiseMax( s.lower ).cwiseMin( s.upper );
    if ( !meets( z.cwiseProduct( s.variable ) ) )
    {
        return std::nullopt;
    }
    return z;
}

// A feasible point sought from the start alone (scaled) (19), or none: from the start pushed off its bounds, then,
// where that finds none, from the start as given, within one budget of at least a hundred iterations (the main
// iterations' limit may have been what ended them, and the search is what the fallback's guarantee rests on). On a
// bound where the constraints' derivatives vanish along the unknown (CUTEst's LOOTSMA, a square on 0; FLETCHER) the
// start is a stationary point of the violation that the search's Gauss-Newton steps cannot leave; from a pushed start a
// stiff problem's search crawled where the start's own found a feasible point (CUTEst's TENBARS3).
// NOLINTNEXTLINE(misc-no-recursion): one level deep, the search's own solve has no fallback
[[nodiscard]] inline std::optional< Eigen::VectorXd > find_feasible(
    const SparseProblem& p, const Scaling& scaling, const SqpOptions& options, const Eigen::VectorXd& z0,
    Clock::time_point deadline, SqpResult& out )
{
    const Scales& s = scaling.s;
    const SparseProblem least = feasibility_problem( p );
    const int budget = std::max( options.max_iterations, 100 );
    const int begun = out.iterations;
    const Eigen::VectorXd pushed = pushed_inside( z0, s.lower, s.upper );
    if ( auto z = search_from( p, least, scaling, options, pushed, budget, deadline, out ) )
    {
        return z;
    }
    const int left = budget - ( out.iterations - begun );
    if ( pushed == z0 || left <= 0 || past( deadline ) )
    {
        return std::nullopt;
    }
    return search_from( p, least, scaling, options, z0, left, deadline, out );
}

// The point corrected back onto the constraints (20): least-norm Gauss-Newton corrections from fresh Jacobians, the
// bounds the QP held kept, up to eight while each halves the violation; the point once it meets them, or none.
[[nodiscard]] inline std::optional< Point > onto_constraints(
    const SparseProblem& p, const Scaling& scaling, Point x, const Eigen::VectorXd& sigma, SqpCounters& counters,
    int& evaluations )
{
    const Eigen::Index n = x.z.size();
    SparseMatrix identity( n, n );
    identity.setIdentity();
    for ( int k = 0; k < 8 && !met( x, scaling.s ); ++k )
    {
        ++counters.projections;
        ++counters.jacobians;
        if ( !add_constraint_jacobian( p, scaling, x ) )
        {
            return std::nullopt;
        }
        Kkt kkt{ identity, x.j, &counters };
        if ( !kkt.factor( sigma.size() == n ? sigma : Eigen::VectorXd::Zero( n ), 0.0 ) )
        {
            return std::nullopt;
        }
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero( n + x.c.size() );
        rhs.tail( x.c.size() ) = -x.c;
        Eigen::VectorXd q = kkt.solve( rhs ).head( n );
        keep_held( q, sigma );
        Eigen::VectorXd z = ( x.z + q ).cwiseMax( scaling.s.lower ).cwiseMin( scaling.s.upper );
        auto next = values_at( p, scaling, std::move( z ), evaluations );
        if ( !next || !( next->c.lpNorm< 1 >() < 0.5 * x.c.lpNorm< 1 >() ) )
        {
            return std::nullopt;
        }
        x = std::move( *next );
    }
    if ( !met( x, scaling.s ) )
    {
        return std::nullopt;
    }
    return x;
}

// What the feasibility-keeping iterations end with: their last point (feasible), its QP's multipliers and stationarity,
// and whether the test (17) passed there.
struct Kept
{
    Point at;
    Eigen::VectorXd lambda;
    double stationarity{ 0.0 };
    bool converged{ false };
};

// The feasibility-keeping iterations from a feasible point (scaled): the QP's step (the Hessian at the QP's last
// multipliers, the inertia correction alone), the test (17) by its multipliers, then the step's trial points (20),
// halved from 1, each corrected back onto the constraints and taken on an Armijo fall of the objective alone.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one loop, its search and its test
[[nodiscard]] inline std::expected< Kept, Error > keep_feasible(
    const SparseProblem& p, const Scaling& scaling, const SqpOptions& options, const Eigen::VectorXd& z, int budget,
    const Report& report, SqpResult& out )
{
    const Scales& s = scaling.s;
    auto first = values_at( p, scaling, z, out.evaluations );
    if ( !first )
    {
        return std::unexpected{ first.error() };
    }
    Point x = std::move( *first );
    ++out.counters.jacobians;
    if ( auto j = add_jacobian( p, scaling, x ); !j )
    {
        return std::unexpected{ j.error() };
    }
    Eigen::VectorXd lambda = least_squares_multipliers( x, out.counters );
    Kept kept{ .at = x, .lambda = lambda };
    double last_delta = 0.0;
    Sides sides;
    for ( int k = 0; k < budget && !past( report.deadline ); ++k )
    {
        ++out.counters.hessians;
        auto w = hessian_at( p, scaling, x, lambda );
        if ( !w )
        {
            return std::unexpected{ w.error() };
        }
        std::optional< Kkt > system;
        const auto inertia = factor_system( system, *w, x.j, &out.counters, 0.0, last_delta );
        if ( !inertia )
        {
            return std::unexpected{ inertia.error() };
        }
        if ( !system )
        {
            return std::unexpected{ error( "a KKT system not made" ) };
        }
        Kkt& kkt = *system;
        double delta = *inertia;
        const Step step = qp_step( kkt, delta, 0.0, x, s, out.counters, sides );
        const Optimality optimality = optimality_at( x, s, step.lambda );
        const double logged = logged_stationarity( optimality, x, options.optimality );
        kept.stationarity = optimality.stationarity;
        kept.lambda = step.lambda;
        const bool converged = kkt_point( optimality, x, options.optimality );
        if ( converged || step.p.cwiseAbs().maxCoeff() <= options.step_tolerance )
        {
            kept.converged = converged;
            break;
        }
        const double descent = x.grad.dot( step.p );
        const Eigen::VectorXd sigma = holding( step.held, step.p.size(), 1.0 + x.grad.cwiseAbs().maxCoeff() );
        std::optional< Point > taken;
        for ( int h = 0; h <= options.max_halvings && !taken; ++h )
        {
            const double alpha = std::ldexp( 1.0, -h );
            auto trial = values_at(
                p, scaling, Eigen::VectorXd{ ( x.z + alpha * step.p ).cwiseMax( s.lower ).cwiseMin( s.upper ) },
                out.evaluations );
            if ( !trial )
            {
                continue; // a point the problem refuses: a shorter step
            }
            auto onto = onto_constraints( p, scaling, std::move( *trial ), sigma, out.counters, out.evaluations );
            const double fall = descent < 0.0 ? 1e-4 * alpha * descent : 0.0;
            if ( onto && onto->f < x.f + fall )
            {
                taken = std::move( onto );
            }
        }
        ++out.iterations;
        ++out.counters.fallback_iterations;
        if ( !taken )
        {
            break; // no fall along the corrected step: the last feasible point is the answer
        }
        x = std::move( *taken );
        ++out.counters.jacobians;
        if ( auto j = add_jacobian( p, scaling, x ); !j )
        {
            return std::unexpected{ j.error() };
        }
        lambda = step.lambda;
        kept.at = x;
        out.stationarity = kept.stationarity;
        report( x, nullptr, out, logged );
        if ( !out.history.empty() )
        {
            out.history.back().fallback = true;
        }
    }
    kept.at = x;
    return kept;
}

// The fallback where the iterations ended without converging (docs/algorithm.md section 4): an answer that meets the
// constraints stays, "feasible" (CUTEst's MPC QPs: stalled at their optima, where the keeping iterations ran a limit of
// 300 s out). Else the answer is replaced by the feasibility-keeping iterations' (20) (converged, or "feasible" at
// their last point) from the best feasible point met, or from a feasible point sought from z0 (19); where none is
// found, the iterations' own answer stays. The search and the keeping share one budget, the solve's iterations (at
// least 100), so that a fallback at most doubles a solve.
// NOLINTNEXTLINE(misc-no-recursion): one level deep, the search's own solve has no fallback
[[nodiscard]] inline std::expected< void, Error > fallback(
    const SparseProblem& p, const Scaling& scaling, const SqpOptions& options, const Eigen::VectorXd& z0,
    const std::optional< Feasible >& best, const Report& report, Point& at, SqpResult& out )
{
    if ( met( at, scaling.s ) )
    {
        // An answer that meets the constraints stays, unless the iterations met a better feasible point, which then
        // answers with its QP's multipliers (CUTEst's LUKVLI17 stalled at a point of stationarity 5e-3 after one of
        // 1e-7 whose objective was the same to nine digits).
        if ( best && best->lambda.size() > 0 &&
             better(
                 best->f, best->stationarity, Feasible{ .z = at.z, .f = at.f, .stationarity = out.stationarity },
                 options.optimality ) )
        {
            auto there = values_at( p, scaling, best->z, out.evaluations );
            if ( there && add_jacobian( p, scaling, *there ) )
            {
                ++out.counters.jacobians;
                at = std::move( *there );
                out.multipliers = best->lambda;
                out.stationarity = best->stationarity;
            }
        }
        out.stop = SqpStop::Feasible;
        return {};
    }
    ++out.counters.fallbacks;
    const int begun = out.iterations;
    std::optional< Eigen::VectorXd > from;
    if ( best )
    {
        from = best->z;
    }
    else
    {
        from = find_feasible( p, scaling, options, z0, report.deadline, out );
    }
    if ( !from )
    {
        return {};
    }
    const int budget = std::max( options.max_iterations, 100 ) - ( out.iterations - begun );
    auto kept = keep_feasible( p, scaling, options, *from, std::max( budget, 0 ), report, out );
    if ( !kept )
    {
        return std::unexpected{ kept.error() };
    }
    at = std::move( kept->at );
    out.multipliers = kept->lambda;
    out.stationarity = kept->stationarity;
    out.converged = kept->converged;
    out.stop = SqpStop::Feasible;
    if ( kept->converged )
    {
        out.stop = SqpStop::Converged;
    }
    else if ( past( report.deadline ) )
    {
        out.stop = SqpStop::Time;
    }
    return {};
}

// The answer at the time limit (the option max_seconds): the best feasible point met, with its QP's multipliers (else
// the least-squares ones there), where the last point does not meet the constraints or is worse; stop "time".
[[nodiscard]] inline std::expected< void, Error > at_time_limit(
    const SparseProblem& p, const Scaling& scaling, const SqpOptions& options, const std::optional< Feasible >& best,
    Point& at, SqpResult& out )
{
    out.stop = SqpStop::Time;
    if ( !best || ( met( at, scaling.s ) &&
                    !better(
                        best->f, best->stationarity, Feasible{ .z = at.z, .f = at.f, .stationarity = out.stationarity },
                        options.optimality ) ) )
    {
        return {};
    }
    auto there = values_at( p, scaling, best->z, out.evaluations );
    if ( !there )
    {
        return std::unexpected{ there.error() };
    }
    ++out.counters.jacobians;
    if ( auto j = add_jacobian( p, scaling, *there ); !j )
    {
        return std::unexpected{ j.error() };
    }
    at = std::move( *there );
    out.multipliers = best->lambda.size() > 0 ? best->lambda : least_squares_multipliers( at, out.counters );
    out.stationarity = best->stationarity;
    return {};
}

// The iterations' end where they did not converge: the point where they ran out reported, then the fallback ((19),
// (20)) for a solve that may (not the restoration's nor the feasibility search's).
// NOLINTNEXTLINE(misc-no-recursion): one level deep, the search's own solve has no fallback
[[nodiscard]] inline std::expected< void, Error > not_converged(
    const SparseProblem& p, const Eigen::VectorXd& z, const SqpOptions& options, const Inner& inner,
    const Scaling& scaling, const std::optional< Feasible >& best, const Report& report, Point& at, SqpResult& out )
{
    if ( out.converged )
    {
        return {};
    }
    if ( past( report.deadline ) )
    {
        out.stop = SqpStop::Time; // also where a restoration cut by the deadline ended the iterations
    }
    if ( out.iterations >= options.max_iterations )
    {
        report( at, nullptr, out ); // the point where the iterations ran out
    }
    if ( out.stop == SqpStop::Time )
    {
        // The restoration's and the feasibility search's own answers are their callers' to judge.
        return inner.restorable ? at_time_limit( p, scaling, options, best, at, out ) : std::expected< void, Error >{};
    }
    if ( !inner.restorable || !options.fallback )
    {
        return {};
    }
    const Scales& s = scaling.s;
    const Eigen::VectorXd z0 = z.cwiseQuotient( s.variable ).cwiseMax( s.lower ).cwiseMin( s.upper );
    return fallback( p, scaling, options, z0, best, report, at, out );
}

// Whether the iterations go on: their limit not reached, nor the time limit's deadline.
[[nodiscard]] inline bool going_on( const SqpResult& out, const SqpOptions& options, Clock::time_point deadline )
{
    return out.iterations < options.max_iterations && !past( deadline );
}

// The restoration's and the feasibility search's own solves neither restore nor fall back: one level deep.
// NOLINTNEXTLINE(misc-no-recursion): one level deep
inline std::expected< SqpResult, Error > solve(
    const SparseProblem& p, const Eigen::VectorXd& z, const SqpOptions& options, const Inner& inner )
{
    namespace impl = detail::sparse_sqp_impl;
    const auto clock = std::chrono::steady_clock::now();
    SqpResult out;
    auto started = impl::start( p, z, options, out );
    if ( !started )
    {
        return std::unexpected{ started.error() };
    }
    const impl::Scaling& scaling = started->scaling;
    const impl::Scales& s = scaling.s;
    impl::Point& at = started->at;
    auto w = std::expected< Curvature, Error >{ std::move( started->w ) };
    impl::Progress progress{ .beta = std::max( at.grad.cwiseAbs().maxCoeff(), 1e-4 ) };
    progress.proximal = options.warm ? 0.0 : progress.beta;
    progress.keep = options.warm;
    impl::filter_from( progress, at, inner.theta_max );
    const auto deadline = impl::deadline_of( clock, options.max_seconds );
    const impl::Report report{ .options = options, .s = s, .start = clock, .deadline = deadline };
    std::optional< impl::Feasible > best; // the fallback's start: the best feasible point met
    impl::keep_best( best, at, s, std::numeric_limits< double >::infinity(), {}, options.optimality );
    int flat = 0; // the accepted iterations in a row whose objective fell by less than flat_fall of it
    for ( ; impl::going_on( out, options, deadline ); ++out.iterations )
    {
        const double multipliers = impl::regularised_for( progress, out );
        std::optional< impl::Kkt > system;
        const auto inertia = impl::factor_system( system, *w, at.j, &out.counters, multipliers, progress.last_delta );
        if ( !inertia )
        {
            return std::unexpected{ inertia.error() };
        }
        if ( !system )
        {
            return std::unexpected{ impl::error( "a KKT system not made" ) };
        }
        impl::Kkt& kkt = *system;
        out.counters.inertia += static_cast< int >( *inertia > 0.0 );
        auto outcome = impl::iterate(
            { .problem = p, .scaling = scaling, .options = options, .deadline = deadline }, kkt, *inertia, at, progress,
            out );
        // The point's stationarity is known now (the test (17) at its QP's step): the best feasible point's tie-break.
        impl::keep_best( best, at, s, out.stationarity, out.multipliers, options.optimality );
        if ( !outcome )
        {
            return std::unexpected{ outcome.error() };
        }
        if ( outcome->done )
        {
            out.converged = true;
            out.stop = SqpStop::Converged;
            report( at, nullptr, out, outcome->logged );
            break;
        }
        if ( !outcome->accepted )
        {
            report( at, &*outcome, out );
            const auto resumed = impl::after_stall(
                { .problem = p, .scaling = scaling, .options = options, .deadline = deadline }, inner.restorable, at,
                *w, progress, out );
            if ( !resumed )
            {
                return std::unexpected{ resumed.error() };
            }
            if ( !*resumed )
            {
                break;
            }
            continue;
        }
        const double here = out.stationarity; // (17) at the point the step leaves: its row's
        const auto done = impl::advance( p, scaling, options, *outcome, progress, *w, out );
        if ( !done )
        {
            return std::unexpected{ done.error() };
        }
        const double there = out.stationarity; // at the point reached, where the test (17) found it stationary
        out.stationarity = here;
        report( at, &*outcome, out );
        const double before = at.f;
        impl::move_to( progress, at, *outcome->accepted );
        impl::keep_best( best, at, s, std::numeric_limits< double >::infinity(), {}, options.optimality );
        // Converged, or (a restoration's) a point enough for the main iterations: its purpose; or the search's flat
        // steps. Where not converged, the test (17) left the stationarity as it was (there == here).
        if ( const auto end = impl::ended( *done, inner, at, s, before, flat ) )
        {
            out.stationarity = there;
            out.converged = *done;
            ++out.iterations;
            out.stop = *end;
            report( at, nullptr, out );
            break;
        }
    }
    if ( auto ended = impl::not_converged( p, z, options, inner, scaling, best, report, at, out ); !ended )
    {
        return std::unexpected{ ended.error() };
    }
    impl::finish( at, scaling, out );
    return out;
}

// (2): the problem with its unknowns left at scale 1 whose start (within their bounds) is at least `from` in size
// scaled by that size (the option scale_large_starts); none where no unknown is, the problem then solved as it is.
[[nodiscard]] inline std::optional< SparseProblem > large_starts_scaled(
    const SparseProblem& p, const Eigen::VectorXd& z, double from )
{
    std::optional< SparseProblem > out;
    if ( !( from < std::numeric_limits< double >::infinity() ) ||
         z.size() != static_cast< Eigen::Index >( p.unknowns() ) )
    {
        return out;
    }
    for ( std::size_t j = 0; j < p.variables.size(); ++j )
    {
        const Variable& v = p.variables[j];
        const double size =
            std::fabs( std::fmax( v.lower, std::fmin( z[static_cast< Eigen::Index >( j )], v.upper ) ) );
        if ( v.scale != 1.0 || !( size >= from ) || !std::isfinite( size ) )
        {
            continue;
        }
        if ( !out )
        {
            out = p;
        }
        out->variables[j].scale = size;
    }
    return out;
}

} // namespace detail::sparse_sqp_impl

// Minimises the problem's objective subject to its constraints and bounds, from z (projected onto the bounds; the
// unknowns of large starts scaled first, docs/algorithm.md (2)); where the iterations stall at a point that does not
// meet the constraints, a feasibility restoration (16); where they end without converging, the feasibility fallback
// ((19), (20)).
[[nodiscard]] inline std::expected< SqpResult, Error > minimise_sparse(
    const SparseProblem& p, const Eigen::VectorXd& z, const SqpOptions& options = {} )
{
#ifdef LUNOPT_BENCH_SOLVER
    if ( auto other = lunopt_bench::solve( p, z, options ) )
    {
        return std::move( *other );
    }
#endif
    const detail::sparse_sqp_impl::FactorsScope factors{ options };
    if ( const auto scaled = detail::sparse_sqp_impl::large_starts_scaled( p, z, options.scale_large_starts ) )
    {
        return detail::sparse_sqp_impl::solve( *scaled, z, options, {} );
    }
    return detail::sparse_sqp_impl::solve( p, z, options, {} );
}

} // namespace lunopt
