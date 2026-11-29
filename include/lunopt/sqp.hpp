// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The dense SQP (docs/algorithm.md section 5): a sequential quadratic programme for
//
//   min f( z )   subject to   g( z ) = g*   (each within its tolerance),   l <= z <= u                          (1)
//
// dense, for tens of unknowns. In the scaled unknowns z^ = z / scale, constraints c = ( g - g* ) / tolerance and
// objective f^ = f / objective_scale, each iteration solves the QP (6) with B in place of W
//
//   min_p  grad f^T p + 1/2 p^T B p   s.t.   J^ p = -c,   l^ - z^ <= p <= u^ - z^
//
// (qp.hpp; where the linearised targets cannot be met within the bounds, its step is the one of least violation),
// with B a damped BFGS approximation of the Lagrangian's Hessian (21) (Powell's damping, B_0 = beta I with beta the
// size of the objective's scaled gradient, so that a first step in the constraints' null space is about one scale;
// reset where it stops being positive definite), then searches along p on the exact penalty (22)
//
//   phi( z ) = f^( z ) + mu || c( z ) ||_1,   phi( z + alpha p ) <= phi( z ) + eta alpha D,
//   D = grad f^T p + mu ( || c + J^ p ||_1 - || c ||_1 ),   eta = 1e-4,
//
// alpha halved from 1, with mu raised (never lowered) to at least twice the largest multiplier and so that D < 0,
// and one second-order correction (the least-norm step back onto the constraints) when the full step is refused.
// Converged (17): every target within its tolerance and the step at most `step_tolerance` in scales, or the scaled
// stationarity || B p ||_inf = || grad f^ + J^T lambda - nu ||_inf at most `optimality` times the scaled gradient's
// size. The Jacobian comes from the problem's evaluation (by hand, or by AD: ad.hpp); no second derivatives.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/QR>

#include "lunopt/dense.hpp"
#include "lunopt/error.hpp"
#include "lunopt/qp.hpp"

namespace lunopt
{

// f( z ) and its gradient.
// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct ObjectiveValue
{
    double f{ 0.0 };
    Eigen::VectorXd gradient{};
};
// NOLINTEND(readability-redundant-member-init)

using Objective = std::function< std::expected< ObjectiveValue, Error >( const Eigen::VectorXd& z ) >;

// The linear objective f( z ) = c^T z (an l1 norm by split unknowns, for instance: | x | as s+ + s- with weight 1).
[[nodiscard]] inline Objective linear_objective( Eigen::VectorXd c )
{
    return [c = std::move( c )]( const Eigen::VectorXd& z ) -> std::expected< ObjectiveValue, Error >
    { return ObjectiveValue{ .f = c.dot( z ), .gradient = c }; };
}

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
// The sparse SQP's report (docs/algorithm.md section 9, as IPOPT's and WORHP's logs give them): one iteration. The
// point's objective (as the problem gives it), its infeasibility (the largest constraint's violation over its
// tolerance: 1 or less is met) and its stationarity (17, relative); the step from it: its length (the largest
// component, in the unknowns' scales), the share of it the line search took (1 the full step; 0 none: the last row,
// converged or stopped) and how its filter (12) took it ('f' for the objective, 'h' for the violation, IPOPT's letters;
// ' ' none; the l1 merit's penalty until LUNOPT 0.4.0), the regularisation of the KKT system (the inertia correction
// (8) or the trust region's (11), the larger); whether the Hessian was evaluated anew at the point the step reached (a
// warm start (18) keeps the start's); the evaluations so far and the seconds since the solve began.
struct SqpIteration
{
    int iteration{ 0 };
    double objective{ 0.0 };
    double infeasibility{ 0.0 };
    double stationarity{ 0.0 };
    double step{ 0.0 };
    double alpha{ 0.0 };
    double regularisation{ 0.0 };
    char taken{ ' ' };
    bool hessian{ false };
    int evaluations{ 0 };
    double seconds{ 0.0 };
    bool restoration{ false }; // an iteration of the feasibility restoration (16)
    bool fallback{ false };    // an iteration of the feasibility fallback (19), (20)
};

// The report's heading and one iteration's line, for a solver's log (a caller's, the tests').
[[nodiscard]] inline std::string sqp_heading()
{
    return " iter        objective  infeasible  stationary      step     alpha  regularised  H  evals     time";
}

[[nodiscard]] inline std::string_view sqp_marker( const SqpIteration& it )
{
    if ( it.restoration )
    {
        return "  restoration";
    }
    return it.fallback ? "  fallback" : "";
}

[[nodiscard]] inline std::string sqp_line( const SqpIteration& it )
{
    return std::format(
        "{:5}  {:15.8e}  {:10.2e}  {:10.2e}  {:8.2e}  {:6.4f} {:1}  {:11.2e}  {:1}  {:5}  {:6.2f} s{}", it.iteration,
        it.objective, it.infeasibility, it.stationarity, it.step, it.alpha, it.taken, it.regularisation,
        it.hessian ? "*" : "", it.evaluations, it.seconds, sqp_marker( it ) );
}

// The sparse SQP's KKT factor (SqpOptions::kkt_factor): LUNOPT's supernodal LDL^T (sparse_ldlt.hpp), Eigen's
// SimplicialLDLT, or the former for systems of at least 20 000 rows and the latter below (Auto): on small systems the
// supernodal factor's fronts are a few columns wide and Eigen's is as fast or faster, on large ones the supernodal one
// is about twice as fast on one thread and runs on threads.
enum class KktFactor : std::uint8_t
{
    Auto,
    Supernodal,
    Simplicial
};

struct SqpOptions
{
    int max_iterations{ 200 };
    int max_halvings{ 30 };
    double optimality{ 1e-6 };     // (17): the scaled stationarity, relative to the scaled gradient's size
    double step_tolerance{ 1e-9 }; // (17): a step this small, in units of the unknowns' scales, is no step
    double objective_scale{ 0.0 }; // f is divided by it; 0: | f | at the start, 1 where that is 0
    // (2), the sparse SQP only: an unknown left at scale 1 whose start (within its bounds) is at least this in size
    // takes that size as its scale; infinity: never. An unknown of 7e5 at scale 1 moved about 5 an iteration where the
    // objective is linear along it, the static regularisation (7) then a trust region (CUTEst's HYDROELS).
    double scale_large_starts{ 1e5 };
    // (17): a point that meets the constraints is done when its step's predicted decrease of the merit is below this
    // share of the merit, where the evaluations cannot resolve more (propagated finite burns, for instance: targets
    // scaled by tolerances of 1e-8 rad from propagations to 1e-12 leave the merit 1e-9 of noise, and a step taken in
    // that noise spoils the quasi-Newton matrix); 0: off, for exact problems.
    double negligible{ 0.0 };
    // (18), the sparse SQP only: the start is a neighbouring problem's solution (the warm start of a problem solved
    // again after a small change). The trust region starts open, and the Hessian of the start is kept while the steps
    // are taken in full.
    bool warm{ false };
    // The sparse SQP only: where the iterations end without converging, the feasibility fallback (the best feasible
    // point met kept, else a feasible point sought from the start (19); then iterations that keep the constraints met
    // (20)), so that a solve once feasible never ends worse than its best feasible point.
    bool fallback{ true };
    // The sparse SQP only: the time limit in seconds, from the solve's start. Its iterations end at the first one begun
    // after it (an iteration under way is finished), the restoration's and the fallback's with them; the answer is the
    // best feasible point met where the last point does not meet the constraints or is worse, stop "time". Infinity:
    // none.
    double max_seconds{ std::numeric_limits< double >::infinity() };
    // The sparse SQP only: called with each iteration as it ends (SqpIteration); none: quiet.
    std::function< void( const SqpIteration& ) > progress{};
    // The sparse SQP only: the KKT system's factor (docs/algorithm.md (7); KktFactor), and the supernodal factor's
    // threads (0: the machine's hardware threads); the answer is the same for any number of threads.
    KktFactor kkt_factor{ KktFactor::Auto };
    int threads{ 1 };
};

// Why a solve stopped (docs/algorithm.md section 4; a benchmark's run that is not solved is sorted by it). An error
// returned in place of a result (an evaluation refused at the start, a KKT system without a factor of the right
// inertia) is the error's.
enum class SqpStop : std::uint8_t
{
    Converged,  // (17)
    Iterations, // the options' max_iterations
    Stalled,    // no step acceptable: no fall of the dense SQP's merit (22), none the sparse SQP's filter (12) takes
    Infeasible, // the sparse SQP's restoration (16) lowers the violation no further: locally infeasible
    Feasible,   // the sparse SQP's fallback (19), (20): not converged, at its best feasible point
    Time,       // the sparse SQP's max_seconds: at its best feasible point met, where it met one
};

[[nodiscard]] constexpr std::string_view stop_name( SqpStop stop ) noexcept
{
    switch ( stop )
    {
    case SqpStop::Converged:
        return "converged";
    case SqpStop::Iterations:
        return "iterations";
    case SqpStop::Stalled:
        return "stalled";
    case SqpStop::Infeasible:
        return "infeasible";
    case SqpStop::Feasible:
        return "feasible";
    case SqpStop::Time:
        return "time";
    }
    return "unknown";
}

// What a sparse solve did besides its iterations and its evaluations of the values (for a benchmark's record; the dense
// SQP leaves them 0): the derivatives' evaluations, the KKT factors (each inertia trial and each interior point's
// iteration one) and their seconds, the iterations whose factor needed an inertia correction (8), the QP steps the
// bounds' interior point (10) took, the second-order corrections (14) and the projections (15) computed and the full
// steps either gave, the trust region's (11) raises; the feasibility restorations (16) and their iterations (counted in
// the result's iterations too; their work in the other counters).
struct SqpCounters
{
    int jacobians{ 0 };
    int hessians{ 0 };
    int factors{ 0 };
    double factor_seconds{ 0.0 };
    int inertia{ 0 };
    int interior{ 0 };
    int predicted{ 0 }; // (9): QPs answered on the last QP's active bounds, without the interior point
    int crossed{ 0 };   // (10): interior points ended on the active bounds they had found, by one factor (9)
    int corrections{ 0 };
    int corrected{ 0 };
    int projections{ 0 };
    int projected{ 0 };
    int regularised{ 0 };
    int restorations{ 0 };
    int restoration_iterations{ 0 };
    int fallbacks{ 0 };           // (19), (20): solves that fell back
    int fallback_iterations{ 0 }; // their iterations, the feasibility search's included
};

struct SqpResult
{
    Eigen::VectorXd z{};
    double f{ 0.0 };
    Eigen::VectorXd g{};
    Eigen::VectorXd residual{};    // g - target
    Eigen::VectorXd multipliers{}; // lambda: grad f + J^T lambda - nu = 0, nu the bounds'
    double stationarity{ 0.0 };    // (17), the last iteration's, relative
    int iterations{ 0 };
    int evaluations{ 0 };
    bool met{ false };       // every constraint within its tolerance
    bool converged{ false }; // (17)
    bool within_bounds{ false };
    std::vector< SqpIteration > history{}; // the sparse SQP's iterations, as reported
    SqpStop stop{ SqpStop::Iterations };
    SqpCounters counters{};
};
// NOLINTEND(readability-redundant-member-init)

namespace detail::sqp_impl
{

[[nodiscard]] inline Error error( std::string message )
{
    return Error{ "lunopt.sqp", std::move( message ) };
}

// One point: the scaled unknowns with the problem's values there.
struct Point
{
    Eigen::VectorXd z;    // scaled
    double f{ 0.0 };      // scaled
    Eigen::VectorXd grad; // scaled
    Eigen::VectorXd c;    // ( g - target ) / tolerance
    Eigen::MatrixXd j;    // dc / dz^
    Eigen::VectorXd g;    // unscaled
};

struct Scales
{
    Eigen::VectorXd variable;
    Eigen::VectorXd target;
    Eigen::VectorXd tolerance;
    Eigen::VectorXd lower; // scaled
    Eigen::VectorXd upper; // scaled
    double objective{ 1.0 };
};

template< class Problem >
[[nodiscard]] std::expected< Scales, Error > scales_of( const Problem& p )
{
    const auto n = static_cast< Eigen::Index >( p.unknowns() );
    const auto m = static_cast< Eigen::Index >( p.equations() );
    Scales s{ .variable = Eigen::VectorXd( n ),
              .target = Eigen::VectorXd( m ),
              .tolerance = Eigen::VectorXd( m ),
              .lower = Eigen::VectorXd( n ),
              .upper = Eigen::VectorXd( n ) };
    for ( Eigen::Index j = 0; j < n; ++j )
    {
        const Variable& v = p.variables[static_cast< std::size_t >( j )];
        if ( !( v.scale > 0.0 ) || !( v.lower <= v.upper ) )
        {
            return std::unexpected{ error( std::format( "unknown '{}': a positive scale, lower <= upper", v.name ) ) };
        }
        s.variable[j] = v.scale;
        s.lower[j] = v.lower / v.scale;
        s.upper[j] = v.upper / v.scale;
    }
    for ( Eigen::Index i = 0; i < m; ++i )
    {
        const Constraint& c = p.constraints[static_cast< std::size_t >( i )];
        if ( !( c.tolerance > 0.0 ) )
        {
            return std::unexpected{ error( std::format( "constraint '{}': a positive tolerance", c.name ) ) };
        }
        s.target[i] = c.target;
        s.tolerance[i] = c.tolerance;
    }
    return s;
}

[[nodiscard]] inline std::expected< Point, Error > evaluate(
    const DenseProblem& p, const Objective& objective, const Scales& s, Eigen::VectorXd z, int& evaluations )
{
    const Eigen::VectorXd x = z.cwiseProduct( s.variable );
    auto e = p.evaluate( x );
    ++evaluations;
    if ( !e )
    {
        return std::unexpected{ e.error() };
    }
    auto f = objective( x );
    if ( !f )
    {
        return std::unexpected{ f.error() };
    }
    if ( !e->g.allFinite() || !e->jacobian.allFinite() || !std::isfinite( f->f ) || !f->gradient.allFinite() )
    {
        return std::unexpected{ error( "the problem gave a value that is not finite" ) };
    }
    Point out{ .z = std::move( z ),
               .f = f->f / s.objective,
               .grad = f->gradient.cwiseProduct( s.variable ) / s.objective,
               .c = ( e->g - s.target ).cwiseQuotient( s.tolerance ),
               .j = s.tolerance.cwiseInverse().asDiagonal() * e->jacobian * s.variable.asDiagonal(),
               .g = std::move( e->g ) };
    return out;
}

[[nodiscard]] inline double merit( const Point& x, double mu )
{
    return x.f + mu * x.c.lpNorm< 1 >();
}

// (21): the damped BFGS update of b with the step s and the change y of the Lagrangian's gradient; b is reset to its
// start where the update leaves it without a Cholesky factor.
inline void bfgs( Eigen::MatrixXd& b, const Eigen::VectorXd& s, Eigen::VectorXd y, double beta )
{
    const Eigen::VectorXd bs = b * s;
    const double sbs = s.dot( bs );
    if ( !( sbs > 0.0 ) )
    {
        return;
    }
    const double sy = s.dot( y );
    if ( sy < 0.2 * sbs )
    {
        const double theta = 0.8 * sbs / ( sbs - sy );
        y = theta * y + ( 1.0 - theta ) * bs;
    }
    b += y * y.transpose() / s.dot( y ) - bs * bs.transpose() / sbs;
    b = 0.5 * ( b + b.transpose() );
    if ( Eigen::LLT< Eigen::MatrixXd >( b ).info() != Eigen::Success )
    {
        b = beta * Eigen::MatrixXd::Identity( b.rows(), b.cols() );
    }
}

// The least-norm step from y back onto the linearised constraints, within the bounds: the second-order correction.
[[nodiscard]] inline Eigen::VectorXd correction( const Point& at, const Point& trial, const Scales& s )
{
    const Eigen::VectorXd q = -at.j.completeOrthogonalDecomposition().solve( trial.c );
    return ( trial.z + q ).cwiseMax( s.lower ).cwiseMin( s.upper ) - trial.z;
}

// The objective's scale: the option's, else | f | at the start, 1 where that is 0.
[[nodiscard]] inline std::expected< double, Error > objective_scale(
    const Objective& objective, const Eigen::VectorXd& x, const SqpOptions& options )
{
    if ( options.objective_scale > 0.0 )
    {
        return options.objective_scale;
    }
    auto f0 = objective( x );
    if ( !f0 )
    {
        return std::unexpected{ f0.error() };
    }
    return std::abs( f0->f ) > 0.0 ? std::abs( f0->f ) : 1.0;
}

// (22): the penalty raised to twice the largest multiplier and so that the step descends.
[[nodiscard]] inline double penalty(
    double mu, const QpResult& qp, const Point& at, const Eigen::MatrixXd& b, double fall )
{
    mu = std::max( mu, 2.0 * ( qp.lambda.size() > 0 ? qp.lambda.cwiseAbs().maxCoeff() : 0.0 ) );
    if ( fall > 0.0 )
    {
        mu = std::max( mu, 2.0 * ( at.grad.dot( qp.p ) + 0.5 * qp.p.dot( b * qp.p ) ) / fall );
    }
    return mu;
}

// What a search along the step needs besides the point.
struct Search
{
    const DenseProblem* problem{ nullptr };
    const Objective* objective{ nullptr };
    const Scales* scales{ nullptr };
    double mu{ 0.0 };
    double slope{ 0.0 }; // D of (22)
    int max_halvings{ 30 };
};

// (22): alpha halved from 1 until the penalty falls enough, with one second-order correction of the full step; the
// point accepted, or none.
[[nodiscard]] inline std::expected< std::optional< Point >, Error > line_search(
    const Search& search, const Point& at, const Eigen::VectorXd& step, int& evaluations )
{
    constexpr double eta = 1e-4;
    const double before = merit( at, search.mu );
    const double descent = std::min( search.slope, 0.0 );
    double alpha = 1.0;
    for ( int h = 0; h <= search.max_halvings; ++h, alpha /= 2.0 )
    {
        auto trial = evaluate(
            *search.problem, *search.objective, *search.scales, Eigen::VectorXd{ at.z + alpha * step }, evaluations );
        if ( !trial )
        {
            continue; // a point the problem refuses (outside its model's domain: burns that overlap): a shorter step
        }
        if ( merit( *trial, search.mu ) <= before + eta * alpha * descent )
        {
            return std::optional< Point >{ std::move( *trial ) };
        }
        if ( h == 0 )
        {
            // The second-order correction: the full step brought back onto the constraints.
            const Eigen::VectorXd soc = correction( at, *trial, *search.scales );
            auto corrected = evaluate(
                *search.problem, *search.objective, *search.scales, Eigen::VectorXd{ trial->z + soc }, evaluations );
            if ( corrected && merit( *corrected, search.mu ) <= before + eta * descent )
            {
                return std::optional< Point >{ std::move( *corrected ) };
            }
        }
    }
    return std::optional< Point >{};
}

// The result at the last point, in the problem's units.
inline void finish( const Point& at, const Scales& s, SqpResult& out )
{
    out.z = at.z.cwiseProduct( s.variable );
    out.f = at.f * s.objective;
    out.g = at.g;
    out.residual = at.g - s.target;
    out.multipliers = out.multipliers.size() == s.tolerance.size()
                          ? Eigen::VectorXd{ s.objective * out.multipliers.cwiseQuotient( s.tolerance ) }
                          : Eigen::VectorXd::Zero( s.tolerance.size() );
    out.met = ( out.residual.cwiseAbs().array() <= s.tolerance.array() ).all();
    out.within_bounds = ( at.z.array() >= s.lower.array() ).all() && ( at.z.array() <= s.upper.array() ).all();
}

} // namespace detail::sqp_impl

// Minimises `objective` over the problem's unknowns subject to its constraints and bounds, from z (projected onto
// the bounds).
[[nodiscard]] inline std::expected< SqpResult, Error > minimise(
    const DenseProblem& p, const Objective& objective, const Eigen::VectorXd& z, const SqpOptions& options = {} )
{
    namespace impl = detail::sqp_impl;
    const auto n = static_cast< Eigen::Index >( p.unknowns() );
    if ( n == 0 || z.size() != n || !objective || !p.evaluate )
    {
        return std::unexpected{ impl::error( std::format( "{} unknowns and a start of {} values", n, z.size() ) ) };
    }
    auto scales = impl::scales_of( p );
    if ( !scales )
    {
        return std::unexpected{ scales.error() };
    }
    impl::Scales& s = *scales;
    SqpResult out;
    const Eigen::VectorXd zs = z.cwiseQuotient( s.variable ).cwiseMax( s.lower ).cwiseMin( s.upper );
    const auto scale = impl::objective_scale( objective, zs.cwiseProduct( s.variable ), options );
    if ( !scale )
    {
        return std::unexpected{ scale.error() };
    }
    s.objective = *scale;
    auto first = impl::evaluate( p, objective, s, zs, out.evaluations );
    if ( !first )
    {
        return std::unexpected{ first.error() };
    }
    impl::Point at = std::move( *first );
    const double beta = std::max( at.grad.cwiseAbs().maxCoeff(), 1e-4 );
    Eigen::MatrixXd b = beta * Eigen::MatrixXd::Identity( n, n );
    impl::Search search{ .problem = &p, .objective = &objective, .scales = &s, .max_halvings = options.max_halvings };
    for ( ; out.iterations < options.max_iterations; ++out.iterations )
    {
        const QpResult qp = solve_qp( b, at.grad, at.j, Eigen::VectorXd{ -at.c }, s.lower - at.z, s.upper - at.z );
        const Eigen::VectorXd& step = qp.p;
        const bool met = ( at.c.cwiseAbs().array() <= 1.0 ).all();
        // The products named: GCC 16 at -O3 takes Eigen's temporaries for uninitialised where they are inlined.
        const Eigen::VectorXd curvature = b * step;
        out.stationarity = curvature.cwiseAbs().maxCoeff() / std::max( at.grad.cwiseAbs().maxCoeff(), 1e-12 ); // (17)
        out.multipliers = qp.lambda;
        if ( met && ( step.cwiseAbs().maxCoeff() <= options.step_tolerance || out.stationarity <= options.optimality ) )
        {
            out.converged = true;
            out.stop = SqpStop::Converged;
            break;
        }
        const Eigen::VectorXd linearised = at.c + at.j * step;
        const double fall = at.c.lpNorm< 1 >() - linearised.lpNorm< 1 >();
        search.mu = impl::penalty( search.mu, qp, at, b, fall );
        search.slope = at.grad.dot( step ) - search.mu * fall;
        if ( met && -search.slope <= options.negligible * std::max( std::fabs( impl::merit( at, search.mu ) ), 1.0 ) )
        {
            out.converged = true; // what the step promises is below the evaluations' resolution
            out.stop = SqpStop::Converged;
            break;
        }
        auto accepted = impl::line_search( search, at, step, out.evaluations );
        if ( !accepted )
        {
            return std::unexpected{ accepted.error() };
        }
        if ( !accepted->has_value() )
        {
            out.stop = SqpStop::Stalled; // no step lowers the penalty: a stationary point of it
            break;
        }
        impl::Point& next = **accepted;
        Eigen::VectorXd dy = next.grad - at.grad;
        if ( qp.lambda.size() > 0 )
        {
            dy += ( next.j - at.j ).transpose() * qp.lambda;
        }
        impl::bfgs( b, Eigen::VectorXd{ next.z - at.z }, std::move( dy ), beta );
        at = std::move( next );
    }
    impl::finish( at, s, out );
    return out;
}

} // namespace lunopt
