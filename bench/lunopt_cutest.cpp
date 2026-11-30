// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The benchmarks' driver (docs/benchmarks.md): one CUTEst problem (the directory run.py leaves: libproblem.so and
// OUTSDIF.d) solved by LUNOPT's sparse SQP or by IPOPT, and one JSON record written: the problem's sizes, why the
// solver stopped, its iterations, its calls into the problem and their seconds, and the verdict's measures at its
// answer (measures.hpp). A watchdog writes the record with the stop "time" and exits at the time limit.
//
//   lunopt_cutest --problem DIR --solver lunopt|ipopt|none|OTHER --record FILE [--max-iterations 3000]
//                 [--max-seconds 300] [--tolerance 1e-8] [--ipopt LIBRARY] [--point yes] [--log yes]
//                 [--hessian exact|differences|derived|updates|updates-differences|updates-bfgs|updates-lbfgs]
//                 [--central yes|no]
//                 [--options NAME=VALUE,...] [--start FILE] [--fallback no] [--factor auto|supernodal|simplicial]
//                 [--threads N]
//
// --hessian: LUNOPT's Hessian CUTEst's (exact), or by differences of the gradient (differences.hpp) on CUTEst's
// pattern (differences) or on the one the first derivatives' structure gives (derived), or by quasi-Newton updates of
// each function's (quasi_newton.hpp) from zero (updates) or from differences on the derived pattern, or by the damped
// BFGS update of the Lagrangian's (updates-bfgs: positive definite, dense). --solver OTHER and
// --options NAME=VALUE,...: a solver added from outside this repository, with its own settings by name (extra.hpp;
// none in this repository's build). --start FILE: the start x (CUTEst's n unknowns, numbers separated by white space:
// another solver's answer, from a record's "x" with --point yes) in place of CUTEst's. none: the sizes alone.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "lunopt/differences.hpp"
#include "lunopt/quasi_newton.hpp"
#include "lunopt/sparse.hpp"
#include "lunopt/sparse_sqp.hpp"
#include "lunopt/sqp.hpp"

#include "cutest.hpp"
#include "extra.hpp"
#include "ipopt_run.hpp"
#include "lunopt_form.hpp"
#include "measures.hpp"

#ifdef LUNOPT_BENCH_EXTRA
#include LUNOPT_BENCH_EXTRA
#endif

#ifndef LUNOPT_VERSION
#define LUNOPT_VERSION "unknown"
#endif
#ifndef LUNOPT_IPOPT_LIBRARY
#define LUNOPT_IPOPT_LIBRARY "libipopt.so"
#endif

namespace
{

// A JSON object written field by field.
class Json
{
public:
    Json& field( std::string_view key, std::string_view value )
    {
        separate( key );
        text_ += '"';
        for ( const char ch : value )
        {
            switch ( ch )
            {
            case '"':
                text_ += "\\\"";
                break;
            case '\\':
                text_ += "\\\\";
                break;
            case '\n':
                text_ += "\\n";
                break;
            case '\t':
                text_ += "\\t";
                break;
            default:
                if ( static_cast< unsigned char >( ch ) < 0x20 )
                {
                    text_ += std::format( "\\u{:04x}", static_cast< int >( ch ) );
                }
                else
                {
                    text_ += ch;
                }
            }
        }
        text_ += '"';
        return *this;
    }
    Json& field( std::string_view key, const char* value ) { return field( key, std::string_view{ value } ); }
    Json& field( std::string_view key, const std::string& value ) { return field( key, std::string_view{ value } ); }
    Json& field( std::string_view key, double value )
    {
        separate( key );
        text_ += std::isfinite( value ) ? std::format( "{:.17g}", value ) : std::string{ "null" };
        return *this;
    }
    Json& field( std::string_view key, int value )
    {
        separate( key );
        text_ += std::format( "{}", value );
        return *this;
    }
    Json& field( std::string_view key, bool value )
    {
        separate( key );
        text_ += value ? "true" : "false";
        return *this;
    }
    Json& field( std::string_view key, const Eigen::VectorXd& value )
    {
        separate( key );
        text_ += '[';
        for ( Eigen::Index k = 0; k < value.size(); ++k )
        {
            text_ += std::format( "{}{:.17g}", k > 0 ? ", " : "", value[k] );
        }
        text_ += ']';
        return *this;
    }
    Json& object( std::string_view key, const Json& value )
    {
        separate( key );
        text_ += value.str();
        return *this;
    }
    [[nodiscard]] std::string str() const { return "{" + text_ + "}"; }

private:
    void separate( std::string_view key )
    {
        if ( !text_.empty() )
        {
            text_ += ", ";
        }
        text_ += std::format( "\"{}\": ", key );
    }

    std::string text_;
};

struct Arguments
{
    std::filesystem::path problem;
    std::string solver;
    std::filesystem::path record;
    int max_iterations{ 3000 };
    double max_seconds{ 300.0 };
    double tolerance{ 1e-8 };
    std::string ipopt{ LUNOPT_IPOPT_LIBRARY };
    bool point{ false }; // the answer's x and y in the record, for a look at one problem
    bool log{ false };   // LUNOPT's iterations on stderr
    std::string hessian{ "exact" };
    bool central{ true };          // the differences central (LUNOPT's default), else forward
    bool fallback{ true };         // LUNOPT's feasibility fallback (19), (20)
    std::string options{};         // another solver's settings, NAME=VALUE,... (extra.hpp)
    std::string factor{ "auto" };  // LUNOPT's KKT factor: auto, supernodal or simplicial (SqpOptions::kkt_factor)
    int threads{ 1 };              // LUNOPT's threads (SqpOptions::threads)
    std::filesystem::path start{}; // a start in place of CUTEst's
};

std::optional< Arguments > parse( int argc, char** argv )
{
    Arguments a;
    std::map< std::string, std::string > given;
    for ( int k = 1; k + 1 < argc; k += 2 )
    {
        given[argv[k]] = argv[k + 1];
    }
    try
    {
        using Setter = std::function< void( const std::string& ) >;
        const std::map< std::string, Setter > setters{
            { "--problem", [&a]( const std::string& v ) { a.problem = v; } },
            { "--solver", [&a]( const std::string& v ) { a.solver = v; } },
            { "--record", [&a]( const std::string& v ) { a.record = v; } },
            { "--max-iterations", [&a]( const std::string& v ) { a.max_iterations = std::stoi( v ); } },
            { "--max-seconds", [&a]( const std::string& v ) { a.max_seconds = std::stod( v ); } },
            { "--tolerance", [&a]( const std::string& v ) { a.tolerance = std::stod( v ); } },
            { "--ipopt", [&a]( const std::string& v ) { a.ipopt = v; } },
            { "--point", [&a]( const std::string& v ) { a.point = v == "yes"; } },
            { "--log", [&a]( const std::string& v ) { a.log = v == "yes"; } },
            { "--hessian", [&a]( const std::string& v ) { a.hessian = v; } },
            { "--central", [&a]( const std::string& v ) { a.central = v == "yes"; } },
            { "--fallback", [&a]( const std::string& v ) { a.fallback = v != "no"; } },
            { "--options", [&a]( const std::string& v ) { a.options = v; } },
            { "--factor", [&a]( const std::string& v ) { a.factor = v; } },
            { "--threads", [&a]( const std::string& v ) { a.threads = std::stoi( v ); } },
            { "--start", [&a]( const std::string& v ) { a.start = v; } },
        };
        for ( const auto& [key, value] : given )
        {
            const auto it = setters.find( key );
            if ( it == setters.end() )
            {
                return std::nullopt;
            }
            it->second( value );
        }
    }
    catch ( const std::exception& )
    {
        return std::nullopt;
    }
#ifdef LUNOPT_BENCH_EXTRA
    constexpr bool others = true; // a solver extra.hpp's build knows, or an error record
#else
    constexpr bool others = false;
#endif
    const bool known =
        a.solver == "lunopt" || a.solver == "ipopt" || a.solver == "none" || ( others && !a.solver.empty() );
    if ( a.problem.empty() || a.record.empty() || !known ||
         ( a.hessian != "exact" && a.hessian != "differences" && a.hessian != "derived" && a.hessian != "updates" &&
           a.hessian != "updates-differences" && a.hessian != "updates-bfgs" && a.hessian != "updates-lbfgs" ) ||
         argc % 2 == 0 )
    {
        return std::nullopt;
    }
    return a;
}

// The record, written once: by the solve's end or by the watchdog.
class Recorder
{
public:
    explicit Recorder( std::filesystem::path path )
        : path_{ std::move( path ) }
    {
    }

    void write( const Json& record )
    {
        if ( written_.exchange( true ) )
        {
            return;
        }
        std::ofstream out( path_ );
        out << record.str() << '\n';
    }

private:
    std::filesystem::path path_;
    std::atomic< bool > written_{ false };
};

Json counters_of( const lunopt::SqpCounters& n )
{
    Json j;
    j.field( "jacobians", n.jacobians )
        .field( "hessians", n.hessians )
        .field( "factors", n.factors )
        .field( "factor_seconds", n.factor_seconds )
        .field( "inertia", n.inertia )
        .field( "interior", n.interior )
        .field( "predicted", n.predicted )
        .field( "crossed", n.crossed )
        .field( "corrections", n.corrections )
        .field( "corrected", n.corrected )
        .field( "projections", n.projections )
        .field( "projected", n.projected )
        .field( "regularised", n.regularised )
        .field( "restorations", n.restorations )
        .field( "restoration_iterations", n.restoration_iterations )
        .field( "fallbacks", n.fallbacks )
        .field( "fallback_iterations", n.fallback_iterations );
    return j;
}

// A solver's version for the records: LUNOPT's own; IPOPT's library's file name with its links resolved
// (libipopt.so.3.13.3), never its directory (a record holds no path of the machine); another solver's name.
std::string version_of( const std::string& solver, const std::string& ipopt )
{
    if ( solver == "lunopt" )
    {
        return LUNOPT_VERSION;
    }
    if ( solver != "ipopt" )
    {
        return solver;
    }
    std::error_code error;
    const std::filesystem::path resolved = std::filesystem::canonical( ipopt, error );
    return ( error ? std::filesystem::path{ ipopt } : resolved ).filename().string();
}

Json calls_of( const bench::Calls& c )
{
    Json j;
    j.field( "f", c.f ).field( "c", c.c ).field( "j", c.j ).field( "h", c.h );
    return j;
}

} // namespace

int main( int argc, char** argv )
{
    const auto args = parse( argc, argv );
    if ( !args )
    {
        std::fputs(
            "usage: lunopt_cutest --problem DIR --solver lunopt|ipopt|none --record FILE [--max-iterations N] "
            "[--max-seconds S] [--tolerance T] [--ipopt LIBRARY] [--point yes] [--log yes] [--hessian H] "
            "[--central yes|no] [--options NAME=VALUE,...] [--start FILE] [--factor auto|supernodal|simplicial] "
            "[--threads N]\n",
            stderr );
        return 2;
    }
    Recorder recorder{ args->record };
    Json record;
    record.field( "solver", args->solver );
    record.field( "version", version_of( args->solver, args->ipopt ) );
    Json settings;
    settings.field( "max_iterations", args->max_iterations )
        .field( "max_seconds", args->max_seconds )
        .field( "tolerance", args->tolerance );
    record.object( "settings", settings );

    auto opened = bench::Cutest::open( args->problem );
    if ( !opened )
    {
        record.field( "problem", args->problem.filename().string() ).field( "stop", "load: " + opened.error() );
        recorder.write( record );
        return 1;
    }
    bench::Cutest& p = **opened;
    if ( !args->start.empty() )
    {
        std::ifstream in( args->start );
        std::vector< double > values;
        for ( double v = 0.0; in >> v; )
        {
            values.push_back( v );
        }
        if ( std::cmp_not_equal( values.size(), p.n() ) )
        {
            record.field( "problem", p.name() )
                .field( "stop", std::format( "error: --start has {} values for {} unknowns", values.size(), p.n() ) );
            recorder.write( record );
            return 1;
        }
        p.start_at( Eigen::Map< const Eigen::VectorXd >( values.data(), p.n() ) );
        record.field( "start", args->start.string() );
    }
    int equations = 0;
    for ( bench::Integer i = 0; i < p.m(); ++i )
    {
        equations += p.equation( i ) || p.constraint_lower()[i] == p.constraint_upper()[i] ? 1 : 0;
    }
    int fixed = 0;
    for ( bench::Integer j = 0; j < p.n(); ++j )
    {
        fixed += p.lower()[j] == p.upper()[j] ? 1 : 0;
    }
    record.field( "problem", p.name() )
        .field( "n", p.n() )
        .field( "m", p.m() )
        .field( "equations", equations )
        .field( "inequalities", p.m() - equations )
        .field( "fixed", fixed )
        .field( "nnz_jacobian", static_cast< int >( p.jacobian_pattern().row.size() ) )
        .field( "nnz_hessian", static_cast< int >( p.hessian_pattern().row.size() ) );
    if ( args->solver == "none" ) // the sizes alone
    {
        recorder.write( record );
        return 0;
    }

    // The watchdog: past the time limit, the record with what is known and an exit. The solvers stop themselves at the
    // limit (LUNOPT's max_seconds, IPOPT's max_cpu_time) after the iteration under way; the watchdog waits 45 s more
    // for it (the runner's own timeout is the limit and 120 s: a large problem's set-up comes before the watchdog).
    std::atomic< int > iterations{ 0 };
    std::mutex mutex;
    std::condition_variable done;
    bool finished = false;
    const auto begun = std::chrono::steady_clock::now();
    std::jthread watchdog(
        [&]
        {
            std::unique_lock lock( mutex );
            if ( !done.wait_for(
                     lock, std::chrono::duration< double >( args->max_seconds + 45.0 ), [&] { return finished; } ) )
            {
                Json late = record;
                late.field( "stop", "time" )
                    .field( "iterations", iterations.load() )
                    .field( "seconds", args->max_seconds );
                recorder.write( late );
                std::_Exit( 0 );
            }
        } );
    const auto stop_watchdog = [&]
    {
        {
            const std::lock_guard lock( mutex );
            finished = true;
        }
        done.notify_all();
    };

    Eigen::VectorXd x;
    Eigen::VectorXd y;
    if ( args->solver == "lunopt" )
    {
        bench::LunoptForm form{ p, args->tolerance };
        record.field( "slacks", form.slacks() );
        auto z0 = form.start();
        if ( !z0 )
        {
            stop_watchdog();
            record.field( "stop", "error: " + z0.error() );
            recorder.write( record );
            return 0;
        }
        lunopt::SqpOptions options{ .max_iterations = args->max_iterations, .optimality = args->tolerance };
        options.fallback = args->fallback;
        options.max_seconds = args->max_seconds; // LUNOPT's own limit, as IPOPT's max_cpu_time
        options.kkt_factor = args->factor == "simplicial"   ? lunopt::KktFactor::Simplicial
                             : args->factor == "supernodal" ? lunopt::KktFactor::Supernodal
                                                            : lunopt::KktFactor::Auto;
        options.threads = args->threads;
        if ( args->log )
        {
            std::println( stderr, "{}", lunopt::sqp_heading() );
        }
        options.progress = [&iterations, log = args->log]( const lunopt::SqpIteration& it )
        {
            iterations.store( it.iteration );
            if ( log )
            {
                std::println( stderr, "{}", lunopt::sqp_line( it ) );
            }
        };
        lunopt::SparseProblem problem = form.problem();
        bool widened = false; // (D4) failed: the full form's groups
        record.field( "hessian", args->hessian );
        const auto counts = std::make_shared< lunopt::QuasiNewtonCounts >();
        if ( args->hessian.starts_with( "updates" ) )
        {
            const bool from_differences = args->hessian == "updates-differences";
            lunopt::SparseMatrix first;
            if ( from_differences )
            {
                first = form.hessian_pattern( true, lunopt::ObjectiveCurvature::Diagonal );
                record.field( "groups", static_cast< int >( lunopt::group_columns( first ).count() ) );
            }
            auto updates = lunopt::with_hessian_by_updates(
                std::move( problem ),
                { .start = from_differences ? lunopt::QuasiNewtonStart::Differences : lunopt::QuasiNewtonStart::Zero,
                  .update = args->hessian == "updates-bfgs"    ? lunopt::QuasiNewtonUpdate::DampedBfgs
                            : args->hessian == "updates-lbfgs" ? lunopt::QuasiNewtonUpdate::LimitedBfgs
                                                               : lunopt::QuasiNewtonUpdate::SymmetricRankOne,
                  .differences = lunopt::DifferenceOptions{ .central = args->central } },
                first, counts );
            if ( !updates )
            {
                stop_watchdog();
                record.field( "stop", std::format( "error: {}", updates.error() ) );
                recorder.write( record );
                return 0;
            }
            problem = std::move( *updates );
        }
        else if ( args->hessian != "exact" )
        {
            // derived: the objective's curvature assumed on its diagonal and checked (D4), the full form where it
            // fails.
            const bool derived = args->hessian == "derived";
            const lunopt::SparseMatrix pattern = form.hessian_pattern( derived, lunopt::ObjectiveCurvature::Diagonal );
            record.field( "groups", static_cast< int >( lunopt::group_columns( pattern ).count() ) )
                .field( "nnz_pattern", static_cast< int >( pattern.nonZeros() ) )
                .field( "central", args->central );
            std::function< lunopt::SparseMatrix() > widen;
            if ( derived )
            {
                widen = [&form, &widened]
                {
                    widened = true;
                    return form.hessian_pattern( true );
                };
            }
            auto differences = lunopt::with_hessian_by_differences(
                std::move( problem ), pattern, lunopt::DifferenceOptions{ .central = args->central }, widen );
            if ( !differences )
            {
                stop_watchdog();
                record.field( "stop", std::format( "error: {}", differences.error() ) );
                recorder.write( record );
                return 0;
            }
            problem = std::move( *differences );
        }
        const auto r = lunopt::minimise_sparse( problem, *z0, options );
        const double seconds = std::chrono::duration< double >( std::chrono::steady_clock::now() - begun ).count();
        stop_watchdog();
        record.field( "seconds", seconds )
            .object( "calls", calls_of( p.calls() ) )
            .field( "seconds_problem", p.calls().seconds )
            .field( "widened", widened )
            .field( "updates", counts->updates )
            .field( "skipped", counts->skipped );
        if ( !r )
        {
            record.field( "stop", std::format( "error: {}", r.error() ) ).field( "iterations", iterations.load() );
            recorder.write( record );
            return 0;
        }
        record.field( "stop", std::string{ lunopt::stop_name( r->stop ) } )
            .field( "iterations", r->iterations )
            .field( "own_stationarity", r->stationarity )
            .field( "evaluations", r->evaluations )
            .field( "seconds_factors", r->counters.factor_seconds )
            .object( "counters", counters_of( r->counters ) );
        x = form.full( r->z );
        y = r->multipliers;
    }
    else if ( args->solver != "ipopt" )
    {
        bench::ExtraSettings settings_extra{ .max_iterations = args->max_iterations,
                                             .tolerance = args->tolerance,
                                             .max_seconds = args->max_seconds,
                                             .log = args->log };
        for ( std::size_t at = 0; at < args->options.size(); )
        {
            const std::size_t end = std::min( args->options.find( ',', at ), args->options.size() );
            const std::string item = args->options.substr( at, end - at );
            const std::size_t equals = item.find( '=' );
            if ( equals == std::string::npos )
            {
                stop_watchdog();
                record.field( "stop", "error: --options takes NAME=VALUE,..." );
                recorder.write( record );
                return 1;
            }
            settings_extra.options.emplace_back( item.substr( 0, equals ), item.substr( equals + 1 ) );
            at = end + 1;
        }
        if ( !args->options.empty() )
        {
            record.field( "options", args->options );
        }
#ifdef LUNOPT_BENCH_EXTRA
        auto r = bench::extra::run( args->solver, p, settings_extra, iterations );
#else
        std::optional< std::expected< bench::ExtraAnswer, std::string > > r;
#endif
        const double seconds = std::chrono::duration< double >( std::chrono::steady_clock::now() - begun ).count();
        stop_watchdog();
        if ( !r )
        {
            record.field( "stop", "error: no solver " + args->solver + " in this build (extra.hpp)" );
            recorder.write( record );
            return 1;
        }
        record.field( "seconds", seconds )
            .object( "calls", calls_of( p.calls() ) )
            .field( "seconds_problem", p.calls().seconds );
        if ( !*r )
        {
            record.field( "stop", "error: " + r->error() ).field( "iterations", iterations.load() );
            recorder.write( record );
            return 0;
        }
        bench::ExtraAnswer& answer = **r;
        record.field( "stop", answer.stop ).field( "iterations", answer.iterations );
        for ( const auto& [key, value] : answer.integers )
        {
            record.field( key, value );
        }
        for ( const auto& [key, value] : answer.reals )
        {
            record.field( key, value );
        }
        x = std::move( answer.x );
        y = std::move( answer.y );
    }
    else
    {
        auto api = bench::Ipopt::load( args->ipopt );
        if ( !api )
        {
            stop_watchdog();
            record.field( "stop", "load: " + api.error() );
            recorder.write( record );
            return 1;
        }
        const bench::IpoptSettings settings_ipopt{ .max_iterations = args->max_iterations,
                                                   .tolerance = args->tolerance,
                                                   .max_seconds = args->max_seconds };
        auto r = bench::run_ipopt( *api, p, settings_ipopt, iterations );
        const double seconds = std::chrono::duration< double >( std::chrono::steady_clock::now() - begun ).count();
        stop_watchdog();
        record.field( "seconds", seconds )
            .object( "calls", calls_of( p.calls() ) )
            .field( "seconds_problem", p.calls().seconds );
        if ( !r )
        {
            record.field( "stop", "error: " + r.error() ).field( "iterations", iterations.load() );
            recorder.write( record );
            return 0;
        }
        record.field( "stop", r->stop )
            .field( "iterations", r->iterations )
            .field( "status", r->status )
            .field( "own_stationarity", r->dual_infeasibility );
        x = std::move( r->x );
        y = std::move( r->y );
    }
    // The process's threads at the answer (the watchdog is one): more means a library threads on its own.
    record.field(
        "threads",
        static_cast< int >( std::distance(
            std::filesystem::directory_iterator( "/proc/self/task" ), std::filesystem::directory_iterator{} ) ) );
    if ( args->point )
    {
        record.field( "x", x ).field( "y", y ).field( "lower", p.lower() ).field( "upper", p.upper() );
        Eigen::VectorXd c( p.m() );
        if ( p.values( x.data(), c.data() ) )
        {
            record.field( "c", c ).field( "cl", p.constraint_lower() ).field( "cu", p.constraint_upper() );
        }
    }
    const auto m = bench::measure( p, x, y );
    if ( !m )
    {
        record.field( "measures", "error: " + m.error() );
    }
    else
    {
        record.field( "f", m->f )
            .field( "violation", m->violation )
            .field( "bound_violation", m->bound_violation )
            .field( "stationarity", m->stationarity )
            .field( "stationarity_raw", m->stationarity_raw )
            .field( "gradient", m->gradient )
            .field( "complementarity", m->complementarity )
            .field( "wrong_sign", m->wrong_sign );
    }
    recorder.write( record );
    return 0;
}
