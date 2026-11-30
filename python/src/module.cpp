// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// LUNOPT's Python bindings: the sparse SQP and the dense one on problems given as Python functions, their options,
// results, reports and the diagnosis. The package's Python layer (lunopt/__init__.py) makes these functions from numpy
// arrays and scipy.sparse matrices, ranges of constraints and the rest; this module takes the solvers' own forms, every
// size and index checked:
//
//   objective( z ) -> ( f, gradient ); objective_value( z ) -> f (optional: the trial points' objective, its gradient
//     then only at the points accepted)
//   values( z ) -> g
//   derivatives( z ) -> ( g, rows, columns, entries ): g and its Jacobian's entries (m x n)
//   hessian( z, sigma, y ) -> ( rows, columns, entries ): the Lagrangian's Hessian (5), its lower triangle read; or
//     none, and a pattern ( rows, columns ) or the derivatives' structure ( rows, columns, the objective's unknowns ):
//     the Hessian by differences of the gradient (differences.hpp); or, with `quasi_newton`, by quasi-Newton updates
//     on each function's gradient (quasi_newton.hpp), started at zero or by differences on that pattern
//   evaluate( z ) -> ( g, jacobian ): the dense SQP's, the Jacobian a dense (m x n) array
//
// A function returns None where it cannot evaluate a point: the solver refuses that trial point and takes a shorter
// step. An exception raised in one is kept and raised again once the solve returns; until then every function refuses,
// so the solver ends soon. Never through the solver: its code is not written for exceptions. The GIL is held
// throughout (the functions are Python's).
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "lunopt/differences.hpp"
#include "lunopt/quasi_newton.hpp"
#include "lunopt/sensitivity.hpp"
#include "lunopt/sparse.hpp"
#include "lunopt/sparse_sqp.hpp"
#include "lunopt/sqp.hpp"
#include "lunopt/sqp_diagnosis.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace
{

// A solve's failure: the error LUNOPT returned in place of a result (lunopt.Error in Python).
class SolveError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

// The first exception a solve's Python functions raised, raised again when the solve returns.
struct Failure
{
    std::optional< nb::python_error > error;
};

using SharedFailure = std::shared_ptr< Failure >;
using Indices = Eigen::Matrix< std::int64_t, Eigen::Dynamic, 1 >;

[[nodiscard]] lunopt::Error refused()
{
    return lunopt::Error{ "lunopt.python", "the problem refused the point" };
}

// A Python function's answer read by `read` (std::nullopt: the function returned None, the point refused); where the
// function raised or its answer cannot be read, the exception is kept and the point refused.
template< class T, class Read >
[[nodiscard]] std::expected< T, lunopt::Error > guarded( Failure& failure, Read&& read )
{
    if ( failure.error )
    {
        return std::unexpected{ refused() };
    }
    try
    {
        std::optional< T > out = std::forward< Read >( read )();
        if ( !out )
        {
            return std::unexpected{ refused() };
        }
        return std::move( *out );
    }
    catch ( nb::python_error& e )
    {
        failure.error.emplace( std::move( e ) );
    }
    catch ( const std::exception& e )
    {
        PyErr_SetString( PyExc_ValueError, e.what() );
        failure.error.emplace();
    }
    return std::unexpected{ refused() };
}

[[nodiscard]] Eigen::VectorXd vector_of( nb::handle value, Eigen::Index size, std::string_view what )
{
    Eigen::VectorXd out;
    if ( !nb::try_cast( value, out ) || out.size() != size )
    {
        throw std::invalid_argument( std::format( "lunopt: {}: a vector of {} floats", what, size ) );
    }
    return out;
}

[[nodiscard]] nb::tuple tuple_of( nb::handle value, std::size_t size, std::string_view what )
{
    nb::tuple out;
    if ( !nb::try_cast( value, out ) || out.size() != size )
    {
        throw std::invalid_argument( std::format( "lunopt: {}: a tuple of {}", what, size ) );
    }
    return out;
}

// A sparse (rows x columns) matrix from its entries (repeated places summed).
[[nodiscard]] lunopt::SparseMatrix sparse_of(
    nb::handle rows, nb::handle columns, nb::handle entries, Eigen::Index n_rows, Eigen::Index n_columns,
    std::string_view what )
{
    Indices r;
    Indices c;
    Eigen::VectorXd v;
    if ( !nb::try_cast( rows, r ) || !nb::try_cast( columns, c ) || !nb::try_cast( entries, v ) ||
         r.size() != c.size() || r.size() != v.size() )
    {
        throw std::invalid_argument(
            std::format( "lunopt: {}: rows, columns and entries, three vectors of one length", what ) );
    }
    std::vector< Eigen::Triplet< double > > triplets;
    triplets.reserve( static_cast< std::size_t >( v.size() ) );
    for ( Eigen::Index k = 0; k < v.size(); ++k )
    {
        if ( r[k] < 0 || r[k] >= n_rows || c[k] < 0 || c[k] >= n_columns )
        {
            throw std::invalid_argument(
                std::format(
                    "lunopt: {}: the entry ( {}, {} ) outside the {} x {} matrix", what, r[k], c[k], n_rows,
                    n_columns ) );
        }
        triplets.emplace_back( static_cast< Eigen::Index >( r[k] ), static_cast< Eigen::Index >( c[k] ), v[k] );
    }
    lunopt::SparseMatrix out( n_rows, n_columns );
    out.setFromTriplets( triplets.begin(), triplets.end() );
    return out;
}

[[nodiscard]] lunopt::Objective objective_of( nb::callable f, Eigen::Index n, const SharedFailure& failure )
{
    return [f = std::move( f ), n, failure]( const Eigen::VectorXd& z )
    {
        return guarded< lunopt::ObjectiveValue >(
            *failure,
            [&]() -> std::optional< lunopt::ObjectiveValue >
            {
                const nb::object out = f( z );
                if ( out.is_none() )
                {
                    return std::nullopt;
                }
                const nb::tuple t = tuple_of( out, 2, "objective( z ) returns ( f, gradient )" );
                double value = 0.0;
                if ( !nb::try_cast( t[0], value ) )
                {
                    throw std::invalid_argument( "lunopt: objective( z ) returns ( f, gradient ), f a float" );
                }
                return lunopt::ObjectiveValue{ .f = value,
                                               .gradient = vector_of( t[1], n, "the objective's gradient" ) };
            } );
    };
}

// The functions of a sparse problem from Python's.
// NOLINTBEGIN(performance-unnecessary-value-param): the functions are kept by the problem's closures
[[nodiscard]] lunopt::SparseProblem sparse_problem(
    std::vector< lunopt::Variable > variables, std::vector< lunopt::Constraint > constraints, nb::callable objective,
    nb::callable values, nb::callable derivatives, std::optional< nb::callable > hessian, const SharedFailure& failure )
// NOLINTEND(performance-unnecessary-value-param)
{
    const auto n = static_cast< Eigen::Index >( variables.size() );
    const auto m = static_cast< Eigen::Index >( constraints.size() );
    lunopt::SparseProblem p{ .variables = std::move( variables ), .constraints = std::move( constraints ) };
    p.objective = objective_of( std::move( objective ), n, failure );
    p.values = [values = std::move( values ), m, failure]( const Eigen::VectorXd& z )
    {
        return guarded< Eigen::VectorXd >(
            *failure,
            [&]() -> std::optional< Eigen::VectorXd >
            {
                const nb::object out = values( z );
                if ( out.is_none() )
                {
                    return std::nullopt;
                }
                return vector_of( out, m, "values( z )" );
            } );
    };
    p.derivatives = [derivatives = std::move( derivatives ), n, m, failure]( const Eigen::VectorXd& z )
    {
        return guarded< lunopt::SparseEvaluation >(
            *failure,
            [&]() -> std::optional< lunopt::SparseEvaluation >
            {
                const nb::object out = derivatives( z );
                if ( out.is_none() )
                {
                    return std::nullopt;
                }
                const nb::tuple t = tuple_of( out, 4, "derivatives( z ) returns ( g, rows, columns, entries )" );
                return lunopt::SparseEvaluation{ .g = vector_of( t[0], m, "derivatives( z )'s g" ),
                                                 .jacobian = sparse_of( t[1], t[2], t[3], m, n, "the Jacobian" ) };
            } );
    };
    if ( !hessian )
    {
        return p;
    }
    p.hessian = [hessian = std::move( *hessian ), n,
                 failure]( const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y )
    {
        return guarded< lunopt::SparseMatrix >(
            *failure,
            [&]() -> std::optional< lunopt::SparseMatrix >
            {
                const nb::object out = hessian( z, sigma, y );
                if ( out.is_none() )
                {
                    return std::nullopt;
                }
                const nb::tuple t = tuple_of( out, 3, "hessian( z, sigma, y ) returns ( rows, columns, entries )" );
                return sparse_of( t[0], t[1], t[2], n, n, "the Hessian" );
            } );
    };
    return p;
}

// The progress function wrapped: an exception it raises is kept (the solve goes on; it is raised when it returns).
[[nodiscard]] std::function< void( const lunopt::SqpIteration& ) > reporter(
    const std::optional< nb::callable >& progress, const SharedFailure& failure )
{
    if ( !progress )
    {
        return {};
    }
    return [f = *progress, failure]( const lunopt::SqpIteration& it )
    {
        if ( failure->error )
        {
            return;
        }
        try
        {
            f( it );
        }
        catch ( nb::python_error& e )
        {
            failure->error.emplace( std::move( e ) );
        }
    };
}

// A solve's answer: the Python exception its functions raised first, else LUNOPT's error, else the result.
template< class T >
[[nodiscard]] T answer( std::expected< T, lunopt::Error > r, Failure& failure )
{
    if ( failure.error )
    {
        std::optional< nb::python_error > kept = std::move( failure.error );
        failure.error.reset();
        throw nb::python_error( std::move( *kept ) );
    }
    if ( !r )
    {
        throw SolveError( std::format( "{}: {}", r.error().component, r.error().message ) );
    }
    return std::move( *r );
}

void check_start( const Eigen::VectorXd& z, std::size_t n )
{
    if ( std::cmp_not_equal( z.size(), n ) )
    {
        throw nb::value_error( std::format( "lunopt: the start has {} values for {} unknowns", z.size(), n ).c_str() );
    }
}

// A Hessian's pattern, ( rows, columns ) of an n x n matrix (ones; read as symmetric).
[[nodiscard]] lunopt::SparseMatrix pattern_of( const nb::tuple& pattern, Eigen::Index n )
{
    if ( pattern.size() != 2 )
    {
        throw std::invalid_argument( "lunopt: a Hessian's pattern is ( rows, columns )" );
    }
    Indices r;
    if ( !nb::try_cast( pattern[0], r ) )
    {
        throw std::invalid_argument( "lunopt: the pattern's rows, a vector of integers" );
    }
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones( r.size() );
    lunopt::SparseMatrix out = sparse_of( pattern[0], pattern[1], nb::cast( ones ), n, n, "the Hessian's pattern" );
    std::fill( out.valuePtr(), out.valuePtr() + out.nonZeros(), 1.0 );
    return out;
}

// The first derivatives' structure ( rows, columns, objective ): the Jacobian's places and the objective's unknowns.
struct Structure
{
    lunopt::SparseMatrix jacobian;
    std::vector< Eigen::Index > objective;
};

[[nodiscard]] Structure structure_of( const nb::tuple& structure, Eigen::Index m, Eigen::Index n )
{
    Indices r;
    Indices objective;
    if ( structure.size() != 3 || !nb::try_cast( structure[0], r ) || !nb::try_cast( structure[2], objective ) )
    {
        throw std::invalid_argument(
            "lunopt: the derivatives' structure is ( rows, columns, the objective's unknowns )" );
    }
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones( r.size() );
    Structure out{ .jacobian =
                       sparse_of( structure[0], structure[1], nb::cast( ones ), m, n, "the Jacobian's structure" ),
                   .objective = {} };
    for ( const std::int64_t c : objective )
    {
        if ( c < 0 || c >= n )
        {
            throw std::invalid_argument( std::format( "lunopt: the objective's unknown {} of {}", c, n ) );
        }
        out.objective.push_back( static_cast< Eigen::Index >( c ) );
    }
    return out;
}

// The quasi-Newton's start by its name.
lunopt::QuasiNewtonStart start_of( const std::string& name )
{
    if ( name == "zero" )
    {
        return lunopt::QuasiNewtonStart::Zero;
    }
    if ( name == "differences" )
    {
        return lunopt::QuasiNewtonStart::Differences;
    }
    throw nb::value_error( R"(lunopt: the quasi-Newton's start is "zero" or "differences")" );
}

// The quasi-Newton's update by its name.
lunopt::QuasiNewtonUpdate update_of( const std::string& name )
{
    if ( name == "sr1" )
    {
        return lunopt::QuasiNewtonUpdate::SymmetricRankOne;
    }
    if ( name == "bfgs" )
    {
        return lunopt::QuasiNewtonUpdate::DampedBfgs;
    }
    if ( name == "lbfgs" )
    {
        return lunopt::QuasiNewtonUpdate::LimitedBfgs;
    }
    throw nb::value_error( R"(lunopt: the quasi-Newton's update is "sr1", "bfgs" or "lbfgs")" );
}

// The objective's value alone (SparseProblem::objective_value).
// NOLINTNEXTLINE(performance-unnecessary-value-param): the function is kept by the closure
[[nodiscard]] lunopt::SparseObjectiveValue objective_value_of( nb::callable f, const SharedFailure& failure )
{
    return [f = std::move( f ), failure]( const Eigen::VectorXd& z )
    {
        return guarded< double >(
            *failure,
            [&]() -> std::optional< double >
            {
                const nb::object out = f( z );
                if ( out.is_none() )
                {
                    return std::nullopt;
                }
                double value = 0.0;
                if ( !nb::try_cast( out, value ) )
                {
                    throw std::invalid_argument( "lunopt: objective_value( z ) returns a float" );
                }
                return value;
            } );
    };
}

// The sparse SQP; its Hessian the problem's, or by differences on a pattern given, or on the one the derivatives'
// structure gives (D3, the objective's curvature on its diagonal, checked: D4), or (`quasi_newton`: its start) by
// quasi-Newton updates (quasi_newton.hpp), started by differences on that pattern, symmetric rank-one or damped BFGS
// (`quasi_newton_update`). Returns ( the result, the differences' groups at the start, whether the check widened the
// pattern, the updates made, those skipped ).
nb::tuple minimise_sparse(
    std::vector< lunopt::Variable > variables, std::vector< lunopt::Constraint > constraints, nb::callable objective,
    nb::callable values, nb::callable derivatives, std::optional< nb::callable > hessian, const Eigen::VectorXd& z,
    lunopt::SqpOptions options, const std::optional< nb::callable >& progress,
    const std::optional< nb::tuple >& pattern, const std::optional< nb::tuple >& structure, bool central,
    const std::optional< std::string >& quasi_newton, const std::string& quasi_newton_update,
    const std::optional< nb::callable >& objective_value, std::size_t quasi_newton_memory )
{
    const lunopt::QuasiNewtonUpdate update = update_of( quasi_newton_update );
    check_start( z, variables.size() );
    const auto updates_from = quasi_newton ? std::optional{ start_of( *quasi_newton ) } : std::nullopt;
    if ( !hessian && !pattern && !structure && updates_from != lunopt::QuasiNewtonStart::Zero )
    {
        throw nb::value_error( "lunopt: without a hessian, the Hessian's pattern or the derivatives' structure" );
    }
    const auto n = static_cast< Eigen::Index >( variables.size() );
    const auto m = static_cast< Eigen::Index >( constraints.size() );
    const auto failure = std::make_shared< Failure >();
    lunopt::SparseProblem p = sparse_problem(
        std::move( variables ), std::move( constraints ), std::move( objective ), std::move( values ),
        std::move( derivatives ), std::move( hessian ), failure );
    if ( objective_value )
    {
        p.objective_value = objective_value_of( *objective_value, failure );
    }
    Eigen::Index groups = 0;
    const auto widened = std::make_shared< bool >( false );
    const auto counts = std::make_shared< lunopt::QuasiNewtonCounts >();
    if ( !p.hessian && updates_from )
    {
        lunopt::SparseMatrix first;
        if ( *updates_from == lunopt::QuasiNewtonStart::Differences )
        {
            if ( pattern )
            {
                first = pattern_of( *pattern, n );
            }
            else if ( structure )
            {
                const Structure s = structure_of( *structure, m, n );
                first = lunopt::hessian_pattern( s.jacobian, s.objective, lunopt::ObjectiveCurvature::Diagonal );
            }
            groups = lunopt::group_columns( first ).count();
        }
        auto updates = lunopt::with_hessian_by_updates(
            std::move( p ),
            lunopt::QuasiNewtonOptions{ .start = *updates_from,
                                        .update = update,
                                        .memory = quasi_newton_memory,
                                        .differences = lunopt::DifferenceOptions{ .central = central } },
            first, counts );
        if ( !updates )
        {
            throw SolveError( std::format( "{}: {}", updates.error().component, updates.error().message ) );
        }
        p = std::move( *updates );
    }
    if ( !p.hessian )
    {
        lunopt::SparseMatrix start;
        std::function< lunopt::SparseMatrix() > widen;
        if ( pattern )
        {
            start = pattern_of( *pattern, n );
        }
        else if ( structure )
        {
            auto s = std::make_shared< const Structure >( structure_of( *structure, m, n ) );
            start = lunopt::hessian_pattern( s->jacobian, s->objective, lunopt::ObjectiveCurvature::Diagonal );
            widen = [s, widened]
            {
                *widened = true;
                return lunopt::hessian_pattern( s->jacobian, s->objective );
            };
        }
        groups = lunopt::group_columns( start ).count();
        auto differences = lunopt::with_hessian_by_differences(
            std::move( p ), start, lunopt::DifferenceOptions{ .central = central }, std::move( widen ) );
        if ( !differences )
        {
            throw SolveError( std::format( "{}: {}", differences.error().component, differences.error().message ) );
        }
        p = std::move( *differences );
    }
    options.progress = reporter( progress, failure );
    return nb::make_tuple(
        answer( lunopt::minimise_sparse( p, z, options ), *failure ), groups, *widened, counts->updates,
        counts->skipped );
}

lunopt::SqpResult minimise_dense(
    std::vector< lunopt::Variable > variables, std::vector< lunopt::Constraint > constraints, nb::callable objective,
    nb::callable evaluate, const Eigen::VectorXd& z, lunopt::SqpOptions options,
    const std::optional< nb::callable >& progress )
{
    check_start( z, variables.size() );
    const auto n = static_cast< Eigen::Index >( variables.size() );
    const auto m = static_cast< Eigen::Index >( constraints.size() );
    const auto failure = std::make_shared< Failure >();
    lunopt::DenseProblem p{ .variables = std::move( variables ), .constraints = std::move( constraints ) };
    p.evaluate = [evaluate = std::move( evaluate ), n, m, failure]( const Eigen::VectorXd& at )
    {
        return guarded< lunopt::Evaluation >(
            *failure,
            [&]() -> std::optional< lunopt::Evaluation >
            {
                const nb::object out = evaluate( at );
                if ( out.is_none() )
                {
                    return std::nullopt;
                }
                const nb::tuple t = tuple_of( out, 2, "evaluate( z ) returns ( g, jacobian )" );
                Eigen::MatrixXd jacobian;
                if ( !nb::try_cast( t[1], jacobian ) || jacobian.rows() != m || jacobian.cols() != n )
                {
                    throw std::invalid_argument(
                        std::format( "lunopt: evaluate( z )'s Jacobian: a {} x {} array of floats", m, n ) );
                }
                return lunopt::Evaluation{ .g = vector_of( t[0], m, "evaluate( z )'s g" ),
                                           .jacobian = std::move( jacobian ) };
            } );
    };
    const lunopt::Objective f = objective_of( std::move( objective ), n, failure );
    options.progress = reporter( progress, failure );
    return answer( lunopt::minimise( p, f, z, options ), *failure );
}

lunopt::SqpDiagnosis diagnose(
    std::vector< lunopt::Variable > variables, std::vector< lunopt::Constraint > constraints, nb::callable objective,
    nb::callable values, nb::callable derivatives, std::optional< nb::callable > hessian,
    const lunopt::SqpResult& result, std::size_t count )
{
    check_start( result.z, variables.size() );
    const auto failure = std::make_shared< Failure >();
    const lunopt::SparseProblem p = sparse_problem(
        std::move( variables ), std::move( constraints ), std::move( objective ), std::move( values ),
        std::move( derivatives ), std::move( hessian ), failure );
    return answer( lunopt::diagnose( p, result, count ), *failure );
}

// The sensitivity of a sparse solve's result (lunopt::sensitivity) to parameters whose partials are given: its Hessian
// the problem's, or by central differences at the answer on a pattern given or on the derivatives' structure's full
// form (D3).
lunopt::Sensitivity sensitivity_of(
    std::vector< lunopt::Variable > variables, std::vector< lunopt::Constraint > constraints, nb::callable objective,
    nb::callable values, nb::callable derivatives, std::optional< nb::callable > hessian,
    const lunopt::SqpResult& result, const lunopt::ParameterPartials& partials,
    const std::optional< nb::tuple >& pattern, const std::optional< nb::tuple >& structure, double at_bound,
    double weak )
{
    check_start( result.z, variables.size() );
    if ( !hessian && !pattern && !structure )
    {
        throw nb::value_error( "lunopt: without a hessian, the Hessian's pattern or the derivatives' structure" );
    }
    const auto n = static_cast< Eigen::Index >( variables.size() );
    const auto m = static_cast< Eigen::Index >( constraints.size() );
    const auto failure = std::make_shared< Failure >();
    lunopt::SparseProblem p = sparse_problem(
        std::move( variables ), std::move( constraints ), std::move( objective ), std::move( values ),
        std::move( derivatives ), std::move( hessian ), failure );
    if ( !p.hessian )
    {
        lunopt::SparseMatrix full;
        if ( pattern )
        {
            full = pattern_of( *pattern, n );
        }
        else if ( structure )
        {
            const Structure s = structure_of( *structure, m, n );
            full = lunopt::hessian_pattern( s.jacobian, s.objective );
        }
        auto differences = lunopt::with_hessian_by_differences( std::move( p ), full );
        if ( !differences )
        {
            throw SolveError( std::format( "{}: {}", differences.error().component, differences.error().message ) );
        }
        p = std::move( *differences );
    }
    return answer( lunopt::sensitivity( p, result, partials, { .at_bound = at_bound, .weak = weak } ), *failure );
}

void bind_types( nb::module_& m )
{
    nb::class_< lunopt::Variable >( m, "Variable", "An unknown: its name, scale and bounds." )
        .def(
            nb::init< std::string, double, double, double >(), "name"_a = "", "scale"_a = 1.0,
            "lower"_a = -std::numeric_limits< double >::infinity(),
            "upper"_a = std::numeric_limits< double >::infinity() )
        .def_rw( "name", &lunopt::Variable::name )
        .def_rw( "scale", &lunopt::Variable::scale )
        .def_rw( "lower", &lunopt::Variable::lower )
        .def_rw( "upper", &lunopt::Variable::upper );
    nb::class_< lunopt::Constraint >(
        m, "Constraint", "A constraint g_i( z ) = target, met where | g_i - target | <= tolerance." )
        .def( nb::init< std::string, double, double >(), "name"_a = "", "target"_a = 0.0, "tolerance"_a = 1e-9 )
        .def_rw( "name", &lunopt::Constraint::name )
        .def_rw( "target", &lunopt::Constraint::target )
        .def_rw( "tolerance", &lunopt::Constraint::tolerance );
    nb::class_< lunopt::SqpOptions >( m, "Options", "The SQP's options (the progress function is minimise's)." )
        .def( nb::init<>() )
        .def_rw( "max_iterations", &lunopt::SqpOptions::max_iterations )
        .def_rw( "max_halvings", &lunopt::SqpOptions::max_halvings )
        .def_rw( "optimality", &lunopt::SqpOptions::optimality )
        .def_rw( "step_tolerance", &lunopt::SqpOptions::step_tolerance )
        .def_rw( "objective_scale", &lunopt::SqpOptions::objective_scale )
        .def_rw( "scale_large_starts", &lunopt::SqpOptions::scale_large_starts )
        .def_rw( "negligible", &lunopt::SqpOptions::negligible )
        .def_rw( "warm", &lunopt::SqpOptions::warm )
        .def_rw( "fallback", &lunopt::SqpOptions::fallback )
        .def_rw( "max_seconds", &lunopt::SqpOptions::max_seconds )
        .def_rw( "threads", &lunopt::SqpOptions::threads )
        .def_prop_rw(
            "factor",
            []( const lunopt::SqpOptions& o )
            {
                switch ( o.kkt_factor )
                {
                case lunopt::KktFactor::Supernodal:
                    return std::string( "supernodal" );
                case lunopt::KktFactor::Simplicial:
                    return std::string( "simplicial" );
                case lunopt::KktFactor::Auto:
                    break;
                }
                return std::string( "auto" );
            },
            []( lunopt::SqpOptions& o, const std::string& name )
            {
                if ( name == "auto" )
                {
                    o.kkt_factor = lunopt::KktFactor::Auto;
                }
                else if ( name == "supernodal" )
                {
                    o.kkt_factor = lunopt::KktFactor::Supernodal;
                }
                else if ( name == "simplicial" )
                {
                    o.kkt_factor = lunopt::KktFactor::Simplicial;
                }
                else
                {
                    throw nb::value_error( "lunopt: the factor is auto, supernodal or simplicial" );
                }
            } );
    nb::class_< lunopt::SqpIteration >( m, "Iteration", "One iteration of the sparse SQP, as its log reports it." )
        .def_ro( "iteration", &lunopt::SqpIteration::iteration )
        .def_ro( "objective", &lunopt::SqpIteration::objective )
        .def_ro( "infeasibility", &lunopt::SqpIteration::infeasibility )
        .def_ro( "stationarity", &lunopt::SqpIteration::stationarity )
        .def_ro( "step", &lunopt::SqpIteration::step )
        .def_ro( "alpha", &lunopt::SqpIteration::alpha )
        .def_ro( "regularisation", &lunopt::SqpIteration::regularisation )
        .def_prop_ro( "taken", []( const lunopt::SqpIteration& it ) { return std::string( 1, it.taken ); } )
        .def_ro( "hessian", &lunopt::SqpIteration::hessian )
        .def_ro( "evaluations", &lunopt::SqpIteration::evaluations )
        .def_ro( "seconds", &lunopt::SqpIteration::seconds )
        .def_ro( "restoration", &lunopt::SqpIteration::restoration )
        .def_ro( "fallback", &lunopt::SqpIteration::fallback )
        .def( "__str__", []( const lunopt::SqpIteration& it ) { return lunopt::sqp_line( it ); } );
    nb::class_< lunopt::SqpCounters >( m, "Counters", "What a sparse solve did besides its iterations." )
        .def_ro( "jacobians", &lunopt::SqpCounters::jacobians )
        .def_ro( "hessians", &lunopt::SqpCounters::hessians )
        .def_ro( "factors", &lunopt::SqpCounters::factors )
        .def_ro( "factor_seconds", &lunopt::SqpCounters::factor_seconds )
        .def_ro( "inertia", &lunopt::SqpCounters::inertia )
        .def_ro( "interior", &lunopt::SqpCounters::interior )
        .def_ro( "predicted", &lunopt::SqpCounters::predicted )
        .def_ro( "crossed", &lunopt::SqpCounters::crossed )
        .def_ro( "corrections", &lunopt::SqpCounters::corrections )
        .def_ro( "corrected", &lunopt::SqpCounters::corrected )
        .def_ro( "projections", &lunopt::SqpCounters::projections )
        .def_ro( "projected", &lunopt::SqpCounters::projected )
        .def_ro( "regularised", &lunopt::SqpCounters::regularised )
        .def_ro( "restorations", &lunopt::SqpCounters::restorations )
        .def_ro( "restoration_iterations", &lunopt::SqpCounters::restoration_iterations )
        .def_ro( "fallbacks", &lunopt::SqpCounters::fallbacks )
        .def_ro( "fallback_iterations", &lunopt::SqpCounters::fallback_iterations );
    nb::class_< lunopt::SqpResult >( m, "Result", "A solve's result, in the solver's unknowns and constraints." )
        .def_ro( "z", &lunopt::SqpResult::z )
        .def_ro( "f", &lunopt::SqpResult::f )
        .def_ro( "g", &lunopt::SqpResult::g )
        .def_ro( "residual", &lunopt::SqpResult::residual )
        .def_ro( "multipliers", &lunopt::SqpResult::multipliers )
        .def_ro( "stationarity", &lunopt::SqpResult::stationarity )
        .def_ro( "iterations", &lunopt::SqpResult::iterations )
        .def_ro( "evaluations", &lunopt::SqpResult::evaluations )
        .def_ro( "met", &lunopt::SqpResult::met )
        .def_ro( "converged", &lunopt::SqpResult::converged )
        .def_ro( "within_bounds", &lunopt::SqpResult::within_bounds )
        .def_ro( "history", &lunopt::SqpResult::history )
        .def_prop_ro( "stop", []( const lunopt::SqpResult& r ) { return std::string( lunopt::stop_name( r.stop ) ); } )
        .def_ro( "counters", &lunopt::SqpResult::counters );
}

void bind_sensitivity( nb::module_& m )
{
    nb::class_< lunopt::ParameterPartials >(
        m, "ParameterPartials",
        "The parameters' partials at an answer (lunopt::ParameterPartials): of the Lagrangian's gradient (n, k), of "
        "the "
        "constraints (m, k), of the objective (k), d2L/dq2 (k, k) and of the bounds (n, k); empty: none." )
        .def(
            "__init__",
            []( lunopt::ParameterPartials* d, Eigen::MatrixXd gradient, Eigen::MatrixXd constraints,
                Eigen::VectorXd objective, Eigen::MatrixXd second, Eigen::MatrixXd lower, Eigen::MatrixXd upper )
            {
                new ( d ) lunopt::ParameterPartials{ .gradient = std::move( gradient ),
                                                     .constraints = std::move( constraints ),
                                                     .objective = std::move( objective ),
                                                     .second = std::move( second ),
                                                     .lower = std::move( lower ),
                                                     .upper = std::move( upper ) };
            },
            "gradient"_a, "constraints"_a, "objective"_a, "second"_a, "lower"_a, "upper"_a );
    nb::class_< lunopt::SensitivitySide >( m, "SensitivitySide", "One direction's side of the map: (S5), (S6)." )
        .def_ro( "z", &lunopt::SensitivitySide::z )
        .def_ro( "range", &lunopt::SensitivitySide::range )
        .def_ro( "limit", &lunopt::SensitivitySide::limit );
    nb::class_< lunopt::Sensitivity >(
        m, "SensitivityResult", "An optimum's sensitivity in the solver's unknowns (lunopt::sensitivity)." )
        .def_ro( "z", &lunopt::Sensitivity::z )
        .def_ro( "multipliers", &lunopt::Sensitivity::multipliers )
        .def_ro( "bounds", &lunopt::Sensitivity::bounds )
        .def_ro( "objective", &lunopt::Sensitivity::objective )
        .def_ro( "second", &lunopt::Sensitivity::second )
        .def_ro( "held", &lunopt::Sensitivity::held )
        .def_ro( "weak", &lunopt::Sensitivity::weak )
        .def_ro( "nu", &lunopt::Sensitivity::nu )
        .def_ro( "ahead", &lunopt::Sensitivity::ahead )
        .def_ro( "behind", &lunopt::Sensitivity::behind )
        .def_ro( "residual", &lunopt::Sensitivity::residual );
}

void bind_diagnosis( nb::module_& m )
{
    nb::class_< lunopt::SqpConstraintReport >( m, "ConstraintReport" )
        .def_ro( "name", &lunopt::SqpConstraintReport::name )
        .def_ro( "violation", &lunopt::SqpConstraintReport::violation )
        .def_ro( "multiplier", &lunopt::SqpConstraintReport::multiplier )
        .def_ro( "price", &lunopt::SqpConstraintReport::price );
    nb::class_< lunopt::SqpUnknownReport >( m, "UnknownReport" )
        .def_ro( "name", &lunopt::SqpUnknownReport::name )
        .def_ro( "value", &lunopt::SqpUnknownReport::value )
        .def_ro( "residual", &lunopt::SqpUnknownReport::residual )
        .def_ro( "bound", &lunopt::SqpUnknownReport::bound );
    nb::class_< lunopt::SqpConstraintFamily >( m, "ConstraintFamily" )
        .def_ro( "family", &lunopt::SqpConstraintFamily::family )
        .def_ro( "count", &lunopt::SqpConstraintFamily::count )
        .def_ro( "violation", &lunopt::SqpConstraintFamily::violation )
        .def_ro( "worst", &lunopt::SqpConstraintFamily::worst )
        .def_ro( "price", &lunopt::SqpConstraintFamily::price )
        .def_ro( "priciest", &lunopt::SqpConstraintFamily::priciest );
    nb::class_< lunopt::SqpUnknownFamily >( m, "UnknownFamily" )
        .def_ro( "family", &lunopt::SqpUnknownFamily::family )
        .def_ro( "count", &lunopt::SqpUnknownFamily::count )
        .def_ro( "at_bounds", &lunopt::SqpUnknownFamily::at_bounds )
        .def_ro( "residual", &lunopt::SqpUnknownFamily::residual )
        .def_ro( "unsettled", &lunopt::SqpUnknownFamily::unsettled );
    nb::class_< lunopt::SqpDiagnosis >( m, "Diagnosis", "Why a solve ended where it did (lunopt::diagnose)." )
        .def_ro( "constraint_families", &lunopt::SqpDiagnosis::constraint_families )
        .def_ro( "unknown_families", &lunopt::SqpDiagnosis::unknown_families )
        .def_ro( "least_squares", &lunopt::SqpDiagnosis::least_squares )
        .def_ro( "violated", &lunopt::SqpDiagnosis::violated )
        .def_ro( "priced", &lunopt::SqpDiagnosis::priced )
        .def_ro( "at_bounds", &lunopt::SqpDiagnosis::at_bounds )
        .def_ro( "unsettled", &lunopt::SqpDiagnosis::unsettled )
        .def_ro( "constraints", &lunopt::SqpDiagnosis::constraints )
        .def_ro( "rank", &lunopt::SqpDiagnosis::rank )
        .def_ro( "dependent", &lunopt::SqpDiagnosis::dependent )
        .def_ro( "unused", &lunopt::SqpDiagnosis::unused )
        .def( "__str__", []( const lunopt::SqpDiagnosis& d ) { return lunopt::describe( d ); } );
}

} // namespace

NB_MODULE( _lunopt, m )
{
    m.doc() = "LUNOPT's solvers on problems given as Python functions (the package lunopt's layer makes them).";
    m.attr( "__version__" ) = LUNOPT_VERSION;
    // No leak report at the interpreter's exit: an object this module made (a result kept by the pygmo algorithm) may
    // be held by another extension's (pygmo's algorithm) until after this module's teardown, which nanobind would
    // report as a leak in every script that keeps its algorithm at module level.
    nb::set_leak_warnings( false );
    // NOLINTNEXTLINE(bugprone-unused-raii,bugprone-throw-keyword-missing): registers lunopt.Error and its translation
    nb::exception< SolveError >( m, "Error" );
    bind_types( m );
    bind_diagnosis( m );
    bind_sensitivity( m );
    m.def( "heading", &lunopt::sqp_heading, "The log's heading (each iteration's line is str( Iteration ))." );
    m.def(
        "minimise_sparse", &minimise_sparse, "variables"_a, "constraints"_a, "objective"_a, "values"_a, "derivatives"_a,
        "hessian"_a.none(), "z"_a, "options"_a, "progress"_a = nb::none(), "pattern"_a = nb::none(),
        "structure"_a = nb::none(), "central"_a = true, "quasi_newton"_a = nb::none(), "quasi_newton_update"_a = "sr1",
        "objective_value"_a = nb::none(), "quasi_newton_memory"_a = 6,
        "The sparse SQP (lunopt::minimise_sparse) on Python's functions, its Hessian the problem's, by differences on "
        "a "
        "pattern or the derivatives' structure, or by quasi-Newton updates (this module's docstring): ( result, "
        "groups, "
        "widened, updates, skipped )." );
    m.def(
        "minimise_dense", &minimise_dense, "variables"_a, "constraints"_a, "objective"_a, "evaluate"_a, "z"_a,
        "options"_a, "progress"_a = nb::none(),
        "The dense SQP with a damped BFGS matrix (lunopt::minimise), for small problems without a Hessian." );
    m.def(
        "sensitivity", &sensitivity_of, "variables"_a, "constraints"_a, "objective"_a, "values"_a, "derivatives"_a,
        "hessian"_a.none(), "result"_a, "partials"_a, "pattern"_a = nb::none(), "structure"_a = nb::none(),
        "at_bound"_a = 1e-8, "weak"_a = 1e-6,
        "An optimum's sensitivity to parameters whose partials are given (lunopt::sensitivity); the Hessian the "
        "problem's, or by central differences on a pattern or the derivatives' structure's full form." );
    m.def(
        "diagnose", &diagnose, "variables"_a, "constraints"_a, "objective"_a, "values"_a, "derivatives"_a,
        "hessian"_a.none(), "result"_a, "count"_a = 10,
        "The diagnosis of a sparse solve's result (lunopt::diagnose)." );
}
