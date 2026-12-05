// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The KKT system's supernodal factor (sparse_ldlt.hpp; docs/algorithm.md (7), section 2): solutions against a dense
// solve, the inertia against a dense eigendecomposition, the same bits for any number of threads (the solve's leaves in
// chunks, the tasks above them on their graph or in order, a chain one task), a zero pivot, and the patterns padded and
// joined.
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SparseCore>
#include <catch2/catch_test_macros.hpp>

#include "lunopt/sparse_ldlt.hpp"

using Eigen::MatrixXd;
using Eigen::VectorXd;
using lunopt::LowerMatrix;
using Index = std::int64_t;
using Triplet = Eigen::Triplet< double, Index >;

namespace
{

// A KKT matrix [ W, J^T; J, -delta I ] of an optimal control problem by its lower triangle: `stages` stages of 4 states
// and 2 controls, x_{k+1} = A x_k + B u_k, W block diagonal (positive definite where `curvature` > 0, some of its
// diagonal negative where it is < 0), random entries from `seed`.
LowerMatrix control_kkt( Index stages, double curvature, unsigned seed )
{
    constexpr Index nx = 4;
    constexpr Index nu = 2;
    const Index per = nx + nu;
    const Index n = ( stages + 1 ) * per;
    const Index m = stages * nx;
    std::mt19937 random( seed );
    std::uniform_real_distribution< double > u( -1.0, 1.0 );
    std::vector< Triplet > entries;
    for ( Index k = 0; k <= stages; ++k )
    {
        for ( Index i = 0; i < per; ++i )
        {
            const Index r = k * per + i;
            const double sign = curvature < 0.0 && i == 0 && k % 7 == 3 ? -1.0 : 1.0;
            entries.emplace_back( r, r, sign * ( 2.0 + std::fabs( curvature ) + u( random ) ) );
            for ( Index j = 0; j < i; ++j )
            {
                entries.emplace_back( r, k * per + j, 0.3 * u( random ) );
            }
        }
    }
    for ( Index k = 0; k < stages; ++k )
    {
        for ( Index i = 0; i < nx; ++i )
        {
            const Index row = n + k * nx + i;
            entries.emplace_back( row, ( k + 1 ) * per + i, -1.0 );
            for ( Index j = 0; j < per; ++j )
            {
                entries.emplace_back( row, k * per + j, ( i == j ? 1.0 : 0.0 ) + 0.2 * u( random ) );
            }
            entries.emplace_back( row, row, -1e-8 );
        }
    }
    LowerMatrix a( n + m, n + m );
    a.setFromTriplets( entries.begin(), entries.end() );
    a.makeCompressed();
    return a;
}

// A side x side grid's five-point Laplacian with a diagonal shift, by its lower triangle: a tree that branches.
LowerMatrix grid( Index side )
{
    std::vector< Triplet > entries;
    const auto at = [side]( Index i, Index j ) { return i * side + j; };
    for ( Index i = 0; i < side; ++i )
    {
        for ( Index j = 0; j < side; ++j )
        {
            entries.emplace_back( at( i, j ), at( i, j ), 4.1 );
            if ( i > 0 )
            {
                entries.emplace_back( at( i, j ), at( i - 1, j ), -1.0 );
            }
            if ( j > 0 )
            {
                entries.emplace_back( at( i, j ), at( i, j - 1 ), -1.0 );
            }
        }
    }
    LowerMatrix a( side * side, side * side );
    a.setFromTriplets( entries.begin(), entries.end() );
    a.makeCompressed();
    return a;
}

// The whole symmetric matrix, dense.
MatrixXd dense( const LowerMatrix& a )
{
    return MatrixXd( LowerMatrix( a.selfadjointView< Eigen::Lower >() ) );
}

// The inertia by a dense eigendecomposition.
lunopt::Inertia dense_inertia( const LowerMatrix& a )
{
    const MatrixXd full = dense( a );
    const VectorXd e = Eigen::SelfAdjointEigenSolver< MatrixXd >( full, Eigen::EigenvaluesOnly ).eigenvalues();
    lunopt::Inertia out;
    out.positive = ( e.array() > 0.0 ).count();
    out.negative = ( e.array() < 0.0 ).count();
    out.zero = e.size() - out.positive - out.negative;
    return out;
}

} // namespace

TEST_CASE( "The supernodal LDL^T: solutions and inertia against dense ones (7)", "[ldlt]" )
{
    for ( const double curvature : { 1.0, -1.0 } )
    {
        const LowerMatrix a = control_kkt( 60, curvature, 7 );
        lunopt::SparseLdlt f;
        f.analyse( a );
        REQUIRE( f.factor( a ) );
        const VectorXd b = VectorXd::LinSpaced( a.rows(), -1.0, 2.0 ).array().sin();
        const VectorXd x = f.solve( b );
        const VectorXd exact = dense( a ).partialPivLu().solve( b );
        INFO( "curvature " << curvature );
        CHECK( ( x - exact ).cwiseAbs().maxCoeff() < 1e-9 * exact.cwiseAbs().maxCoeff() );
        const lunopt::Inertia signs = f.inertia();
        const lunopt::Inertia dense = dense_inertia( a );
        CHECK( signs.positive == dense.positive );
        CHECK( signs.negative == dense.negative );
        CHECK( signs.zero == 0 );
        CHECK( f.supernodes() < f.size() );
    }
}

TEST_CASE( "The supernodal LDL^T: the same factor and solutions for any number of threads", "[ldlt]" )
{
    // A grid's tree branches: tasks side by side, those above the leaves large enough for a graph of their own.
    const LowerMatrix a = grid( 240 );
    const VectorXd b = VectorXd::LinSpaced( a.rows(), -3.0, 1.0 ).array().cos();
    lunopt::SparseLdlt one( 1 );
    one.analyse( a );
    REQUIRE( one.factor( a ) );
    const VectorXd x1 = one.solve( b );
    for ( const int threads : { 2, 3, 8 } )
    {
        lunopt::SparseLdlt many( threads );
        many.analyse( a );
        REQUIRE( many.factor( a ) );
        INFO( threads << " threads, " << many.task_count() << " tasks, " << many.solve_chunks() << " chunks" );
        CHECK( many.task_count() > 1 );
        CHECK( many.solve_top_on_graph() );
        CHECK( many.pivots() == one.pivots() );
        CHECK( many.solve( b ) == x1 );
        // A second factor of the same pattern, other values: the analysis reused.
        LowerMatrix scaled = a;
        scaled *= 2.0;
        REQUIRE( many.factor( scaled ) );
        CHECK( ( many.solve( b ) - 0.5 * x1 ).cwiseAbs().maxCoeff() < 1e-12 * x1.cwiseAbs().maxCoeff() );
    }
}

TEST_CASE( "The supernodal LDL^T: a chain of supernodes one task", "[ldlt]" )
{
    // An optimal control problem's tree is a chain: a task that is its parent's only child runs with it, so the chain
    // is one task (handed over task by task it took four times the factor's time on threads).
    const LowerMatrix a = control_kkt( 4000, 1.0, 11 );
    const VectorXd b = VectorXd::LinSpaced( a.rows(), -3.0, 1.0 ).array().cos();
    lunopt::SparseLdlt one( 1 );
    one.analyse( a );
    REQUIRE( one.factor( a ) );
    const VectorXd x1 = one.solve( b );
    for ( const int threads : { 2, 8 } )
    {
        lunopt::SparseLdlt many( threads );
        many.analyse( a );
        REQUIRE( many.factor( a ) );
        INFO( threads << " threads" );
        CHECK( many.task_count() == 1 );
        CHECK( many.pivots() == one.pivots() );
        CHECK( many.solve( b ) == x1 );
    }
}

TEST_CASE( "The supernodal LDL^T: the solve's leaves in chunks on the threads, the same bits", "[ldlt]" )
{
    // Many dense blocks under a few rows they share: a tree of many leaves and a small top, which the solve runs as
    // chunks of leaves on the threads and the top in order.
    constexpr Index blocks = 1200;
    constexpr Index size = 20;
    constexpr Index shared = 3;
    const Index n = blocks * size + shared;
    std::mt19937 random( 5 );
    std::uniform_real_distribution< double > u( -1.0, 1.0 );
    std::vector< Triplet > entries;
    for ( Index k = 0; k < blocks; ++k )
    {
        for ( Index i = 0; i < size; ++i )
        {
            const Index r = k * size + i;
            entries.emplace_back( r, r, 2.0 * size + u( random ) );
            for ( Index j = 0; j < i; ++j )
            {
                entries.emplace_back( r, k * size + j, u( random ) );
            }
        }
        for ( Index s = 0; s < shared; ++s )
        {
            entries.emplace_back( blocks * size + s, k * size + size - 1, 0.01 * u( random ) );
        }
    }
    for ( Index s = 0; s < shared; ++s )
    {
        entries.emplace_back( blocks * size + s, blocks * size + s, 10.0 );
    }
    LowerMatrix a( n, n );
    a.setFromTriplets( entries.begin(), entries.end() );
    a.makeCompressed();
    const VectorXd b = VectorXd::LinSpaced( n, -2.0, 2.0 ).array().sin();
    lunopt::SparseLdlt one( 1 );
    one.analyse( a );
    REQUIRE( one.factor( a ) );
    const VectorXd x1 = one.solve( b );
    const VectorXd residual = b - LowerMatrix( a.selfadjointView< Eigen::Lower >() ) * x1;
    CHECK( residual.cwiseAbs().maxCoeff() < 1e-12 * b.cwiseAbs().maxCoeff() );
    for ( const int threads : { 2, 5, 8 } )
    {
        lunopt::SparseLdlt many( threads );
        many.analyse( a );
        REQUIRE( many.factor( a ) );
        INFO( threads << " threads, " << many.task_count() << " tasks, " << many.solve_chunks() << " chunks" );
        CHECK( many.solve_chunks() > 1 );
        CHECK( !many.solve_top_on_graph() );
        CHECK( many.solve( b ) == x1 );
    }
}

TEST_CASE( "The supernodal LDL^T: a zero pivot ends the factor", "[ldlt]" )
{
    LowerMatrix a = control_kkt( 5, 1.0, 3 );
    // The first unknown alone: its row's and column's entries 0, so its pivot is 0.
    for ( Index c = 0; c < a.outerSize(); ++c )
    {
        for ( LowerMatrix::InnerIterator it( a, c ); it; ++it )
        {
            if ( it.row() == 0 || it.col() == 0 )
            {
                it.valueRef() = 0.0;
            }
        }
    }
    lunopt::SparseLdlt f;
    f.analyse( a );
    CHECK( !f.factor( a ) );
    CHECK( !f.factored() );
}

TEST_CASE( "The supernodal LDL^T's analysis: patterns padded and joined", "[ldlt]" )
{
    const LowerMatrix a = control_kkt( 20, 1.0, 5 );
    // b: a's pattern less some entries off the diagonal.
    LowerMatrix b = a;
    Index dropped = 0;
    b.prune( [&]( Index row, Index col, double ) { return row == col || ( row + col ) % 5 != 0 || ++dropped < 0; } );
    REQUIRE( dropped > 0 );
    const lunopt::SparseLdlt::Analysis analysis( a, 1 );
    CHECK( analysis.matches( a ) );
    CHECK( !analysis.matches( b ) );
    const std::optional< LowerMatrix > padded = analysis.padded( b );
    REQUIRE( padded.has_value() );
    const LowerMatrix& bp = padded.has_value() ? *padded : b;
    CHECK( analysis.matches( bp ) );
    CHECK( MatrixXd( bp ) == MatrixXd( b ) );
    // A pattern beyond a's: none padded; the union holds both.
    const lunopt::SparseLdlt::Analysis smaller( b, 1 );
    CHECK( !smaller.padded( a ) );
    const LowerMatrix both = smaller.joined( a );
    CHECK( both.nonZeros() == a.nonZeros() );
    // The factor of the padded matrix solves b's system.
    lunopt::SparseLdlt f( std::make_shared< const lunopt::SparseLdlt::Analysis >( a, 1 ) );
    REQUIRE( f.factor( bp ) );
    const VectorXd rhs = VectorXd::Ones( b.rows() );
    const VectorXd exact = dense( b ).partialPivLu().solve( rhs );
    CHECK( ( f.solve( rhs ) - exact ).cwiseAbs().maxCoeff() < 1e-9 * exact.cwiseAbs().maxCoeff() );
}
