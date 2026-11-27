// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The diagnosis of a solve (sqp_diagnosis.hpp, (28)): at HS 71's optimum the bound held and the constraints' prices;
// on a problem whose targets contradict each other, the violated constraints, the one the Jacobian's rank leaves over,
// and an unknown nothing depends on.
#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>

#include "lunopt/ad.hpp"
#include "lunopt/sparse_sqp.hpp"
#include "lunopt/sqp_diagnosis.hpp"

using Eigen::VectorXd;

namespace
{

bool named( const std::vector< std::string >& names, const std::string& name )
{
    return std::ranges::find( names, name ) != names.end();
}

} // namespace

TEST_CASE( "The diagnosis: HS 71's optimum, its bound held and its constraints priced", "[diagnosis]" )
{
    // HS 71 with a slack s >= 0 for its inequality (test_sqp.cpp).
    const double inf = std::numeric_limits< double >::infinity();
    std::vector< lunopt::Variable > variables;
    variables.reserve( 5 );
    for ( int j = 0; j < 4; ++j )
    {
        variables.push_back( lunopt::Variable{ .name = std::format( "x[{}]", j ), .lower = 1.0, .upper = 5.0 } );
    }
    variables.push_back( lunopt::Variable{ .name = "s", .lower = 0.0, .upper = inf } );
    const auto p = lunopt::sparse_by_ad(
        variables,
        { lunopt::Constraint{ .name = "product", .tolerance = 1e-10 },
          lunopt::Constraint{ .name = "sphere", .tolerance = 1e-10 } },
        []( const auto& x )
        {
            return std::vector{ x[0] * x[1] * x[2] * x[3] - x[4] - 25.0,
                                x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] - 40.0 };
        },
        []( const auto& x ) { return x[0] * x[3] * ( x[0] + x[1] + x[2] ) + x[2]; } );
    const auto r = lunopt::minimise_sparse( p, VectorXd{ { 1.0, 5.0, 5.0, 1.0, 0.0 } } );
    REQUIRE( r );
    REQUIRE( r->converged );
    const auto d = lunopt::diagnose( p, *r );
    REQUIRE( d );
    CHECK( d->violated.empty() );
    CHECK( d->rank == 2 );
    CHECK( d->dependent.empty() );
    CHECK( d->unused.empty() );
    // x1 at its lower bound 1 and the slack at 0; both constraints priced, each family of one.
    std::vector< std::string > held;
    for ( const auto& u : d->at_bounds )
    {
        CHECK( u.bound == "lower" );
        held.push_back( u.name );
    }
    CHECK( named( held, "x[0]" ) );
    CHECK( named( held, "s" ) );
    REQUIRE( d->priced.size() == 2 );
    CHECK( d->priced[0].price >= d->priced[1].price );
    CHECK( d->priced[0].price > 0.0 );
    REQUIRE( !d->unknown_families.empty() );
    CHECK(
        std::ranges::any_of( d->unknown_families, []( const auto& f ) { return f.family == "x" && f.count == 4; } ) );
}

TEST_CASE( "The diagnosis: targets that contradict each other, and an unknown nothing depends on", "[diagnosis]" )
{
    // a + b = 1 and a + b = 2 cannot both hold; c appears nowhere.
    const auto p = lunopt::sparse_by_ad(
        { lunopt::Variable{ .name = "a" }, lunopt::Variable{ .name = "b" }, lunopt::Variable{ .name = "c" } },
        { lunopt::Constraint{ .name = "one", .target = 1.0, .tolerance = 1e-9 },
          lunopt::Constraint{ .name = "two", .target = 2.0, .tolerance = 1e-9 } },
        []( const auto& x ) { return std::vector{ x[0] + x[1], x[0] + x[1] }; },
        []( const auto& x ) { return x[0] * x[0] + x[1] * x[1]; } );
    const auto r = lunopt::minimise_sparse( p, VectorXd::Zero( 3 ), { .max_iterations = 30 } );
    REQUIRE( r );
    CHECK( !r->met );
    const auto d = lunopt::diagnose( p, *r );
    REQUIRE( d );
    CHECK( d->rank == 1 );
    CHECK( d->dependent.size() == 1 );
    CHECK( d->unused == std::vector< std::string >{ "c" } );
    REQUIRE( !d->violated.empty() );
    CHECK( std::fabs( d->violated[0].violation ) > 1.0 );
}
