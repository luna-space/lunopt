// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The README's example, compiled and run by the tests.
#include <cmath>
#include <cstdio>
#include <exception>
#include <print>
#include <vector>

#include <Eigen/Core>

#include "lunopt/ad.hpp"
#include "lunopt/sparse_sqp.hpp"

namespace
{

int run()
{
    // min x0^2 + x1^2  subject to  x0 x1 = 1,  x0 >= 0.
    const auto problem = lunopt::sparse_by_ad(
        { lunopt::Variable{ .name = "x0", .lower = 0.0 }, lunopt::Variable{ .name = "x1" } },
        { lunopt::Constraint{ .name = "product", .target = 1.0, .tolerance = 1e-10 } }, []( const auto& x )
        { return std::vector{ x[0] * x[1] }; }, []( const auto& x ) { return x[0] * x[0] + x[1] * x[1]; } );
    const auto r = lunopt::minimise_sparse( problem, Eigen::VectorXd{ { 2.0, 0.3 } } );
    if ( !r || !r->converged || std::fabs( r->z[0] - 1.0 ) > 1e-8 || std::fabs( r->z[1] - 1.0 ) > 1e-8 )
    {
        std::println( "the README's example did not reach ( 1, 1 )" );
        return 1;
    }
    std::println( "( {:.9f}, {:.9f} ) in {} iterations", r->z[0], r->z[1], r->iterations );
    return 0;
}

} // namespace

int main()
{
    try
    {
        return run();
    }
    catch ( const std::exception& e )
    {
        std::fputs( e.what(), stderr );
        return 2;
    }
}
