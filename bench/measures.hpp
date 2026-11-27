// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The measures the verdict is made of (docs/benchmarks.md), at the point a solver returns, in CUTEst's form and the
// same for every solver: the largest violation of a constraint's side and of a bound, each relative to the side's size
// where that is larger than 1 (IPOPT relaxes both by 1e-8 of their size, ipopt_run.hpp); the stationarity || grad f +
// J^T y - z ||_inf with the solver's multipliers y, each inequality's put to 0 where its sign is the wrong one for the
// side it may hold (the Lagrangian f + y^T c: y <= 0 holds c at cl, y >= 0 at cu), and the bounds' z taken from the
// residual wherever a finite bound can hold it (z >= 0 at a lower bound, <= 0 at an upper); IPOPT's scaling of it, by
// s_d = max( 100, ( || y ||_1 + || z ||_1 ) / ( m + n ) ) / 100; the complementarity, the largest multiplier (y's and
// z's) times its side's distance, which judges how far from its bound a multiplier is taken (a guess of the active
// bounds by a distance failed IPOPT's answers: 1e-5 from a bound with a multiplier of 1e-3 is a KKT point to 1e-8). The
// verdict itself (verdict.py) is made from these, so that its thresholds can change without a run.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <string>

#include <Eigen/Core>

#include "cutest.hpp"

namespace bench
{

struct Measures
{
    double f{ 0.0 };
    double violation{ 0.0 };        // the constraints', relative to max( 1, | side | )
    double bound_violation{ 0.0 };  // the bounds', relative to max( 1, | bound | )
    double stationarity{ 0.0 };     // scaled as IPOPT scales its dual infeasibility
    double stationarity_raw{ 0.0 }; // unscaled
    double gradient{ 0.0 };         // || grad f ||_inf
    double complementarity{ 0.0 };
    double wrong_sign{ 0.0 }; // the largest multiplier put to 0 for its sign
};

[[nodiscard]] inline std::expected< Measures, std::string > measure(
    Cutest& p, const Eigen::VectorXd& x, const Eigen::VectorXd& y )
{
    const Integer n = p.n();
    const Integer m = p.m();
    Measures out;
    Eigen::VectorXd c( m );
    auto f = p.values( x.data(), c.data() );
    if ( !f )
    {
        return std::unexpected{ f.error() };
    }
    out.f = *f;
    Eigen::VectorXd grad( n );
    if ( auto r = p.objective( x.data(), grad.data() ); !r )
    {
        return std::unexpected{ r.error() };
    }
    out.gradient = n > 0 ? grad.cwiseAbs().maxCoeff() : 0.0;
    const auto finite = []( double b ) { return std::fabs( b ) < cutest_infinity; };
    for ( Integer i = 0; i < m; ++i )
    {
        const double lo = p.constraint_lower()[i];
        const double hi = p.constraint_upper()[i];
        if ( finite( lo ) )
        {
            out.violation = std::max( out.violation, ( lo - c[i] ) / std::max( 1.0, std::fabs( lo ) ) );
        }
        if ( finite( hi ) )
        {
            out.violation = std::max( out.violation, ( c[i] - hi ) / std::max( 1.0, std::fabs( hi ) ) );
        }
    }
    for ( Integer j = 0; j < n; ++j )
    {
        if ( finite( p.lower()[j] ) )
        {
            out.bound_violation =
                std::max( out.bound_violation, ( p.lower()[j] - x[j] ) / std::max( 1.0, std::fabs( p.lower()[j] ) ) );
        }
        if ( finite( p.upper()[j] ) )
        {
            out.bound_violation =
                std::max( out.bound_violation, ( x[j] - p.upper()[j] ) / std::max( 1.0, std::fabs( p.upper()[j] ) ) );
        }
    }
    // The multipliers with their signs checked against the sides they may hold.
    Eigen::VectorXd yy = y.size() == m ? y : Eigen::VectorXd::Zero( m );
    double y_size = 0.0;
    for ( Integer i = 0; i < m; ++i )
    {
        const double lo = p.constraint_lower()[i];
        const double hi = p.constraint_upper()[i];
        if ( !( p.equation( i ) || lo == hi ) )
        {
            if ( ( yy[i] < 0.0 && !finite( lo ) ) || ( yy[i] > 0.0 && !finite( hi ) ) )
            {
                out.wrong_sign = std::max( out.wrong_sign, std::fabs( yy[i] ) );
                yy[i] = 0.0;
            }
            const double distance = yy[i] < 0.0 ? c[i] - lo : yy[i] > 0.0 ? hi - c[i] : 0.0;
            out.complementarity = std::max( out.complementarity, std::fabs( yy[i] ) * std::max( distance, 0.0 ) );
        }
        y_size += std::fabs( yy[i] );
    }
    Eigen::VectorXd r = grad;
    Entries j;
    if ( m > 0 )
    {
        if ( auto e = p.jacobian( x.data(), j ); !e )
        {
            return std::unexpected{ e.error() };
        }
        for ( std::size_t k = 0; k < j.value.size(); ++k )
        {
            r[j.col[k]] += j.value[k] * yy[j.row[k]];
        }
    }
    double z_size = 0.0;
    for ( Integer k = 0; k < n; ++k )
    {
        const double lo = p.lower()[k];
        const double hi = p.upper()[k];
        // A bound's multiplier takes the residual where its sign is right (>= 0 at a lower bound, <= 0 at an upper).
        if ( ( finite( lo ) && r[k] > 0.0 ) || ( finite( hi ) && r[k] < 0.0 ) )
        {
            z_size += std::fabs( r[k] );
            const double distance = r[k] > 0.0 ? x[k] - lo : hi - x[k];
            out.complementarity = std::max( out.complementarity, std::fabs( r[k] ) * std::max( distance, 0.0 ) );
            r[k] = 0.0;
        }
    }
    out.stationarity_raw = n > 0 ? r.cwiseAbs().maxCoeff() : 0.0;
    const double s_max = 100.0;
    const double s_d = std::max( s_max, ( y_size + z_size ) / static_cast< double >( std::max( m + n, 1 ) ) ) / s_max;
    out.stationarity = out.stationarity_raw / s_d;
    return out;
}

} // namespace bench
