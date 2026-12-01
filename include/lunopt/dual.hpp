// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The dual numbers of the automatic differentiation (ad.hpp) are lunad's (https://github.com/luna-space/lunad):
// Dual< T > is lunad::Dual< T, lunad::Dynamic >, a value and its derivatives with respect to n unknowns, any n (on the
// heap). Nested, Dual< Dual< double > > carries second derivatives (the Lagrangian's Hessian of `sparse_by_ad`).
//
// A dual's value is bitwise the value computed in doubles. Comparisons compare the values. Constants mix with duals:
// T itself, and double in nested duals; integers only explicitly (write 2.0, not 2). The functions (sqrt, exp, sin,
// atan2, pow, sinh, ...) are lunad's, found by argument-dependent lookup: in a function generic over the scalar, call
// sqrt( x ) unqualified (with `using std::sqrt;` for double) or lunad::sqrt( x ).
#include "lunad/dual.hpp"
#include "lunad/dynamic.hpp"
#include "lunad/real.hpp"

namespace lunopt
{

template< class T >
using Dual = lunad::Dual< T, lunad::Dynamic >;

// The floating-point type at the bottom of a nest of duals.
using lunad::PrimalOf;

} // namespace lunopt
