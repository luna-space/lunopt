// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// Forward-mode automatic differentiation for the problems' functions (ad.hpp): Dual< T > carries a value and its
// derivatives with respect to n unknowns, any n (on the heap). Nested, Dual< Dual< double > > carries second
// derivatives (the Lagrangian's Hessian of `sparse_by_ad`). Dense: for small problems and tests.
//
// The value parts are computed with the operations of the plain computation, so that a dual's value is bitwise the
// value computed in doubles. Comparisons compare the values. Constants mix with duals: T itself, and double in
// nested duals. Functions found by argument-dependent lookup (sqrt( x ), not std::sqrt( x ), in a function generic
// over the scalar).
#include <cmath>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

namespace lunopt
{

// The derivative columns: missing columns are zero.
template< class T >
struct Derivatives
{
    std::vector< T > data{};

    [[nodiscard]] std::size_t size() const noexcept { return data.size(); }

    void resize( std::size_t n ) { data.resize( n ); }

    T& operator[]( std::size_t i ) { return data[i]; }

    const T& operator[]( std::size_t i ) const { return data[i]; }

    [[nodiscard]] T get( std::size_t i ) const { return i < data.size() ? data[i] : T{}; }
};

template< class T >
struct Dual;

namespace detail::dual_impl
{

template< class T >
struct Primal
{
    using type = T;
};

template< class T >
struct Primal< Dual< T > >
{
    using type = Primal< T >::type;
};

} // namespace detail::dual_impl

// The floating-point type at the bottom of a nest of duals.
template< class T >
using PrimalOf = detail::dual_impl::Primal< T >::type;

// S is a constant for Dual< T >: T itself or the primal type.
template< class S, class T >
concept ConstantFor = std::same_as< S, T > || std::same_as< S, PrimalOf< T > >;

template< class T >
struct Dual
{
    T v{};
    Derivatives< T > d{};

    Dual() = default;

    // NOLINTNEXTLINE(google-explicit-constructor, hicpp-explicit-conversions): a constant, exactly
    Dual( T value )
        : v( std::move( value ) )
    {
    }

    // NOLINTNEXTLINE(google-explicit-constructor, hicpp-explicit-conversions): a constant, exactly (nested duals)
    template< std::same_as< PrimalOf< T > > P >
        requires( !std::same_as< T, P > )
    Dual( P value )
        : v( T( value ) )
    {
    }

    // Integers explicitly only (Eigen writes Scalar( 0 )): x * 2 does not compile (write 2.0).
    template< std::integral I >
    explicit Dual( I value )
        : v( T( static_cast< PrimalOf< T > >( value ) ) )
    {
    }

    // Unknown number i of n: the value, the derivative e_i.
    [[nodiscard]] static Dual variable( const T& value, std::size_t i, std::size_t n )
    {
        Dual r{ value };
        r.d.resize( n );
        r.d[i] = T( PrimalOf< T >( 1.0 ) );
        return r;
    }

    [[nodiscard]] std::size_t columns() const noexcept { return d.size(); }

    Dual& operator+=( const Dual& b ) { return *this = *this + b; }
    Dual& operator-=( const Dual& b ) { return *this = *this - b; }
    Dual& operator*=( const Dual& b ) { return *this = *this * b; }
    Dual& operator/=( const Dual& b ) { return *this = *this / b; }
};

namespace detail::dual_impl
{

// r.d = ca a.d + cb b.d, the columns of either.
template< class T >
void combine( Derivatives< T >& r, const T& ca, const Derivatives< T >& a, const T& cb, const Derivatives< T >& b )
{
    const std::size_t n = a.size() < b.size() ? b.size() : a.size();
    r.resize( n );
    for ( std::size_t i = 0; i < n; ++i )
    {
        r[i] = ca * a.get( i ) + cb * b.get( i );
    }
}

// The chain rule: value f, derivative df / da.
template< class T >
[[nodiscard]] Dual< T > chain( const Dual< T >& a, T f, const T& df )
{
    Dual< T > r{ std::move( f ) };
    r.d.resize( a.d.size() );
    for ( std::size_t i = 0; i < a.d.size(); ++i )
    {
        r.d[i] = df * a.d[i];
    }
    return r;
}

template< class T >
[[nodiscard]] PrimalOf< T > primal( const T& x )
{
    if constexpr ( std::same_as< T, PrimalOf< T > > )
    {
        return x;
    }
    else
    {
        return primal( x.v );
    }
}

} // namespace detail::dual_impl

// ---- arithmetic -------------------------------------------------------------------------------------------------

template< class T >
[[nodiscard]] Dual< T > operator+( const Dual< T >& a )
{
    return a;
}

template< class T >
[[nodiscard]] Dual< T > operator-( const Dual< T >& a )
{
    Dual< T > r{ -a.v };
    r.d.resize( a.d.size() );
    for ( std::size_t i = 0; i < a.d.size(); ++i )
    {
        r.d[i] = -a.d[i];
    }
    return r;
}

template< class T >
[[nodiscard]] Dual< T > operator+( const Dual< T >& a, const Dual< T >& b )
{
    Dual< T > r{ a.v + b.v };
    const std::size_t n = a.d.size() < b.d.size() ? b.d.size() : a.d.size();
    r.d.resize( n );
    for ( std::size_t i = 0; i < n; ++i )
    {
        r.d[i] = a.d.get( i ) + b.d.get( i );
    }
    return r;
}

template< class T >
[[nodiscard]] Dual< T > operator-( const Dual< T >& a, const Dual< T >& b )
{
    Dual< T > r{ a.v - b.v };
    const std::size_t n = a.d.size() < b.d.size() ? b.d.size() : a.d.size();
    r.d.resize( n );
    for ( std::size_t i = 0; i < n; ++i )
    {
        r.d[i] = a.d.get( i ) - b.d.get( i );
    }
    return r;
}

template< class T >
[[nodiscard]] Dual< T > operator*( const Dual< T >& a, const Dual< T >& b )
{
    Dual< T > r{ a.v * b.v };
    detail::dual_impl::combine( r.d, b.v, a.d, a.v, b.d );
    return r;
}

template< class T >
[[nodiscard]] Dual< T > operator/( const Dual< T >& a, const Dual< T >& b )
{
    Dual< T > r{ a.v / b.v };
    const std::size_t n = a.d.size() < b.d.size() ? b.d.size() : a.d.size();
    r.d.resize( n );
    for ( std::size_t i = 0; i < n; ++i )
    {
        r.d[i] = ( a.d.get( i ) - r.v * b.d.get( i ) ) / b.v;
    }
    return r;
}

template< class T, ConstantFor< T > S >
[[nodiscard]] Dual< T > operator+( const Dual< T >& a, const S& c )
{
    Dual< T > r = a;
    r.v = a.v + c;
    return r;
}

template< class T, ConstantFor< T > S >
[[nodiscard]] Dual< T > operator+( const S& c, const Dual< T >& a )
{
    Dual< T > r = a;
    r.v = c + a.v;
    return r;
}

template< class T, ConstantFor< T > S >
[[nodiscard]] Dual< T > operator-( const Dual< T >& a, const S& c )
{
    Dual< T > r = a;
    r.v = a.v - c;
    return r;
}

template< class T, ConstantFor< T > S >
[[nodiscard]] Dual< T > operator-( const S& c, const Dual< T >& a )
{
    Dual< T > r = -a;
    r.v = c - a.v;
    return r;
}

template< class T, ConstantFor< T > S >
[[nodiscard]] Dual< T > operator*( const Dual< T >& a, const S& c )
{
    Dual< T > r{ a.v * c };
    r.d.resize( a.d.size() );
    for ( std::size_t i = 0; i < a.d.size(); ++i )
    {
        r.d[i] = a.d[i] * c;
    }
    return r;
}

template< class T, ConstantFor< T > S >
[[nodiscard]] Dual< T > operator*( const S& c, const Dual< T >& a )
{
    Dual< T > r{ c * a.v };
    r.d.resize( a.d.size() );
    for ( std::size_t i = 0; i < a.d.size(); ++i )
    {
        r.d[i] = c * a.d[i];
    }
    return r;
}

template< class T, ConstantFor< T > S >
[[nodiscard]] Dual< T > operator/( const Dual< T >& a, const S& c )
{
    Dual< T > r{ a.v / c };
    r.d.resize( a.d.size() );
    for ( std::size_t i = 0; i < a.d.size(); ++i )
    {
        r.d[i] = a.d[i] / c;
    }
    return r;
}

template< class T, ConstantFor< T > S >
[[nodiscard]] Dual< T > operator/( const S& c, const Dual< T >& a )
{
    Dual< T > r{ c / a.v };
    r.d.resize( a.d.size() );
    for ( std::size_t i = 0; i < a.d.size(); ++i )
    {
        r.d[i] = -r.v * a.d[i] / a.v;
    }
    return r;
}

// ---- comparisons: the values ------------------------------------------------------------------------------------

template< class A, class B >
    requires(
        std::same_as< PrimalOf< A >, PrimalOf< B > > &&
        (!std::same_as< A, PrimalOf< A > > || !std::same_as< B, PrimalOf< B > >))
[[nodiscard]] auto operator<=>( const A& a, const B& b )
{
    return detail::dual_impl::primal( a ) <=> detail::dual_impl::primal( b );
}

template< class A, class B >
    requires(
        std::same_as< PrimalOf< A >, PrimalOf< B > > &&
        (!std::same_as< A, PrimalOf< A > > || !std::same_as< B, PrimalOf< B > >))
[[nodiscard]] bool operator==( const A& a, const B& b )
{
    return detail::dual_impl::primal( a ) == detail::dual_impl::primal( b );
}

// ---- functions --------------------------------------------------------------------------------------------------

template< class T >
[[nodiscard]] Dual< T > sqrt( const Dual< T >& a )
{
    using std::sqrt;
    T s = sqrt( a.v );
    const T ds = PrimalOf< T >( 0.5 ) / s;
    return detail::dual_impl::chain( a, std::move( s ), ds );
}

template< class T >
[[nodiscard]] Dual< T > exp( const Dual< T >& a )
{
    using std::exp;
    T e = exp( a.v );
    const T de = e;
    return detail::dual_impl::chain( a, std::move( e ), de );
}

template< class T >
[[nodiscard]] Dual< T > log( const Dual< T >& a )
{
    using std::log;
    return detail::dual_impl::chain( a, log( a.v ), T( PrimalOf< T >( 1.0 ) / a.v ) );
}

template< class T >
[[nodiscard]] Dual< T > sin( const Dual< T >& a )
{
    using std::cos;
    using std::sin;
    return detail::dual_impl::chain( a, sin( a.v ), cos( a.v ) );
}

template< class T >
[[nodiscard]] Dual< T > cos( const Dual< T >& a )
{
    using std::cos;
    using std::sin;
    return detail::dual_impl::chain( a, cos( a.v ), T( -sin( a.v ) ) );
}

template< class T >
[[nodiscard]] Dual< T > tan( const Dual< T >& a )
{
    using std::tan;
    T t = tan( a.v );
    const T dt = PrimalOf< T >( 1.0 ) + t * t;
    return detail::dual_impl::chain( a, std::move( t ), dt );
}

template< class T >
[[nodiscard]] Dual< T > asin( const Dual< T >& a )
{
    using std::asin;
    using std::sqrt;
    return detail::dual_impl::chain(
        a, asin( a.v ), T( PrimalOf< T >( 1.0 ) / sqrt( PrimalOf< T >( 1.0 ) - a.v * a.v ) ) );
}

template< class T >
[[nodiscard]] Dual< T > acos( const Dual< T >& a )
{
    using std::acos;
    using std::sqrt;
    return detail::dual_impl::chain(
        a, acos( a.v ), T( PrimalOf< T >( -1.0 ) / sqrt( PrimalOf< T >( 1.0 ) - a.v * a.v ) ) );
}

template< class T >
[[nodiscard]] Dual< T > atan( const Dual< T >& a )
{
    using std::atan;
    return detail::dual_impl::chain( a, atan( a.v ), T( PrimalOf< T >( 1.0 ) / ( PrimalOf< T >( 1.0 ) + a.v * a.v ) ) );
}

// atan2( y, x ): d = ( x dy - y dx ) / ( x^2 + y^2 ).
template< class T >
[[nodiscard]] Dual< T > atan2( const Dual< T >& y, const Dual< T >& x )
{
    using std::atan2;
    Dual< T > r{ atan2( y.v, x.v ) };
    const T r2 = x.v * x.v + y.v * y.v;
    detail::dual_impl::combine( r.d, T( x.v / r2 ), y.d, T( -y.v / r2 ), x.d );
    return r;
}

template< class T >
[[nodiscard]] Dual< T > sinh( const Dual< T >& a )
{
    using std::cosh;
    using std::sinh;
    return detail::dual_impl::chain( a, sinh( a.v ), cosh( a.v ) );
}

template< class T >
[[nodiscard]] Dual< T > cosh( const Dual< T >& a )
{
    using std::cosh;
    using std::sinh;
    return detail::dual_impl::chain( a, cosh( a.v ), sinh( a.v ) );
}

template< class T >
[[nodiscard]] Dual< T > tanh( const Dual< T >& a )
{
    using std::tanh;
    T t = tanh( a.v );
    const T dt = PrimalOf< T >( 1.0 ) - t * t;
    return detail::dual_impl::chain( a, std::move( t ), dt );
}

// |a|: the derivative of a's sign (+1 at 0).
template< class T >
[[nodiscard]] Dual< T > abs( const Dual< T >& a )
{
    return detail::dual_impl::primal( a ) < PrimalOf< T >( 0.0 ) ? -a : a;
}

// a^p for a constant p.
template< class T >
[[nodiscard]] Dual< T > pow( const Dual< T >& a, PrimalOf< T > p )
{
    using std::pow;
    return detail::dual_impl::chain( a, pow( a.v, p ), T( p * pow( a.v, p - PrimalOf< T >( 1.0 ) ) ) );
}

// a^b = exp( b log a ), a > 0.
template< class T >
[[nodiscard]] Dual< T > pow( const Dual< T >& a, const Dual< T >& b )
{
    using std::log;
    using std::pow;
    Dual< T > r{ pow( a.v, b.v ) };
    detail::dual_impl::combine(
        r.d, T( b.v * pow( a.v, b.v - PrimalOf< T >( 1.0 ) ) ), a.d, T( r.v * log( a.v ) ), b.d );
    return r;
}

} // namespace lunopt
