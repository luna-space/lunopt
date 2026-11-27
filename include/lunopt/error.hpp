// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The error type: returned as std::expected< T, lunopt::Error > by the solvers, and by the problems' functions.
//
// A problem's functions may return their own error type instead, and a caller may carry LUNOPT's errors on as its
// own: Error is made from any type with the members `component` and `message` (implicitly, so that a function
// returning std::expected< T, Theirs > fits the problem's std::function), and converts to any type that can be made
// from { .component, .message } (so that std::unexpected{ r.error() } returns into std::expected< T, Theirs >).
// std::expected does not convert where T takes anything in a constructor (Eigen's vectors and matrices): a function
// returning std::expected< Eigen::VectorXd, Theirs > passes its result through `with_error` instead.
#include <concepts>
#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <utility>

namespace lunopt
{

struct Error;

// A caller's error type with the two members of Error's.
template< class E >
concept ErrorLike = !std::same_as< std::remove_cvref_t< E >, Error > && requires( const E& e ) {
    { e.component } -> std::convertible_to< std::string >;
    { e.message } -> std::convertible_to< std::string >;
};

// A caller's error type made from { .component, .message }.
template< class E >
concept ErrorTarget = !std::same_as< E, Error > && requires( std::string s ) { E{ .component = s, .message = s }; };

struct Error
{
    std::string component; // what failed, e.g. "lunopt.sparse_sqp"
    std::string message;   // how, with the context

    Error() = default;

    Error( std::string component_, std::string message_ )
        : component( std::move( component_ ) )
        , message( std::move( message_ ) )
    {
    }

    // NOLINTNEXTLINE(google-explicit-constructor, hicpp-explicit-conversions): implicit on purpose (above)
    template< ErrorLike E >
    Error( const E& e )
        : component( e.component )
        , message( e.message )
    {
    }

    // NOLINTNEXTLINE(google-explicit-constructor, hicpp-explicit-conversions): implicit on purpose (above)
    template< ErrorTarget E >
    operator E() const
    {
        return E{ .component = component, .message = message };
    }
};

// A result with a caller's error type as one with LUNOPT's.
template< class T, ErrorLike E >
[[nodiscard]] std::expected< T, Error > with_error( std::expected< T, E > r )
{
    if ( !r )
    {
        return std::unexpected{ Error( r.error() ) };
    }
    return std::move( *r );
}

} // namespace lunopt

// "component: message"; width and alignment as for strings ({:<40}).
template<>
struct std::formatter< lunopt::Error, char > : std::formatter< std::string_view, char >
{
    auto format( const lunopt::Error& e, std::format_context& ctx ) const
    {
        const std::string text = e.component + ": " + e.message;
        return std::formatter< std::string_view, char >::format( text, ctx );
    }
};
