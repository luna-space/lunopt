// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The KKT system's factor (docs/algorithm.md (7), section 2): a sparse LDL^T without pivoting of a symmetric matrix
// given by its lower triangle, supernodal and multifrontal (Duff and Reid 1983; Liu 1992), on threads.
//
// - The analysis, once a pattern: the approximate minimum degree ordering (Eigen's AMDOrdering, as Eigen's
//   SimplicialLDLT orders), the elimination tree (Liu's algorithm with path compression), its postorder, the columns'
//   counts by their row subtrees, the fundamental supernodes (a column joins the one before where that is its only
//   difference) and their relaxed amalgamation (a supernode absorbs its last child where the explicit zeros stay few:
//   CHOLMOD's published rule, at most 4 columns always, 16 with fewer than 80 % zeros, 48 with fewer than 10 %, any
//   with fewer than 5 %), each front's rows, where its contribution lands in its parent's, and where each of the
//   matrix's entries lands in a front.
// - The factor: each supernode's front assembled from the matrix's entries, then its children's contributions in their
//   order, factored dense (blocked, Eigen's matrix products), its contribution to its parent left behind. The fronts of
//   independent subtrees on threads, small subtrees one task each; a front's arithmetic is the same whichever thread
//   computes it, so the factor is the same to the bit for any number of threads.
// - The solve: forward and backward by the supernodes' dense blocks.
//
// No pivoting (as Eigen's SimplicialLDLT): the KKT matrix is quasi-definite where it is regularised as (7) has it
// (Gill, Saunders and Shinnerl 1996), and the inertia is the pivots' signs. A pivot that is 0 or not finite ends the
// factor.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/OrderingMethods>
#include <Eigen/SparseCore>

namespace lunopt
{

// A symmetric matrix by its lower triangle, with 64-bit indices (Eigen's minimum degree ordering sums a column's row
// indices in the index type).
using LowerMatrix = Eigen::SparseMatrix< double, Eigen::ColMajor, std::int64_t >;

// The signs of a factor's pivots: the matrix's inertia (Sylvester's law of inertia).
struct Inertia
{
    Eigen::Index positive{ 0 };
    Eigen::Index negative{ 0 };
    Eigen::Index zero{ 0 };
};

class SparseLdlt;

namespace detail::ldlt_impl
{

using Index = std::int64_t;

// A std::vector indexed by signed indices (Index), as Eigen's.
template< class T >
class Array
{
public:
    Array() = default;
    explicit Array( Index count, const T& value = T{} )
        : data_( static_cast< std::size_t >( count ), value )
    {
    }
    template< class It >
    Array( It first, It last )
        : data_( first, last )
    {
    }

    [[nodiscard]] T& operator[]( Index i ) noexcept { return data_[static_cast< std::size_t >( i )]; }
    [[nodiscard]] const T& operator[]( Index i ) const noexcept { return data_[static_cast< std::size_t >( i )]; }
    [[nodiscard]] Index size() const noexcept { return static_cast< Index >( data_.size() ); }
    [[nodiscard]] bool empty() const noexcept { return data_.empty(); }
    [[nodiscard]] T* data() noexcept { return data_.data(); }
    [[nodiscard]] const T* data() const noexcept { return data_.data(); }
    [[nodiscard]] auto begin() noexcept { return data_.begin(); }
    [[nodiscard]] auto end() noexcept { return data_.end(); }
    [[nodiscard]] auto begin() const noexcept { return data_.begin(); }
    [[nodiscard]] auto end() const noexcept { return data_.end(); }
    [[nodiscard]] auto rbegin() const noexcept { return data_.rbegin(); }
    [[nodiscard]] auto rend() const noexcept { return data_.rend(); }
    [[nodiscard]] T& back() noexcept { return data_.back(); }
    [[nodiscard]] const T& back() const noexcept { return data_.back(); }
    [[nodiscard]] T& front() noexcept { return data_.front(); }
    void push_back( const T& value ) { data_.push_back( value ); }
    void pop_back() { data_.pop_back(); }
    void clear() noexcept { data_.clear(); }
    void reserve( Index count ) { data_.reserve( static_cast< std::size_t >( count ) ); }
    void resize( Index count ) { data_.resize( static_cast< std::size_t >( count ) ); }
    void assign( Index count, const T& value ) { data_.assign( static_cast< std::size_t >( count ), value ); }
    template< class It >
    void append( It first, It last )
    {
        data_.insert( data_.end(), first, last );
    }
    // The memory given back.
    void release() noexcept { std::vector< T >{}.swap( data_ ); }

private:
    std::vector< T > data_;
};

// Helper threads that run a tree of tasks, each after its children; the calling thread works too.
class Workers
{
public:
    explicit Workers( int helpers )
    {
        threads_.reserve( static_cast< std::size_t >( helpers ) );
        for ( int k = 0; k < helpers; ++k )
        {
            threads_.emplace_back( [this] { loop(); } );
        }
    }
    Workers( const Workers& ) = delete;
    Workers& operator=( const Workers& ) = delete;
    Workers( Workers&& ) = delete;
    Workers& operator=( Workers&& ) = delete;
    ~Workers()
    {
        {
            const std::scoped_lock lock( mutex_ );
            stopping_ = true;
        }
        wake_.notify_all();
        for ( std::thread& t : threads_ )
        {
            t.join();
        }
    }

    // Runs task( k ) for every k of a graph without cycles, each after the tasks of which it is a successor: task k's
    // successors next[start[k] .. start[k + 1]).
    void run( const Array< Index >& start, const Array< Index >& next, const std::function< void( Index ) >& task )
    {
        {
            const std::scoped_lock lock( mutex_ );
            start_ = &start;
            next_ = &next;
            task_ = &task;
            const Index count = start.size() - 1;
            pending_.assign( count, 0 );
            for ( const Index k : next )
            {
                ++pending_[k];
            }
            ready_.clear();
            for ( Index k = count; k-- > 0; )
            {
                if ( pending_[k] == 0 )
                {
                    ready_.push_back( k );
                }
            }
            remaining_ = count;
            ++generation_;
        }
        wake_.notify_all();
        work();
    }

    // Runs task( k ) for k = 0 .. count - 1, in any order.
    void for_each( Index count, const std::function< void( Index ) >& task )
    {
        const Array< Index > start( count + 1, 0 );
        const Array< Index > next;
        run( start, next, task );
    }

private:
    // Takes ready tasks until every task of the run is done.
    void work()
    {
        std::unique_lock lock( mutex_ );
        while ( remaining_ > 0 )
        {
            if ( ready_.empty() )
            {
                wake_.wait( lock );
                continue;
            }
            const Index k = ready_.back();
            ready_.pop_back();
            const std::function< void( Index ) >* task = task_;
            lock.unlock();
            ( *task )( k );
            lock.lock();
            --remaining_;
            for ( Index e = ( *start_ )[k]; e < ( *start_ )[k + 1]; ++e )
            {
                const Index p = ( *next_ )[e];
                if ( --pending_[p] == 0 )
                {
                    ready_.push_back( p );
                    wake_.notify_one();
                }
            }
            if ( remaining_ == 0 )
            {
                wake_.notify_all();
            }
        }
    }

    void loop()
    {
        std::uint64_t seen = 0;
        while ( true )
        {
            {
                std::unique_lock lock( mutex_ );
                wake_.wait( lock, [&] { return stopping_ || generation_ != seen; } );
                if ( stopping_ )
                {
                    return;
                }
                seen = generation_;
            }
            work();
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_;
    std::vector< std::thread > threads_;
    const Array< Index >* start_{ nullptr };
    const Array< Index >* next_{ nullptr };
    const std::function< void( Index ) >* task_{ nullptr };
    Array< Index > pending_;
    Array< Index > ready_;
    Index remaining_{ 0 };
    std::uint64_t generation_{ 0 };
    bool stopping_{ false };
};

// A supernode: columns first .. first + columns - 1 of the factor's order, its front's rows (its columns, then the
// rows its contribution updates) from rows_[structure], its block of L (rows x columns, column-major) from
// values_[values], its children children_[children .. children_end), the matrix's entries it assembles entry_*[entries
// .. entries_end), and where its contribution's rows land in its parent's front, relative_[relative ..].
struct Supernode
{
    Index first{ 0 };
    Index columns{ 0 };
    Index rows{ 0 };
    Index structure{ 0 };
    Index values{ 0 };
    Index parent{ -1 };
    Index children{ 0 };
    Index children_end{ 0 };
    Index entries{ 0 };
    Index entries_end{ 0 };
    Index relative{ 0 };
};

// The relaxed amalgamation's rule (CHOLMOD's published defaults): a merged supernode of `columns` columns whose block
// holds `zeros` of `entries` as explicit zeros.
[[nodiscard]] inline bool amalgamate( Index columns, double zeros, double entries ) noexcept
{
    const double share = entries > 0.0 ? zeros / entries : 0.0;
    return columns <= 4 || ( columns <= 16 && share < 0.8 ) || ( columns <= 48 && share < 0.1 ) || share < 0.05;
}

// The entries of a block of `columns` columns and `rows` rows, lower trapezoidal.
[[nodiscard]] inline double trapezoid( Index columns, Index rows ) noexcept
{
    return static_cast< double >( columns ) * static_cast< double >( rows ) -
           0.5 * static_cast< double >( columns ) * static_cast< double >( columns - 1 );
}

// The dense part of a front: its block L (m x ns, column-major, the front's columns: the assembled values below the
// diagonal and on it) factored in place to the unit lower trapezoid and the pivots d (ns), and its contribution u (rs x
// rs, rs = m - ns, the lower triangle) less L_21 D L_21^T. False where a pivot is 0 or not finite.
[[nodiscard]] inline bool factor_front( double* block, Index m, Index ns, double* d, double* u )
{
    using Matrix = Eigen::Matrix< double, Eigen::Dynamic, Eigen::Dynamic >;
    using Map = Eigen::Map< Matrix >;
    constexpr Index panel = 32;
    Map l( block, m, ns );
    thread_local Matrix w;
    for ( Index jb = 0; jb < ns; jb += panel )
    {
        const Index bs = std::min( panel, ns - jb );
        for ( Index j = jb; j < jb + bs; ++j )
        {
            const double pivot = l( j, j );
            if ( !std::isfinite( pivot ) || pivot == 0.0 )
            {
                return false;
            }
            d[j] = pivot;
            for ( Index k = j + 1; k < jb + bs; ++k )
            {
                const double f = l( k, j ) / pivot;
                l.col( k ).segment( k, m - k ) -= f * l.col( j ).segment( k, m - k );
            }
            l.col( j ).segment( j + 1, m - j - 1 ) /= pivot;
        }
        const Index rest = jb + bs;
        if ( rest < ns )
        {
            const Eigen::Map< const Eigen::VectorXd > pivots( d + jb, bs );
            w.noalias() = l.block( rest, jb, m - rest, bs ) * pivots.asDiagonal();
            l.block( rest, rest, m - rest, ns - rest ).noalias() -= w * l.block( rest, jb, ns - rest, bs ).transpose();
        }
    }
    const Index rs = m - ns;
    if ( rs > 0 )
    {
        const Eigen::Map< const Eigen::VectorXd > pivots( d, ns );
        Map contribution( u, rs, rs );
        w.noalias() = l.bottomRows( rs ) * pivots.asDiagonal();
        contribution.triangularView< Eigen::Lower >() -= w * l.bottomRows( rs ).transpose();
    }
    return true;
}

// The analysis of a pattern (SparseLdlt's): the order, the supernodes, the fronts' rows, the entries' places and the
// threads' tasks; immutable, shared by the factors of matrices of that pattern.
class Analysis
{
public:
    // The ordering and the symbolic factor of the matrix's pattern (its lower triangle, compressed), its tasks for
    // `threads` threads.
    Analysis( const LowerMatrix& a, int threads )
        : threads_{ std::max( threads, 1 ) }
        , n_{ a.rows() }
        , pattern_outer_( a.outerIndexPtr(), a.outerIndexPtr() + a.rows() + 1 )
        , pattern_inner_( a.innerIndexPtr(), a.innerIndexPtr() + a.nonZeros() )
    {
        symbolic( a, ordered( a ) );
        tasks();
    }

    // Whether the matrix has the pattern analysed.
    [[nodiscard]] bool matches( const LowerMatrix& a ) const
    {
        return a.isCompressed() && a.rows() == n_ && a.cols() == n_ && a.nonZeros() == pattern_inner_.size() &&
               std::equal( pattern_outer_.begin(), pattern_outer_.end(), a.outerIndexPtr() ) &&
               std::equal( pattern_inner_.begin(), pattern_inner_.end(), a.innerIndexPtr() );
    }

    // The matrix with the analysed pattern: its entries, and explicit zeros where the pattern has entries it has not;
    // none where it has an entry outside the pattern.
    [[nodiscard]] std::optional< LowerMatrix > padded( const LowerMatrix& a ) const
    {
        if ( !a.isCompressed() || a.rows() != n_ || a.cols() != n_ )
        {
            return std::nullopt;
        }
        Eigen::VectorXd values = Eigen::VectorXd::Zero( pattern_inner_.size() );
        for ( Index c = 0; c < n_; ++c )
        {
            Index at = pattern_outer_[c];
            const Index end = pattern_outer_[c + 1];
            for ( LowerMatrix::InnerIterator it( a, c ); it; ++it )
            {
                while ( at < end && pattern_inner_[at] < it.row() )
                {
                    ++at;
                }
                if ( at == end || pattern_inner_[at] != it.row() )
                {
                    return std::nullopt;
                }
                values[at] = it.value();
            }
        }
        return LowerMatrix{ Eigen::Map< const LowerMatrix >(
            n_, n_, pattern_inner_.size(), pattern_outer_.data(), pattern_inner_.data(), values.data() ) };
    }

    // The union of the matrix's pattern and the analysed one (ones on both): a pattern for the next analysis where the
    // matrices' patterns move (entries that are zero dropped by the problem).
    [[nodiscard]] LowerMatrix joined( const LowerMatrix& a ) const
    {
        std::vector< Eigen::Triplet< double, Index > > entries;
        entries.reserve( static_cast< std::size_t >( a.nonZeros() + pattern_inner_.size() ) );
        for ( Index c = 0; c < n_; ++c )
        {
            for ( Index k = pattern_outer_[c]; k < pattern_outer_[c + 1]; ++k )
            {
                entries.emplace_back( pattern_inner_[k], c, 1.0 );
            }
            for ( LowerMatrix::InnerIterator it( a, c ); it; ++it )
            {
                entries.emplace_back( it.row(), c, 1.0 );
            }
        }
        LowerMatrix out( n_, n_ );
        out.setFromTriplets( entries.begin(), entries.end() );
        return out;
    }

    [[nodiscard]] Index size() const noexcept { return n_; }
    [[nodiscard]] int threads() const noexcept { return threads_; }
    // The entries of L stored (explicit zeros of the amalgamation included), the supernodes, the threads' tasks.
    [[nodiscard]] Index stored() const noexcept { return stored_; }
    [[nodiscard]] Index supernodes() const noexcept { return nodes_.size(); }
    [[nodiscard]] Index task_count() const noexcept { return task_parent_.size(); }
    // The factor's floating-point operations, about.
    [[nodiscard]] double flops() const noexcept { return flops_; }

private:
    friend class lunopt::SparseLdlt;

    // The approximate minimum degree ordering of the matrix's pattern, as Eigen's SimplicialLDLT computes it: order[i]
    // the place of row i.
    [[nodiscard]] Array< Index > ordered( const LowerMatrix& a ) const
    {
        Array< Index > order( n_ );
        if ( n_ == 0 )
        {
            return order;
        }
        const LowerMatrix full = a.selfadjointView< Eigen::Lower >();
        Eigen::PermutationMatrix< Eigen::Dynamic, Eigen::Dynamic, Index > inverse;
        Eigen::AMDOrdering< Index > amd;
        amd( full, inverse );
        const Eigen::PermutationMatrix< Eigen::Dynamic, Eigen::Dynamic, Index > p = inverse.inverse();
        for ( Index i = 0; i < n_; ++i )
        {
            order[i] = p.indices()[i];
        }
        return order;
    }

    // The pattern of P A P^T for the order: by columns, the rows above the diagonal (upper) or below it (lower).
    struct Pattern
    {
        Array< Index > start;
        Array< Index > rows;
    };
    [[nodiscard]] Pattern permuted( const LowerMatrix& a, const Array< Index >& order, bool upper ) const
    {
        Pattern out;
        out.start.assign( n_ + 1, 0 );
        const auto each = [&]( const auto& f )
        {
            for ( Index c = 0; c < n_; ++c )
            {
                for ( LowerMatrix::InnerIterator it( a, c ); it; ++it )
                {
                    const Index i = order[it.row()];
                    const Index j = order[c];
                    if ( i != j )
                    {
                        f( upper ? std::max( i, j ) : std::min( i, j ), upper ? std::min( i, j ) : std::max( i, j ) );
                    }
                }
            }
        };
        each( [&]( Index column, Index ) { ++out.start[column + 1]; } );
        std::partial_sum( out.start.begin(), out.start.end(), out.start.begin() );
        out.rows.resize( out.start.back() );
        Array< Index > next( out.start.begin(), out.start.end() - 1 );
        each( [&]( Index column, Index row ) { out.rows[next[column]++] = row; } );
        return out;
    }

    // The elimination tree of the pattern (Liu; its upper triangle by columns).
    [[nodiscard]] Array< Index > tree( const Pattern& upper ) const
    {
        Array< Index > parent( n_, -1 );
        Array< Index > ancestor( n_, -1 );
        for ( Index k = 0; k < n_; ++k )
        {
            for ( Index p = upper.start[k]; p < upper.start[k + 1]; ++p )
            {
                Index i = upper.rows[p];
                while ( i != -1 && i < k )
                {
                    const Index next = ancestor[i];
                    ancestor[i] = k;
                    if ( next == -1 )
                    {
                        parent[i] = k;
                    }
                    i = next;
                }
            }
        }
        return parent;
    }

    // A postorder of the tree, children in increasing order: post[k] the k-th node.
    [[nodiscard]] Array< Index > postorder( const Array< Index >& parent ) const
    {
        Array< Index > head( n_, -1 );
        Array< Index > next( n_, -1 );
        for ( Index j = n_; j-- > 0; )
        {
            if ( parent[j] >= 0 )
            {
                next[j] = head[parent[j]];
                head[parent[j]] = j;
            }
        }
        Array< Index > post;
        post.reserve( n_ );
        Array< Index > stack;
        for ( Index root = 0; root < n_; ++root )
        {
            if ( parent[root] != -1 )
            {
                continue;
            }
            stack.push_back( root );
            while ( !stack.empty() )
            {
                const Index top = stack.back();
                const Index child = head[top];
                if ( child == -1 )
                {
                    stack.pop_back();
                    post.push_back( top );
                }
                else
                {
                    head[top] = next[child];
                    stack.push_back( child );
                }
            }
        }
        return post;
    }

    // The symbolic factor in the order (postordered: a subtree's columns are consecutive).
    void symbolic( const LowerMatrix& a, const Array< Index >& order )
    {
        const Array< Index > parent = postordered( a, order );
        const Array< Index > count = column_counts( permuted( a, order_, true ), parent );
        supernodes_of( amalgamated( parent, count ), parent );
        fronts( permuted( a, order_, false ) );
        place_entries( a );
    }

    // The order postordered (order_) and the elimination tree in it.
    [[nodiscard]] Array< Index > postordered( const LowerMatrix& a, const Array< Index >& order )
    {
        const Array< Index > parent = tree( permuted( a, order, true ) );
        const Array< Index > post = postorder( parent );
        Array< Index > place( n_ );
        for ( Index k = 0; k < n_; ++k )
        {
            place[post[k]] = k;
        }
        order_ = Array< Index >( n_ );
        for ( Index i = 0; i < n_; ++i )
        {
            order_[i] = place[order[i]];
        }
        Array< Index > relabelled( n_ );
        for ( Index j = 0; j < n_; ++j )
        {
            relabelled[place[j]] = parent[j] >= 0 ? place[parent[j]] : -1;
        }
        return relabelled;
    }

    // The columns' counts by their row subtrees (the diagonal included).
    [[nodiscard]] Array< Index > column_counts( const Pattern& upper, const Array< Index >& parent ) const
    {
        Array< Index > count( n_, 1 );
        Array< Index > mark( n_, -1 );
        for ( Index i = 0; i < n_; ++i )
        {
            mark[i] = i;
            for ( Index p = upper.start[i]; p < upper.start[i + 1]; ++p )
            {
                for ( Index j = upper.rows[p]; mark[j] != i; j = parent[j] )
                {
                    mark[j] = i;
                    ++count[j];
                }
            }
        }
        return count;
    }

    // The supernodes' column ranges: [begin, last] where kept[s].
    struct Ranges
    {
        Array< Index > begin;
        Array< Index > last;
        Array< char > kept;
    };

    // The fundamental supernodes (a column joins the one before where it is that one's parent with one row fewer),
    // then their relaxed amalgamation: each into its parent where it is the parent's last child and the rule allows.
    [[nodiscard]] Ranges amalgamated( const Array< Index >& parent, const Array< Index >& count ) const
    {
        Ranges out;
        for ( Index j = 0; j < n_; ++j )
        {
            if ( j == 0 || parent[j - 1] != j || count[j - 1] != count[j] + 1 )
            {
                out.begin.push_back( j );
            }
        }
        const Index fundamental = out.begin.size();
        out.last = Array< Index >( fundamental );
        Array< Index > of( n_ );
        for ( Index s = 0; s < fundamental; ++s )
        {
            out.last[s] = s + 1 < fundamental ? out.begin[s + 1] - 1 : n_ - 1;
            for ( Index j = out.begin[s]; j <= out.last[s]; ++j )
            {
                of[j] = s;
            }
        }
        // Each supernode's front rows and true nonzeros, as merged so far.
        Array< Index > rows( fundamental );
        Array< double > nonzeros( fundamental, 0.0 );
        for ( Index s = 0; s < fundamental; ++s )
        {
            rows[s] = count[out.begin[s]];
            for ( Index j = out.begin[s]; j <= out.last[s]; ++j )
            {
                nonzeros[s] += static_cast< double >( count[j] );
            }
        }
        out.kept = Array< char >( fundamental, 1 );
        for ( Index s = 0; s < fundamental; ++s )
        {
            const Index top = parent[out.last[s]];
            const Index p = top >= 0 ? of[top] : -1;
            if ( p < 0 || out.begin[p] != out.last[s] + 1 )
            {
                continue; // a root, or not its parent's last child
            }
            const Index columns = out.last[p] - out.begin[s] + 1;
            const Index front = ( out.last[s] - out.begin[s] + 1 ) + rows[p];
            const double entries = detail::ldlt_impl::trapezoid( columns, front );
            const double together = nonzeros[s] + nonzeros[p];
            if ( detail::ldlt_impl::amalgamate( columns, entries - together, entries ) )
            {
                out.begin[p] = out.begin[s];
                rows[p] = front;
                nonzeros[p] = together;
                out.kept[s] = 0;
            }
        }
        return out;
    }

    // The supernodes kept, in order, their parents and their children (in order).
    void supernodes_of( const Ranges& ranges, const Array< Index >& parent )
    {
        nodes_.clear();
        node_of_column_ = Array< Index >( n_ );
        for ( Index s = 0; s < ranges.begin.size(); ++s )
        {
            if ( ranges.kept[s] == 0 )
            {
                continue;
            }
            Supernode sn;
            sn.first = ranges.begin[s];
            sn.columns = ranges.last[s] - ranges.begin[s] + 1;
            for ( Index j = sn.first; j <= ranges.last[s]; ++j )
            {
                node_of_column_[j] = nodes_.size();
            }
            nodes_.push_back( sn );
        }
        const Index supernodes = nodes_.size();
        Array< Index > counts( supernodes + 1, 0 );
        for ( auto& sn : nodes_ )
        {
            const Index top = parent[sn.first + sn.columns - 1];
            sn.parent = top >= 0 ? node_of_column_[top] : -1;
            if ( sn.parent >= 0 )
            {
                ++counts[sn.parent + 1];
            }
        }
        std::partial_sum( counts.begin(), counts.end(), counts.begin() );
        children_ = Array< Index >( counts.back() );
        for ( Index s = 0; s < supernodes; ++s )
        {
            nodes_[s].children = counts[s];
            nodes_[s].children_end = counts[s];
        }
        for ( Index s = 0; s < supernodes; ++s )
        {
            if ( nodes_[s].parent >= 0 )
            {
                children_[nodes_[nodes_[s].parent].children_end++] = s;
            }
        }
    }

    // A front's rows below its columns: those of its columns' entries and of its children's contributions, sorted.
    void below_rows(
        const Supernode& sn, Index s, const Pattern& lower, Array< Index >& mark, Array< Index >& below ) const
    {
        const Index end = sn.first + sn.columns;
        below.clear();
        const auto add = [&]( Index i )
        {
            if ( i >= end && mark[i] != s )
            {
                mark[i] = s;
                below.push_back( i );
            }
        };
        for ( Index j = sn.first; j < end; ++j )
        {
            for ( Index p = lower.start[j]; p < lower.start[j + 1]; ++p )
            {
                add( lower.rows[p] );
            }
        }
        for ( Index c = sn.children; c < sn.children_end; ++c )
        {
            const auto& child = nodes_[children_[c]];
            for ( Index k = child.columns; k < child.rows; ++k )
            {
                add( rows_[child.structure + k] );
            }
        }
        std::ranges::sort( below );
    }

    // Each front's rows (its columns, then those below), where its children's contributions land in it, its block's
    // place; the factor's size and work.
    void fronts( const Pattern& lower )
    {
        rows_.clear();
        relative_.clear();
        Array< Index > mark( n_, -1 );
        Array< Index > position( n_, 0 );
        Array< Index > below;
        stored_ = 0;
        flops_ = 0.0;
        for ( Index s = 0; s < nodes_.size(); ++s )
        {
            auto& sn = nodes_[s];
            below_rows( sn, s, lower, mark, below );
            sn.structure = rows_.size();
            sn.rows = sn.columns + below.size();
            for ( Index j = sn.first; j < sn.first + sn.columns; ++j )
            {
                rows_.push_back( j );
            }
            rows_.append( below.begin(), below.end() );
            for ( Index k = 0; k < sn.rows; ++k )
            {
                position[rows_[sn.structure + k]] = k;
            }
            for ( Index c = sn.children; c < sn.children_end; ++c )
            {
                auto& child = nodes_[children_[c]];
                child.relative = relative_.size();
                for ( Index k = child.columns; k < child.rows; ++k )
                {
                    relative_.push_back( position[rows_[child.structure + k]] );
                }
            }
            sn.values = stored_;
            stored_ += sn.rows * sn.columns;
            flops_ += front_work( sn );
        }
    }

    // A front's floating-point operations, about: its columns' squared lengths.
    [[nodiscard]] static double front_work( const Supernode& sn )
    {
        double out = 0.0;
        for ( Index j = 0; j < sn.columns; ++j )
        {
            const auto r = static_cast< double >( sn.rows - j );
            out += r * r;
        }
        return out;
    }

    // Where each of the matrix's entries lands: grouped by supernode, its value's index and its place in the factor's
    // values.
    void place_entries( const LowerMatrix& a )
    {
        const Index supernodes = nodes_.size();
        Array< Index > counts( supernodes + 1, 0 );
        const auto node_of = [&]( Index r, Index c ) { return node_of_column_[std::min( order_[r], order_[c] )]; };
        for ( Index c = 0; c < n_; ++c )
        {
            for ( LowerMatrix::InnerIterator it( a, c ); it; ++it )
            {
                ++counts[node_of( it.row(), c ) + 1];
            }
        }
        std::partial_sum( counts.begin(), counts.end(), counts.begin() );
        entry_source_ = Array< Index >( counts.back() );
        entry_target_ = Array< Index >( counts.back() );
        Array< Index > next( counts.begin(), counts.end() - 1 );
        Array< Index > column_of( counts.back() );
        Array< Index > row_of( counts.back() );
        for ( Index c = 0; c < n_; ++c )
        {
            for ( LowerMatrix::InnerIterator it( a, c ); it; ++it )
            {
                const Index k = next[node_of( it.row(), c )]++;
                entry_source_[k] = &it.value() - a.valuePtr();
                column_of[k] = std::min( order_[it.row()], order_[c] );
                row_of[k] = std::max( order_[it.row()], order_[c] );
            }
        }
        Array< Index > position( n_, 0 );
        for ( Index s = 0; s < supernodes; ++s )
        {
            auto& sn = nodes_[s];
            sn.entries = counts[s];
            sn.entries_end = counts[s + 1];
            for ( Index k = 0; k < sn.rows; ++k )
            {
                position[rows_[sn.structure + k]] = k;
            }
            for ( Index k = sn.entries; k < sn.entries_end; ++k )
            {
                entry_target_[k] = sn.values + ( column_of[k] - sn.first ) * sn.rows + position[row_of[k]];
            }
        }
    }

    // The threads' tasks: subtrees of little work one task each (their supernodes in order), the others one each; then
    // the tasks' successors, the forward solve's places and the solve's split.
    void tasks()
    {
        partition();
        successors();
        update_start_.assign( nodes_.size() + 1, 0 );
        for ( Index k = 0; k < nodes_.size(); ++k )
        {
            update_start_[k + 1] = update_start_[k] + nodes_[k].rows - nodes_[k].columns;
        }
        solve_split();
    }

    // The solve's tasks. Its work at a supernode is its block's entries, a few hundred where the factor's is tens of
    // thousands, so that a task's handover through the workers' lock (3 to 5 us) costs as much as its work (about a
    // nanosecond an entry): the tasks without tasks below them (whole subtrees, most of them a leaf supernode alone)
    // go to the threads in chunks of about an eighth of a thread's share of their entries; the tasks above them on
    // their own graph where they hold top_task_entries each on average, else in order on the calling thread (after the
    // chunks going forward, before them going backward). On a collocated transfer with the attitude (3.3e5 rows, 1.3e5
    // supernodes, 2.5e4 leaves, the tasks above them 700 supernodes of 2000 entries) a solve took 15 ms on the
    // solver's threads, task by task, against 24 ms on one; 9.2 ms so, the same bits.
    static constexpr double top_task_entries = 16384.0;

    void solve_split()
    {
        solve_leaves_.clear();
        solve_top_.clear();
        solve_chunks_.clear();
        double top = 0.0;
        double all = 0.0;
        Array< double > leaf_entries;
        Array< Index > place( task_parent_.size(), -1 );
        for ( Index t = 0; t < task_parent_.size(); ++t )
        {
            double entries = 0.0;
            for ( Index s = task_first_[t]; s <= task_last_[t]; ++s )
            {
                entries += static_cast< double >( nodes_[s].rows ) * static_cast< double >( nodes_[s].columns );
            }
            all += entries;
            if ( down_start_[t + 1] == down_start_[t] )
            {
                solve_leaves_.push_back( t );
                leaf_entries.push_back( entries );
            }
            else
            {
                place[t] = solve_top_.size();
                solve_top_.push_back( t );
                top += entries;
            }
        }
        const double chunk = ( all - top ) / ( 8.0 * static_cast< double >( threads_ ) );
        double filled = 0.0;
        solve_chunks_.push_back( 0 );
        for ( Index k = 0; k < solve_leaves_.size(); ++k )
        {
            filled += leaf_entries[k];
            if ( filled >= chunk && k + 1 < solve_leaves_.size() )
            {
                solve_chunks_.push_back( k + 1 );
                filled = 0.0;
            }
        }
        solve_chunks_.push_back( solve_leaves_.size() );
        const Index count = solve_top_.size();
        top_graph_ = count > 1 && top >= top_task_entries * static_cast< double >( count );
        // The tasks above as a graph of their own: k's successor its parent's place, its children's places below.
        top_up_start_.assign( count + 1, 0 );
        top_up_next_.clear();
        top_down_start_.assign( count + 1, 0 );
        for ( Index k = 0; k < count; ++k )
        {
            const Index p = task_parent_[solve_top_[k]];
            top_up_start_[k + 1] = top_up_start_[k] + ( p >= 0 ? 1 : 0 );
            if ( p >= 0 )
            {
                top_up_next_.push_back( place[p] );
                ++top_down_start_[place[p] + 1];
            }
        }
        std::partial_sum( top_down_start_.begin(), top_down_start_.end(), top_down_start_.begin() );
        top_down_next_ = Array< Index >( top_up_next_.size() );
        Array< Index > fill( top_down_start_.begin(), top_down_start_.end() - 1 );
        for ( Index k = 0; k < count; ++k )
        {
            const Index p = task_parent_[solve_top_[k]];
            if ( p >= 0 )
            {
                top_down_next_[fill[place[p]]++] = k;
            }
        }
    }

    // Each subtree's work (its fronts' and their contributions') and its supernodes but the root's.
    void subtree_work( Array< double >& work, Array< Index >& descendants ) const
    {
        for ( Index s = 0; s < nodes_.size(); ++s )
        {
            const auto& sn = nodes_[s];
            const auto u = static_cast< double >( sn.rows - sn.columns );
            work[s] += front_work( sn ) + u * u + static_cast< double >( sn.rows );
            if ( sn.parent >= 0 )
            {
                work[sn.parent] += work[s];
                descendants[sn.parent] += descendants[s] + 1;
            }
        }
    }

    // The tasks: one (the calling thread alone) where the threads would cost more than the work; else every subtree of
    // at most an eighth of a thread's share whose parent's is more, whole, and every other supernode alone.
    void partition()
    {
        task_first_.clear();
        task_last_.clear();
        const Index supernodes = nodes_.size();
        Array< double > work( supernodes, 0.0 );
        Array< Index > descendants( supernodes, 0 );
        subtree_work( work, descendants );
        double total = 0.0;
        for ( Index s = 0; s < supernodes; ++s )
        {
            total += nodes_[s].parent < 0 ? work[s] : 0.0;
        }
        task_of_ = Array< Index >( supernodes, 0 );
        if ( threads_ == 1 || total < 1e6 )
        {
            if ( supernodes > 0 )
            {
                task_first_.push_back( 0 );
                task_last_.push_back( supernodes - 1 );
            }
            return;
        }
        const double small = total / ( 8.0 * threads_ );
        for ( Index s = 0; s < supernodes; ++s )
        {
            const Index p = nodes_[s].parent;
            const bool whole = work[s] <= small && ( p < 0 || work[p] > small );
            if ( whole || work[s] > small )
            {
                const Index t = task_first_.size();
                task_first_.push_back( whole ? s - descendants[s] : s );
                task_last_.push_back( s );
                for ( Index k = task_first_.back(); k <= s; ++k )
                {
                    task_of_[k] = t;
                }
            }
        }
        merge_chains();
    }

    // A task that is its parent task's only child cannot run beside it: the two are one task, and so a chain of them
    // (a collocation's tree is mostly one: 2.6e4 tasks of a supernode each, handed over one after another through the
    // workers' lock, made a KKT system of 4e5 rows factor four times and solve fourteen times slower on 14 threads than
    // on one). In postorder such a child's supernodes end where its parent's supernode begins.
    void merge_chains()
    {
        const Index count = task_first_.size();
        Array< Index > parent( count, -1 );
        Array< Index > children( count, 0 );
        for ( Index t = 0; t < count; ++t )
        {
            const Index p = nodes_[task_last_[t]].parent;
            parent[t] = p >= 0 ? task_of_[p] : -1;
            if ( parent[t] >= 0 )
            {
                ++children[parent[t]];
            }
        }
        Array< char > kept( count, 1 );
        for ( Index t = 0; t < count; ++t )
        {
            const Index p = parent[t];
            if ( p >= 0 && children[p] == 1 && task_first_[p] == task_last_[t] + 1 )
            {
                task_first_[p] = task_first_[t];
                kept[t] = 0;
            }
        }
        Array< Index > first;
        Array< Index > last;
        for ( Index t = 0; t < count; ++t )
        {
            if ( kept[t] != 0 )
            {
                for ( Index k = task_first_[t]; k <= task_last_[t]; ++k )
                {
                    task_of_[k] = first.size();
                }
                first.push_back( task_first_[t] );
                last.push_back( task_last_[t] );
            }
        }
        task_first_ = std::move( first );
        task_last_ = std::move( last );
    }

    // The tasks' parents and successors: bottom-up a task's parent, top-down its children.
    void successors()
    {
        const Index count = task_first_.size();
        task_parent_ = Array< Index >( count );
        up_start_.assign( count + 1, 0 );
        up_next_.clear();
        down_start_.assign( count + 1, 0 );
        for ( Index t = 0; t < count; ++t )
        {
            const Index p = nodes_[task_last_[t]].parent;
            task_parent_[t] = p >= 0 ? task_of_[p] : -1;
            up_start_[t + 1] = up_start_[t] + ( p >= 0 ? 1 : 0 );
            if ( p >= 0 )
            {
                up_next_.push_back( task_parent_[t] );
                ++down_start_[task_parent_[t] + 1];
            }
        }
        std::partial_sum( down_start_.begin(), down_start_.end(), down_start_.begin() );
        down_next_ = Array< Index >( up_next_.size() );
        Array< Index > fill( down_start_.begin(), down_start_.end() - 1 );
        for ( Index t = 0; t < count; ++t )
        {
            if ( task_parent_[t] >= 0 )
            {
                down_next_[fill[task_parent_[t]]++] = t;
            }
        }
    }

    int threads_;
    Index n_{ 0 };
    Array< Index > pattern_outer_;
    Array< Index > pattern_inner_;
    Array< Index > order_;
    Array< Supernode > nodes_;
    Array< Index > node_of_column_;
    Array< Index > task_of_;
    Array< Index > children_;
    Array< Index > rows_;
    Array< Index > relative_;
    Array< Index > entry_source_;
    Array< Index > entry_target_;
    Array< Index > task_parent_;
    Array< Index > task_first_;
    Array< Index > task_last_;
    Array< Index > up_start_;
    Array< Index > up_next_;
    Array< Index > down_start_;
    Array< Index > down_next_;
    Array< Index > update_start_{ 0 };
    // The solve's tasks without tasks below them (in order) and those above (in order, children before parents);
    // the chunks of solve_leaves_ handed to the threads (chunk k is [ solve_chunks_[k], solve_chunks_[k + 1] )); the
    // tasks above as a graph of their own (places in solve_top_), and whether the solve runs them so (solve_split).
    Array< Index > solve_leaves_;
    Array< Index > solve_top_;
    Array< Index > solve_chunks_;
    Array< Index > top_up_start_;
    Array< Index > top_up_next_;
    Array< Index > top_down_start_;
    Array< Index > top_down_next_;
    bool top_graph_{ false };
    Index stored_{ 0 };
    double flops_{ 0.0 };
};

} // namespace detail::ldlt_impl

// A sparse LDL^T without pivoting, supernodal and multifrontal, on threads (1: the calling thread alone; the factor is
// the same for any number): analyse() once a pattern (or adopt() an analysis made already, shared), factor() for a
// matrix's values, then solve(). Its threads are its own, or shared with other factors (one at work at a time).
class SparseLdlt
{
public:
    using Index = detail::ldlt_impl::Index;
    using Analysis = detail::ldlt_impl::Analysis;
    using Workers = detail::ldlt_impl::Workers;
    template< class T >
    using Array = detail::ldlt_impl::Array< T >;

    explicit SparseLdlt( int threads = 1 )
        : threads_{ std::max( threads, 1 ) }
    {
    }
    // A factor of the analysis's pattern on its threads, the helpers shared (none: its own where it needs them).
    explicit SparseLdlt( std::shared_ptr< const Analysis > analysis, std::shared_ptr< Workers > workers = nullptr )
        : threads_{ analysis->threads() }
        , analysis_{ std::move( analysis ) }
        , workers_{ std::move( workers ) }
    {
        d_.resize( analysis_->size() );
    }

    // The ordering and the symbolic factor of the matrix's pattern (its lower triangle, compressed).
    void analyse( const LowerMatrix& a )
    {
        analysis_ = std::make_shared< const Analysis >( a, threads_ );
        d_.resize( analysis_->size() );
        factored_ = false;
    }
    [[nodiscard]] const std::shared_ptr< const Analysis >& analysis() const noexcept { return analysis_; }
    // Whether the matrix has the pattern analysed.
    [[nodiscard]] bool analysed_for( const LowerMatrix& a ) const { return analysis_ && analysis_->matches( a ); }
    // The numeric factor of a matrix of the analysed pattern; false where a pivot is 0 or not finite.
    [[nodiscard]] bool factor( const LowerMatrix& a )
    {
        const double* values = a.valuePtr();
        values_.resize( analysis_->stored_ );
        contributions_.resize( analysis_->nodes_.size() );
        std::atomic< bool > failed{ false };
        const auto node = [&]( Index s )
        {
            if ( !failed.load( std::memory_order_relaxed ) && !factor_node( s, values ) )
            {
                failed.store( true, std::memory_order_relaxed );
            }
        };
        if ( threads_ == 1 || analysis_->task_parent_.size() <= 1 )
        {
            for ( Index s = 0; s < analysis_->nodes_.size(); ++s )
            {
                node( s );
            }
        }
        else
        {
            const std::function< void( Index ) > task = [&]( Index t )
            {
                for ( Index s = analysis_->task_first_[t]; s <= analysis_->task_last_[t]; ++s )
                {
                    node( s );
                }
            };
            workers().run( analysis_->up_start_, analysis_->up_next_, task );
        }
        for ( auto& c : contributions_ )
        {
            c.release();
        }
        factored_ = !failed.load();
        return factored_;
    }

    // The solution of the factored system for b: forward by the supernodes, each passing its update of the rows below
    // it to its parent (in the children's order, as the factor), then backward from the roots; on the threads, with the
    // same result for any number (a supernode's arithmetic and its children's order are the same whichever thread
    // runs it and whatever ran before). Not to be called concurrently on one factor.
    [[nodiscard]] Eigen::VectorXd solve( const Eigen::VectorXd& b ) const
    {
        Eigen::VectorXd x( analysis_->n_ );
        for ( Index i = 0; i < analysis_->n_; ++i )
        {
            x[analysis_->order_[i]] = b[i];
        }
        Array< double > carried( analysis_->update_start_.back() );
        const auto forward = [&]( Index s ) { forward_node( s, x, carried ); };
        const auto backward = [&]( Index s ) { backward_node( s, x ); };
        if ( threads_ == 1 || analysis_->task_parent_.size() <= 1 )
        {
            for ( Index s = 0; s < supernodes(); ++s )
            {
                forward( s );
            }
            x.array() /= d_.array();
            for ( Index s = supernodes(); s-- > 0; )
            {
                backward( s );
            }
        }
        else
        {
            solve_on_threads( x, carried );
        }
        Eigen::VectorXd out( analysis_->n_ );
        for ( Index i = 0; i < analysis_->n_; ++i )
        {
            out[i] = x[analysis_->order_[i]];
        }
        return out;
    }

    // The pivots' signs.
    [[nodiscard]] Inertia inertia() const
    {
        Inertia out;
        out.positive = static_cast< Eigen::Index >( ( d_.array() > 0.0 ).count() );
        out.negative = static_cast< Eigen::Index >( ( d_.array() < 0.0 ).count() );
        out.zero = analysis_->n_ - out.positive - out.negative;
        return out;
    }

    // The pivots, in the factor's order.
    [[nodiscard]] const Eigen::VectorXd& pivots() const noexcept { return d_; }
    [[nodiscard]] Index size() const noexcept { return analysis_->n_; }
    // The entries of L stored (explicit zeros of the amalgamation included), the supernodes, the threads' tasks.
    [[nodiscard]] Index stored() const noexcept { return analysis_->stored_; }
    [[nodiscard]] Index supernodes() const noexcept { return analysis_->nodes_.size(); }
    [[nodiscard]] Index task_count() const noexcept { return analysis_->task_parent_.size(); }
    // The solve's chunks of leaves on the threads (0: the calling thread alone), and whether the tasks above them run
    // on their own graph (else in order on the calling thread).
    [[nodiscard]] Index solve_chunks() const noexcept
    {
        const auto& a = *analysis_;
        return threads_ > 1 && a.task_parent_.size() > 1 ? a.solve_chunks_.size() - 1 : 0;
    }
    [[nodiscard]] bool solve_top_on_graph() const noexcept { return solve_chunks() > 0 && analysis_->top_graph_; }
    // The factor's floating-point operations, about.
    [[nodiscard]] double flops() const noexcept { return analysis_->flops_; }
    [[nodiscard]] bool factored() const noexcept { return factored_; }

private:
    // The solve's forward and backward passes on the threads: the leaves in chunks, the tasks above them on their graph
    // or in order (Analysis::solve_split).
    void solve_on_threads( Eigen::VectorXd& x, Array< double >& carried ) const
    {
        const auto& a = *analysis_;
        const auto up = [&]( Index t )
        {
            for ( Index s = a.task_first_[t]; s <= a.task_last_[t]; ++s )
            {
                forward_node( s, x, carried );
            }
        };
        const auto down = [&]( Index t )
        {
            for ( Index s = a.task_last_[t]; s >= a.task_first_[t]; --s )
            {
                backward_node( s, x );
            }
        };
        const auto leaves = [&]( const auto& pass )
        {
            workers().for_each(
                a.solve_chunks_.size() - 1,
                [&]( Index c )
                {
                    for ( Index k = a.solve_chunks_[c]; k < a.solve_chunks_[c + 1]; ++k )
                    {
                        pass( a.solve_leaves_[k] );
                    }
                } );
        };
        leaves( up );
        if ( a.top_graph_ )
        {
            workers().run( a.top_up_start_, a.top_up_next_, [&]( Index k ) { up( a.solve_top_[k] ); } );
        }
        else
        {
            for ( const Index t : a.solve_top_ )
            {
                up( t );
            }
        }
        x.array() /= d_.array();
        if ( a.top_graph_ )
        {
            workers().run( a.top_down_start_, a.top_down_next_, [&]( Index k ) { down( a.solve_top_[k] ); } );
        }
        else
        {
            for ( Index k = a.solve_top_.size(); k-- > 0; )
            {
                down( a.solve_top_[k] );
            }
        }
        leaves( down );
    }

    using Supernode = detail::ldlt_impl::Supernode;

    // The forward solve's supernode: its columns' values with its children's carried updates, solved by L_11, and its
    // update of the rows below it, L_21's, with its children's for those rows, carried to its parent.
    void forward_node( Index s, Eigen::VectorXd& x, Array< double >& carried ) const
    {
        const Supernode& sn = analysis_->nodes_[s];
        const Index ns = sn.columns;
        const Index rs = sn.rows - ns;
        auto xs = x.segment( sn.first, ns );
        double* f = carried.data() + analysis_->update_start_[s];
        std::fill( f, f + rs, 0.0 );
        for ( Index c = sn.children; c < sn.children_end; ++c )
        {
            const Index child = analysis_->children_[c];
            const Supernode& cn = analysis_->nodes_[child];
            const Index rc = cn.rows - cn.columns;
            const Index* relative = analysis_->relative_.data() + cn.relative;
            const double* from = carried.data() + analysis_->update_start_[child];
            for ( Index k = 0; k < rc; ++k )
            {
                const Index p = relative[k];
                if ( p < ns )
                {
                    xs[p] += from[k];
                }
                else
                {
                    f[p - ns] += from[k];
                }
            }
        }
        // Column by column down the block (L_11's below the diagonal into the columns, L_21's into the rows below): one
        // pass in the block's order, without a kernel's call for a front of a few columns.
        const double* l = values_.data() + sn.values;
        const Index m = sn.rows;
        for ( Index j = 0; j < ns; ++j )
        {
            const double xj = xs[j];
            const double* column = l + j * m;
            for ( Index i = j + 1; i < ns; ++i )
            {
                xs[i] -= column[i] * xj;
            }
            const double* below = column + ns;
            for ( Index k = 0; k < rs; ++k )
            {
                f[k] -= below[k] * xj;
            }
        }
    }

    // The backward solve's supernode: its columns less L_21^T times the rows below it (its ancestors', done), solved by
    // L_11^T: from its last column, each a dot product of its column below the diagonal with the values below it.
    void backward_node( Index s, Eigen::VectorXd& x ) const
    {
        const Supernode& sn = analysis_->nodes_[s];
        const Index ns = sn.columns;
        const Index m = sn.rows;
        auto xs = x.segment( sn.first, ns );
        thread_local Eigen::VectorXd y;
        y.resize( m );
        const Index* rows = analysis_->rows_.data() + sn.structure;
        for ( Index k = ns; k < m; ++k )
        {
            y[k] = x[rows[k]];
        }
        const double* l = values_.data() + sn.values;
        for ( Index j = ns; j-- > 0; )
        {
            const double* column = l + j * m;
            double sum = 0.0;
            for ( Index i = j + 1; i < m; ++i )
            {
                sum += column[i] * y[i];
            }
            y[j] = xs[j] - sum;
            xs[j] = y[j];
        }
    }

    // A supernode's front: assembled, factored, its contribution left for its parent.
    [[nodiscard]] bool factor_node( Index s, const double* a )
    {
        const Supernode& sn = analysis_->nodes_[s];
        const Index m = sn.rows;
        const Index ns = sn.columns;
        const Index rs = m - ns;
        double* block = values_.data() + sn.values;
        std::fill( block, block + m * ns, 0.0 );
        for ( Index k = sn.entries; k < sn.entries_end; ++k )
        {
            values_[analysis_->entry_target_[k]] += a[analysis_->entry_source_[k]];
        }
        Array< double >& u = contributions_[s];
        u.assign( rs * rs, 0.0 );
        for ( Index c = sn.children; c < sn.children_end; ++c )
        {
            const Index child = analysis_->children_[c];
            const Supernode& cn = analysis_->nodes_[child];
            Array< double >& uc = contributions_[child];
            const Index rc = cn.rows - cn.columns;
            const Index* relative = analysis_->relative_.data() + cn.relative;
            for ( Index jj = 0; jj < rc; ++jj )
            {
                const Index pj = relative[jj];
                const double* from = uc.data() + jj * rc;
                if ( pj < ns )
                {
                    double* to = block + pj * m;
                    for ( Index ii = jj; ii < rc; ++ii )
                    {
                        to[relative[ii]] += from[ii];
                    }
                }
                else
                {
                    double* to = u.data() + ( pj - ns ) * rs - ns;
                    for ( Index ii = jj; ii < rc; ++ii )
                    {
                        to[relative[ii]] += from[ii];
                    }
                }
            }
            uc.release();
        }
        return detail::ldlt_impl::factor_front( block, m, ns, d_.data() + sn.first, u.data() );
    }

    [[nodiscard]] Workers& workers() const
    {
        if ( !workers_ )
        {
            workers_ = std::make_shared< Workers >( threads_ - 1 );
        }
        return *workers_;
    }

    int threads_;
    std::shared_ptr< const Analysis > analysis_;
    mutable std::shared_ptr< Workers > workers_;
    Array< double > values_;
    Array< Array< double > > contributions_;
    Eigen::VectorXd d_;
    bool factored_{ false };
};

} // namespace lunopt
