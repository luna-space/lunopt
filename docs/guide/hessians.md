# Choosing the Hessian

The SQP's step solves a quadratic model whose curvature is the Hessian of the Lagrangian, `W = σ ∇²f + Σ yᵢ ∇²cᵢ`.
LUNOPT takes it in one of four ways.

| Way | C++ | Python | Its cost |
|---|---|---|---|
| **Exact**: the problem's own | `SparseProblem::hessian` | `hessian=`; `method="exact"` | one evaluation an iteration |
| **Differences** of the gradient and the Jacobian | `with_hessian_by_differences` | `method="differences"` | a gradient and a Jacobian for each group of unknowns, every iteration (two with central differences, the default) |
| **Quasi-Newton** updates from the steps | `with_hessian_by_updates` | `method="quasi-newton"` | none beyond the iterations' own |
| The **dense SQP** with a BFGS matrix | `lunopt::minimise` | `method="bfgs"` | none; a different, dense solver for small problems |

In Python, `method="auto"` (the default) takes the exact Hessian where the problem gives one, the differences where it
gives only the Hessian's pattern (`hessian_pattern`), and otherwise the limited-memory BFGS: a problem with first
derivatives alone costs one gradient an iteration. The pygmo algorithm follows the same rules, with pygmo's
`hessians_sparsity` as the pattern.

## An example: a hanging chain

A chain of 20 links hangs between two points; its 19 inner nodes' positions are the unknowns, the links' lengths the
constraints, and the nodes' height (the potential energy) the objective:

<!-- example: examples/hessians.cpp#chain -->
```cpp
// A chain of 20 links, each 0.075 long, hung from ( 0, 0 ) and ( 1, 0 ): its 19 inner nodes' ( x, y ) the unknowns, its
// links' squared lengths the constraints, the nodes' height the objective (their potential energy).
constexpr int links = 20;
constexpr int inner = 2 * ( links - 1 ); // the unknowns
constexpr double link = 1.5 / links;

// Node i: an end, or unknowns 2 ( i - 1 ) and 2 ( i - 1 ) + 1.
template< class T >
std::pair< T, T > node( const std::vector< T >& z, int i )
{
    if ( i == 0 || i == links )
    {
        return { T( i == 0 ? 0.0 : 1.0 ), T( 0.0 ) };
    }
    const std::size_t k = 2 * static_cast< std::size_t >( i - 1 );
    return { z[k], z[k + 1] };
}

lunopt::SparseProblem chain()
{
    std::vector< lunopt::Variable > unknowns;
    std::vector< lunopt::Constraint > lengths;
    unknowns.reserve( static_cast< std::size_t >( inner ) );
    lengths.reserve( static_cast< std::size_t >( links ) );
    for ( int i = 1; i < links; ++i )
    {
        unknowns.push_back( { .name = std::format( "x[{}]", i ) } );
        unknowns.push_back( { .name = std::format( "y[{}]", i ) } );
    }
    for ( int i = 0; i < links; ++i )
    {
        lengths.push_back( { .name = std::format( "link[{}]", i ), .target = link * link, .tolerance = 1e-12 } );
    }
    const auto squared_lengths = []( const auto& z )
    {
        using T = std::remove_cvref_t< decltype( z[0] ) >;
        std::vector< T > out;
        for ( int i = 0; i < links; ++i )
        {
            const auto [xa, ya] = node( z, i );
            const auto [xb, yb] = node( z, i + 1 );
            out.push_back( ( ( xb - xa ) * ( xb - xa ) ) + ( ( yb - ya ) * ( yb - ya ) ) );
        }
        return out;
    };
    const auto height = []( const auto& z )
    {
        using T = std::remove_cvref_t< decltype( z[0] ) >;
        T sum( 0.0 );
        for ( int i = 1; i < links; ++i )
        {
            sum += node( z, i ).second;
        }
        return sum;
    };
    return lunopt::sparse_by_ad( std::move( unknowns ), std::move( lengths ), squared_lengths, height );
}
```

The same problem with its Hessian made each way. The differences need the Hessian's sparsity pattern; here the
Jacobian's structure gives it (each constraint's curvature lies among its own unknowns):

<!-- example: examples/hessians.cpp#hessians -->
```cpp
// By differences of the gradient, on the Hessian's pattern: here the one the Jacobian's structure gives (each
// constraint's curvature among its own unknowns; the objective is linear).
const auto first = exact.derivatives( start );
if ( !first )
{
    return 1;
}
const lunopt::SparseMatrix pattern = lunopt::hessian_pattern( first->jacobian, {} );
const auto by_differences = [&]( lunopt::SparseProblem p )
{ return lunopt::with_hessian_by_differences( std::move( p ), pattern ); };
// By quasi-Newton updates: the symmetric rank-one updates of each function's own Hessian, and the limited-memory
// BFGS of the whole Lagrangian's.
const auto by_rank_one = []( lunopt::SparseProblem p )
{ return lunopt::with_hessian_by_updates( std::move( p ) ); };
const auto by_limited_bfgs = []( lunopt::SparseProblem p )
{
    return lunopt::with_hessian_by_updates(
        std::move( p ), { .update = lunopt::QuasiNewtonUpdate::LimitedBfgs, .memory = 6 } );
};
```

Each solve's evaluations of the derivatives (a gradient and a Jacobian each) counted:

```
38 unknowns; the differences' groups: 6
Hessian           iterations  evaluations  derivatives        height
exact                      8            9            9  -6.048005865
differences                8            9          105  -6.048005865
rank-one                   8           14            9  -6.048005865
limited BFGS              27           33           28  -6.048005865
```

In Python, the same chain (`examples/hessians.py`) with each method:

<!-- example: examples/hessians.py#methods -->
```python
ways = {
    "exact": (chain(True), {}),
    "auto": (chain(False), {}),  # no Hessian: the limited-memory BFGS
    "differences": (chain(False), {"method": "differences"}),
    "rank-one": (chain(False), {"method": "quasi-newton"}),
}
results = {}
for name, (problem, options) in ways.items():
    calls.update(gradient=0, jacobian=0)
    r = results[name] = lunopt.minimise(problem, start, **options)
    print(
        f"{name:12} {r.method:13} {r.quasi_newton_update:6} {r.iterations:3} iterations, "
        f"{calls['gradient']:3} gradients, {calls['jacobian']:3} Jacobians, height {r.f:.9f}"
    )
```

```
exact        exact                  8 iterations,  10 gradients,   9 Jacobians, height -6.048005865
auto         quasi-newton  lbfgs   27 iterations,  29 gradients,  28 Jacobians, height -6.048005865
differences  differences            8 iterations, 108 gradients, 107 Jacobians, height -6.048005865
rank-one     quasi-newton  sr1      8 iterations,  10 gradients,   9 Jacobians, height -6.048005865
```

## The exact Hessian

The fastest where it is available: few iterations, each with one Hessian. The automatic differentiation of
`sparse_by_ad` gives it for small problems; a large one assembles it from its blocks (each collocation interval's, each
segment's), as in [Optimal control](optimal-control.md). A Hessian of either sign is fine: the solver corrects the
inertia of its linear system.

## The Hessian by differences

The Hessian is estimated from differences of the Lagrangian's gradient along groups of unknowns that share no row of
its pattern (Powell and Toint's symmetric grouping), so a Hessian costs as many gradient-and-Jacobian evaluations as
there are groups (twice that with central differences, the default; `central=False` halves it at about 10⁻⁸ accuracy
instead of 10⁻¹¹). A banded or block pattern has few groups however many unknowns it has: the chain's 38 unknowns need 6.

The pattern is the problem's (`hessian_pattern`) or, without one, the one its first derivatives' structure gives: each
constraint's curvature among the unknowns of its Jacobian row, and the objective's on the diagonal. That guess is
checked at the first Hessian by one more difference and widened where it fails. Give the pattern where you know it, or
where a Jacobian entry that is not always zero happens to be zero at the start. In C++, `hessian_pattern( jacobian,
objective_unknowns, ObjectiveCurvature::Diagonal )` makes the derived pattern from a Jacobian.

Use it where the problem has cheap first derivatives and no Hessian, and its structure is sparse.

## Quasi-Newton Hessians

Updates from the steps and the changes of the gradients, at no evaluation beyond the iterations' own: for problems
whose evaluations are dear (propagations: single and multiple shooting, an arc's adjoints). `quasi_newton_update` (C++
`QuasiNewtonOptions::update`) chooses the update:

- **`"lbfgs"`, the limited-memory BFGS** (`QuasiNewtonUpdate::LimitedBfgs`): the whole Lagrangian's Hessian by damped
  BFGS updates from the last `quasi_newton_memory` steps (6 by default; `QuasiNewtonOptions::memory`), kept as a
  diagonal and a low-rank part, so that no dense matrix exists and the problem can have any size. It is always positive
  definite: the solver never has to shift it, which keeps the steps long where the Hessian is strongly indefinite. It
  usually takes more iterations than an exact Hessian, each costing one gradient. `auto` takes it without a Hessian.
- **`"sr1"`, the symmetric rank-one updates** (the default of `method="quasi-newton"`): each function's own Hessian,
  objective and constraints separately, over the unknowns it involves. A function's Hessian of either sign is learned,
  and a quadratic function's exactly once the steps span its unknowns: the chain's links are quadratic, so the
  rank-one updates take as many iterations there as the exact Hessian. An objective of more than 200 unknowns is taken
  by differences of its own gradient instead.
- **`"bfgs"`, the dense damped BFGS**: the limited memory's matrix in full, for up to 1000 unknowns. It keeps curvature
  the multipliers have since changed, and usually takes more iterations than the limited memory.

The quasi-Newton Hessians start at zero (the solver's regularisation makes the first steps); the rank-one updates can
also start from one round of differences (`quasi_newton_start="differences"`).

## The dense SQP

`method="bfgs"` (C++ `lunopt::minimise` on a `DenseProblem`) is a different solver: dense, with a damped BFGS matrix
and an active-set QP, for problems of a few dozen unknowns. It has none of the sparse SQP's safeguards (the filter, the
feasibility restoration, the fallback); for anything larger, take the sparse SQP's limited-memory BFGS.

## Which to use

| The problem has | Use |
|---|---|
| a Hessian | the exact Hessian (`auto`) |
| cheap first derivatives, a sparse structure | differences (`method="differences"`, or `auto` with `hessian_pattern`) |
| dear first derivatives (each a propagation), few unknowns a function | rank-one updates (`method="quasi-newton"`) |
| dear first derivatives, a strongly indefinite Hessian, or many unknowns | the limited-memory BFGS (`auto`) |

Measure on your own problem: the iterations differ by a few times between the ways, and the cost of an iteration by
much more.
