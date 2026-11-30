# Sensitivity

At a converged answer, LUNOPT computes the answer's derivatives with respect to the problem's parameters (a target, a
bound, a coefficient of the dynamics), without solving again: the parametric sensitivity of Fiacco and of Büskens and
Maurer, from the KKT system on the answer's active set. It gives

- dx*/dq, the answer's derivatives, and dy*/dq, the multipliers';
- df*/dq, the optimal objective's (and d²f*/dq² where asked);
- how far each parameter may move, either way, before the active set changes (a bound starts or stops holding), and
  which unknown limits it;
- one-sided derivatives where a bound is held weakly (its multiplier about zero).

## An example

The point of the circle of radius √q₂ nearest to ( q₀, q₁ ): f* = ( ‖ ( q₀, q₁ ) ‖ − √q₂ )².

<!-- example: examples/diagnosis_and_sensitivity.cpp#parametric -->
```cpp
// The point of the circle of radius sqrt( q2 ) nearest to ( q0, q1 ): f* = ( |( q0, q1 )| - sqrt( q2 ) )^2.
lunopt::SparseProblem nearest( const Eigen::VectorXd& q )
{
    return lunopt::sparse_by_ad(
        { { .name = "x0" }, { .name = "x1" } }, { { .name = "circle", .target = q[2], .tolerance = 1e-12 } },
        []( const auto& x ) { return std::vector{ ( x[0] * x[0] ) + ( x[1] * x[1] ) }; },
        [a = q[0], b = q[1]]( const auto& x )
        { return ( ( x[0] - a ) * ( x[0] - a ) ) + ( ( x[1] - b ) * ( x[1] - b ) ); } );
}
```

In C++, the parameters' partial derivatives of the problem's functions come first (here by central differences of the
problem made at q ± h, `partials_by_differences`; a problem may compute them itself), then `sensitivity` at the answer:

<!-- example: examples/diagnosis_and_sensitivity.cpp#sensitivity -->
```cpp
const Eigen::VectorXd q{ { 1.0, 2.0, 1.0 } };
const auto solved = lunopt::minimise_sparse( nearest( q ), Eigen::VectorXd{ { 0.5, 0.5 } } );
if ( !solved || !solved->converged )
{
    return 1;
}
// The parameters' partials by central differences of the problem made at q +- h; then the derivatives at the
// answer.
const auto at = []( const Eigen::VectorXd& moved ) -> std::expected< lunopt::SparseProblem, lunopt::Error >
{ return nearest( moved ); };
const auto partials = lunopt::partials_by_differences( at, q, solved->z, solved->multipliers );
const auto s = partials
                   ? lunopt::sensitivity( nearest( q ), *solved, *partials )
                   : std::expected< lunopt::Sensitivity, lunopt::Error >{ std::unexpected{ partials.error() } };
if ( !s )
{
    std::println( "no sensitivity: {}", s.error().message );
    return 1;
}
std::println( "df*/dq = ( {:.6f}, {:.6f}, {:.6f} )", s->objective[0], s->objective[1], s->objective[2] );
// The answer at q + dq predicted to first order, against a solve there.
const Eigen::VectorXd dq{ { 0.01, -0.02, 0.03 } };
const Eigen::VectorXd predicted = solved->z + ( s->z * dq );
const auto moved = lunopt::minimise_sparse( nearest( q + dq ), solved->z );
if ( !moved || !moved->converged )
{
    return 1;
}
std::println(
    "at q + dq: x predicted ( {:.6f}, {:.6f} ), solved ( {:.6f}, {:.6f} )", predicted[0], predicted[1], moved->z[0],
    moved->z[1] );
```

```
df*/dq = ( 1.105573, 2.211146, -1.236068 )
at q + dq: x predicted ( 0.461077, 0.904266 ), solved ( 0.461163, 0.904062 )
```

At q = ( 1, 2, 1 ): df*/dq₀ = 2 ( √5 − 1 ) / √5 = 1.105573, and df*/dq₂ = −( √5 − 1 ) = −1.236068, the circle's
multiplier with its sign changed: the multiplier is the derivative of the optimum with respect to the constraint's
target.

In Python, `lunopt.sensitivity( problem_at, q, result )` takes a function that makes the problem at any q, and does
the differences itself. `predict` and `predict_objective` give the answer at q + dq, to first order, or to second for
the objective with `second_order=True`:

<!-- example: examples/diagnosis_and_sensitivity.py#sensitivity -->
```python
# The point of the circle of radius sqrt( q2 ) nearest to ( q0, q1 ): f* = ( |( q0, q1 )| - sqrt( q2 ) )^2.
def nearest(q):
    return lunopt.Problem(
        objective=lambda x: float((x[0] - q[0]) ** 2 + (x[1] - q[1]) ** 2),
        gradient=lambda x: 2.0 * (x - q[:2]),
        constraints=lambda x: np.array([x @ x]),
        jacobian=lambda x: 2.0 * x.reshape(1, 2),
        hessian=lambda x, sigma, y: (2.0 * sigma + 2.0 * y[0]) * np.eye(2),
        constraint_lower=[q[2]],
        constraint_upper=[q[2]],
        tolerance=1e-12,
    )


q = np.array([1.0, 2.0, 1.0])
solved = lunopt.minimise(nearest(q), [0.5, 0.5])
s = lunopt.sensitivity(nearest, q, solved, second_order=True)
print(f"df*/dq = {s.objective}, dx*/dq =\n{s.x}")
dq = np.array([0.01, -0.02, 0.03])
moved = lunopt.minimise(nearest(q + dq), solved.x)
print(f"at q + dq: x predicted {s.predict(solved.x, dq)}, solved {moved.x}")
print(f"f* predicted {s.predict_objective(solved.f, dq):.8f}, solved {moved.f:.8f}")
```

```
df*/dq = [ 1.10557281  2.21114562 -1.23606798], dx*/dq =
[[ 0.35777088 -0.17888544  0.2236068 ]
 [-0.17888544  0.08944272  0.4472136 ]]
at q + dq: x predicted [0.46107722 0.90426589], solved [0.46116308 0.90406228]
f* predicted 1.45887732, solved 1.45886393
```

## What it is for

- **Navigation and dispersion analysis.** How a trajectory's optimum moves with an error in its initial state, a
  thrust level, a mass: dx*/dq maps a parameter's uncertainty to the optimum's.
- **Real-time updates.** Where a parameter changes a little, `predict` gives the new optimum at the cost of a
  matrix product, until the active set changes (`range_ahead`, `range_behind` say when).
- **Prices.** df*/dq is how much each parameter costs: the propellant per unit of target change, per newton of thrust.

## Its requirements

The answer must be converged, by the sparse SQP. The Hessian at the answer is the problem's, or by central
differences of its gradient (never a quasi-Newton's, which is right along the steps taken only); in C++ a problem with
a `low_rank` part is refused. The problem must have the same unknowns and constraints at every q; anything else of it
(its functions, the targets, the bounds) may depend on q.
