# Describing a problem

A problem has unknowns with bounds, constraints, and an objective; the solver asks for their values and first
derivatives, and for the Hessian of the Lagrangian unless it builds one itself ([Choosing the Hessian](hessians.md)).

## Unknowns

Each unknown has a **name** (used by the diagnosis and the sensitivity), **bounds** (infinite by default: free) and a
**scale**. The solver works in the scaled unknowns x / scale, so a scale should be about the size by which the unknown
moves: a duration in days for a transfer of months, a position in kilometres. The steps, the trust region and the
convergence test are all measured in these units. An unknown left at scale 1 whose start is 10⁵ or more in size takes
that size as its scale (`scale_large_starts`; infinity turns it off).

## Constraints, equations and inequalities

In **C++**, a constraint is an equation `g_i( x ) = target` with a **tolerance**: it is met where `| g_i − target | ≤
tolerance`. The tolerance only says when a constraint is met; the solver weighs the constraints by their gradients, not
their tolerances, so a tight tolerance on one constraint does not distort the others. An inequality is an equation on
a **slack** unknown that you declare, whose bounds carry the inequality: `x₀ x₁ x₂ x₃ ≥ 25` becomes `x₀ x₁ x₂ x₃ − s =
0` with `s ≥ 25`.

In **Python**, the constraints are `c( x )` with bounds `constraint_lower ≤ c( x ) ≤ constraint_upper` (both 0 by
default). Equal bounds make an equation; different ones a range or an inequality (an infinite bound: one-sided), and the
package adds the slack itself.

**The multipliers' signs.** The Lagrangian is `f + yᵀ c`. At a solution, an equation's multiplier has either sign; an
inequality's is 0 where it is not active, `y ≤ 0` where it holds at its lower bound and `y ≥ 0` at its upper bound.
Moving an active bound by δ changes the optimum by about `−y δ`.

## Derivatives by hand (C++)

A `lunopt::SparseProblem` holds the unknowns, the constraints and four functions, each returning a `std::expected`:

- `objective( z )`: f and its gradient (an `ObjectiveValue`);
- `values( z )`: the constraints' values g alone, which the line search asks for at its trial points;
- `derivatives( z )`: g with its sparse Jacobian (m × n), asked for at the points the solver accepts;
- `hessian( z, σ, y )`: the Hessian of the Lagrangian `σ f + yᵀ g` for the weights given, as a sparse matrix of which
  only the lower triangle is read.

Hock and Schittkowski's problem 71, with its inequality on a slack:

<!-- example: examples/problem_by_hand.cpp#problem -->
```cpp
// Hock and Schittkowski's problem 71:
//   min x0 x3 ( x0 + x1 + x2 ) + x2
//   subject to x0 x1 x2 x3 >= 25,  x0^2 + x1^2 + x2^2 + x3^2 = 40,  1 <= x0, x1, x2, x3 <= 5.
// The inequality is the equation x0 x1 x2 x3 - s = 0 on a slack s >= 25 (unknown 4).
Eigen::VectorXd constraints_of( const Eigen::VectorXd& z )
{
    return Eigen::VectorXd{ { ( z[0] * z[1] * z[2] * z[3] ) - z[4], z.head( 4 ).squaredNorm() } };
}

lunopt::SparseProblem hs71()
{
    lunopt::SparseProblem p{ .variables = { { .name = "x0", .lower = 1.0, .upper = 5.0 },
                                            { .name = "x1", .lower = 1.0, .upper = 5.0 },
                                            { .name = "x2", .lower = 1.0, .upper = 5.0 },
                                            { .name = "x3", .lower = 1.0, .upper = 5.0 },
                                            { .name = "s", .lower = 25.0 } },
                             .constraints = { { .name = "product", .target = 0.0, .tolerance = 1e-10 },
                                              { .name = "sphere", .target = 40.0, .tolerance = 1e-10 } } };
    // The objective and its gradient.
    p.objective = []( const Eigen::VectorXd& z ) -> std::expected< lunopt::ObjectiveValue, lunopt::Error >
    {
        const double a = z[0] + z[1] + z[2];
        const Eigen::VectorXd gradient{ { z[3] * ( a + z[0] ), z[0] * z[3], ( z[0] * z[3] ) + 1.0, z[0] * a, 0.0 } };
        return lunopt::ObjectiveValue{ .f = ( z[0] * z[3] * a ) + z[2], .gradient = gradient };
    };
    // The constraints' values alone (the line search's trial points)...
    p.values = []( const Eigen::VectorXd& z ) -> std::expected< Eigen::VectorXd, lunopt::Error >
    { return constraints_of( z ); };
    // ... and with their Jacobian, m x n (the points the solver accepts).
    p.derivatives = []( const Eigen::VectorXd& z ) -> std::expected< lunopt::SparseEvaluation, lunopt::Error >
    {
        const std::vector< Eigen::Triplet< double > > entries{ { 0, 0, z[1] * z[2] * z[3] },
                                                               { 0, 1, z[0] * z[2] * z[3] },
                                                               { 0, 2, z[0] * z[1] * z[3] },
                                                               { 0, 3, z[0] * z[1] * z[2] },
                                                               { 0, 4, -1.0 },
                                                               { 1, 0, 2.0 * z[0] },
                                                               { 1, 1, 2.0 * z[1] },
                                                               { 1, 2, 2.0 * z[2] },
                                                               { 1, 3, 2.0 * z[3] } };
        lunopt::SparseMatrix jacobian( 2, 5 );
        jacobian.setFromTriplets( entries.begin(), entries.end() );
        return lunopt::SparseEvaluation{ .g = constraints_of( z ), .jacobian = std::move( jacobian ) };
    };
    // The lower triangle of the Lagrangian's Hessian sigma grad^2 f + y0 grad^2 g0 + y1 grad^2 g1.
    p.hessian = []( const Eigen::VectorXd& z, double sigma,
                    const Eigen::VectorXd& y ) -> std::expected< lunopt::SparseMatrix, lunopt::Error >
    {
        const double s = sigma;
        const std::vector< Eigen::Triplet< double > > entries{
            { 0, 0, ( s * 2.0 * z[3] ) + ( y[1] * 2.0 ) },
            { 1, 0, ( s * z[3] ) + ( y[0] * z[2] * z[3] ) },
            { 2, 0, ( s * z[3] ) + ( y[0] * z[1] * z[3] ) },
            { 3, 0, ( s * ( ( 2.0 * z[0] ) + z[1] + z[2] ) ) + ( y[0] * z[1] * z[2] ) },
            { 1, 1, y[1] * 2.0 },
            { 2, 1, y[0] * z[0] * z[3] },
            { 3, 1, ( s * z[0] ) + ( y[0] * z[0] * z[2] ) },
            { 2, 2, y[1] * 2.0 },
            { 3, 2, ( s * z[0] ) + ( y[0] * z[0] * z[1] ) },
            { 3, 3, y[1] * 2.0 }
        };
        lunopt::SparseMatrix w( 5, 5 );
        w.setFromTriplets( entries.begin(), entries.end() );
        return w;
    };
    return p;
}
```

<!-- example: examples/problem_by_hand.cpp#solve -->
```cpp
const auto r = lunopt::minimise_sparse( hs71(), Eigen::VectorXd{ { 1.0, 5.0, 5.0, 1.0, 25.0 } } );
if ( !r )
{
    std::println( "no solve: {}", r.error().message );
    return 1;
}
std::println(
    "{} in {} iterations: f = {:.7f} at ( {:.7f}, {:.7f}, {:.7f}, {:.7f} ), the slack {:.6f}",
    lunopt::stop_name( r->stop ), r->iterations, r->f, r->z[0], r->z[1], r->z[2], r->z[3], r->z[4] );
std::println( "multipliers: product {:.6f}, sphere {:.6f}", r->multipliers[0], r->multipliers[1] );
```

```
converged in 5 iterations: f = 17.0140173 at ( 1.0000000, 4.7429996, 3.8211500, 1.3794083 ), the slack 25.000000
multipliers: product -0.552294, sphere 0.161469
```

The product's inequality is active (the slack is on its bound, 25), and its multiplier is negative: raising the bound
25 by δ raises the optimum by 0.55 δ.

Two optional functions save work where an evaluation is dear:

- `objective_value( z )`: f alone. Where the objective's gradient costs as much as the whole Jacobian (pygmo's
  problems compute every gradient in one call), the trial points then take f alone and the gradient comes only at the
  points accepted. Python's problems always give it.
- `low_rank( z, σ, y )`: a low-rank part of the Hessian, `W = hessian + u c uᵀ` (u of a few columns), which the solver
  never forms: it factors the sparse part and solves through the rest. LUNOPT's limited-memory BFGS uses it.

And one setting, `weights`: the multipliers the solver asks the Hessian with at a new point. By default the QP's whose
step led there (`HessianWeights::Step`); `HessianWeights::LeastSquares` for a Hessian that keeps what it was asked
with, as a quasi-Newton update of the Lagrangian's does: the least-squares multipliers at the point, which carry
nothing of the step's regularisation. LUNOPT's limited-memory BFGS sets it.

**By automatic differentiation.** `lunopt::sparse_by_ad( unknowns, constraints, g, f )` builds the whole problem from
two functions written once, generic over the number type (they take a `std::vector< T >`; call functions such as
`sqrt( x )` unqualified so that the dual numbers' overloads are found). The dual numbers are
[lunad](https://lunad.readthedocs.io)'s. It is dense inside, for small problems and
tests ([Getting started](getting-started.md) uses it); a large problem assembles its sparse derivatives itself, as in
[Optimal control](optimal-control.md).

## Python's problems

The same problem in Python, with the inequality as a bound on `c( x )`. A matrix (the Jacobian, the Hessian) may be a
scipy.sparse matrix, a dense array, or triplets `( rows, columns, entries )` whose repeated places are summed:

<!-- example: examples/problem_forms.py#problem -->
```python
# Hock and Schittkowski's problem 71:
#   min x0 x3 ( x0 + x1 + x2 ) + x2
#   subject to x0 x1 x2 x3 >= 25,  x0^2 + x1^2 + x2^2 + x3^2 = 40,  1 <= x0, x1, x2, x3 <= 5.
def objective(x):
    return x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]


def gradient(x):
    a = x[0] + x[1] + x[2]
    return np.array([x[3] * (a + x[0]), x[0] * x[3], x[0] * x[3] + 1.0, x[0] * a])


def constraints(x):
    return np.array([x[0] * x[1] * x[2] * x[3], x @ x])


def jacobian(x):
    p = np.prod(x)
    return scipy.sparse.csr_matrix(np.vstack([p / x, 2.0 * x]))  # any scipy.sparse matrix, or a dense array


def hessian(x, sigma, y):
    # The lower triangle of sigma grad^2 f + y0 grad^2 c0 + y1 grad^2 c1, as triplets ( rows, columns, entries ).
    rows, columns, entries = [], [], []
    for i in range(4):
        rows.append(i)
        columns.append(i)
        entries.append(2.0 * y[1] + (2.0 * sigma * x[3] if i == 0 else 0.0))
        for j in range(i):
            others = [x[k] for k in range(4) if k not in (i, j)]
            rows.append(i)
            columns.append(j)
            entries.append(y[0] * others[0] * others[1])
    f = {(1, 0): x[3], (2, 0): x[3], (3, 0): 2.0 * x[0] + x[1] + x[2], (3, 1): x[0], (3, 2): x[0]}
    for (i, j), value in f.items():  # repeated places are summed
        rows.append(i)
        columns.append(j)
        entries.append(sigma * value)
    return rows, columns, entries


problem = lunopt.Problem(
    objective=objective,
    gradient=gradient,
    constraints=constraints,
    jacobian=jacobian,
    hessian=hessian,
    lower=[1.0] * 4,
    upper=[5.0] * 4,
    constraint_lower=[25.0, 40.0],  # c0 >= 25: an inequality (its upper bound infinite)
    constraint_upper=[np.inf, 40.0],  # c1 = 40: an equation (equal bounds)
    tolerance=1e-10,
    names=["x0", "x1", "x2", "x3"],
    constraint_names=["product", "sphere"],
)
r = lunopt.minimise(problem, [1.0, 5.0, 5.0, 1.0])
print(f"{r.stop} in {r.iterations} iterations: f = {r.f:.7f} at {np.round(r.x, 7)}, multipliers {r.multipliers}")
```

`Problem` also takes `scale` (one value, or one an unknown) and `hessian_pattern` (the places where the Hessian may be
non-zero, for the Hessian by differences); the [reference](reference.md#problem) lists every field.

## Refusing a point

A function that cannot evaluate a point (a propagation that fails, a root not found, an overflow) refuses it: in
Python it raises `lunopt.PointRefused`, in C++ it returns `std::unexpected( lunopt::Error{ ... } )`. At a trial point
the solver takes a shorter step; at the start, the solve fails with that error. Any other exception a Python function
raises ends the solve and is raised again from `minimise`.

<!-- example: examples/problem_forms.py#refused -->
```python
# A function raises lunopt.PointRefused where it cannot evaluate a point (a propagation that fails, a root not found,
# an overflow): the solver takes a shorter step. min exp( x ) - 2 x from x = -6, where the curvature is tiny and the
# steps long: the function refuses x > 2 (as if exp overflowed there), and the step that reaches beyond is shortened.
refusals = []


def exponential(x):
    if x[0] > 2.0:
        refusals.append(x[0])
        raise lunopt.PointRefused
    return np.exp(x[0]) - 2.0 * x[0]


steep = lunopt.Problem(
    objective=exponential,
    gradient=lambda x: np.array([np.exp(x[0]) - 2.0]),
    hessian=lambda x, sigma, y: np.array([[sigma * np.exp(x[0])]]),
)
r = lunopt.minimise(steep, [-6.0])
print(f"{r.stop}: x = {r.x[0]:.9f} (ln 2 = {np.log(2.0):.9f}); refused: {np.round(refusals, 3)}")
```

```
converged: x = 0.693147181 (ln 2 = 0.693147181); refused: [4.652]
```
