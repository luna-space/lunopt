# Getting started

## Installing

**Python.** `pip install lunopt` installs the Linux wheels (CPython 3.12 to 3.14, x86-64), with numpy. scipy is
optional (sparse matrices are accepted where it is installed), and so is pygmo (for `lunopt.sqp`, the pygmo
algorithm). From a source checkout, `pip install .` builds the module (scikit-build-core, CMake and a C++23 compiler).

**C++.** LUNOPT is header-only. With CMake, add it as a subdirectory or with `FetchContent` (it fetches Eigen 5.0.1
and [lunad](https://github.com/luna-space/lunad), the dual numbers of its automatic differentiation, unless your
project already has an `Eigen3::Eigen` or a `lunad::lunad` target), or install it (`cmake --install`) and find it:

```cmake
find_package(lunopt REQUIRED)   # or add_subdirectory(lunopt), or FetchContent
target_link_libraries(your_target PRIVATE lunopt::lunopt)
```

It needs a C++23 compiler (GCC 15 or 16, Clang 22), Eigen 5 and lunad 0.2.

## A first problem

The point of the unit circle nearest to ( 1, 2 ), with x₀ kept non-negative:

```
min ( x₀ − 1 )² + ( x₁ − 2 )²   subject to   x₀² + x₁² = 1,   x₀ ≥ 0
```

**In C++**, the quickest way to state a small problem is by automatic differentiation: write the constraints and the
objective once, generic over the number type, and `sparse_by_ad` derives the Jacobian and the Hessian with dual
numbers. Each unknown is a `Variable` (a name, bounds, a scale) and each constraint a `Constraint` (a name, a target
and a tolerance: the constraint is met when it is within the tolerance of its target).

<!-- example: examples/getting_started.cpp#problem -->
```cpp
// The point of the unit circle nearest to ( 1, 2 ), in the half plane x0 >= 0:
//   min ( x0 - 1 )^2 + ( x1 - 2 )^2   subject to   x0^2 + x1^2 = 1,   x0 >= 0.
const lunopt::SparseProblem problem = lunopt::sparse_by_ad(
    { { .name = "x0", .lower = 0.0 }, { .name = "x1" } },
    { { .name = "circle", .target = 1.0, .tolerance = 1e-10 } },
    []( const auto& x ) { return std::vector{ x[0] * x[0] + x[1] * x[1] }; },
    []( const auto& x ) { return ( x[0] - 1.0 ) * ( x[0] - 1.0 ) + ( x[1] - 2.0 ) * ( x[1] - 2.0 ); } );
```

`minimise_sparse` solves it from a starting point. It returns a `std::expected`: a result, or an error where the solver
could not run at all (a function that failed at the start, sizes that do not agree). Setting `progress` prints the
solver's log as it goes:

<!-- example: examples/getting_started.cpp#solve -->
```cpp
lunopt::SqpOptions options;
options.progress = []( const lunopt::SqpIteration& it ) { std::println( "{}", lunopt::sqp_line( it ) ); };
std::println( "{}", lunopt::sqp_heading() );
const auto r = lunopt::minimise_sparse( problem, Eigen::VectorXd{ { 0.5, 0.5 } }, options );
if ( !r )
{
    std::println( "no solve: {}: {}", r.error().component, r.error().message );
    return 1;
}
std::println(
    "{} in {} iterations: x = ( {:.6f}, {:.6f} ), f = {:.6f}, the circle's multiplier {:.6f}",
    lunopt::stop_name( r->stop ), r->iterations, r->z[0], r->z[1], r->f, r->multipliers[0] );
```

It prints

```
 iter        objective  infeasible  stationary      step     alpha  regularised  H  evals     time
    0   2.50000000e+00    5.00e+09    1.08e+00  3.61e-01  1.0000 h     1.20e+00  *      2    0.00 s
    1   1.42746914e+00    1.50e+09    1.96e-01  3.88e-01  1.0000 h     1.20e-01  *      4    0.00 s
    2   1.66291096e+00    2.04e+08    5.69e-01  2.70e-01  1.0000 h     1.20e-02  *      6    0.00 s
    3   1.52553896e+00    2.22e+07    1.17e-02  1.31e-02  1.0000 h     1.20e-03  *      7    0.00 s
    4   1.52761423e+00    2.03e+06    8.03e-04  3.97e-04  1.0000 h     1.20e-04  *      8    0.00 s
    5   1.52786373e+00    2.55e+03    2.01e-07  9.93e-08  1.0000 h     0.00e+00         9    0.00 s
    6   1.52786405e+00    1.75e-04    8.10e-15  0.00e+00  0.0000       0.00e+00         9    0.00 s
converged in 6 iterations: x = ( 0.447214, 0.894427 ), f = 1.527864, the circle's multiplier 1.236068
```

**In Python** a problem is a `lunopt.Problem` of functions of numpy arrays. Constraints are written as `c( x )` with
bounds (`constraint_lower ≤ c( x ) ≤ constraint_upper`, both 0 by default: equations `c( x ) = 0`); the Hessian is that
of `σ f + yᵀ c` for the weights the solver passes, and only its lower triangle is read.

<!-- example: examples/getting_started.py#problem -->
```python
# The point of the unit circle nearest to ( 1, 2 ), in the half plane x0 >= 0:
#   min ( x0 - 1 )^2 + ( x1 - 2 )^2   subject to   x0^2 + x1^2 - 1 = 0,   x0 >= 0.
problem = lunopt.Problem(
    objective=lambda x: (x[0] - 1.0) ** 2 + (x[1] - 2.0) ** 2,
    gradient=lambda x: np.array([2.0 * (x[0] - 1.0), 2.0 * (x[1] - 2.0)]),
    constraints=lambda x: np.array([x[0] ** 2 + x[1] ** 2 - 1.0]),
    jacobian=lambda x: np.array([[2.0 * x[0], 2.0 * x[1]]]),
    # The Hessian of sigma f + y^T c (its lower triangle is read).
    hessian=lambda x, sigma, y: np.diag([2.0 * sigma + 2.0 * y[0]] * 2),
    lower=[0.0, -np.inf],
    tolerance=1e-10,
    names=["x0", "x1"],
    constraint_names=["circle"],
)
```

<!-- example: examples/getting_started.py#solve -->
```python
r = lunopt.minimise(problem, [0.5, 0.5], progress=True)
print(f"{r.stop} in {r.iterations} iterations: x = {r.x}, f = {r.f:.6f}, the multiplier {r.multipliers[0]:.6f}")
```

The log and the answer are the same as C++'s.

## Reading the answer

The answer is ( 1, 2 ) / √5 = ( 0.447214, 0.894427 ), at f = ( √5 − 1 )² = 1.527864.

- **`converged`** (C++ `r->converged`, Python `r.converged`) says the solver's convergence test passed: every
  constraint within its tolerance, and the point stationary to the relative tolerance `optimality` (10⁻⁶ by default).
  **`met`** says the constraints alone are met. **`stop`** says why the solve ended: `converged`, or one of the reasons
  in [Solving](solving.md#why-a-solve-stopped).
- **The multipliers.** LUNOPT's Lagrangian is `f + yᵀ c`, so at a solution where no bound holds, `∇f + Jᵀ y = 0`. A
  multiplier is the price of its constraint: moving a constraint's target by δ changes the optimal objective by about
  `−y δ`. Here y = √5 − 1 = 1.236068: a circle of radius² 1 + δ brings the point nearer to ( 1, 2 ), and f* falls by
  1.236 δ. ([Sensitivity](sensitivity.md) computes such derivatives for any parameter.)
- **The log** has one line an iteration. `infeasible` is the largest constraint violation divided by its tolerance
  (1 or less: met); `stationary` how far the point is from the convergence test's stationarity (at most `optimality`
  where it holds); `step` the step's largest component in the unknowns' scales, `alpha` the share of it taken and the
  letter what the line search judged it by (`f` the objective, `h` the violation). `regularised` is the
  regularisation of the step's linear system (a trust region early on), `H` marks a Hessian evaluated anew, `evals`
  counts evaluations of the functions. Every column is described in the [reference](reference.md#the-log).

Next: [describing a problem](problems.md) in full, with derivatives written by hand.
