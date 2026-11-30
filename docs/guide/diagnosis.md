# When a solve fails

A solve that ends `infeasible`, `stalled` or out of iterations has a reason, and it is usually in the problem: a
constraint that cannot be met, two that contradict each other, an unknown nothing depends on, a derivative that is
wrong, unknowns of very different sizes. `diagnose` reports what the problem looks like at the result's point.

## An infeasible problem

The circle x₀² + x₁² = 9 does not meet the box [ 0, 1 ] × [ 0, 2 ]: the nearest the constraint can come is the box's
corner ( 1, 2 ), where x₀² + x₁² = 5.

<!-- example: examples/diagnosis_and_sensitivity.cpp#infeasible -->
```cpp
// The circle x0^2 + x1^2 = 9 does not meet the box 0 <= x0 <= 1, 0 <= x1 <= 2: the solve ends at the least violation,
// the box's corner ( 1, 2 ).
lunopt::SparseProblem infeasible()
{
    return lunopt::sparse_by_ad(
        { { .name = "x0", .lower = 0.0, .upper = 1.0 }, { .name = "x1", .lower = 0.0, .upper = 2.0 } },
        { { .name = "circle", .target = 9.0, .tolerance = 1e-8 } },
        []( const auto& x ) { return std::vector{ ( x[0] * x[0] ) + ( x[1] * x[1] ) }; },
        []( const auto& x ) { return ( x[0] * x[0] ) + ( x[1] * x[1] ); } );
}
```

<!-- example: examples/diagnosis_and_sensitivity.cpp#diagnose -->
```cpp
const lunopt::SparseProblem p = infeasible();
const auto r = lunopt::minimise_sparse( p, Eigen::VectorXd{ { 0.2, 0.3 } } );
if ( !r )
{
    std::println( "no solve: {}", r.error().message );
    return 1;
}
std::println( "stop: {}, constraints met: {}", lunopt::stop_name( r->stop ), r->met );
const auto d = lunopt::diagnose( p, *r );
if ( !d )
{
    std::println( "no diagnosis: {}", d.error().message );
    return 1;
}
std::println( "{}", lunopt::describe( *d ) );
```

```
stop: infeasible, constraints met: false
constraints by family (violation in tolerances; price | lambda | x tolerance):
  circle                    1  worst  -4.00e+08 (circle)  price   6.63e+00 (circle)
unknowns by family (the largest stationarity residual, relative):
  x0                        1  at a bound    0  residual  -3.32e+08 (x0)
  x1                        1  at a bound    0  residual  -6.63e+08 (x1)
the constraints' Jacobian: rank 1 of 1 constraints
violated (in tolerances):
  circle                    -4.000e+08
the highest prices (| lambda | x tolerance; d f / d target = -lambda):
  circle                     6.631e+00   d f / d target  +6.631e+08
the largest stationarity residuals (relative):
  x1                       +1.999988e+00   -6.63e+08
  x0                       +9.999942e-01   -3.32e+08
```

Python's is the same (`print( lunopt.diagnose( problem, result ) )`; `examples/diagnosis_and_sensitivity.py`):

<!-- example: examples/diagnosis_and_sensitivity.py#diagnose -->
```python
# The circle x0^2 + x1^2 = 9 does not meet the box 0 <= x0 <= 1, 0 <= x1 <= 2.
box = lunopt.Problem(
    objective=lambda x: float(x @ x),
    gradient=lambda x: 2.0 * x,
    constraints=lambda x: np.array([x @ x - 9.0]),
    jacobian=lambda x: 2.0 * x.reshape(1, 2),
    hessian=lambda x, sigma, y: (2.0 * sigma + 2.0 * y[0]) * np.eye(2),
    lower=[0.0, 0.0],
    upper=[1.0, 2.0],
    tolerance=1e-8,
    names=["x0", "x1"],
    constraint_names=["circle"],
)
r = lunopt.minimise(box, [0.2, 0.3])
print(f"stop: {r.stop}, met: {r.met}, at {r.x}")
print(lunopt.diagnose(box, r))
```

## Reading the report

- **Families.** Unknowns and constraints are grouped by their names without indices (`x[3]` and `x[17]` are the family
  `x`; `phase[1].defect[3][2]` is `phase.defect`), so that a problem of thousands of unknowns reads in a few lines.
- **Violated**: the constraints beyond their tolerance, the worst first, in units of their tolerance. Here the circle
  is 4 short (`−4·10⁸` tolerances of 10⁻⁸): the constraint cannot be met.
- **Prices**: each constraint's multiplier times its tolerance, the objective's change for a change of a tolerance in
  its target (`d f / d target = −λ`). At a converged answer, a high price points at the constraint that limits the
  objective most; at an infeasible point the multipliers have no such meaning.
- **At a bound**: the unknowns held at a bound (within 10⁻⁶ of it, relative). The restoration ended 6·10⁻⁶ short of
  the corner, so neither counts as held here.
- **Stationarity residuals**: the unknowns where the balance `∇f + Jᵀ λ = 0` fails most. Both pull outwards (negative:
  towards their upper bounds), where the circle wants them.
- **Rank**: the rank of the constraints' Jacobian, and the constraints it leaves over (dependent constraints: two
  equations that say the same thing, or contradict each other). A rank deficiency at the answer often explains a
  stall.
- **Unused**: unknowns neither the objective nor any constraint depends on (a modelling slip, or an index error).

## A checklist for a solve that fails

1. **Is the problem feasible?** `infeasible` with a constraint violated by much more than its tolerance usually means
   it is not, as here: relax a bound, a target, or the time allowed.
2. **Are the derivatives right?** A wrong Jacobian or gradient makes the steps useless and the solve stall. Compare them
   with differences of the values at a point or two (C++: `check_derivatives` in `derivative_check.hpp` for a dense
   problem); with `method="differences"` the Hessian at least is consistent with the gradient.
3. **Are the unknowns scaled?** Unknowns whose sizes differ by many orders of magnitude, each at scale 1, make the
   steps lopsided: give each its scale ([Describing a problem](problems.md#unknowns)).
4. **Is the start reasonable?** A start that violates the constraints by orders of magnitude takes the solver's
   first iterations to recover; an interpolation of the boundary conditions is often enough.
5. **Is a constraint dependent on the others?** The diagnosis's rank says so.
6. **Does it need more time?** `feasible` or `time` with the violation met: the answer can be used, and more
   iterations would improve its objective.
