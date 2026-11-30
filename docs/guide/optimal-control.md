# Optimal control

LUNOPT was written for problems like this one: a trajectory transcribed into a large, sparse nonlinear programme whose
unknowns are the states and controls at many nodes, whose constraints tie each node to the next, and whose derivatives
the problem assembles itself, block by block.

## The problem

A cart starts at rest at 0 and must reach rest at 1 in the least time, its acceleration within ±1:

```
min T   subject to   x' = v,   v' = u,   | u | ≤ 1,   x( 0 ) = v( 0 ) = 0,   x( T ) = 1,   v( T ) = 0
```

The answer is bang-bang: full acceleration for half the time, full braking for the rest, T = 2.

## The transcription

The time is normalised, s = t / T on [ 0, 1 ], so that the free final time is an unknown like the others; on n
intervals (h = 1 / n) the unknowns are the state and the control at each node, ( x_k, v_k, u_k ), then T. The
constraints are the four end conditions and, on each interval, the trapezoidal rule's defects. Each defect involves six
unknowns, so the Jacobian has a few entries a row however large n is. Each defect is bilinear in T and its rates, so
the Hessian of the Lagrangian has entries only between T and the rates, each a multiplier times −h / 2.

In C++, with the Jacobian and the Hessian assembled from triplets (entries at the same place are summed):

<!-- example: examples/optimal_control.cpp#transcription -->
```cpp
// x' = v, v' = u, |u| <= 1, from rest at 0 to rest at `target` in the least time T. On n intervals of the normalised
// time s = t / T (h = 1 / n) the unknowns are ( x_k, v_k, u_k ) at the n + 1 nodes, then T; the constraints the ends
// (x_0, v_0, x_n, v_n) and the trapezoids' defects
//   x_k+1 - x_k - h T ( v_k + v_k+1 ) / 2 = 0,   v_k+1 - v_k - h T ( u_k + u_k+1 ) / 2 = 0.
constexpr int n = 100;
constexpr double h = 1.0 / n;
constexpr int size = ( 3 * ( n + 1 ) ) + 1;
constexpr int t_at = size - 1;

constexpr int x_at( int k )
{
    return 3 * k;
}
constexpr int v_at( int k )
{
    return ( 3 * k ) + 1;
}
constexpr int u_at( int k )
{
    return ( 3 * k ) + 2;
}

Eigen::VectorXd values( const Eigen::VectorXd& z )
{
    Eigen::VectorXd g( 4 + ( 2 * n ) );
    g.head( 4 ) << z[x_at( 0 )], z[v_at( 0 )], z[x_at( n )], z[v_at( n )];
    const double t = z[t_at];
    for ( int k = 0; k < n; ++k )
    {
        g[4 + k] = z[x_at( k + 1 )] - z[x_at( k )] - ( 0.5 * h * t * ( z[v_at( k )] + z[v_at( k + 1 )] ) );
        g[4 + n + k] = z[v_at( k + 1 )] - z[v_at( k )] - ( 0.5 * h * t * ( z[u_at( k )] + z[u_at( k + 1 )] ) );
    }
    return g;
}

lunopt::SparseProblem double_integrator( double target )
{
    lunopt::SparseProblem p;
    for ( int k = 0; k <= n; ++k )
    {
        p.variables.push_back( { .name = std::format( "x[{}]", k ) } );
        p.variables.push_back( { .name = std::format( "v[{}]", k ) } );
        p.variables.push_back( { .name = std::format( "u[{}]", k ), .lower = -1.0, .upper = 1.0 } );
    }
    p.variables.push_back( { .name = "T", .lower = 0.1, .upper = 10.0 } );
    p.constraints = { { .name = "x[0]", .tolerance = 1e-10 },
                      { .name = "v[0]", .tolerance = 1e-10 },
                      { .name = "x[n]", .target = target, .tolerance = 1e-10 },
                      { .name = "v[n]", .tolerance = 1e-10 } };
    for ( int k = 0; k < n; ++k )
    {
        p.constraints.push_back( { .name = std::format( "dx[{}]", k ), .tolerance = 1e-10 } );
    }
    for ( int k = 0; k < n; ++k )
    {
        p.constraints.push_back( { .name = std::format( "dv[{}]", k ), .tolerance = 1e-10 } );
    }
    // The least time: f = T.
    p.objective = []( const Eigen::VectorXd& z ) -> std::expected< lunopt::ObjectiveValue, lunopt::Error >
    { return lunopt::ObjectiveValue{ .f = z[t_at], .gradient = Eigen::VectorXd::Unit( size, t_at ) }; };
    p.values = []( const Eigen::VectorXd& z ) -> std::expected< Eigen::VectorXd, lunopt::Error >
    { return values( z ); };
    // Six entries a defect: its two nodes' state, their rates, and T.
    p.derivatives = []( const Eigen::VectorXd& z ) -> std::expected< lunopt::SparseEvaluation, lunopt::Error >
    {
        std::vector< Eigen::Triplet< double > > j{
            { 0, x_at( 0 ), 1.0 }, { 1, v_at( 0 ), 1.0 }, { 2, x_at( n ), 1.0 }, { 3, v_at( n ), 1.0 }
        };
        const double t = z[t_at];
        for ( int k = 0; k < n; ++k )
        {
            const int dx = 4 + k;
            const int dv = 4 + n + k;
            j.insert(
                j.end(), { { dx, x_at( k + 1 ), 1.0 },
                           { dx, x_at( k ), -1.0 },
                           { dx, v_at( k ), -0.5 * h * t },
                           { dx, v_at( k + 1 ), -0.5 * h * t },
                           { dx, t_at, -0.5 * h * ( z[v_at( k )] + z[v_at( k + 1 )] ) },
                           { dv, v_at( k + 1 ), 1.0 },
                           { dv, v_at( k ), -1.0 },
                           { dv, u_at( k ), -0.5 * h * t },
                           { dv, u_at( k + 1 ), -0.5 * h * t },
                           { dv, t_at, -0.5 * h * ( z[u_at( k )] + z[u_at( k + 1 )] ) } } );
        }
        lunopt::SparseMatrix jacobian( 4 + ( 2 * n ), size );
        jacobian.setFromTriplets( j.begin(), j.end() );
        return lunopt::SparseEvaluation{ .g = values( z ), .jacobian = std::move( jacobian ) };
    };
    // The objective is linear; each defect is bilinear in T and the rates: its multiplier times -h / 2 at ( T, rate ),
    // in the lower triangle (T is the last unknown). Entries at the same place are summed.
    p.hessian = []( const Eigen::VectorXd&, double,
                    const Eigen::VectorXd& y ) -> std::expected< lunopt::SparseMatrix, lunopt::Error >
    {
        std::vector< Eigen::Triplet< double > > w;
        for ( int k = 0; k < n; ++k )
        {
            const double dx = -0.5 * h * y[4 + k];
            const double dv = -0.5 * h * y[4 + n + k];
            w.insert(
                w.end(), { { t_at, v_at( k ), dx },
                           { t_at, v_at( k + 1 ), dx },
                           { t_at, u_at( k ), dv },
                           { t_at, u_at( k + 1 ), dv } } );
        }
        lunopt::SparseMatrix out( size, size );
        out.setFromTriplets( w.begin(), w.end() );
        return out;
    };
    return p;
}
```

The control's bounds and T's are the unknowns' bounds: the solver keeps every iterate within them, so a control never
leaves its range even where the constraints are not yet met. The names (`x[3]`, `dv[17]`) group the unknowns and the
constraints into families in the [diagnosis](diagnosis.md).

## Solving it, then solving it again

From a rough first guess (x straight from 0 to 1, a constant v, a small u, T = 3); then for a new target, from the last
answer, warm:

<!-- example: examples/optimal_control.cpp#solve -->
```cpp
// A first guess: x from 0 to 1, v constant, u small, T = 3.
Eigen::VectorXd start( size );
for ( int k = 0; k <= n; ++k )
{
    start[x_at( k )] = h * k;
    start[v_at( k )] = 1.0 / 3.0;
    start[u_at( k )] = 0.1 * std::sin( 1.0 + ( 3.0 * h * k ) );
}
start[t_at] = 3.0;
const auto cold = lunopt::minimise_sparse( double_integrator( 1.0 ), start );
if ( !cold || !cold->converged )
{
    std::println( "not converged" );
    return 1;
}
std::println( "to 1: T = {:.6f} in {} iterations (bang-bang: T = 2)", cold->f, cold->iterations );
// The same problem a little changed, from the last answer: a warm start keeps the trust region open and the start's
// Hessian while the steps are full.
lunopt::SqpOptions warm;
warm.warm = true;
const auto moved = lunopt::minimise_sparse( double_integrator( 1.21 ), cold->z, warm );
const auto again = lunopt::minimise_sparse( double_integrator( 1.21 ), start );
if ( !moved || !again || !moved->converged || !again->converged )
{
    std::println( "not converged" );
    return 1;
}
std::println(
    "to 1.21: T = {:.6f} in {} iterations from the last answer, warm; {} from the first guess (T = 2.2)", moved->f,
    moved->iterations, again->iterations );
```

```
to 1: T = 2.000200 in 6 iterations (bang-bang: T = 2)
to 1.21: T = 2.200220 in 3 iterations from the last answer, warm; 6 from the first guess (T = 2.2)
```

The trapezoids over 100 intervals put T 2·10⁻⁴ above the continuous answer: the transcription's error, of order h² (5·10⁻³
at 20 intervals).

## In Python

The same transcription with numpy, its index arithmetic vectorised:

<!-- example: examples/optimal_control.py#transcription -->
```python
# x' = v, v' = u, |u| <= 1, from rest at 0 to rest at `target` in the least time T. On n intervals of s = t / T the
# unknowns are ( x_k, v_k, u_k ) at the n + 1 nodes, interleaved, then T; the constraints the ends and the trapezoids'
# defects  x_k+1 - x_k - h T ( v_k + v_k+1 ) / 2  and  v_k+1 - v_k - h T ( u_k + u_k+1 ) / 2.
n = 100
h = 1.0 / n
size = 3 * (n + 1) + 1
k = np.arange(n)
X, V, U, T = 3 * k, 3 * k + 1, 3 * k + 2, size - 1  # node k's unknowns (and node k + 1's: + 3)


def split(z):
    return z[0:-1:3], z[1:-1:3], z[2:-1:3], z[-1]


def constraints(z):
    x, v, u, t = split(z)
    ends = [x[0], v[0], x[-1], v[-1]]
    dx = x[1:] - x[:-1] - h * t * (v[:-1] + v[1:]) / 2
    dv = v[1:] - v[:-1] - h * t * (u[:-1] + u[1:]) / 2
    return np.concatenate([ends, dx, dv])


def jacobian(z):
    x, v, u, t = split(z)
    dx, dv = 4 + k, 4 + n + k
    rows = np.concatenate([[0, 1, 2, 3], np.repeat(dx, 5), np.repeat(dv, 5)])
    columns = np.concatenate(
        [[0, 1, 3 * n, 3 * n + 1], np.ravel(np.column_stack([X + 3, X, V, V + 3, np.full(n, T)])),
         np.ravel(np.column_stack([V + 3, V, U, U + 3, np.full(n, T)]))]
    )
    entries = np.concatenate(
        [[1.0, 1.0, 1.0, 1.0],
         np.ravel(np.column_stack([np.ones(n), -np.ones(n), np.full(n, -h * t / 2), np.full(n, -h * t / 2),
                                   -h * (v[:-1] + v[1:]) / 2])),
         np.ravel(np.column_stack([np.ones(n), -np.ones(n), np.full(n, -h * t / 2), np.full(n, -h * t / 2),
                                   -h * (u[:-1] + u[1:]) / 2]))]
    )
    return rows, columns, entries


def hessian(z, sigma, y):
    # Each defect is bilinear in T and its rates: -h / 2 times its multiplier at ( T, rate ), the lower triangle.
    wx, wv = -h / 2 * y[4 : 4 + n], -h / 2 * y[4 + n :]
    rows = np.full(4 * n, T)
    columns = np.concatenate([V, V + 3, U, U + 3])
    return rows, columns, np.concatenate([wx, wx, wv, wv])


def double_integrator(target, with_hessian=True):
    gradient = np.zeros(size)
    gradient[T] = 1.0
    lower, upper = np.full(size, -np.inf), np.full(size, np.inf)
    lower[2:-1:3], upper[2:-1:3] = -1.0, 1.0  # |u| <= 1
    lower[T], upper[T] = 0.1, 10.0
    bounds = np.zeros(4 + 2 * n)
    bounds[2] = target  # x_n = target; the other ends and the defects 0
    return lunopt.Problem(
        objective=lambda z: z[T],
        gradient=lambda z: gradient,
        constraints=constraints,
        jacobian=jacobian,
        hessian=hessian if with_hessian else None,
        lower=lower,
        upper=upper,
        constraint_lower=bounds,
        constraint_upper=bounds,
        tolerance=1e-10,
    )
```

Solved with its Hessian, without it (`auto` then takes the limited-memory BFGS), and warm:

<!-- example: examples/optimal_control.py#solve -->
```python
s = np.linspace(0.0, 1.0, n + 1)
start = np.zeros(size)
start[0:-1:3], start[1:-1:3], start[2:-1:3], start[T] = s, 1.0 / 3.0, 0.1 * np.sin(1.0 + 3.0 * s), 3.0
cold = lunopt.minimise(double_integrator(1.0), start)
print(f"to 1: T = {cold.f:.6f} in {cold.iterations} iterations (bang-bang: T = 2)")
auto = lunopt.minimise(double_integrator(1.0, with_hessian=False), start, max_iterations=1000)
print(f"to 1 without the Hessian ({auto.method}, {auto.quasi_newton_update}): T = {auto.f:.6f}, {auto.iterations} iterations")
warm = lunopt.minimise(double_integrator(1.21), cold.x, warm=True)
print(f"to 1.21 from the last answer, warm: T = {warm.f:.6f} in {warm.iterations} iterations (T = 2.2)")
```

```
to 1: T = 2.000200 in 6 iterations (bang-bang: T = 2)
to 1 without the Hessian (quasi-newton, lbfgs): T = 2.000200, 14 iterations
to 1.21 from the last answer, warm: T = 2.200220 in 3 iterations (T = 2.2)
```

## Advice for trajectory problems

- **Scale the unknowns.** Give each unknown a scale of the size it moves by (`Variable::scale`, Python's `scale=`): a
  state in its natural units, a duration in the units of the transfer. The steps and the convergence test are measured
  in these units.
- **Normalise free times**, as here: a duration multiplies the dynamics, and the nodes stay fixed in s.
- **Give the Hessian where you can.** Assembled by blocks, it costs little more than the Jacobian and saves many
  iterations. Without it, the differences cost a gradient a group of unknowns (few groups for a banded problem), the
  quasi-Newton updates nothing (see [Choosing the Hessian](hessians.md)).
- **Start from a feasible-looking guess** where you have one; otherwise from a simple interpolation, as here. A
  previous solution of a neighbouring problem is the best start: use `warm`.
- **Keep the unknowns within ranges the physics allows** with bounds, rather than with constraints: bounds hold at
  every iterate, constraints only at the answer.
- **Threads.** From about 20 000 rows of the KKT system (unknowns plus constraints) the supernodal factor runs on
  `threads`; on smaller problems the factor is not the bottleneck.
