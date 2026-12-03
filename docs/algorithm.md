# The algorithm

LUNOPT, the Lightweight Unified Nonlinear OPTimiser, minimises a smooth objective subject to smooth equality
constraints and bounds. This document is its algorithm, with the equations the code's comments cite by number: (1) to
(28) here, (D1) to (D4) for the Hessian by differences, (Q1) to (Q5) for the quasi-Newton Hessian and (S1) to (S6) for
the sensitivity. It describes LUNOPT 0.23.0.

LUNOPT holds:

- **the sparse SQP** (`sparse_sqp.hpp`, `minimise_sparse`), the main solver, for problems of up to about 10^4
  unknowns whose Jacobian and Hessian are sparse: collocations, multiple shooting, discretised optimal control;
  sections 1 to 4;
- **the dense SQP** (`sqp.hpp`, `minimise`) for problems of tens of unknowns without second derivatives, on the dense
  QP of `qp.hpp`; section 5;
- **the dense solver** (`dense_solver.hpp`) for equations alone: Newton, least norm or least squares; section 6;
- **the Lagrangian's Hessian** for the sparse SQP: the problem's own (exact, or by dual numbers from `ad.hpp`), by
  differences of the gradient (`differences.hpp`), or by quasi-Newton updates (`quasi_newton.hpp`); section 7;
- **an optimum's parametric sensitivity** (`sensitivity.hpp`); section 8;
- **the diagnosis** of a solve (`sqp_diagnosis.hpp`) and the report of its iterations; section 9.

The notation: z the unknowns, n of them; g the constraint functions, m of them, J = ∂g/∂z their Jacobian; f the
objective; l and u the bounds; scaled quantities carry a hat. Vectors are columns; `∘` is the elementwise product.

## 1. The problem

```
(1)  min f( x )   subject to   g_i( x ) = t_i  within the tolerance τ_i  ( | g_i( x ) − t_i | ≤ τ_i ),   l ≤ x ≤ u
     an inequality  c_L,i ≤ c_i( x ) ≤ c_U,i:  the equation  c_i( x ) − ξ_i = 0  on a slack  c_L,i ≤ ξ_i ≤ c_U,i
```

A constraint is an equation with a target `t_i` and a tolerance `τ_i`, which says when it is met. A bound may be
infinite. The problem gives `g` alone (at the trial points of a line search), `g` with its sparse Jacobian (at the
points accepted), the objective with its gradient, and the Lagrangian's Hessian (5) or the means to have it (section 7).
It may also give the objective's value alone (`objective_value`): the trial points then take that, and the gradient
comes at the points accepted, for an objective whose gradient costs as much as the whole Jacobian (pygmo's problems
evaluate the gradient of the objective and of every constraint in one call), so that a trial point the line search
refuses costs no gradient. And it may give a low-rank part of the Hessian beside it (`low_rank`: W = hessian + u c uᵀ, u
of a few columns), which the solver never forms: section 7's (Q5).

**Inequalities.** The solvers know equations and bounds only: a nonlinear inequality, or a range, becomes an equation on
a slack unknown whose bounds carry it (the second line of (1); `c( x ) ≤ 0` has `c_L = −∞`, `c_U = 0`). The Python layer
does so for every constraint whose `constraint_lower` and `constraint_upper` differ, the pygmo algorithm for pygmo's
inequalities, the benchmarks' harness for CUTEst's; a C++ problem declares the slack itself, an unknown with those
bounds and the constraint `c_i( x ) − ξ_i` with the target 0. The slack starts at `c_i( x_0 )` clipped into its range,
so that its equation starts met wherever the range holds the start's value; its column of the Jacobian is `−e_i` and its
Hessian is zero. The SQP then sees bounds alone: an active inequality is a slack on its bound, which the QP holds (9) or
its interior point finds (10), while the filter (12) and the convergence test (17) see the equation's violation; the
slack never leaves its range, since every step stays within the bounds. At a solution the slack's row of the
stationarity (4) gives its bound's multiplier `ν_ξ = −λ_i`, so the constraint's own multiplier is `λ_i ≥ 0` at the upper
end of its range, `λ_i ≤ 0` at the lower end and 0 between. A result reports x alone; the diagnosis (28) and the
sensitivity (S5) name a held inequality by its slack (`slack <name>`). This is the slack form IPOPT uses as well; on the
benchmarks the problems with many inequalities are where LUNOPT is weakest (docs/benchmarks.md, T2).

**The scaling.** Every unknown has a scale `s_j`, the objective a scale `f_s` (the option `objective_scale`, else
`| f |` at the start, 1 where that is 0):

```
(2)  ẑ = x / s,   f̂ = f / f_s,   l̂ = l / s,   û = u / s
(3)  c_i = r_i ( g_i − t_i ),   r_i = 1 / max_j | ∂g_i / ∂ẑ_j |  at the start   (1 where the row is empty)
```

**Large starts.** An unknown whose scale is left at 1 and whose start (within its bounds) is at least `10^5` in size
takes that size as its scale (the option `scale_large_starts`; infinity: never). The solver's absolute quantities, the
static regularisation (7) above all, assume unknowns of about unit size in their scales. Unscaled, an unknown of `7·10^5`
along which the objective is linear moved about 5 an iteration: its scaled gradient was `5·10^-8`, and the
regularisation `10^-8` acted as a trust region of that length (CUTEst's HYDROELS, three thousand iterations short of
its optimum; scaled, one). A smaller size is left alone: from `10^3` or `10^4` on, the rescaled control problems and
QPs lost more than they gained. The bounds' range is no guide: it rescaled QPs whose unknowns move a small part of it,
and they ran out of time. A size the problem gives is never changed.

The constraints' factors `r` are fixed for a solve. They weigh the constraints as the algorithm sees them, as IPOPT
and WORHP scale them; the tolerances only say when a constraint is met. (Scaling by the tolerances instead, as the
dense SQP does, makes a constraint with a tight tolerance dominate every merit: a defect of a collocation 10^-8 off,
against a tolerance of 10^-10, would count 100.)

**The multipliers.** At a solution, with λ the constraints' multipliers and ν the bounds':

```
(4)  ∇f̂ + Ĵᵀ λ − ν = 0,   ν_j ≥ 0 at a lower bound,   ν_j ≤ 0 at an upper bound,   ν_j = 0 where free
```

**The Lagrangian's Hessian**, for the weights σ (the objective's) and y (the constraints'):

```
(5)  W = σ ∇²f + Σ_i y_i ∇²g_i
```

The solver asks for it with `σ = 1 / f_s` and `y = r ∘ λ`, and uses `diag( s ) W diag( s )` in the scaled unknowns.
Only its lower triangle is read. λ is the multipliers of the QP (6) whose step led to the point, or, where the problem
says so (`SparseProblem::weights`, `HessianWeights::LeastSquares`: section 7's limited-memory updates do), the
least-squares multipliers at the point.

## 2. The sparse SQP's step

Each iteration solves the quadratic programme

```
(6)  min_p  ∇f̂ᵀ p + ½ pᵀ ( W + δ I ) p   subject to   Ĵ p = −c,   l̂ − ẑ ≤ p ≤ û − ẑ
```

with `δ = max( δ_w, δ_t )`, the inertia correction (8) or the trust region's regularisation (11), whichever is larger.

**The KKT system.** The equality-constrained step and every step of the bounds' interior point solve

```
(7)  [ W + Σ + δ I   Ĵᵀ ] [ p ]     [ −∇f̂ ]
     [ Ĵ             0  ] [ λ ]  =  [ −c   ]
```

by a sparse LDLᵀ factor without pivoting, with Σ diagonal (0 for the equality-constrained step; the bounds' terms in
(9) and (10)); where W has a low-rank part, the factor is the sparse part's and the solve and the inertia take the rest
by (Q5). The factor is LUNOPT's own (`sparse_ldlt.hpp`), supernodal and multifrontal (Duff and Reid 1983; Liu
1992): the approximate minimum degree ordering (Eigen's, as Eigen's `SimplicialLDLT` orders), the elimination tree and
its postorder, the columns' counts by their row subtrees, the fundamental supernodes and their relaxed amalgamation
(CHOLMOD's published rule: a supernode absorbs its last child where the merged block keeps few explicit zeros), then
each supernode's front assembled from the matrix's entries and its children's contributions, in the children's order,
and factored dense by Eigen's matrix products. The fronts of independent subtrees run on threads (`SqpOptions::threads`;
small subtrees one task each), and so do the solves (forward with each supernode passing its update of the rows below
it to its parent, backward from the roots) and the products of iterative refinement (row by row); each front's, each
row's arithmetic is the same whichever thread does it, so the answer is the same to the bit for any number of threads.
On a KKT system of 75 088 rows from an optimal control problem with some 23 000 box-bounded unknowns, Eigen's
simplicial factor took 47 ms, this one 22 ms on one thread and 4 ms on 13, and its solve 2.3 ms against 6 ms. Eigen's
`SimplicialLDLT` stays, and by default (`SqpOptions::kkt_factor`, `Auto`) takes the systems of fewer than 20 000 rows:
there the supernodal factor's fronts are a few columns wide, and its fixed cost a front makes it up to 1.5 times
slower on one thread than Eigen's (the discretised control problems of CUTEst: OPTCDEG3, TRAINF), while the arithmetic
of small systems stays the same to the bit as before it. The analysis is kept across a solve's systems: a matrix
whose pattern lies within one analysed is padded with explicit zeros to it, and a new analysis covers the union with
the last one, since a problem that leaves out the entries that are zero at its point moves the pattern a little at
every iteration (57 analyses for 59 systems until then). Inside the factor, Ĵ's rows are
equilibrated by their largest entries, and static regularisations `+δ_s` on the first block and `−δ_c` on the second
(`δ_s = δ_c = 10^-8`) make the matrix quasi-definite where W is positive definite, which keeps a factor without pivoting
stable (Gill, Saunders and Shinnerl 1996); iterative refinement against the matrix without them takes them out of the
answer. Beside a positive diagonal W whose entries are all above 1 (with a low-rank part, its diagonal counted in),
`δ_c` is `10^-8` over the least of them, h: the factor is as stable as that of the system scaled to a first block of
unit size (a diagonal scaling changes no pivot of a factor without pivoting), and refinement contracts along a
constraint direction by `δ_c / ( δ_c + μ )`, μ that direction's eigenvalue of `Ĵ H⁻¹ Ĵᵀ`, of the size `σ² / h` for
Ĵ's singular value σ. With `δ_c` the same beside any W, a diagonal Hessian of `10^8` left every direction of σ below 1
in the step's linearised constraints: a convex QP of 201 unknowns (a chain of 200 steps, whose Jacobian's singular
values go down to 0.016) was not solved in 200 iterations, where it now takes one; and a limited-memory quasi-Newton
W of 20 (Q5) left half of the smooth part of a multiple shooting problem's defects in every step. A positive diagonal
W alone: its least entry bounds H from below. Beside a W with entries off its diagonal the least diagonal entry bounds
nothing (an indefinite Lagrangian's is large where H has directions without curvature), and scaled to it a collocated
low-thrust transfer that converges in 11 iterations ran 265 without. Nor are the regularisations δ counted in h: they
are a trust region, and under one the constraints' directions of small σ are damped with the step (scaled down with δ
as well, CUTEst's problems with dependent rows took steps of any length there: five ended without a factor, nine more
were lost and four gained).
Where the constraints' rows are dependent (a degenerate active set), refinement cannot take `δ_c` out, and the
step leaves `δ_c λ` in its linearised constraints: once a step has left a tenth of a tolerance there, the solve's later
systems take `δ_c = 10^-8 / max( 1, ‖ λ ‖_∞ )`, within `10^-10` and `10^-8`, and `10^-8` again where that finds no
factor of the right inertia (a Jacobian short of rank needs it). With multipliers of 10^2 to 10^4, CUTEst's model
predictive control QPs kept their linear constraints 10^-6 off, where IPOPT meets them to 10^-8, until the time ran out;
`δ_c = 10^-10` for every system lost others the factor without pivoting needed it for. One iteration factors the same
matrix many times with other values on the diagonal alone (the inertia correction, the trust region's retries, the
interior point's iterations), so the ordering and the elimination tree are computed once a system, and each factor after
that is the numeric one alone. The matrix and its factor take 64-bit indices: the minimum degree ordering sums a
column's row indices for its hash in the index type, which a 32-bit int no longer holds at a column of a few thousand
entries in a system of some 10^5 rows.

**The inertia correction** (IPOPT's rule, Wächter and Biegler 2006, with a faster way down):

```
(8)  δ_w = 0 where the factor's inertia is ( n, m, 0 ) (W positive definite on Ĵ's null space); else from 10^-4
     (the first time) or a third of the last, multiplied by 100 (the first time) or by 8 until it is; where that first
     trial is already right, divided by ten while the factor stays right
```

Dividing a third at a time took about ten iterations to come down after a spike, the steps meanwhile held short by a
correction far larger than the Hessian needed; a factor costs little against an evaluation of the Hessian.

**The bounds.** Where the equality-constrained step (Σ = 0) lies within the bounds, it is the answer of (6). Else the
bounds the last QP's answer held are tried first:

```
(9)  the QP (6) with the bounds H of the last answer held (p_j on its bound for j ∈ H) and the others free:
     p = b + q, b the held bounds' values (0 elsewhere), Σ large on H (10^10 the gradient's size) so that q_H = 0;
     the held bounds' multipliers from the stationarity's rows of H; one factor
```

This is the QP's answer where the factor's inertia is right (W + δI positive definite on the directions H and Ĵ leave
free), the free unknowns are within their bounds, and the held bounds' multipliers have their sign (4). Near a solution
the active set changes little from one QP to the next, and the answer's multipliers are exact.

Else the bounds' primal-dual interior point solves (6):

```
(10) Σ = ν_l / s_l + ν_u / s_u,   s_l = p − ( l̂ − ẑ ),   s_u = ( û − ẑ ) − p   (the slacks; 1 where a bound is
     infinite, with its multiplier 0); Mehrotra's predictor and corrector, the corrector centred by ( μ_aff / μ )³,
     one factor an iteration; started from the equality-constrained step pushed inside the bounds, centred: every
     bound's multiplier μ_start / s, μ_start = 0.1; ended at μ ≤ 10^-10 with the residuals below 10^-10 ( 1 + the
     gradient's or the constraints' size ), or at its active set: where the bounds the iterate holds (a slack below
     its multiplier) are those of the iteration before and a set not tried yet, (9) on them, and its answer where
     that is the QP's
```

The interior point's own regularisation starts at a floor: 0, or the trust region's (11) on a retry at a point that does
not meet the constraints once a restoration (16) has failed. It raises it by the rule (8) where a factor with Σ has the
wrong inertia (W needs to be positive definite only on the directions the active bounds leave free, which Σ's large
entries close). The bounds its answer holds are kept for the next QP's (9). The floor was measured three other ways:
from 0 always, raising the trust region did not shorten a step with active bounds or slacks, and such iterations
stalled; from the trust region's on every retry, the end games of feasible points were lost (a full step refused in the
rounding of f̂ raised the trust region, the next steps shrank to 10^-10, and the short-step test of (17) never passed:
CUTEst's HOLMES and NONDIANE); from it on every attempt, CUTEst's HS106 was lost. Floored from the first stall on, the
shorter steps were taken where a restoration would have done better.

The centred start matters: with every multiplier started at 1, slacks from 10^-2 (the start pushed inside) to 10^10 (far
bounds) give μ an average of 10^10, the corrector asks the near bounds for multipliers of `μ / s`, 10^12, and the steps
stay at 10^-12 for many iterations (CUTEst's CMPC1 never converged). The end at the active set takes a third of the
factors away.

## 3. The globalisation

**The trust region by regularisation.** A step that is long along a direction of small curvature (an exact Newton
step can be) is turned and shortened by adding δ_t I to W, as in Levenberg and Marquardt's method:

```
(11) δ_t = β at the start, β = max( ‖ ∇f̂ ‖_∞, 10^-4 ) the objective's scaled gradient's size, so that the first
     steps are about a scale long (0 on a warm start (18)); where the line search refuses the step, δ_t ← 10 δ_t (from
     0: β) and the step is computed again, up to δ_t = 10^12 β, the trust region's limit; after a full step
     δ_t ← δ_t / 10 (0 below 10^-3 β)
```

The line search halves the step at most twice while the regularisation still shortens it (the step at least halved
from the last attempt); where it no longer does (a step the linearised constraints ask for), it backtracks in full
(`max_halvings`, 30). The factor is ten at each level: raising it to at least a given size skipped levels, and the steps
then alternated between two lengths ten times apart. (Rules by the ratio of the merit's fall to the model's were
measured and took more iterations: near feasibility the fall is below its rounding.)

**The filter line search** (Wächter and Biegler 2005; 2006, section 2.3) on the pair ( θ, f̂ ), `θ = ‖ c ‖₁` the
violation of the scaled constraints. The step from `z_k`, with `D = ∇f̂ᵀ p`, is tried at α = 1, ½, ¼, …:

```
(12) a trial point ( θ, f̂ ) is acceptable where θ < θ_max and no pair of the filter dominates it (θ ≥ θ_j and
     f̂ ≥ f̂_j); where z_k is nearly feasible and the step descends enough (the switching condition
         θ_k ≤ θ_min,   D < 0,   α ( −D )^s_φ > δ θ_k^s_θ ),
     it is taken for the objective on f̂'s Armijo condition, f̂ ≤ f̂_k + η_φ α D, and the filter stays as it was;
     else it is taken for the violation where θ ≤ ( 1 − γ_θ ) θ_k (θ_k > 0) or f̂ ≤ f̂_k − γ_φ θ_k, and the filter
     gains the pair ( ( 1 − γ_θ ) θ_k, f̂_k − γ_φ θ_k ) (the pairs it dominates go);
     α ≥ α_min = γ_α min( γ_θ, γ_φ θ_k / ( −D ), [ θ_k ≤ θ_min: ] δ θ_k^s_θ / ( −D )^s_φ ),
     γ_θ = 10^-5, γ_φ = 10^-8, δ = 1, s_θ = 1.1, s_φ = 2.3, η_φ = 10^-8, γ_α = 0.05 (the publication's)
(13) θ_max = max( 2 θ_least, 10^-2 ),  θ_least the least violation the iterations have reached (the start's at first;
     θ_max never rises);   θ_min = 10^-4 max( 1, θ_0 )
```

At a feasible point (θ_k = 0) only a fall of f̂ counts: the interior point may take a step that does not descend on f̂,
and the pair ( 0, f̂_k ) it would leave in the filter would refuse every later point. θ_max departs from the
publication's `10^4 max( 1, θ_0 )`: that let trajectory problems raise their violation twentyfold in a few steps for a
few per cent of the objective, at points whose multipliers took the inertia correction to 10^8, after which the steps
crawled. Twice the least violation alone still let a step from a nearly feasible point take it from 2·10^-6 to 0.17;
the floor 10^-2 keeps the room a step near feasibility needs (10^-4 made CUTEst's HS93 crawl).

**The second-order corrections**, after the full step is refused (IPOPT's, up to four):

```
(14) q_k = −Ĵ⁺ c( z_k ),  z_{k+1} = z_k + q_k   from the trial point z_0 = ẑ + p: Newton steps on the constraints by the
     step's KKT factor (7) (its minimum-norm solve), the bounds the QP's answer holds kept by Σ large on them (q = 0
     there), the others kept within their bounds; while each cuts ‖ c ‖₁ by 1 % at least; the first point the filter
     takes (judged as the full step), or none
```

One correction leaves a long step's violation second order in its own length; along a direction where the
constraints' curvatures cancel in the Lagrangian it cut the violation tenfold where the filter needed a thousandfold.
Holding the QP's bounds matters near a bang-bang solution: corrections spread over every unknown lifted hundreds of
controls off the bounds the QP held, broke the constraints and left the point below the optimum (CUTEst's READING3).

**The projection**, where the corrections fail too and the point's violation is below a hundredth of the trial's (the
trial's violation then the constraints' curvature along the step):

```
(15) up to three Gauss–Newton steps back onto the constraints from the trial point, each the least-norm correction by
     the Jacobian at its own point, the QP's held bounds kept as in (14), while each halves the violation; the first
     point the filter takes (judged as the full step), or none
```

Along a long step of strongly curved constraints the step's own corrections (14), by the Jacobian where the step
starts, cut the violation by a third each (from 0.063 to 0.013 in four, on a low-thrust transfer); a fresh Jacobian cuts
it quadratically (from 8.3·10^-3 to 2.3·10^-5 in one). Only near feasibility: far from it, a least-norm projection
ignores the objective.

**The feasibility restoration**, where the trust region (11) reaches its limit at a point that does not meet the
constraints (Wächter and Biegler 2006, section 3.3): the same SQP, from the point x_r where the iterations stalled, on
the elastic problem

```
(16) min_{x, v, w}  Σ_i r_i ( v_i + w_i ) + ζ/2 ‖ ( x − x_r ) / s ‖²   s.t.   g( x ) − v + w = t,   v, w ≥ 0,
     l ≤ x ≤ u;   ζ = 10^-3
```

with the Hessian of its Lagrangian by Gauss and Newton (the proximity's alone): every direction of x is free in the
elastic problem (v and w take up any change), so the exact Hessian's curvature, indefinite, would have to be made
positive on all of x, and the inertia correction doing so held CUTEst's HS97 at steps of 10^-4 of a scale; on the
stalls of CUTEst's problems this form solved 13 where the exact one solved 10, with a third of the time-outs. Its
linearisation is always consistent, and it starts feasible (v and w the start's violations). The sum is the violation
θ the main iterations' filter counts. The restoration's own violation is held below a tenth of θ at the stall: above
it the elastic constraints no longer hold the violation its objective counts, and with the ceiling (13) alone its
iterations, whose Hessian has none of the constraints' curvature, let those constraints reach 10^7 tolerances and
stalled. It returns as soon as its point is acceptable to the main iterations' filter (which first gains the stall's
pair) and lowers θ by a tenth (IPOPT's rule; run to its own convergence, it solved one CUTEst problem fewer); the
main iterations then start afresh from it (its Jacobian, its Hessian with the least-squares multipliers, δ_t = β as at
the start). Where it converges without that (a stationary point of the violation), the solve stops as `Infeasible`.
Where the first restoration fails, the iterations go on from the stall instead, the trust region from its start β (from
the stall's own, one CUTEst problem fewer was solved) and the interior point (10) floored by it on retries at points
that do not meet the constraints; where a later one fails, they stop. The
restoration itself neither restores nor falls back.

**A futile cycle**: the iterations stall again at a violation no lower than the last restoration left them (they gave
back what it gained), and the restoration ends no more than a tenth below the last one's violation, nor a tenfold below
the stall's. At the second futile cycle in a row the solve stops `Infeasible`, at the restoration's answer. On an
infeasible problem the iterations trade the violation for the objective after each restoration, and the restorations
end where the last one did: on x₀ + x₁ = 3 and x₀ x₁ = 4 (no real solution) they took θ from 1.42 to 0.995, and the
iterations took it back, five times, after which the solve ended `Stalled` (281 iterations, until 0.21.0); it now ends
`Infeasible` at ( 1.95, 2.05 ) after 53 (IPOPT's answer: ( 2, 2 )). On feasible problems that cycle, the restorations
end lower each time (CUTEst's CAMSHAPE and DISCS, by a sixth to a half) or close the stall's violation by orders of
magnitude (SMMPSF and MESH: from the filter's ceiling (13) 10^-2 to 10^-10, dozens of times, before they converge).
A restoration run on from a cycle to its own convergence was tried, and lost those four: it converged at a local
minimum of the violation (DISCS's at 0.99) that the main iterations, resumed from its early answer, had left.

## 4. Convergence and the end

```
(17) converged:  every constraint met ( | g_i − t_i | ≤ τ_i ), and either
       with the QP's multipliers λ and the bounds' implied by the point, r = ∇f̂ + Ĵᵀ λ: each r_j that the
       finite bound its sign names (r_j > 0 the lower, r_j < 0 the upper) can hold counts in the complementarity,
       | r_j | d_j (d_j the distance of ẑ_j from that bound), every other in the stationarity; the stationarity
       max | r_j | ≤ ε_opt max( ‖ ∇f̂ ‖_∞, 10^-12 ) (`optimality`, 10^-6) and the complementarity
       | r_j | d_j ≤ max( ε_opt ‖ ∇f̂ ‖_∞, 10^-9 ) where ẑ_j is on its bound ( d_j ≤ 10^-6 (1 + | bound | ) ),
       ≤ max( ε_opt ‖ ∇f̂ ‖_∞, 10^-9 min( 1, | f̂ | ) ) where it is not,
     or a step of at most `step_tolerance` (10^-9 scales) where neither regularisation is on
```

These are the verdict's measures, in the solver's own unknowns. The complementarity is the objective's change a bound
could still make. The bounds' multipliers are those the point implies, not the QP's: the QP's belong to its answer, and
where that held bounds the point was not on yet, they met the stationarity at the point without its being a KKT point
(CUTEst's SIPOW1 to 4, ELATTAR, OET4). A slack's row carries its inequality's multiplier (section 1), so that a
multiplier left on an inactive inequality counts in the complementarity (CUTEst's MPC and LEUVEN QPs and HS72 were taken
for converged so, the verdict's complementarity 10^-4 to 6). The floor, 10^-9, is ten times the products of slack and
multiplier at which the bounds' interior point (10) ends: against a scaled gradient of 5·10^-4 alone those would refuse
a KKT point on its bounds (CUTEst's LISWET3); at 10^-8 it let bound-constrained problems whose gradients are 10^-9 to
10^-5 stop a step early, short of their bounds. Off a bound it is relative to the objective's size: at 10^-9 alone, it
let a point far from its bounds pass where the objective had fallen 10^15 below its start (CUTEst's CHARDIS0); in the
objective's own units, it refused the optima of CUTEst's MPC QPs (objectives of 2·10^7); without a floor, an unknown
10^-3 from its bound with a residual of 10^-5 of the gradient was refused, and the iterations wandered from the optimum
(CUTEst's ZAMB2).

A short step counts only where the inertia correction alone shortened it: the trust region makes steps short far from
an optimum. At every new point, before its Hessian is evaluated, the test runs with the least-squares multipliers
(min ‖ ∇f̂ + Ĵᵀ λ ‖, by the KKT system (7) with W = I; no bound's multiplier, so a point held by a bound is left to the
QP's): a point that meets the constraints and is stationary with them is done without its Hessian. The option
`negligible` (0, off, by default) also ends a solve at a point that meets the constraints where the step's predicted
change of the objective is below that share of it: for problems whose evaluations cannot resolve more.

**The warm start** (the option `warm`), for a start that is a neighbouring problem's solution:

```
(18) the trust region starts open, and the start's Hessian is kept while the steps are taken in full and the
     stationarity falls at least twofold an iteration
```

**Why a solve stops** (`SqpStop`): `Converged` (17); `Iterations` (the option `max_iterations`, 200); `Stalled` (no
step acceptable at a point that meets the constraints); `Infeasible` (16); `Feasible`, the fallback's below; `Time`,
the time limit's below. An
evaluation refused at the start, or a KKT system without a factor of the right inertia, is an error in place of a
result.

**The feasibility fallback** (the option `fallback`, on by default): a solve once feasible never ends worse than its
best feasible point. Where the iterations end without converging, an answer that meets the constraints stays, as
`Feasible` (CUTEst's MPC QPs stall at their optima, where the keeping iterations would only spend time), unless the
iterations met a better feasible point, which then answers with its QP's multipliers: a lower objective, or where two
objectives differ by less than the optimality tolerance (relative to their size, at least 1) the more stationary point
(CUTEst's LUKVLI17 stalled at a stationarity of 5·10^-3 after a point of 10^-7 whose objective was the same to nine
digits). Else the answer is replaced by that of feasibility-keeping iterations started from the best feasible point the
iterations met (by the same rule), or, where they met none, from a feasible point sought from the start alone, the
objective ignored:

```
(19) min_x  ½ ‖ ( g( x ) − t ) / τ ‖²   within the bounds,   by the SQP with the Gauss–Newton Hessian Jᵀ D² J,
     D = diag( 1 / τ ),   from the start pushed off its bounds: at least min( κ max( 1, | bound | ), κ ( u − l ) )
     inside each finite bound (in scales), κ = 10^-2 (IPOPT's rule, Wächter and Biegler 2006, section 3.6); where
     that finds no feasible point, from the start as given, within the same budget
```

The push is for a start on a bound along which the constraints' derivatives vanish: there the violation is stationary
within the bounds, the iterations and the restoration (16) end at the start, and so did the search from it (CUTEst's
LOOTSMA, a square on its bound 0; FLETCHER, every derivative of its equation zero at the start). The start as given
stays the second try: from the pushed one, a stiff problem's search crawled where the start's own found a feasible
point (CUTEst's TENBARS3). The main iterations keep the start as given: a start on its bounds is what an active-set
method wants, and only the search, run where no feasible point was met, is pushed.

A search ends without a feasible point where five accepted iterations in a row lower its objective by less than 10^-10
of it. At a stationary point of its least squares that does not meet the constraints, its steps went on being taken
until its budget was spent (until 0.21.0): each an Armijo fall below the objective's rounding, the trust region still
on, so no short step ended it (190 iterations of steps of 5·10^-15 on the two equations of (16)'s cycle).

The feasibility-keeping iterations take the QP's step (6) (the Hessian at the QP's last multipliers, the inertia
correction alone), test (17) with its multipliers, then try the step's points

```
(20) z + α p,  α = 1, ½, ¼, …, each corrected back onto the constraints (least-norm Gauss–Newton corrections from
     fresh Jacobians, the QP's held bounds kept, up to eight while each halves the violation) and taken on
     f̂ ≤ f̂_k + η α D alone
```

and end converged, or `Feasible` at their last point. Where no feasible point is found, the iterations' own answer
stays. The search and the keeping iterations share one budget, the solve's iterations (at least 100), so that a
fallback at most doubles a solve. In the report, the search's iterations give as their violation the root of twice its objective,
‖ ( g − t ) / τ ‖₂, an upper bound of the largest residual over its tolerance that the other iterations give (the
search has no constraints of its own: its rows said 0 until 0.18.1).

**The time limit** (the option `max_seconds`, none by default; the sparse SQP only): measured from the solve's start,
it ends the iterations at the first one begun after it (an iteration under way is finished, so a solve may overrun
the limit by one iteration), and the restoration's (16), the feasibility search's (19) and the keeping iterations' (20)
with them. The answer is the best feasible point met, by the fallback's rule above and with its QP's multipliers,
where the last point does not meet the constraints or is worse; else the last point. Its stop is `Time`, met or not as
its answer is. A feasible answer is often what a trajectory needs before an optimal one, and a solve cut short from
outside returns nothing.

## 5. The dense SQP

For problems of tens of unknowns with first derivatives alone (`minimise`). In the unknowns (2), with the constraints
scaled by their tolerances, `c = ( g − t ) / τ`, each iteration solves the QP (6) with W replaced by B and no δ, by
`qp.hpp`; where the linearised constraints cannot be met within the bounds, its step is the one of least violation.

```
(21) B: the damped BFGS approximation of the Lagrangian's Hessian (Powell 1978), with the step s and the change y of
     the Lagrangian's gradient; B_0 = β I, β the size of the objective's scaled gradient (at least 10^-4), so that a
     first step in the constraints' null space is about one scale; reset to B_0 where an update leaves it without a
     Cholesky factor
(22) the l1 merit  φ( z ) = f̂( z ) + μ ‖ c( z ) ‖₁,  α halved from 1 until  φ( z + α p ) ≤ φ( z ) + η α D,
     D = ∇f̂ᵀ p + μ ( ‖ c + Ĵ p ‖₁ − ‖ c ‖₁ ),  η = 10^-4;  μ raised (never lowered in a solve) to at least twice the
     largest multiplier and so that D < 0; one second-order correction (the least-norm step back onto the
     constraints) where the full step is refused
```

It converges by (17) with the stationarity `‖ B p ‖_∞ = ‖ ∇f̂ + Ĵᵀ λ − ν ‖_∞`.

**The dense QP** (`qp.hpp`): `min gᵀ p + ½ pᵀ H p` subject to `A p = b`, `lo ≤ p ≤ hi`, H positive definite
(semi-definite where the constraints and bounds leave no direction in which it is singular), by a primal active-set
method on the bounds. It starts at the point of least violation, `min ‖ A p − b ‖²` within the bounds (the same method
with `H = Aᵀ A` and no equality constraints); where `A p = b` cannot be met within the bounds, that point is the answer
(`feasible` false). Each iteration solves the problem on the free unknowns with the equality constraints by a complete
orthogonal decomposition of its KKT matrix (the minimum-norm solution where the constraints are dependent), then moves
to the first bound in the way (added to the working set) or, at the working set's minimiser, releases the bound whose
multiplier has the wrong sign. No step is judged small: with the constraints scaled by tight tolerances, a step of
10^-16 may be the one that meets them. Its answer satisfies

```
(23) H p + g + Aᵀ λ − ν = 0,   ν_j ≥ 0 at a lower bound,   ν_j ≤ 0 at an upper one,   ν_j = 0 where free
```

## 6. The dense solver

For equations alone (`dense_solver.hpp`):

```
(24) find z with  g( z ) = t,   n unknowns, m constraints;   J = ∂g/∂z,  ρ = g( z ) − t
(25) n = m:  Newton                  z ← z − J⁻¹ ρ
(26) n > m:  least norm              z ← z_0 + V⁻¹ Jᵀ ( J V⁻¹ Jᵀ )⁻¹ ( t − g − J ( z_0 − z ) )
(27) n < m:  weighted least squares  z ← z − ( Jᵀ S J )⁻¹ Jᵀ S ρ,   S = diag( 1 / τ² )
```

V is diagonal (the options' weights, 1 by default) and z_0 the options' reference (0 by default), so that (26) with the
defaults is the point of least sum of squares on the linearised constraints. A step is halved while the violation
`Σ ( ρ_i / τ_i )²` does not fall; least norm also accepts a step that keeps every constraint met, since it moves along
them towards z_0. Converged: Newton where every constraint is met; least norm where, besides, its full step is below
`stationary` in scales; least squares where its step is that small, met or not (the residuals then say how far the
constraints cannot be met).

## 7. The Lagrangian's Hessian

The sparse SQP needs W (5). A problem gives it exactly (by hand, or by dual numbers, lunad's: `sparse_by_ad` in `ad.hpp`
makes the whole sparse problem from two functions generic over the scalar type), or LUNOPT computes it from first
derivatives, by differences or by quasi-Newton updates (the Python layer's `method`: `"exact"`, `"differences"`,
`"quasi-newton"`; `"auto"` is the exact Hessian where the problem has one, else differences; `"bfgs"` is the dense SQP
of section 5).

**By differences** (`differences.hpp`, `with_hessian_by_differences`), for a problem with exact first derivatives:

```
(D1) ∇L( z ) = σ ∇f( z ) + J( z )ᵀ y
```

changes along a step h e_j by h times W's column j, to first order in h; along a sum of such steps, by the sum of their
columns, from which an entry W_ij can be read in row i where no other column of the sum has an entry in that row. So
the unknowns are grouped, and a group costs one objective and one Jacobian however many unknowns it holds: for a
collocation's or a multiple shooting's banded blocks, about the width of a block's band. The grouping is Powell and
Toint's direct symmetric estimate (1979): the unknowns taken in turn, the densest first, and an entry `W_ij = W_ji`
read only in the column of i and j taken first,

```
(D2) R_j = { i : P_ij ≠ 0, i not taken before j };   j and k apart where no i ∈ R_j has P_ik ≠ 0, nor i ∈ R_k P_ij ≠ 0
```

so an unknown on which every other depends (a transfer's duration) takes a group of its own and leaves the others'
groups as they were, where grouping the columns alone (Curtis, Powell and Reid 1974) would need a group for every
unknown. The steps are central by default, `h_j = ε^(1/3) max( | z_j |, s_j )`, two gradients a group (about 10^-11 of
the entries; forward ones, `ε^(1/2)`, one gradient a group and 10^-8, took ten times the iterations on some of CUTEst's
optimal control problems); a forward step is turned back at an upper bound, and a side the problem refuses gives way to
the other. The pattern P is the one given, or one from the first derivatives' structure:

```
(D3) P = the constraints' | J |ᵀ | J | with the objective's curvature on the diagonal
```

since a pattern from the objective's gradient is dense wherever it involves many unknowns (a quadrature of the controls
over a path), while its curvature mostly lies where the constraints' does and on the diagonal (a path's quadrature, a
final state, a duration). That assumption is checked: the first Hessian is tried by one more difference, along all the
unknowns at once, against its product,

```
(D4) | d_i − ( W h )_i | ≤ 10^-3 max( | d_i |, ( |W| |h| )_i ) + 10^-6 ‖ d ‖_∞ + 64 ε ( | ∇L_i | at both points )
```

and where a row fails, the wider pattern's groups are taken from then on.

**By quasi-Newton updates** (`quasi_newton.hpp`, `with_hessian_by_updates`), for problems whose evaluations are dear (a
propagation each, as in single and multiple shooting), where differences cost a gradient and a Jacobian a group at
every iteration and the updates cost none. Each function, the objective and every constraint, is an element of its own
(Griewank and Toint's partitioned updating, 1982), its Hessian B_e a dense matrix over the unknowns its derivatives
involve, updated by the symmetric rank-one formula on its own gradient's change:

```
(Q1) s = ( z⁺ − z )_e,   ρ = ( ∇g_e( z⁺ ) − ∇g_e( z ) )_e − B_e s,   B_e ← B_e + ρ ρᵀ / ( ρᵀ s ),
     skipped where | ρᵀ s | < 10^-8 ‖ ρ ‖ ‖ s ‖
(Q2) W = σ B_f + Σ_i y_i B_i
```

Rank one, not BFGS: a constraint's curvature has either sign, and the solver corrects the inertia of the whole (8) as it
does an exact Hessian's. An element learns its own function's curvature whatever the multipliers, so W is right for any
weights (the restoration's, the fallback's); a linear function's element stays zero, and on a quadratic function an
element is exact once the steps span its unknowns. An element's unknowns are those its gradient ever had an entry at,
grown where a new one appears. An element is dense up to `largest` unknowns (200). Beyond that, the objective (a
quadrature over every control of a path, which rank-one updates would take as many steps to learn) is the one function
that can be evaluated alone, and its Hessian is taken by differences of its own gradient at every new point, on (D2)'s
groups of its pattern (the one given, or (D3)'s diagonal form, checked by (D4) at its first Hessian and widened where it
fails). A constraint beyond `largest` keeps its diagonal alone, by the least change that meets the secant condition
along s (Zhu, Nazareth and Wolkowicz 1999):

```
(Q3) D ← D + ( sᵀ y − sᵀ D s ) / ( Σ_j s_j⁴ ) diag( s_j² )
```

The elements start at zero (the default), or at their functions' Hessians by one round of differences at the first
point, on the groups (D2) of a pattern.

**By damped BFGS updates** (`QuasiNewtonUpdate::DampedBfgs`), for problems whose Lagrangian's Hessian is so indefinite
on the constraints' null space that the inertia correction's shifts (8) make the steps short: W kept positive definite,
the whole Lagrangian's as one dense matrix over the unknowns, by the BFGS formula with Powell's damping on the change of
the Lagrangian's gradient for the weights of the solver's call at the new point:

```
(Q4) s = z⁺ − z,   y = ∇L( z⁺ ) − ∇L( z ),   ∇L = σ ∇f + Jᵀ y,
     θ = 1 where sᵀ y ≥ 0.2 sᵀ B s,  else  0.8 sᵀ B s / ( sᵀ B s − sᵀ y ),   r = θ y + ( 1 − θ ) B s,
     B ← B + r rᵀ / ( sᵀ r ) − B s sᵀ B / ( sᵀ B s )
```

(Powell 1978; Nocedal and Wright, procedure 18.2), so that `sᵀ r ≥ 0.2 sᵀ B s > 0`. It works in the unknowns' scales the
problem gives (`s / scale`, `y · scale`; `W = diag( 1 / scale ) B diag( 1 / scale )`), as the solver does: in the
problem's own units the same updates took four times the iterations on a single shooting problem. B is zero at the first
point (the trust region's regularisation (11) makes the first step), and its first update starts from the scaled
identity `( yᵀ y / | sᵀ y | ) I` (Shanno and Phua 1978). It serves whatever weights are asked (the restoration's and the
fallback's subproblems too). It is not partitioned: positive definite elements lose the curvature one function cancels
in another (each function's damped BFGS took fourteen times the rank-one updates' iterations on that single shooting
problem, and did not converge on its multiple shooting form). Dense, for problems of hundreds of unknowns whose
evaluations are propagations: the dense block's factor costs the cube of the unknowns (on CUTEst's control problems 4 s
an iteration at 600 unknowns, 18 s at 1000, 150 s at 2000), and it is refused beyond `dense_limit` (1000, slacks
included); never started by differences. On a problem whose differenced Hessian needed shifts of 10^4 to 10^8 (a
low-thrust transfer's adjoint controls, 254 unknowns), it needed none and took one gradient an iteration.

**By limited-memory BFGS updates** (`QuasiNewtonUpdate::LimitedBfgs`, `memory` pairs, 6 by default): (Q4)'s updates
from the last steps alone, B made anew at every point from a scaled identity, and kept in its compact form so that no
dense matrix exists (Byrd, Nocedal and Schnabel 1994; Nocedal and Wright (7.24)):

```
(Q5) B = γ I − [ γ S  R ] M⁻¹ [ γ S  R ]ᵀ,   M = [ γ Sᵀ S   L  ]     S = [ s_i ], R = [ r_i ] (the damped changes),
                                               [ Lᵀ      −D ],    L the strictly lower triangle of Sᵀ R, D its diagonal,
     γ = ‖ y ‖ / ‖ s ‖ of the newest pair of positive curvature
```

each pair's r_i damped by (Q4) against the B of the pairs before it, so that every `s_iᵀ r_i > 0` and M is nonsingular
(their theorem 2.3). W is then the diagonal `γ diag( 1 / scale² )` as the sparse Hessian and `u c uᵀ` with `u = diag( 1
/ scale ) [ γ S  R ]`, `c = −M⁻¹` as the problem's low-rank part. The solver factors (7) with the diagonal alone, K₀,
and takes the rest by the Sherman–Morrison–Woodbury formula: c as `u′ diag( ℓ ) u′ᵀ` by its eigenvalues (those below
10⁻¹⁴ of the largest dropped), then after each factor `Z = K₀⁻¹ [ u′; 0 ]`, `T = diag( 1 / ℓ ) + u′ᵀ Z₁` (r × r, r at
most twice the memory), the solve `x = x₀ − Z T⁻¹ u′ᵀ x₀,₁` from `x₀ = K₀⁻¹ b`, and the inertia by Haynsworth's
formula on the bordered matrix `[ K₀, U; Uᵀ, −diag( 1 / ℓ ) ]`: `In( K ) = In( K₀ ) + In( −T ) − In( −diag( 1 / ℓ ) )`,
so that the inertia correction (8) works as for any W. Each factor costs r more solves.

γ is the geometric mean of IPOPT's `sᵀ y / sᵀ s` and Nocedal and Wright's `yᵀ y / sᵀ y`. On a single and a multiple
shooting problem the first took 11 iterations each and the second 23 and 430; on a low-thrust transfer's adjoint
controls (254 unknowns) the first 216 and the second 87; the mean 13, 31 and 89; on CUTEst's 115 small problems the mean
solved 106, the others 105 and 99, and where all three solve (90) in a quarter of their iterations. With 6 pairs the
transfer took 85 iterations, where the full matrix (Q4) took 447: a dense BFGS keeps curvature the multipliers have
since changed. More pairs help the multiple shooting problem (31 iterations at 6, 23 at 10, 20 at 20) and not the
transfer (95 at 20).

**The weights of (Q5)'s pairs** are the least-squares multipliers at the new point, `min ‖ ∇f̂ + Ĵᵀ λ ‖` over the
unknowns the QP's answer holds at no bound (the problem's `weights`, section 1), not the QP's own. The QP's multipliers
carry what its regularisation and the point's violation put into them: from a point off the constraints,
`λ = ( Ĵ H⁻¹ Ĵᵀ )⁻¹ ( c − Ĵ H⁻¹ ∇f̂ )`, whose first term grows with H and, along Ĵ's small singular values, with
`c / σ²`. A pair keeps the weights it was made with; γ, `‖ y ‖ / ‖ s ‖`, then grows with them, the next QP's H with
γ, and its multipliers with H: on a multiple shooting problem of 129 segments (969 unknowns, the Jacobian's singular
values down to `5·10^-4`) γ went from 20 to `10^5` in five iterations and to `10^10` in twelve, the multipliers to
thousands of times their values at the solution, and the steps to the constraints' alone. With the least-squares
multipliers γ stays, and the same stage converges. On CUTEst with these updates the same numbers of problems are
solved either way (T0: 105, four lost and four gained; T1c: 30, three and three), T0's in 38 % fewer iterations and
T1c's in 2 % more. The dense update (Q4) and the rank-one updates (Q1) keep the step's: measured on T1c they gained
nothing (5 for 6, and 44 for 45 with six lost and five gained); (Q1)'s elements learn each function's own curvature
whatever the weights.

## 8. An optimum's parametric sensitivity

`sensitivity.hpp`, after Fiacco (1983) and Büskens and Maurer (2001). At a converged answer z* with multipliers λ and ν
(4), the derivatives of the answer, its multipliers and its objective with respect to the problem's parameters q come
from the KKT system on the active set: the held unknowns H on their bounds (`dz_H / dq` the bounds' own partials, 0
where the bounds do not depend on q), the free unknowns F and the multipliers from

```
(S1) [ W_FF  J_Fᵀ ] [ dz_F / dq ]       [ d( ∇L )_F / dq + W_FH dz_H / dq ]
     [ J_F   0    ] [ dλ / dq   ]  = −  [ dc / dq + J_H dz_H / dq         ]
```

one factor for every parameter, and the held bounds' multipliers' from the stationarity's held rows,

```
(S2) dν_H / dq = W_H dz / dq + J_Hᵀ dλ / dq + d( ∇L )_H / dq
```

The objective's first derivative needs no solve (the envelope theorem), and its second follows from the first-order
solution:

```
(S3) df* / dq = dL / dq = ∂f / ∂q + λᵀ ∂c / ∂q + ν_Hᵀ db_H / dq
(S4) d²f* / dq² = d²L / dq² + ( d( ∇L ) / dq )ᵀ dz / dq + ( dc / dq )ᵀ dλ / dq + ( db_H / dq )ᵀ dν_H / dq
```

with b_H the held bounds (taken linear in q). The linear map holds while the active set does:

```
(S5) along +e_k and −e_k, the step to the first free unknown that reaches a bound ( z_i + t dz_i / dq_k ) or the first
     held bound whose multiplier reaches zero ( ν_i + t dν_i / dq_k ): that parameter's range either way, with the
     unknown that limits it (a bound that moves with q, relative to it)
(S6) a weakly active bound (held, its multiplier within `weak` of the gradient's size of zero) leaves the active set at
     once one way: there the derivatives are one-sided, found along each direction by holding or releasing the weak
     bounds alone until the signs agree, and the range along a direction is that direction's active set's
```

W is the Lagrangian's Hessian at the answer: exact or by differences, never a quasi-Newton one, which is right along
the steps taken only. The parameters' partials are the user's, or by central differences of the problem made at
`q ± h` (`partials_by_differences`). The system is scaled by the unknowns' scales and the Jacobian's rows' largest
entries, solved by a sparse LU (Eigen's `SparseLU` with the COLAMD ordering) and refined once.

## 9. The diagnosis and the report

**The diagnosis** (`sqp_diagnosis.hpp`) says what holds an optimisation back, at a point and multipliers (a result's;
where those are not finite, the least-squares ones, `( J Jᵀ ) λ = −J ∇f`):

```
(28) each constraint's violation ( g_i − t_i ) / τ_i (met where its size is at most 1) and its price | λ_i | τ_i, the
     objective's change were its target moved by its tolerance ( df* / dt_i = −λ_i );
     each unknown's stationarity residual ( ∇f + Jᵀ λ − ν )_j s_j / ‖ ∇f ∘ s ‖_∞, and the bound it is held at with the
     bound's multiplier;
     the rank of J with its rows equilibrated, by a rank-revealing sparse QR of its transpose (COLAMD, pivot threshold
     10^-10): the constraints beyond the rank in the pivots' order are dependent;
     the unknowns neither a constraint nor the objective depends on;
     each family (a name without its indices: phase[1].simpson[3][2] → phase.simpson) in brief: its count, its worst
     violation, its highest price, its largest residual
```

The priced constraints are the prohibitive ones; a solve that stops shows its violated families.

**The report** (`SqpIteration`, `sqp_heading`, `sqp_line`): one line an iteration, as IPOPT's and WORHP's logs give
them. The point's objective, its infeasibility (the largest violation over its tolerance), its stationarity: the larger
of (17)'s stationarity and complementarity, the latter in the former's units (over ‖ ∇f̂ ‖_∞, or over the floor (17)
allows where that is larger), so that a row reads at most ε_opt where (17) holds but for the constraints (until 0.21.0
the stationarity alone, which read 0 throughout on a problem whose every unknown has two finite bounds: (17) then
counts every residual in the complementarity); the step from it: its length in scales, the share the line search took (1 the full step, 0 none: the last row), how the
filter took it (IPOPT's letters: `f` for the objective, `h` for the violation), the KKT system's regularisation (the
larger of (8) and (11)), whether the Hessian was evaluated anew, the evaluations so far and the seconds since the
start. A restoration's iterations are marked.

## References

- Büskens, Maurer, "Sensitivity analysis and real-time optimization of parametric nonlinear programming problems", in
  Grötschel, Krumke, Rambau (eds.), Online Optimization of Large Scale Systems, Springer (2001).
- Büskens, Wassel, "The ESA NLP solver WORHP", in Fasano, Pintér (eds.), Modeling and Optimization in Space
  Engineering, Springer Optimization and Its Applications 73 (2013).
- Chen, Davis, Hager, Rajamanickam, "Algorithm 887: CHOLMOD, supernodal sparse Cholesky factorization and
  update/downdate", ACM Transactions on Mathematical Software 35 (2008).
- Byrd, Nocedal, Schnabel, "Representations of quasi-Newton matrices and their use in limited memory methods",
  Mathematical Programming 63 (1994).
- Curtis, Powell, Reid, "On the estimation of sparse Jacobian matrices", Journal of the Institute of Mathematics and
  its Applications 13 (1974).
- Duff, Reid, "The multifrontal solution of indefinite sparse symmetric linear equations", ACM Transactions on
  Mathematical Software 9 (1983).
- Fiacco, Introduction to Sensitivity and Stability Analysis in Nonlinear Programming, Academic Press (1983).
- Fletcher, Leyffer, "Nonlinear programming without a penalty function", Mathematical Programming 91 (2002).
- Gill, Saunders, Shinnerl, "On the stability of Cholesky factorization for symmetric quasidefinite systems", SIAM
  Journal on Matrix Analysis and Applications 17 (1996).
- Griewank, Toint, "Partitioned variable metric updates for large structured optimization problems", Numerische
  Mathematik 39 (1982).
- Levenberg, "A method for the solution of certain non-linear problems in least squares", Quarterly of Applied
  Mathematics 2 (1944); Marquardt, "An algorithm for least-squares estimation of nonlinear parameters", Journal of the
  Society for Industrial and Applied Mathematics 11 (1963).
- Liu, "The multifrontal method for sparse matrix solution: theory and practice", SIAM Review 34 (1992).
- Mehrotra, "On the implementation of a primal-dual interior point method", SIAM Journal on Optimization 2 (1992).
- Nocedal, Wright, Numerical Optimization, second edition, Springer (2006).
- Powell, "A fast algorithm for nonlinearly constrained optimization calculations", in Watson (ed.), Numerical
  Analysis, Lecture Notes in Mathematics 630, Springer (1978).
- Powell, Toint, "On the estimation of sparse Hessian matrices", SIAM Journal on Numerical Analysis 16 (1979).
- Shanno, Phua, "Matrix conditioning and nonlinear optimization", Mathematical Programming 14 (1978).
- Wächter, Biegler, "Line search filter methods for nonlinear programming: motivation and global convergence", SIAM
  Journal on Optimization 16 (2005); "On the implementation of an interior-point filter line-search algorithm for
  large-scale nonlinear programming", Mathematical Programming 106 (2006).
- Zhu, Nazareth, Wolkowicz, "The quasi-Cauchy relation and diagonal updating", SIAM Journal on Optimization 9 (1999).
