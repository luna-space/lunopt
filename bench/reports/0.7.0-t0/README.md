# Benchmark report: LUNOPT 0.7.0 (db47d18), LUNOPT 0.6.1 (2e5535f), IPOPT 3.13.3

115 problems in common; records: `t0-lunopt-db47d18.jsonl`, `t0-lunopt-2e5535f.jsonl`, `t0-ipopt-ipopt-3.13.3.jsonl`. Made by `bench/report.py`; the verdicts by `bench/verdict.py` (docs/benchmarks.md).

## Verdicts

| Run | Solved | Acceptable | Failed |
|---|---|---|---|
| LUNOPT 0.7.0 (db47d18) | 105 | 0 | 10 |
| LUNOPT 0.6.1 (2e5535f) | 102 | 2 | 11 |
| IPOPT 3.13.3 | 113 | 0 | 2 |

## Performance profiles

The share of the problems a run solves within a factor of the best run's cost on each (Dolan and Moré 2002): at 1, how often it is the best; to the right, how often it solves at all.

### Iterations

![Iterations](profile-iterations.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.7.0 (db47d18) | 59% | 76% | 78% | 85% | 85% | 90% |
| LUNOPT 0.6.1 (2e5535f) | 57% | 75% | 78% | 84% | 84% | 87% |
| IPOPT 3.13.3 | 42% | 79% | 94% | 97% | 98% | 98% |

### Points evaluated (f and c)

![Points evaluated (f and c)](profile-evaluations.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.7.0 (db47d18) | 48% | 63% | 73% | 78% | 81% | 87% |
| LUNOPT 0.6.1 (2e5535f) | 45% | 62% | 73% | 77% | 79% | 86% |
| IPOPT 3.13.3 | 55% | 82% | 95% | 98% | 98% | 98% |

### Hessian evaluations

![Hessian evaluations](profile-hessians.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.7.0 (db47d18) | 57% | 76% | 78% | 85% | 85% | 90% |
| LUNOPT 0.6.1 (2e5535f) | 54% | 75% | 78% | 84% | 84% | 87% |
| IPOPT 3.13.3 | 47% | 83% | 97% | 98% | 98% | 98% |

### Solver time (s, the problem's taken out, at least 0.1 s)

![Solver time (s, the problem's taken out, at least 0.1 s)](profile-time.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.7.0 (db47d18) | 88% | 90% | 91% | 91% | 91% | 91% |
| LUNOPT 0.6.1 (2e5535f) | 87% | 87% | 89% | 89% | 89% | 89% |
| IPOPT 3.13.3 | 98% | 98% | 98% | 98% | 98% | 98% |

## Unsolved, by reason

### LUNOPT 0.7.0 (db47d18)

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | iterations | 5 | HS13, HS33, HS54, HS70, HS87 |
| failed | stalled | 4 | HS106, HS109, HS85, HS95 |
| failed | converged | 1 | HS72 |

### LUNOPT 0.6.1 (2e5535f)

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | iterations | 5 | HS13, HS33, HS54, HS97, HS98 |
| failed | stalled | 5 | HS106, HS109, HS85, HS87, HS95 |
| acceptable | converged | 2 | HS64, HS67 |
| failed | converged | 1 | HS72 |

### IPOPT 3.13.3

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | Maximum_Iterations_Exceeded | 1 | HS87 |
| failed | Solve_Succeeded | 1 | HS55 |

## Solved by one run only

- LUNOPT 0.7.0 (db47d18): 0
- LUNOPT 0.6.1 (2e5535f): 0
- IPOPT 3.13.3: 8 (HS106, HS109, HS13, HS33, HS54, HS72, HS85, HS95)

## Different local optima

Both runs solved, objectives more than 1e-06 apart relative to max(1, |f|): the lower first.

| Problem | Objective | Objective | Lower |
|---|---|---|---|
| HS59 | LUNOPT 0.7.0 (db47d18): -7.802789404 | LUNOPT 0.6.1 (2e5535f): -6.74950472 | LUNOPT 0.7.0 (db47d18) |
| HS68 | LUNOPT 0.7.0 (db47d18): -0.9204250058 | LUNOPT 0.6.1 (2e5535f): 2.400000022e-05 | LUNOPT 0.7.0 (db47d18) |
| HS105 | LUNOPT 0.7.0 (db47d18): 1137.960457 | IPOPT 3.13.3: 1136.307304 | IPOPT 3.13.3 |
| HS44 | LUNOPT 0.7.0 (db47d18): -15 | IPOPT 3.13.3: -13.0000001 | LUNOPT 0.7.0 (db47d18) |
| HS57 | LUNOPT 0.7.0 (db47d18): 0.02845966942 | IPOPT 3.13.3: 0.03064761905 | LUNOPT 0.7.0 (db47d18) |
| HS61 | LUNOPT 0.7.0 (db47d18): -81.91909609 | IPOPT 3.13.3: -143.6461422 | IPOPT 3.13.3 |
| HS88 | LUNOPT 0.7.0 (db47d18): 1.362656814 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS89 | LUNOPT 0.7.0 (db47d18): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS90 | LUNOPT 0.7.0 (db47d18): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS91 | LUNOPT 0.7.0 (db47d18): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS92 | LUNOPT 0.7.0 (db47d18): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS96 | LUNOPT 0.7.0 (db47d18): 0.01561952524 | IPOPT 3.13.3: 0.01561773324 | IPOPT 3.13.3 |
| HS97 | LUNOPT 0.7.0 (db47d18): 4.071246357 | IPOPT 3.13.3: 3.135805836 | IPOPT 3.13.3 |
| HS98 | LUNOPT 0.7.0 (db47d18): 4.071246357 | IPOPT 3.13.3: 4.071240824 | IPOPT 3.13.3 |
| HS105 | LUNOPT 0.6.1 (2e5535f): 1137.960457 | IPOPT 3.13.3: 1136.307304 | IPOPT 3.13.3 |
| HS44 | LUNOPT 0.6.1 (2e5535f): -15 | IPOPT 3.13.3: -13.0000001 | LUNOPT 0.6.1 (2e5535f) |
| HS57 | LUNOPT 0.6.1 (2e5535f): 0.02845966942 | IPOPT 3.13.3: 0.03064761905 | LUNOPT 0.6.1 (2e5535f) |
| HS59 | LUNOPT 0.6.1 (2e5535f): -6.74950472 | IPOPT 3.13.3: -7.802789402 | IPOPT 3.13.3 |
| HS61 | LUNOPT 0.6.1 (2e5535f): -81.91909609 | IPOPT 3.13.3: -143.6461422 | IPOPT 3.13.3 |
| HS68 | LUNOPT 0.6.1 (2e5535f): 2.400000022e-05 | IPOPT 3.13.3: -0.9204250036 | IPOPT 3.13.3 |
| HS70 | LUNOPT 0.6.1 (2e5535f): 0.1863491221 | IPOPT 3.13.3: 0.007498463574 | IPOPT 3.13.3 |
| HS88 | LUNOPT 0.6.1 (2e5535f): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS89 | LUNOPT 0.6.1 (2e5535f): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS90 | LUNOPT 0.6.1 (2e5535f): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS91 | LUNOPT 0.6.1 (2e5535f): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS92 | LUNOPT 0.6.1 (2e5535f): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS96 | LUNOPT 0.6.1 (2e5535f): 0.01561952565 | IPOPT 3.13.3: 0.01561773324 | IPOPT 3.13.3 |
