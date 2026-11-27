# Benchmark report: LUNOPT 0.3.0 (9e7e329), LUNOPT 0.2.0 (d701f25), IPOPT 3.13.3

115 problems in common; records: `t0-lunopt-9e7e329.jsonl`, `t0-lunopt-d701f25.jsonl`, `t0-ipopt-ipopt-3.13.3.jsonl`. Made by `bench/report.py`; the verdicts by `bench/verdict.py` (docs/benchmarks.md).

## Verdicts

| Run | Solved | Acceptable | Failed |
|---|---|---|---|
| LUNOPT 0.3.0 (9e7e329) | 101 | 2 | 12 |
| LUNOPT 0.2.0 (d701f25) | 98 | 2 | 15 |
| IPOPT 3.13.3 | 113 | 0 | 2 |

## Performance profiles

The share of the problems a run solves within a factor of the best run's cost on each (Dolan and Moré 2002): at 1, how often it is the best; to the right, how often it solves at all.

### Iterations

![Iterations](profile-iterations.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.3.0 (9e7e329) | 63% | 77% | 78% | 83% | 83% | 84% |
| LUNOPT 0.2.0 (d701f25) | 62% | 75% | 77% | 82% | 82% | 83% |
| IPOPT 3.13.3 | 41% | 82% | 94% | 97% | 98% | 98% |

### Points evaluated (f and c)

![Points evaluated (f and c)](profile-evaluations.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.3.0 (9e7e329) | 48% | 64% | 75% | 80% | 82% | 84% |
| LUNOPT 0.2.0 (d701f25) | 48% | 64% | 75% | 80% | 81% | 83% |
| IPOPT 3.13.3 | 57% | 84% | 95% | 98% | 98% | 98% |

### Hessian evaluations

![Hessian evaluations](profile-hessians.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.3.0 (9e7e329) | 62% | 77% | 78% | 83% | 83% | 84% |
| LUNOPT 0.2.0 (d701f25) | 60% | 75% | 77% | 82% | 82% | 83% |
| IPOPT 3.13.3 | 47% | 87% | 97% | 98% | 98% | 98% |

### Solver time (s, the problem's taken out, at least 0.1 s)

![Solver time (s, the problem's taken out, at least 0.1 s)](profile-time.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.3.0 (9e7e329) | 87% | 87% | 87% | 87% | 87% | 88% |
| LUNOPT 0.2.0 (d701f25) | 85% | 85% | 85% | 85% | 85% | 85% |
| IPOPT 3.13.3 | 98% | 98% | 98% | 98% | 98% | 98% |

## Unsolved, by reason

### LUNOPT 0.3.0 (9e7e329)

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | stalled | 7 | HS109, HS116, HS13, HS85, HS87, HS96, HS97 |
| failed | iterations | 3 | HS33, HS54, HS95 |
| acceptable | converged | 2 | HS64, HS67 |
| failed | converged | 1 | HS72 |
| failed | infeasible | 1 | HS98 |

### LUNOPT 0.2.0 (d701f25)

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | stalled | 12 | HS101, HS102, HS109, HS116, HS13, HS15, HS85, HS87, HS95, HS96, HS97, HS98 |
| acceptable | converged | 2 | HS64, HS67 |
| failed | iterations | 2 | HS33, HS54 |
| failed | converged | 1 | HS72 |

### IPOPT 3.13.3

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | Maximum_Iterations_Exceeded | 1 | HS87 |
| failed | Solve_Succeeded | 1 | HS55 |

## Solved by one run only

- LUNOPT 0.3.0 (9e7e329): 0
- LUNOPT 0.2.0 (d701f25): 0
- IPOPT 3.13.3: 13 (HS109, HS116, HS13, HS33, HS54, HS64, HS67, HS72, HS85, HS95, HS96, HS97, HS98)

## Different local optima

Both runs solved, objectives more than 1e-06 apart relative to max(1, |f|): the lower first.

| Problem | Objective | Objective | Lower |
|---|---|---|---|
| HS44 | LUNOPT 0.3.0 (9e7e329): -15 | IPOPT 3.13.3: -13.0000001 | LUNOPT 0.3.0 (9e7e329) |
| HS57 | LUNOPT 0.3.0 (9e7e329): 0.02845966942 | IPOPT 3.13.3: 0.03064761905 | LUNOPT 0.3.0 (9e7e329) |
| HS59 | LUNOPT 0.3.0 (9e7e329): -6.74950472 | IPOPT 3.13.3: -7.802789402 | IPOPT 3.13.3 |
| HS61 | LUNOPT 0.3.0 (9e7e329): -81.9190961 | IPOPT 3.13.3: -143.6461422 | IPOPT 3.13.3 |
| HS88 | LUNOPT 0.3.0 (9e7e329): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS89 | LUNOPT 0.3.0 (9e7e329): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS90 | LUNOPT 0.3.0 (9e7e329): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS91 | LUNOPT 0.3.0 (9e7e329): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS92 | LUNOPT 0.3.0 (9e7e329): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS44 | LUNOPT 0.2.0 (d701f25): -15 | IPOPT 3.13.3: -13.0000001 | LUNOPT 0.2.0 (d701f25) |
| HS57 | LUNOPT 0.2.0 (d701f25): 0.02845966942 | IPOPT 3.13.3: 0.03064761905 | LUNOPT 0.2.0 (d701f25) |
| HS59 | LUNOPT 0.2.0 (d701f25): -6.74950472 | IPOPT 3.13.3: -7.802789402 | IPOPT 3.13.3 |
| HS61 | LUNOPT 0.2.0 (d701f25): -81.9190961 | IPOPT 3.13.3: -143.6461422 | IPOPT 3.13.3 |
| HS88 | LUNOPT 0.2.0 (d701f25): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS89 | LUNOPT 0.2.0 (d701f25): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS90 | LUNOPT 0.2.0 (d701f25): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS91 | LUNOPT 0.2.0 (d701f25): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS92 | LUNOPT 0.2.0 (d701f25): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
