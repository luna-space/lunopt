# Benchmark report: LUNOPT 0.4.1 (d139268), LUNOPT 0.4.0 (81f34f6), IPOPT 3.13.3

115 problems in common; records: `t0-lunopt-d139268.jsonl`, `t0-lunopt-81f34f6.jsonl`, `t0-ipopt-ipopt-3.13.3.jsonl`. Made by `bench/report.py`; the verdicts by `bench/verdict.py` (docs/benchmarks.md).

## Verdicts

| Run | Solved | Acceptable | Failed |
|---|---|---|---|
| LUNOPT 0.4.1 (d139268) | 102 | 3 | 10 |
| LUNOPT 0.4.0 (81f34f6) | 101 | 3 | 11 |
| IPOPT 3.13.3 | 113 | 0 | 2 |

## Performance profiles

The share of the problems a run solves within a factor of the best run's cost on each (Dolan and Moré 2002): at 1, how often it is the best; to the right, how often it solves at all.

### Iterations

![Iterations](profile-iterations.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.4.1 (d139268) | 60% | 75% | 78% | 84% | 84% | 87% |
| LUNOPT 0.4.0 (81f34f6) | 60% | 75% | 77% | 83% | 83% | 86% |
| IPOPT 3.13.3 | 45% | 80% | 94% | 97% | 98% | 98% |

### Points evaluated (f and c)

![Points evaluated (f and c)](profile-evaluations.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.4.1 (d139268) | 46% | 62% | 73% | 77% | 80% | 86% |
| LUNOPT 0.4.0 (81f34f6) | 46% | 62% | 73% | 77% | 80% | 85% |
| IPOPT 3.13.3 | 57% | 83% | 95% | 98% | 98% | 98% |

### Hessian evaluations

![Hessian evaluations](profile-hessians.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.4.1 (d139268) | 57% | 75% | 78% | 84% | 84% | 87% |
| LUNOPT 0.4.0 (81f34f6) | 57% | 75% | 77% | 83% | 83% | 86% |
| IPOPT 3.13.3 | 50% | 84% | 97% | 98% | 98% | 98% |

### Solver time (s, the problem's taken out, at least 0.1 s)

![Solver time (s, the problem's taken out, at least 0.1 s)](profile-time.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.4.1 (d139268) | 87% | 87% | 87% | 89% | 89% | 89% |
| LUNOPT 0.4.0 (81f34f6) | 86% | 86% | 86% | 88% | 88% | 88% |
| IPOPT 3.13.3 | 98% | 98% | 98% | 98% | 98% | 98% |

## Unsolved, by reason

### LUNOPT 0.4.1 (d139268)

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | stalled | 5 | HS106, HS109, HS85, HS87, HS95 |
| failed | iterations | 4 | HS33, HS54, HS97, HS98 |
| acceptable | converged | 2 | HS64, HS67 |
| acceptable | stalled | 1 | HS13 |
| failed | converged | 1 | HS72 |

### LUNOPT 0.4.0 (81f34f6)

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | stalled | 8 | HS106, HS109, HS116, HS85, HS87, HS95, HS97, HS98 |
| acceptable | converged | 2 | HS64, HS67 |
| failed | iterations | 2 | HS33, HS54 |
| acceptable | stalled | 1 | HS13 |
| failed | converged | 1 | HS72 |

### IPOPT 3.13.3

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | Maximum_Iterations_Exceeded | 1 | HS87 |
| failed | Solve_Succeeded | 1 | HS55 |

## Solved by one run only

- LUNOPT 0.4.1 (d139268): 0
- LUNOPT 0.4.0 (81f34f6): 0
- IPOPT 3.13.3: 12 (HS106, HS109, HS13, HS33, HS54, HS64, HS67, HS72, HS85, HS95, HS97, HS98)

## Different local optima

Both runs solved, objectives more than 1e-06 apart relative to max(1, |f|): the lower first.

| Problem | Objective | Objective | Lower |
|---|---|---|---|
| HS105 | LUNOPT 0.4.1 (d139268): 1137.960457 | IPOPT 3.13.3: 1136.307304 | IPOPT 3.13.3 |
| HS44 | LUNOPT 0.4.1 (d139268): -15 | IPOPT 3.13.3: -13.0000001 | LUNOPT 0.4.1 (d139268) |
| HS57 | LUNOPT 0.4.1 (d139268): 0.02845966942 | IPOPT 3.13.3: 0.03064761905 | LUNOPT 0.4.1 (d139268) |
| HS59 | LUNOPT 0.4.1 (d139268): -6.74950472 | IPOPT 3.13.3: -7.802789402 | IPOPT 3.13.3 |
| HS61 | LUNOPT 0.4.1 (d139268): -81.91909609 | IPOPT 3.13.3: -143.6461422 | IPOPT 3.13.3 |
| HS68 | LUNOPT 0.4.1 (d139268): 2.400000022e-05 | IPOPT 3.13.3: -0.9204250036 | IPOPT 3.13.3 |
| HS70 | LUNOPT 0.4.1 (d139268): 0.1863491221 | IPOPT 3.13.3: 0.007498463574 | IPOPT 3.13.3 |
| HS88 | LUNOPT 0.4.1 (d139268): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS89 | LUNOPT 0.4.1 (d139268): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS90 | LUNOPT 0.4.1 (d139268): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS91 | LUNOPT 0.4.1 (d139268): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS92 | LUNOPT 0.4.1 (d139268): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS96 | LUNOPT 0.4.1 (d139268): 0.01561952565 | IPOPT 3.13.3: 0.01561773324 | IPOPT 3.13.3 |
| HS105 | LUNOPT 0.4.0 (81f34f6): 1137.960457 | IPOPT 3.13.3: 1136.307304 | IPOPT 3.13.3 |
| HS44 | LUNOPT 0.4.0 (81f34f6): -15 | IPOPT 3.13.3: -13.0000001 | LUNOPT 0.4.0 (81f34f6) |
| HS57 | LUNOPT 0.4.0 (81f34f6): 0.02845966942 | IPOPT 3.13.3: 0.03064761905 | LUNOPT 0.4.0 (81f34f6) |
| HS59 | LUNOPT 0.4.0 (81f34f6): -6.74950472 | IPOPT 3.13.3: -7.802789402 | IPOPT 3.13.3 |
| HS61 | LUNOPT 0.4.0 (81f34f6): -81.91909609 | IPOPT 3.13.3: -143.6461422 | IPOPT 3.13.3 |
| HS68 | LUNOPT 0.4.0 (81f34f6): 2.400000022e-05 | IPOPT 3.13.3: -0.9204250036 | IPOPT 3.13.3 |
| HS70 | LUNOPT 0.4.0 (81f34f6): 0.1863491221 | IPOPT 3.13.3: 0.007498463574 | IPOPT 3.13.3 |
| HS88 | LUNOPT 0.4.0 (81f34f6): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS89 | LUNOPT 0.4.0 (81f34f6): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS90 | LUNOPT 0.4.0 (81f34f6): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS91 | LUNOPT 0.4.0 (81f34f6): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS92 | LUNOPT 0.4.0 (81f34f6): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS96 | LUNOPT 0.4.0 (81f34f6): 0.01561952565 | IPOPT 3.13.3: 0.01561773324 | IPOPT 3.13.3 |
