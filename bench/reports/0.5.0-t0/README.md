# Benchmark report: LUNOPT 0.5.0 (3b17c74), LUNOPT 0.4.1 (d139268), IPOPT 3.13.3

115 problems in common; records: `t0-lunopt-3b17c74.jsonl`, `t0-lunopt-d139268.jsonl`, `t0-ipopt-ipopt-3.13.3.jsonl`. Made by `bench/report.py`; the verdicts by `bench/verdict.py` (docs/benchmarks.md).

## Verdicts

| Run | Solved | Acceptable | Failed |
|---|---|---|---|
| LUNOPT 0.5.0 (3b17c74) | 102 | 4 | 9 |
| LUNOPT 0.4.1 (d139268) | 102 | 3 | 10 |
| IPOPT 3.13.3 | 113 | 0 | 2 |

## Performance profiles

The share of the problems a run solves within a factor of the best run's cost on each (Dolan and Moré 2002): at 1, how often it is the best; to the right, how often it solves at all.

### Iterations

![Iterations](profile-iterations.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.5.0 (3b17c74) | 57% | 76% | 77% | 83% | 84% | 88% |
| LUNOPT 0.4.1 (d139268) | 59% | 75% | 77% | 84% | 84% | 87% |
| IPOPT 3.13.3 | 43% | 80% | 94% | 97% | 98% | 98% |

### Points evaluated (f and c)

![Points evaluated (f and c)](profile-evaluations.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.5.0 (3b17c74) | 44% | 61% | 75% | 79% | 83% | 86% |
| LUNOPT 0.4.1 (d139268) | 46% | 62% | 73% | 77% | 80% | 86% |
| IPOPT 3.13.3 | 57% | 83% | 95% | 98% | 98% | 98% |

### Hessian evaluations

![Hessian evaluations](profile-hessians.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.5.0 (3b17c74) | 55% | 76% | 77% | 83% | 84% | 88% |
| LUNOPT 0.4.1 (d139268) | 55% | 75% | 77% | 84% | 84% | 87% |
| IPOPT 3.13.3 | 49% | 84% | 97% | 98% | 98% | 98% |

### Solver time (s, the problem's taken out, at least 0.1 s)

![Solver time (s, the problem's taken out, at least 0.1 s)](profile-time.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.5.0 (3b17c74) | 87% | 87% | 87% | 88% | 89% | 89% |
| LUNOPT 0.4.1 (d139268) | 87% | 87% | 87% | 89% | 89% | 89% |
| IPOPT 3.13.3 | 98% | 98% | 98% | 98% | 98% | 98% |

## Unsolved, by reason

### LUNOPT 0.5.0 (3b17c74)

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | iterations | 5 | HS109, HS33, HS54, HS85, HS87 |
| failed | stalled | 3 | HS106, HS95, HS96 |
| acceptable | converged | 2 | HS64, HS67 |
| acceptable | iterations | 1 | HS13 |
| acceptable | stalled | 1 | HS97 |
| failed | converged | 1 | HS72 |

### LUNOPT 0.4.1 (d139268)

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | stalled | 5 | HS106, HS109, HS85, HS87, HS95 |
| failed | iterations | 4 | HS33, HS54, HS97, HS98 |
| acceptable | converged | 2 | HS64, HS67 |
| acceptable | stalled | 1 | HS13 |
| failed | converged | 1 | HS72 |

### IPOPT 3.13.3

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | Maximum_Iterations_Exceeded | 1 | HS87 |
| failed | Solve_Succeeded | 1 | HS55 |

## Solved by one run only

- LUNOPT 0.5.0 (3b17c74): 0
- LUNOPT 0.4.1 (d139268): 0
- IPOPT 3.13.3: 11 (HS106, HS109, HS13, HS33, HS54, HS64, HS67, HS72, HS85, HS95, HS97)

## Different local optima

Both runs solved, objectives more than 1e-06 apart relative to max(1, |f|): the lower first.

| Problem | Objective | Objective | Lower |
|---|---|---|---|
| HS105 | LUNOPT 0.5.0 (3b17c74): 1137.960457 | IPOPT 3.13.3: 1136.307304 | IPOPT 3.13.3 |
| HS44 | LUNOPT 0.5.0 (3b17c74): -15 | IPOPT 3.13.3: -13.0000001 | LUNOPT 0.5.0 (3b17c74) |
| HS57 | LUNOPT 0.5.0 (3b17c74): 0.02845966942 | IPOPT 3.13.3: 0.03064761905 | LUNOPT 0.5.0 (3b17c74) |
| HS59 | LUNOPT 0.5.0 (3b17c74): -6.74950472 | IPOPT 3.13.3: -7.802789402 | IPOPT 3.13.3 |
| HS61 | LUNOPT 0.5.0 (3b17c74): -81.91909609 | IPOPT 3.13.3: -143.6461422 | IPOPT 3.13.3 |
| HS68 | LUNOPT 0.5.0 (3b17c74): 2.400000022e-05 | IPOPT 3.13.3: -0.9204250036 | IPOPT 3.13.3 |
| HS70 | LUNOPT 0.5.0 (3b17c74): 0.1863491221 | IPOPT 3.13.3: 0.007498463574 | IPOPT 3.13.3 |
| HS88 | LUNOPT 0.5.0 (3b17c74): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS89 | LUNOPT 0.5.0 (3b17c74): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS90 | LUNOPT 0.5.0 (3b17c74): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS91 | LUNOPT 0.5.0 (3b17c74): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS92 | LUNOPT 0.5.0 (3b17c74): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS98 | LUNOPT 0.5.0 (3b17c74): 4.071246357 | IPOPT 3.13.3: 4.071240824 | IPOPT 3.13.3 |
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
