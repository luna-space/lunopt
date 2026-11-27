# Benchmark report: LUNOPT 0.8.0 (737c260), LUNOPT 0.7.0 (db47d18), IPOPT 3.13.3

115 problems in common; records: `t0-lunopt-737c260.jsonl`, `t0-lunopt-db47d18.jsonl`, `t0-ipopt-ipopt-3.13.3.jsonl`. Made by `bench/report.py`; the verdicts by `bench/verdict.py` (docs/benchmarks.md).

## Verdicts

| Run | Solved | Acceptable | Failed |
|---|---|---|---|
| LUNOPT 0.8.0 (737c260) | 110 | 0 | 5 |
| LUNOPT 0.7.0 (db47d18) | 105 | 0 | 10 |
| IPOPT 3.13.3 | 113 | 0 | 2 |

## Performance profiles

The share of the problems a run solves within a factor of the best run's cost on each (Dolan and Moré 2002): at 1, how often it is the best; to the right, how often it solves at all.

### Iterations

![Iterations](profile-iterations.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.8.0 (737c260) | 63% | 83% | 83% | 89% | 89% | 92% |
| LUNOPT 0.7.0 (db47d18) | 51% | 74% | 76% | 84% | 84% | 89% |
| IPOPT 3.13.3 | 37% | 72% | 88% | 96% | 97% | 98% |

### Points evaluated (f and c)

![Points evaluated (f and c)](profile-evaluations.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.8.0 (737c260) | 53% | 70% | 80% | 84% | 85% | 91% |
| LUNOPT 0.7.0 (db47d18) | 43% | 61% | 72% | 77% | 79% | 87% |
| IPOPT 3.13.3 | 49% | 76% | 90% | 97% | 98% | 98% |

### Hessian evaluations

![Hessian evaluations](profile-hessians.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.8.0 (737c260) | 60% | 83% | 83% | 89% | 89% | 92% |
| LUNOPT 0.7.0 (db47d18) | 50% | 75% | 77% | 84% | 84% | 89% |
| IPOPT 3.13.3 | 42% | 77% | 93% | 97% | 98% | 98% |

### Solver time (s, the problem's taken out, at least 0.1 s)

![Solver time (s, the problem's taken out, at least 0.1 s)](profile-time.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.8.0 (737c260) | 95% | 95% | 95% | 96% | 96% | 96% |
| LUNOPT 0.7.0 (db47d18) | 88% | 90% | 91% | 91% | 91% | 91% |
| IPOPT 3.13.3 | 98% | 98% | 98% | 98% | 98% | 98% |

## Unsolved, by reason

### LUNOPT 0.8.0 (737c260)

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | iterations | 3 | HS13, HS54, HS87 |
| failed | converged | 1 | HS72 |
| failed | stalled | 1 | HS109 |

### LUNOPT 0.7.0 (db47d18)

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | iterations | 5 | HS13, HS33, HS54, HS70, HS87 |
| failed | stalled | 4 | HS106, HS109, HS85, HS95 |
| failed | converged | 1 | HS72 |

### IPOPT 3.13.3

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | Maximum_Iterations_Exceeded | 1 | HS87 |
| failed | Solve_Succeeded | 1 | HS55 |

## Solved by one run only

- LUNOPT 0.8.0 (737c260): 0
- LUNOPT 0.7.0 (db47d18): 0
- IPOPT 3.13.3: 4 (HS109, HS13, HS54, HS72)

## Different local optima

Both runs solved, objectives more than 1e-06 apart relative to max(1, |f|): the lower first.

| Problem | Objective | Objective | Lower |
|---|---|---|---|
| HS105 | LUNOPT 0.8.0 (737c260): 1149.345598 | LUNOPT 0.7.0 (db47d18): 1137.960457 | LUNOPT 0.7.0 (db47d18) |
| HS16 | LUNOPT 0.8.0 (737c260): 23.14466094 | LUNOPT 0.7.0 (db47d18): 0.25 | LUNOPT 0.7.0 (db47d18) |
| HS44 | LUNOPT 0.8.0 (737c260): -13 | LUNOPT 0.7.0 (db47d18): -15 | LUNOPT 0.7.0 (db47d18) |
| HS59 | LUNOPT 0.8.0 (737c260): -6.74950472 | LUNOPT 0.7.0 (db47d18): -7.802789404 | LUNOPT 0.7.0 (db47d18) |
| HS105 | LUNOPT 0.8.0 (737c260): 1149.345598 | IPOPT 3.13.3: 1136.307304 | IPOPT 3.13.3 |
| HS16 | LUNOPT 0.8.0 (737c260): 23.14466094 | IPOPT 3.13.3: 0.2500000119 | IPOPT 3.13.3 |
| HS33 | LUNOPT 0.8.0 (737c260): -4 | IPOPT 3.13.3: -4.585786544 | IPOPT 3.13.3 |
| HS57 | LUNOPT 0.8.0 (737c260): 0.02845966942 | IPOPT 3.13.3: 0.03064761905 | LUNOPT 0.8.0 (737c260) |
| HS59 | LUNOPT 0.8.0 (737c260): -6.74950472 | IPOPT 3.13.3: -7.802789402 | IPOPT 3.13.3 |
| HS61 | LUNOPT 0.8.0 (737c260): -81.91909609 | IPOPT 3.13.3: -143.6461422 | IPOPT 3.13.3 |
| HS88 | LUNOPT 0.8.0 (737c260): 1.362656814 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS89 | LUNOPT 0.8.0 (737c260): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS90 | LUNOPT 0.8.0 (737c260): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS91 | LUNOPT 0.8.0 (737c260): 1.362656814 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS92 | LUNOPT 0.8.0 (737c260): 1.362656815 | IPOPT 3.13.3: 1.36264622 | IPOPT 3.13.3 |
| HS95 | LUNOPT 0.8.0 (737c260): 0.01561952524 | IPOPT 3.13.3: 0.01561773325 | IPOPT 3.13.3 |
| HS96 | LUNOPT 0.8.0 (737c260): 0.01561952524 | IPOPT 3.13.3: 0.01561773324 | IPOPT 3.13.3 |
| HS97 | LUNOPT 0.8.0 (737c260): 4.071246356 | IPOPT 3.13.3: 3.135805836 | IPOPT 3.13.3 |
| HS98 | LUNOPT 0.8.0 (737c260): 4.071246357 | IPOPT 3.13.3: 4.071240824 | IPOPT 3.13.3 |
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
