# Benchmark report: LUNOPT 0.13.0 (fd8a5d7), IPOPT 3.13.3

128 problems in common; records: `t2-lunopt-fd8a5d7.jsonl`, `t2-ipopt-ipopt-3.13.3.jsonl`. Made by `bench/report.py`; the verdicts by `bench/verdict.py` (docs/benchmarks.md).

## Verdicts

| Run | Solved | Acceptable | Failed |
|---|---|---|---|
| LUNOPT 0.13.0 (fd8a5d7) | 99 | 6 | 23 |
| IPOPT 3.13.3 | 118 | 4 | 6 |

## Performance profiles

The share of the problems a run solves within a factor of the best run's cost on each (Dolan and Moré 2002): at 1, how often it is the best; to the right, how often it solves at all.

### Iterations

![Iterations](profile-iterations.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.13.0 (fd8a5d7) | 41% | 63% | 69% | 73% | 73% | 75% |
| IPOPT 3.13.3 | 66% | 82% | 88% | 91% | 91% | 92% |

### Points evaluated (f and c)

![Points evaluated (f and c)](profile-evaluations.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.13.0 (fd8a5d7) | 27% | 52% | 63% | 66% | 70% | 75% |
| IPOPT 3.13.3 | 73% | 84% | 89% | 92% | 92% | 92% |

### Hessian evaluations

![Hessian evaluations](profile-hessians.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.13.0 (fd8a5d7) | 40% | 63% | 69% | 73% | 73% | 75% |
| IPOPT 3.13.3 | 65% | 83% | 89% | 91% | 92% | 92% |

### Solver time (s, the problem's taken out, at least 0.1 s)

![Solver time (s, the problem's taken out, at least 0.1 s)](profile-time.svg)

| Run | within 1× | within 2× | within 4× | within 8× | within 16× | within 64× |
|---|---|---|---|---|---|---|
| LUNOPT 0.13.0 (fd8a5d7) | 50% | 59% | 65% | 67% | 73% | 77% |
| IPOPT 3.13.3 | 74% | 85% | 88% | 91% | 92% | 92% |

## Unsolved, by reason

### LUNOPT 0.13.0 (fd8a5d7)

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| failed | feasible | 13 | LUKVLE15@N=997, LUKVLE15@N=9997, LUKVLE8@N=10000, LUKVLI11@N=998, LUKVLI11@N=9998, LUKVLI12@N=9997, LUKVLI17@N=997, LUKVLI17@N=9997, LUKVLI18@N=997, LUKVLI18@N=9997, LUKVLI1@N=10000, LUKVLI5@N=10000, and 1 more |
| failed | stalled | 6 | GLIDER@NH=400, LUKVLE12@N=997, LUKVLE18@N=997, LUKVLI15@N=997, PINENE@NH=100,NC=3, PINENE@NH=50,NC=2 |
| failed | time | 3 | CORKSCRW@T=1000, LUKVLI15@N=9997, LUKVLI2@N=10000 |
| acceptable | feasible | 2 | CAMSHAPE@N=800, LUKVLI8@N=10000 |
| acceptable | infeasible | 2 | LUKVLE17@N=9997, LUKVLE18@N=9997 |
| acceptable | converged | 1 | LUKVLI14@N=998 |
| acceptable | iterations | 1 | LUKVLE17@N=997 |
| failed | converged | 1 | LUKVLI14@N=9998 |

### IPOPT 3.13.3

| Verdict | Stopped | Count | Problems |
|---|---|---|---|
| acceptable | Solve_Succeeded | 4 | LUKVLE15@N=997, LUKVLE15@N=9997, LUKVLE4@N=10000, LUKVLI4@N=10000 |
| failed | Infeasible_Problem_Detected | 3 | LUKVLE11@N=998, LUKVLE12@N=997, LUKVLE16@N=9997 |
| failed | Maximum_Iterations_Exceeded | 2 | LUKVLE11@N=9998, LUKVLI1@N=10000 |
| failed | time | 1 | LUKVLE17@N=9997 |

## Solved by one run only

- LUNOPT 0.13.0 (fd8a5d7): 5 (LUKVLE11@N=998, LUKVLE11@N=9998, LUKVLE16@N=9997, LUKVLE4@N=10000, LUKVLI4@N=10000)
- IPOPT 3.13.3: 24 (CAMSHAPE@N=800, CORKSCRW@T=1000, GLIDER@NH=400, LUKVLE17@N=997, LUKVLE18@N=997, LUKVLE18@N=9997, LUKVLE8@N=10000, LUKVLI11@N=998, LUKVLI11@N=9998, LUKVLI12@N=9997, LUKVLI14@N=998, LUKVLI14@N=9998, LUKVLI15@N=997, LUKVLI15@N=9997, LUKVLI17@N=997, LUKVLI17@N=9997, LUKVLI18@N=997, LUKVLI18@N=9997, LUKVLI2@N=10000, LUKVLI5@N=10000, LUKVLI8@N=10000, OPTCDEG3@T=400, PINENE@NH=100,NC=3, PINENE@NH=50,NC=2)

## Different local optima

Both runs solved, objectives more than 1e-06 apart relative to max(1, |f|): the lower first.

| Problem | Objective | Objective | Lower |
|---|---|---|---|
| CATMIX@NH=3000 | LUNOPT 0.13.0 (fd8a5d7): -0.04636411757 | IPOPT 3.13.3: -0.04783245937 | IPOPT 3.13.3 |
| CATMIX@NH=400 | LUNOPT 0.13.0 (fd8a5d7): -0.0464256579 | IPOPT 3.13.3: -0.04791369125 | IPOPT 3.13.3 |
| DTOC1ND@N=50,NX=5,NY=10 | LUNOPT 0.13.0 (fd8a5d7): 12.77580659 | IPOPT 3.13.3: 12.7515616 | IPOPT 3.13.3 |
| DTOC1ND@N=500,NX=5,NY=10 | LUNOPT 0.13.0 (fd8a5d7): 131.6910672 | IPOPT 3.13.3: 131.5001247 | IPOPT 3.13.3 |
| ELEC@NP=200 | LUNOPT 0.13.0 (fd8a5d7): 18438.93332 | IPOPT 3.13.3: 18438.96007 | LUNOPT 0.13.0 (fd8a5d7) |
| LUKVLE12@N=9997 | LUNOPT 0.13.0 (fd8a5d7): 192815.4325 | IPOPT 3.13.3: 192911.7898 | LUNOPT 0.13.0 (fd8a5d7) |
| LUKVLE13@N=998 | LUNOPT 0.13.0 (fd8a5d7): 9025.143543 | IPOPT 3.13.3: 9224.720817 | LUNOPT 0.13.0 (fd8a5d7) |
| LUKVLE13@N=9998 | LUNOPT 0.13.0 (fd8a5d7): 91371.99396 | IPOPT 3.13.3: 91571.57123 | LUNOPT 0.13.0 (fd8a5d7) |
| LUKVLE16@N=997 | LUNOPT 0.13.0 (fd8a5d7): 552.2791076 | IPOPT 3.13.3: 1496.373075 | LUNOPT 0.13.0 (fd8a5d7) |
| LUKVLE4@N=1000 | LUNOPT 0.13.0 (fd8a5d7): 1.631974763e+131 | IPOPT 3.13.3: 3624.497446 | IPOPT 3.13.3 |
| LUKVLI1@N=1000 | LUNOPT 0.13.0 (fd8a5d7): 1.96342942e-21 | IPOPT 3.13.3: 9.906055595e-06 | LUNOPT 0.13.0 (fd8a5d7) |
| LUKVLI4@N=1000 | LUNOPT 0.13.0 (fd8a5d7): 1.631974763e+131 | IPOPT 3.13.3: 3624.497446 | IPOPT 3.13.3 |
| LUKVLI5@N=1000 | LUNOPT 0.13.0 (fd8a5d7): 0.5268069995 | IPOPT 3.13.3: 0.4890032976 | IPOPT 3.13.3 |
| LUKVLI8@N=1000 | LUNOPT 0.13.0 (fd8a5d7): 106016.9745 | IPOPT 3.13.3: 105981.6114 | IPOPT 3.13.3 |
| MINSURFO@NX=100,NY=100 | LUNOPT 0.13.0 (fd8a5d7): 2.488867407 | IPOPT 3.13.3: 2.488871524 | LUNOPT 0.13.0 (fd8a5d7) |
| ROBOTARM@NH=400 | LUNOPT 0.13.0 (fd8a5d7): 9.141026037 | IPOPT 3.13.3: 9.141037988 | LUNOPT 0.13.0 (fd8a5d7) |
| TORSION1@Q=50 | LUNOPT 0.13.0 (fd8a5d7): -0.4272610044 | IPOPT 3.13.3: -0.4272533231 | LUNOPT 0.13.0 (fd8a5d7) |
