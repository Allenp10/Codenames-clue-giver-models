# Limited retrieval on Cultural Codes

All models used 6,875 training turns. We fitted the sampled and full-vocabulary softmax temperatures on 455 validation turns, then compared all models on the same 373 previously examined test turns. Budget 8 is the shared default. The tolerance for both approximate threshold models is 0.50. No human search or response-time data enter the comparison.

| Test model | Mean candidates considered | Mean full checks | Expected reference match | Reference NLL (covered turns) |
|---|---:|---:|---:|---:|
| Full threshold, tolerance 0.50 | 1,954.08 | 1.00 | 17.69% | 9.45 |
| Sample-Max | 8 | 8 | 18.28% | 5.83 |
| Sample-Threshold | 8 | 1.00 | 18.51% | 5.68 |
| Sample-Softmax | 8 | 8 | 9.59% | 3.76 |
| Full-vocabulary softmax | 1,954.08 | 1,954.08 | 13.40% | 4.70 |

The target lists contained an average of 51.38 distinct eligible clues per test turn. Drawing eight requires visiting that local pool to assign sampling weights. At most eight candidates then receive target bounds and at most eight receive full scores. All three sampled models saw the recorded clue in 37.27% of eight-clue samples. The resource counts describe algorithmic work. They do not measure time or words considered by human players.

Increasing the Sample-Threshold budget from 2 to 4, 8, and 16 yielded expected match rates of 12.68%, 16.46%, 18.51%, and 18.62%. Most of the observed gain occurred by eight candidates. These data describe an effort–prediction trade-off. A claim that eight is a human optimum would additionally require a cost of effort and behavioral evidence.

### How to read the metrics

- **Expected reference match** averages over all turns, counting unretrievable human clues as zero. For stochastic models it estimates the probability of producing the one recorded clue on a single run, rather than the success rate of choosing the best of 256 attempts.
- **Reference retrieved** is the estimated probability the sampled set contains the human clue, averaged over turns. For full-vocabulary baselines it is the fraction of turns with a project-eligible reference.
- **Covered NLL** is the mean negative log probability assigned to the human choice (natural logs, lower is better). It includes the same 294 test turns for every model where the reference was in the full eligible vocabulary. For scoring and fitting only, we mix each estimated distribution with a 1% uniform lapse over eligible clues. This keeps loss finite for deterministic models, structurally unreachable choices, and choices missed by all Monte Carlo samples. The CLI and match-rate metric use the original distributions. Log loss depends on this convention and on the simulation count.
- **Mean score loss** measures the model's expected shortfall against the best original full-vocabulary utility for the same board. It measures the objective used by the code; human preference is a separate outcome. A tolerance of 0.50 bounds only the loss relative to the best sampled clue for Sample-Threshold.
- **Fitting** used a fixed grid of inverse temperatures (0, 2, 4, 8, 16, 32, 64). At budget 8 the local model selected 4; the full model selected 16. The local model uses this same setting at other budgets. The simulation seed is 73193. Each turn gets its own reproducible stream. The sampled softmax assigns some probability to many plausible alternatives, which can improve log loss while lowering its single-draw exact-match rate.

[Summary by split, budget, and target count](summary.csv) · [Per-turn predictions and costs averaged over retrieval draws](turns.csv) · [Validation temperature sweep](validation_fit.csv)
