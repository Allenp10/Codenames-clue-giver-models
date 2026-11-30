# Codenames research progress

**November 30, 2026 · Section 3, Simulate model and experiment, complete.** The three probabilistic RSA speakers are implemented, the synthetic datasets are saved, and all model families have been rerun locally. The next question is whether the observed clue choices let us recover which speaker generated them and how many candidates it considered. [Experiment report](reports/README.md)

## Research question and model choices

Given the words a player wants to connect, how much does the clue depend on which associations come to mind first? The Cultural Codes export provides one recorded clue per turn and the intended targets. Across 7,703 turns, players designated 9,519 targets, averaging **1.24 targets per clue**. We condition on those targets and predict the clue word. The RSA listener estimates how a teammate might interpret a candidate, so we can evaluate the speaker directly from recorded choices. [Data](data/clue_generation_task/) · [EDA notebook](%28all.csv%29codenames_eda.ipynb)

| Speaker | Role in the study |
|---|---|
| Local Sampling RSA | Lead hypothesis. The player retrieves a few familiar associations and chooses among them using expected listener interpretation. |
| Exact Global RSA | Tests whether considering the full vocabulary with some choice noise could explain the same behavior. |
| Importance-Sampled RSA | Tests whether discounting frequently retrieved words better explains choices within a small candidate set. |

All three share the same 1,965-word training clue vocabulary and listener utility. Sample-Threshold provides a simple search benchmark. Sample-Softmax tests how much a simpler association score can explain after local retrieval. The deterministic and embedding baselines are documented in the [full comparison](reports/README.md).

## Section 3 · What the simulations show

Each of 44 settings generated 20 datasets of 300 turns, yielding **264,000 synthetic clues**. We varied the candidate budget (M) and sensitivity to clue utility (β). At β = 3 and M = 10, Local Sampling RSA chose a clue tied for the strongest retrieval association **25.92%** of the time. Importance-Sampled RSA did so **7.70%** of the time. Both almost always stayed within the local pool. This gives us a measurable behavioral prediction: among familiar candidate clues, how often do players choose the one most readily retrieved? [Simulation design and results](reports/rsa_simulation/README.md)

## Exploratory results on human clues

The supplied splits contain 6,875 training, 455 validation, and 373 test turns. **Expected match** is the mean probability of producing the recorded word across all 373 test turns. **Covered log loss** measures probability assigned to human clues on the 294 turns where the reference was eligible, using a common 1% scoring lapse. Lower log loss is better.

| Speaker | Expected match | Covered log loss |
|---|---:|---:|
| Sample-Threshold | 18.51% | 5.678 |
| Sample-Softmax | 9.59% | 3.763 |
| Local Sampling RSA | 10.27% | 3.811 |
| Importance-Sampled RSA | 3.13% | 4.488 |
| Exact Global RSA | 0.48% | 5.810 |

At the eight-candidate budget, Sample-Threshold led on expected match. Local Sampling RSA led the three RSA speakers on both metrics. Sample-Softmax had a slightly lower log loss than Local Sampling RSA. Its temperature was selected on validation data, whereas the three probabilistic RSA speakers used β = 1. The test turns have also been examined repeatedly. These results motivate carrying both local models forward. [RSA scores](reports/rsa_probabilities/summary.csv) · [Sampling benchmarks](reports/limited_sampling/README.md)

The code audit corrected bounded RSA probability estimates, normalization at extreme β, and fixed-budget check counts on small boards. All 16 tests passed. The rerun verified per-turn results and all 264,000 synthetic choices. [Audit and verification](reports/README.md#code-audit-and-verification)

## Next process · Recovery

1. **Sections 4–5, parameter recovery.** Group the saved choices by generating speaker, β, budget, and replicate to reconstruct each 300-turn dataset. Estimate β and M from its clues, then compare estimates with the known settings. At M = 1, the single retrieved clue must be chosen, so β cannot be recovered. [Synthetic choices](reports/rsa_simulation/choices.csv.gz) · [Run settings](reports/rsa_simulation/run.json)
2. **Section 6, model recovery.** Fit all three speakers to each synthetic dataset with its generating label withheld. Tabulate which speakers get confused. The two bounded speakers predict identical distributions at M = 1.
3. **Section 7, fit real data.** Use recovery to decide which distinctions the boards support before estimating human parameters. Compare models on a common set of eligible clues with consistent scoring and parameter selection.
