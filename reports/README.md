# Clue-giver experiment report · November 30, 2026

**Research status.** Section 3 has been reproduced. This round also scores the three probabilistic RSA speakers on recorded clues at their existing defaults. Parameter and model recovery (Sections 4–6) are pending. All human-choice results below are exploratory because the supplied test split has been examined in earlier project runs.

## Human clue prediction

All models received the intended targets and the same visible distractors. The association model learned from 6,875 training turns. The report files contain all 455 validation and 373 test turns. The table shows the test split. No validation or test board matched a training board exactly after sorting words within each of the three roles.

**Expected match** is the mean probability of producing the one recorded clue, across all 373 turns. For deterministic models it equals the observed exact-match rate. **Covered NLL** is average negative log probability on the 294 turns with an eligible human reference, with the same 1% uniform scoring lapse across these rows. Lower values indicate better predictions on that subset.

| Speaker | Search setting | Expected match | Covered NLL |
|---|---|---:|---:|
| Exact Global RSA | All eligible, β = 1 | 0.48% | 5.810 |
| Local Sampling RSA | 8 draws, β = 1 | 10.27% | 3.811 |
| Importance-Sampled RSA | 8 draws, β = 1 | 3.13% | 4.488 |
| Original threshold | Tolerance 0 | 17.96% | 9.409 |
| Original threshold | Tolerance 0.5 | 17.69% | 9.450 |
| Full-vocabulary softmax | All eligible, β = 16 | 13.40% | 4.697 |
| Sample-Max | 8 distinct | 18.28% | 5.826 |
| Sample-Softmax | 8 distinct, β = 4 | 9.59% | 3.763 |
| Sample-Threshold | 8 distinct, tolerance 0.5 | 18.51% | 5.678 |

Sample-Threshold had the highest expected match among the settings in this table. Sample-Softmax assigned the recorded words the best covered log loss. Local Sampling RSA was strongest of the three fixed-default RSA speakers on both measures. The non-RSA softmax temperatures were selected on validation data. The three probabilistic RSA speakers all used the same starting temperature. The small log-loss difference between Sample-Softmax and Local Sampling RSA needs uncertainty estimates and comparable parameter selection before drawing a behavioral conclusion.

The global RSA probabilities are exact. For each bounded RSA reference we estimated its probability with 4,096 conditional Monte Carlo replicates, seed 20261130, at M = 8, listener scale 16, β = 1 and uniform retrieval floor 0.0001. The limited-sampling study used 256 paired retrieval trials and also reports budgets 2, 4, and 16. [RSA per-turn probabilities](rsa_probabilities/predictions.csv) · [RSA split summaries](rsa_probabilities/summary.csv) · [Limited-sampling report and full budget sweep](limited_sampling/README.md)

## Deterministic and embedding comparisons

| Speaker | Recorded clues reproduced (of 373) | Mean cosine to the recorded clue |
|---|---:|---:|
| GloVe published | 9 | 0.250 |
| GloVe training vocabulary | 17 | 0.279 |
| fastText 1-NN | 0 | 0.117 |
| fastText 1-NN eligible | 0 | 0.118 |
| Threshold 0.50 | 66 | 0.375 |
| Threshold exact | 67 | 0.370 |
| RSA exact | 65 | 0.366 |

Cosine uses the pretrained fastText word vectors. The published GloVe configuration uses its own candidate and legality rules. The full-prompt fastText baseline gives the clue from the nearest training prompt. These measures describe clue imitation. Evaluating a teammate’s guessing success would require observations of guesses made from the new clues. [Embedding run and replication notes](embedding_comparison/README.md)

The threshold validation sweep selected tolerance 0.5. Deterministic RSA selected listener scale 16. The search comparison measures adaptive stopping against fixed budgets, including exhaustive search, and compares policies at matched mean work. The review forms contain 54 exact-versus-approximate threshold disagreements and 56 original-versus-RSA disagreements. Generating these forms supplies no reviewer votes. [Threshold sweep](cluegiver/summary.csv) · [Search-budget comparison](search_comparison/budget_summary.csv) · [Deterministic RSA](rsa/summary.csv)

## Synthetic choices

The three probabilistic speakers generated 264,000 clues across 300 distinct training boards, 44 conditions, and 20 replicates. At β = 3 and M = 10, Local Sampling RSA chose a clue tied for highest retrieval probability on 25.92% of turns. Importance-Sampled RSA did so on 7.70%. The corresponding global rate at β = 3 was 5.75%. These are predictions for the recovery study. [Simulation design, data, and plot](rsa_simulation/README.md)

## Code audit and verification

- The previous finite-budget RSA estimator could return 1.5 for a single word on a two-clue board with one Monte Carlo replicate. The corrected estimator multiplies the probability of retrieving the clue at least once by its expected share of the selection weight conditional on retrieval. Every replicate is bounded by the retrieval probability. Regression checks cover sparse replicates, repeated candidates, and agreement with exact enumeration.
- Global RSA previously returned total probability 2 on a two-clue utility tie at β = 10²⁰. Centering utilities before scaling preserves the tie. Generation and likelihood evaluation use consistent weight offsets.
- Fixed-budget comparisons previously counted the requested checks even when fewer eligible clues existed. The comparison now counts actual work and brackets adaptive effort using observed mean fixed-policy costs, including exhaustive search. These edge cases left the original test-board match rates unchanged.
- All 16 automated tests passed. We recomputed the human-choice match summaries from the per-turn files and checked eligibility where the model enforces it. We checked all 264,000 synthetic choices for eligibility and unique turn identifiers, reproduced all 44 outside-pool rates, and verified the run’s recorded source hashes. The seven raw-data figures were also regenerated from the retained EDA notebook.

Reproduce the fixed-default comparison with `python -m experiments.compare_rsa_probabilities`. The project README gives the other commands and required pretrained weights. [Local run instructions](../README.md)
