# Codenames clue-giver research progress

**November 30, 2026 · Section 3, Simulate model and experiment, complete.** The three probabilistic Rational Speech Act (RSA) speakers are implemented and their synthetic choices are saved. The next task is to check whether we can recover the known search budget, sensitivity to clue utility, and speaker identity from those choices.

## Research question and data

**Given the words a player intends to connect, does limited retrieval help explain which clue they give?** A player might first think of a few familiar associations, then choose the one that best steers a teammate toward the targets. The competing explanation is that a speaker considers the whole eligible vocabulary and sometimes chooses a lower-utility clue. The recorded human clue gives us an observable outcome. The number of candidates a person considered is latent.

The Cultural Codes clue-generation export supplies intended targets, avoid words, neutral words, and one recorded clue per turn. Across 7,703 turns, players designated 9,519 targets, or **1.24 intended targets per clue**. We condition on those targets. Our outcome is the clue word, and the RSA listener supplies an internal estimate of how a teammate might interpret it. This design needs no separate guessing agent. [Exploratory notebook](notebooks/codenames_eda.ipynb) · [Clue-generation data](data/clue_generation_task/)

## Models to carry forward

| Model | Role in the study | What distinguishes it |
|---|---|---|
| Local Sampling RSA | Lead hypothesis about human clue choice | Draws a small set of target-related clues, then favors those with higher pragmatic utility. Frequently retrieved words have more chances to be chosen. |
| Exact Global RSA | Full-search comparison | Assigns a choice probability to every eligible clue. The speaker’s sensitivity to utility controls how consistently it chooses high-utility words. |
| Importance-Sampled RSA | Alternative account of limited search | Draws from the same local proposal, then discounts clues in proportion to how frequently retrieval proposes them. With enough draws it approaches Exact Global RSA. |
| Sample-Threshold | Practical benchmark | Uses the original association score and stops when the remaining candidates in the sample can improve the score by at most the chosen tolerance. |
| Sample-Softmax | Simpler probabilistic benchmark | Chooses among locally retrieved clues using the original board score. It lets us ask what the RSA listener adds to a model that already has limited retrieval. |

The three RSA speakers share a vocabulary of 1,965 alphabetic training clues, a listener scale of 16, and the same utility for reaching targets and avoiding distractors. Earlier comparisons also cover the original threshold model, fixed search budgets, Sample-Max, full-vocabulary softmax, the deterministic RSA utility maximizer, GloVe, and fastText retrieval. The four comparison scripts now live in `experiments/`. [RSA speakers](cluegiver/rsa_speakers.py) · [Experiment guide](README.md#search-comparison-and-blind-review)

## What the human-clue comparisons established

Earlier experiments used 6,875 training turns, 455 validation turns, and 373 test turns. The test turns have been examined repeatedly, so these results are exploratory.

- **Limited sampling.** At a budget of eight, Sample-Threshold had the highest expected exact match in the earlier sampling comparison, **18.51%** across all 373 turns. Sample-Softmax had the lowest mean negative log-likelihood, **3.76**, on the 294 turns with an eligible reference clue. These metrics reward different predictions. Exact match measures how often one draw reproduces the recorded word. Log loss measures the probability assigned to that word. The earlier log-loss calculation used a 1% uniform lapse, which matters when comparing it with future RSA scores. [Sampling results and scoring conventions](reports/limited_sampling/README.md)
- **Deterministic speakers.** The original exact search matched **67/373** recorded clues and the earlier deterministic RSA speaker matched **65/373**. Their choices differed on 56 turns, including 46 multi-target turns. Blind review forms are available for examining disagreements. [RSA comparison](reports/rsa/summary.csv) · [Review instructions](README.md#rational-speech-act-clue-giver)
- **Published baselines.** Threshold at tolerance 0.50 matched **66/373**, the published GloVe scoring rule matched **9/373**, and the fastText full-prompt retrieval reconstruction matched **0/373**. Only 14 fastText nearest training prompts shared any target with the query. These counts measure reproduction of the recorded word. [Embedding comparison and replication details](reports/embedding_comparison/README.md)

## Section 3 results from synthetic clues

The three RSA speakers generated **264,000 choices** on the same 300 distinct training boards. We varied sensitivity to utility (β = 1, 3, 6, 10) and the bounded speakers’ candidate budget (M = 1, 3, 10, 30, 100). The 44 settings each produced 20 replicate datasets with one clue per board. The uniform retrieval floor was 0.0001. [Run configuration](reports/rsa_simulation/run.json) · [Board manifest](reports/rsa_simulation/boards.csv)

At β = 3, with 10 candidate draws for each bounded speaker, the clearest differences concerned which associations were selected. A clue belongs to the **local pool** if it appeared in training for at least one intended target and is eligible on this board.

| Speaker | Chose outside the local pool | Chose a clue tied for highest retrieval probability |
|---|---:|---:|
| Exact Global RSA | 13.02% | 5.75% |
| Local Sampling RSA | 0.00% | 25.92% |
| Importance-Sampled RSA | 0.07% | 7.70% |

Both bounded speakers stayed close to their target associations, yet Local Sampling RSA chose the strongest learned association over three times as often as Importance-Sampled RSA. That yields a specific prediction to examine in human choices. The generating model is known only for the synthetic data, and recovery is still pending. [Simulation report](reports/rsa_simulation/README.md) · [All 44 settings](reports/rsa_simulation/summary.csv)

## Where to resume in the research flow

1. **Sections 4–5 · Parameter recovery.** Load the saved synthetic choices and group by speaker, β, budget, and replicate to reconstruct each 300-turn dataset. Fit β and, for bounded speakers, M from the board and chosen clue. Compare estimates with the generating values after fitting. At M = 1, the single retrieved clue is always selected, so β is unidentifiable. [Synthetic choices](reports/rsa_simulation/choices.csv.gz)
2. **Section 6 · Model recovery.** Fit all three speakers to each synthetic dataset and tabulate which model wins for each known generator. Pay particular attention to confusion between limited search and noisy global choice. At M = 1, the two bounded speakers have identical choice distributions.
3. **Section 7 · Fit real data, after the recovery decision.** Use recovery to decide which distinctions these boards support. The planned primary comparison is the probability assigned to recorded human clues, with a common vocabulary-coverage and scoring convention. Report exact match as a secondary measure and label conclusions from the previously examined test turns as exploratory.

To check the current implementation or reproduce Section 3, run these commands from the repository root. The simulation seed and parameters are recorded with the outputs.

```sh
python3 -m unittest discover -s tests
python3 -m cluegiver.simulate_rsa
```
