# Final model set on the Connector data

Connector is Kumar & Hawkins's own dataset: 60 word pairs on 20-word boards, 2,250 clues,
two targets, no assassin. This folder reruns the final Cultural Codes model set on it.
It is a robustness check. It does not change the final Cultural Codes table.

    python connector_final/run_connector_final.py --rule strict   # 51 pairs, same board rule as Cultural Codes
    python connector_final/run_connector_final.py --rule all      # all 60 pairs

About 25 minutes each on 4 cores (the first run also makes the K&H random walks for the
Connector targets, cached in `connector_final/kh_cache/`). Results are written to
`results/connector_final_strict/` and `results/connector_final_all/`:
`summary.csv`, `contrasts.csv`, `by_level.csv`, `item_ll.csv`, `params.csv`, `mcmc_choices.csv`, `data_log.csv`.

## What is the same as the final Cultural Codes run

Same model code (`models.py`, `explore_memory.py`, `baselines_kh.py`, `mcmc_speaker.py`),
case-folded SWOW lexicon, all-SWOW memory, lambda fixed at 5.6, every fit restarted once,
K&H fitted on its published grid with its own embedding and with the shared one,
held-out log-likelihood per human clue over the legal vocabulary of the board (about 11,250 words),
5 folds with no board in both train and test, 95% intervals from a bootstrap over boards.

## Differences from the Cultural Codes run

1. One item is a word pair with all the clues people gave for it (about 37), so likelihoods are weighted by clue counts.
2. There is no assassin, so kappa is fixed at 0 and not fitted.
3. Folds and bootstrap groups are the 20 boards (3 pairs each).
4. B+ is fitted with `models.fit` on `RichSpeaker.logp`. The Cultural Codes run used the batched `fit_fast`, which is the same maths for one clue per item.
5. Three board words are not SWOW cues (Baptist, bandanna, bluejay; none is a target).
   `--rule strict` drops their 3 boards, as the Cultural Codes rule does. `--rule all` keeps all 60 pairs and deletes those words from the modelled board.
6. MCMC settings (beta factor, rho) are picked on all training pairs of the fold. MCMC is run on both the B-inf memory (as in the final table) and the B+ memory (rows `C+`, `walk+`).

Extra rows: `(CC params)` is the model with its Cultural Codes parameters and no refitting on Connector.
`crowd` is a reference, not a model: the leave-one-out share of the other givers of the same pair, with a uniform floor.

## Results (held-out log-likelihood per clue; higher is better)

| Model | 51 pairs, 1,770 clues | 60 pairs, 2,022 clues | Cultural Codes final (568 clues) |
|---|---|---|---|
| B+ (richer memory) | **-4.721** [-5.005, -4.446] | **-4.743** [-5.003, -4.496] | -4.280 |
| MCMC on B+, K=16 / K=64 | -4.722 / -4.712 | -4.733 / -4.738 | -4.291 / -4.288 (separate run, `results/mcmc_on_bplus_2026-12-15/`) |
| crowd reference | -4.722 | -4.778 | n/a |
| B+ no-board control | -4.753 | -4.763 | -4.287 |
| B+ with Cultural Codes parameters, no refit | -4.780 | -4.806 | n/a |
| MCMC on B-inf, K=16 / K=64 | -4.940 / -4.922 | -4.953 / -4.935 | -4.509 / -4.511 |
| B-16 | -4.958 | -4.972 | -4.511 |
| B-inf | -4.971 | -4.983 | -4.500 |
| no-board | -5.036 | -5.039 | -4.537 |
| B-1 | -5.236 | -5.256 | -4.815 |
| A (exact, no memory) | -5.493 | -5.531 | -5.225 |
| K&H, shared embedding | -5.608 | -5.631 | -5.664 |
| K&H, as published | -5.696 | -5.720 | -5.815 |
| uniform | -9.328 | -9.328 | -9.327 |

Contrasts on the 51 pairs [60 pairs in brackets], nats per clue, 95% interval over boards:

| Contrast | Difference |
|---|---|
| B+ minus B-inf | +0.250 [0.186, 0.315]  (60 pairs: +0.240 [0.178, 0.301]; Cultural Codes: +0.219) |
| B+ minus its no-board control | +0.032 [-0.009, 0.069]  (60 pairs: +0.020 [-0.018, 0.057]; Cultural Codes: +0.007) |
| B-inf minus no-board | +0.065 [0.012, 0.112]  (60 pairs: +0.056 [0.006, 0.102]) |
| B+ minus A | +0.772 [0.620, 0.914] |
| B+ minus K&H as published | +0.975 [0.816, 1.130] |
| B+ minus K&H shared embedding | +0.887 [0.744, 1.033] |
| B+ minus crowd reference | +0.001 [-0.253, 0.259]  (60 pairs: +0.035 [-0.203, 0.281]) |
| B+ refit minus B+ with Cultural Codes parameters | +0.059 [0.031, 0.087] |
| MCMC K=64 on B+ minus B+ | +0.010 [-0.013, 0.034] |
| MCMC K=64 on B-inf minus B-inf | +0.049 [0.016, 0.098] |

Top-5 accuracy (51 pairs): B+ .41, B-inf .39, K&H shared .34, K&H published .33, B-1 .30, A .27.

By difficulty (51 pairs): B+ Easy -3.73, Medium -5.21, Hard -5.29. Crowd: -3.45, -5.48, -5.32.
B+ is behind the crowd on easy pairs and level with or ahead of it on medium and hard pairs.

Fitted B+ on Connector: memory weights forward .62-.63, backward .04, two-step .33-.34
(Cultural Codes: .72, .15, .13); eps about .005, so alpha and omega are not identified, as on Cultural Codes.

## How this compares with other numbers

* Earlier Connector runs in this project: B-inf -4.96 (now -4.97 / -4.98), 2-step memory -4.74 (B+ now -4.72 / -4.74),
  crowd about -4.80 (now -4.72 on 51 pairs, -4.78 on 60). The old and new runs agree.
* Kumar, Garg & Hawkins (2021, CogSci, Table 3) report for their best SWOW speaker on Connector a total
  log-likelihood of -12,895.74 over a 12,218-word vocabulary and top-5 accuracy .21 (target-only SWOW model: -13,204.00, .16).
  They do not state the number of clues scored. Over all 2,250 clues that is -5.73 per clue; over the 2,022
  clues in our vocabulary it would be -6.38. Our vocabulary is slightly smaller (uniform -9.33 against -9.41 for theirs),
  so the comparison is approximate. Their number is in the range of our A and K&H rows and about one nat per clue below B+.
* Kumar & Hawkins's public `pragmatic_speaker` normalises over the clues people gave for the pair, but their published
  Table 2 is normalised over the full vocabulary, the same kind of number as ours (-5.90 per clue; see
  `kh_repro_2026-12-15/`). `summary.csv` has a column `ll_clueset` with each model's predictions renormalised over the
  observed clues (B+ -3.49, K&H as published -3.79 on 51 pairs). It is not on the scale of their table, and the models
  were not refitted under that normalisation.

## Caveats

* Only 17 or 20 boards, so intervals over boards are wide for absolute levels and tighter for paired differences.
* B+ was chosen among memory variants on Cultural Codes, not on Connector, so Connector is a real out-of-sample check
  of that choice. The row with Cultural Codes parameters involves no fitting on Connector at all.
* lambda 5.6 was originally fitted on Connector (Model A), so it is not out-of-sample here.
* B-16's likelihood is a Monte Carlo estimate; its restart moved the training NLL by up to 13 nats (0.01 per clue).
* 201 (51 pairs) or 228 (60 pairs) clues are not in the lexicon and are not scored, as on Cultural Codes.
