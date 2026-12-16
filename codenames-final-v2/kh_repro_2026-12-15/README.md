# Check of our Kumar & Hawkins port against their code and published numbers

Analysis only. Nothing in the final model, final results or final pipeline was changed.
`baselines_kh.py` is imported as it is.

## Result in one paragraph

Our port (`baselines_kh.py`) computes the same speaker as Kumar & Hawkins's public code.
Fed the same random walks, the two give the same clue probabilities to 3e-13 in log
probability (7.43 million values: their whole 247-point grid x 14 budgets x 2,148 clues).
Run in their Experiment 1 setup, with our own walker, the port reproduces their published
Table 2: the walk-free rows exactly (to the cent), the walk-based rows within 0.4%, which is
the size of the run-to-run spread of their own walker. The K&H row of our final Connector
table (-5.72 per clue) is this same model, and every step from their setting to ours is
accounted for below.

## Sources

| What | Where |
|---|---|
| 2025 model code and data | github.com/hawkrobe/lexical-search-and-pragmatics, commit 8d82479 (5 Feb 2025) |
| 2025 published numbers | Kumar & Hawkins (2025), JEP:General, Table 2. Read from the PsyArXiv preprint, version 2 (psyarxiv.org/preprint/3a9kq) |
| 2021 model code and data | github.com/hawkrobe/connector_cogsci |
| 2021 published numbers | Kumar, Garg & Hawkins (2021), CogSci, Table 3 |

Not reachable from the machine this ran on: their stored model outputs on OSF
(`speaker_df.csv`, `cdfs_long.csv`, the walks; osf.io/xq2s3) and the 2021 embedding zip on
Google Drive. The 2025 outputs were therefore regenerated with their code. The Table 2
numbers were transcribed from the preprint (version 2); the three walk-free rows match the
rerun to the cent.

## 1. Their code, their setup

Environment as in their `environment.yml` (Python 3.10, numpy 1.22, pandas 1.4.2, networkx
2.8.4, scipy 1.8.1, graph-walker 1.0.6).

* `run_their_search.py` runs their `search.py` unmodified: 1,000 walks of length 10,000 with
  restart 0.2 from each of the 120 target words, on their SWOW graph (12,217 nodes, 1,066,427
  edges).
* `build_cdfs.py` builds `cdfs_long.csv`. The script that made this file is not in their
  repository. The definition used is the one in their `blended.py` and `experiment4.Rmd`:
  step 1 is the start word, and cdf(clue, pair, B) is the share of the pair's 2,000 walks
  that first reach the clue at a step <= B, for B = 1, 2, 4, ..., 8192.
* `run_their_pragmatics.py` runs their `pragmatics.py` (class `Selector`, unmodified) over
  their grid (13 alphas x 19 weights x 14 budgets). Their `__main__` has an undefined name
  (`exp_path`), so the driver calls `get_speaker_df()` directly.
* Levels are recomputed from mean speaker response time (tertiles), as in their
  `experiment1.Rmd`. They are not the `Level` column in `cleaned.csv`: 19 of 60 pairs differ.

Data: 60 pairs, 20 boards, 2,250 corrected first clues, 2,148 of them in the 12,218-word
vocabulary (102 dropped, as in their code).

### The published table is normalised over the whole vocabulary, not over the clue set

Their public `pragmatic_speaker` ends with `softmax(alpha * utility[clueset])`, where
`clueset` is the list of clue tokens people gave for that pair. That function does not
produce Table 2. A softmax over the clue tokens is maximised by giving every token the same
utility, so the best "fit" is the flat one (alpha 1, weight 1, budget 1; -3.59 per clue) and
every real parameter setting scores worse. Normalising the same utilities over all 12,218
vocabulary words gives Table 2:

| Level | Model | Budget | alpha | beta | Published | Their walker, run 1 | Their walker, run 2 | Our walker, their graph | Our walker, our SWOW file |
|---|---|---|---|---|---|---|---|---|---|
| Easy (680 clues) | search + pragmatics | 512 | 12 | .64 | -2747.26 | -2739.91 | -2754.25 | -2744.84 | -2747.49 |
| Easy | no pragmatics | 512 | 10 | 1 | -3002.81 | -2992.89 | -3015.72 | -3005.39 | -3008.83 |
| Easy | no search | n/a | 8 | 0 | -4157.33 | -4157.33 | -4157.33 | -4157.33 | -4157.33 |
| Medium (723) | search + pragmatics | 1024 | 10 | .64 | -4742.51 | -4739.31 | -4740.61 | -4742.25 | -4742.23 |
| Medium | no pragmatics | 512 | 8 | 1 | -4852.05 | -4850.48 | -4852.82 | -4849.40 | -4850.08 |
| Medium | no search | n/a | 6 | 0 | -6073.74 | -6073.74 | -6073.74 | -6073.74 | -6073.74 |
| Hard (745) | search + pragmatics | 256 | 16 | .64 | -5189.06 | -5179.56 | -5179.14 | -5181.91 | -5182.35 |
| Hard | no pragmatics | 256 | 10 | 1 | -5268.15 | -5260.75 | -5258.99 | -5264.90 | -5265.64 |
| Hard | no search | n/a | 8 | 0 | -6822.93 | -6822.93 | -6822.93 | -6822.93 | -6822.93 |
| All | search + pragmatics | | | | -12678.83 | -12658.78 | -12674.00 | -12669.00 | -12672.07 |

All columns are evaluated at the published parameters (`results/table2_at_published_params.csv`).

* The no-search rows have no random part and match to the cent. This fixes the response
  space (12,218 words), the clue set (2,148), the levels, the embedding, the listener
  (alpha 50) and the softmax.
* Refitting the grid on rerun 1 finds the published alpha and budget in every row; the
  weight comes out .70 instead of .64 for Easy and Medium, the neighbouring grid value, with
  8 to 10 log-likelihood points between them (`results/table2_reproduction.csv`).
* The Hard rows of all four reruns sit 7 to 10 points (0.15%) above the published value,
  a little more than the reruns differ from each other. Cause not identified; their stored
  walks would settle it.
* Their `example_params.csv` lists the best parameters per pair from their own run. With
  the full-vocabulary softmax the rerun gives the identical triple for 8 of 18 pairs and a
  neighbouring grid point for the rest (at most 3.6 points apart). With the clue-token
  softmax none match (`results/example_params_check.csv`).
* Published total for the full model: -12,678.83 over 2,148 clues = -5.90 per clue
  (parameters fitted per level, in sample; uniform would be -9.41).

## 2. Our port in the identical setup

`ours_identical.py` imports `baselines_kh.py` unmodified and gives it their boards, clues,
vocabulary, embedding and grid.

* Same walks: largest difference in log probability 2.9e-13 over all 7,427,784 values. The
  listener, the blend, the softmax and the grid are therefore identical.
* Our own walker (`SwowWalker`) against their graph-walker: the cdf values of the scored
  clues correlate .9998; per-clue log probabilities correlate .9996 (mean absolute
  difference .056, the same as between two runs of their walker, .059); the total at the
  published parameters is -12,669 against -12,659 and -12,674 for their two runs.
* Our SWOW-EN18 file against their `swow_strengths.csv`: 1,066,426 against 1,066,427 edges
  in the walk graph, total -12,672 against -12,669. No measurable effect.

## 3. Differences in formulation, and what each is worth

| Item | Theirs | Ours | Effect |
|---|---|---|---|
| Walk score | share of 2,000 walks first reaching the clue within B steps, restart .2, step 1 = target | same definition, own implementation | none beyond walk noise (about .005 per clue) |
| Walk length | 10,000 | 8,192 | none, the largest budget is 8,192 |
| Blend | U = (1 - w) L0 + w cdf, softmax with alpha | same | none (identical to 1e-12) |
| Listener | softmax over the 190 board pairs of 50 x product of (cos + 1) / 2 | same, alpha 50 | none |
| Parameter grid | 13 alphas, 19 weights, 14 budgets | same grid | none |
| Fitting | best grid point per difficulty level, in sample | one pooled grid fit on training folds, scored held out | pooled instead of per level: -5.936 against -5.885 per clue in their setup (.05). Held out against in sample: about .005, together with walk noise (same grid point in every fold) |
| Response space | all 12,218 vocabulary words, board words and targets included | our lexicon's candidate words minus the board (about 11,278) | board words removed: +.107 per clue. Smaller lexicon: +.086 |
| Clues scored | spell-corrected first clues in their vocabulary (2,148) | raw first clues, lower-cased, in our lexicon (2,022) | +.018 |
| Levels | tertiles of mean speaker response time | `Level` column of the data file | 19 of 60 pairs change level, so our by-level numbers are not comparable with their Table 2 rows |
| Missing words | every board and target word has an embedding; `bandanna` has no graph node | Connector: Baptist, bandanna, bluejay removed from boards (9 board slots) | negligible: per-pair log-likelihoods of step 4 below and of our final table correlate .9994 |
| `march` (Cultural Codes only) | their embedding has the row `March` | `data/kh_swow_embeddings.npz` has no `march` row, so the K&H listener sees similarity .5 to it on 143 of 673 turns | filling the row moves K&H on Cultural Codes from -5.815 to -5.801 per clue (+.014; +.064 on the 122 scored turns with `march` on the board). Same fitted parameters. The gap to B+ stays about 1.5 |

Step by step from their setting to the K&H row of our final Connector table (their walks,
pooled in-sample grid fit, `results/bridge_to_final_table.csv`):

| Step | Clues | Response space | Per clue | Fitted |
|---|---|---|---|---|
| 1. Their setting: all 12,218 words, corrected clues | 2,148 | 12,218 | -5.936 | alpha 12, w .70, B 512 |
| 2. Board words removed | 2,142 | 12,198 | -5.829 | same |
| 3. Response space cut to our lexicon's candidates | 2,093 | 11,278 | -5.743 | same |
| 4. Raw first clues instead of corrected clues | 2,028 | 11,278 | -5.725 | same |
| 5. Our final Connector table, K&H row (held out, 5 folds, our walks) | 2,022 | 11,278 | -5.720 | alpha 12, w .70, B 512 in all folds |

The gap between their published -5.90 and our -5.72 is therefore the response space and
the clue list, not the model.

## 4. Implications for comparing with the published numbers

* Their public `pragmatic_speaker` normalises over the clues people gave, but the published
  numbers are full-vocabulary log-likelihoods, the same kind as ours.
* The `ll_clueset` column of the Connector results (K&H -3.79, B+ -3.49) was added as
  "Kumar & Hawkins's response space". It is a renormalisation over the observed clues, not
  the scale of their published table.
* For a published reference, cite the 2025 Table 2 (-12,678.83 over 2,148 clues, -5.90 per
  clue, full vocabulary, fitted per level). The 2021 figure (-12,895.74) belongs to a
  different model, see below.

## 5. The 2021 CogSci number

The 2021 speaker is not the model we ported. It has no random walks: utility is
(1 - w) log L0 - w x cost with a word-frequency cost, a listener softmax with alpha 1, and a
softmax over all 12,218 words. `cogsci_repro.py` runs their notebook functions with their
published parameters (beta 25.15, cost .0386), using the SWOW embedding shipped with the
2025 repository because the 2021 embedding file is on Google Drive.

| | Published | Rerun |
|---|---|---|
| SWOW pragmatic speaker, log-likelihood | -12,895.74 | -13,452.84 (2,074 clue tokens in vocabulary, -6.49 per clue) |
| Top-5 accuracy | .21 | .216 |
| Best point of a coarse grid around the published values | | the published values |

Same model and same optimum, but the log-likelihood is 4% lower than published. The reason
was not found; the candidates are the 2021 embedding file or an older version of the clue
file.

## Files

| File | What it does |
|---|---|
| `run_their_search.py`, `build_cdfs.py`, `run_their_pragmatics.py` | their code in their setup |
| `ours_identical.py` | our port in the same setup (their walks, our walker on their graph, our walker on our SWOW file) |
| `compare.py` | Table 2 reproduction, port against their code, walker comparison, response-space table |
| `levels_table.py` | the table in section 1 |
| `bridge.py` | the step table in section 3 |
| `kh_cc_march.py` | the `march` side check on Cultural Codes |
| `cogsci_repro.py`, `cogsci_opt.py` | the 2021 check |
| `results/` | all tables as csv, `compare_output.txt` and `cc_march_output.txt` with the printed output |

The scripts take the paths of the two cloned repositories and a working folder as
arguments (see each docstring). The large intermediate files (walks 4.8 GB, their grid
output 500 MB) were not kept; a full rerun takes about 25 minutes on 4 cores.
