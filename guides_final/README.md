# Project documents

Everything here describes the final configuration of 14 to 15 Dec 2026 (`run_spec.py --final`): 673 Cultural Codes turns with 2 or 3 targets, 568 scored clues, SWOW-only models, complete boards. Numbers in any older document are superseded.

## Reading order

| # | File | What it is | Read it if |
|---|---|---|---|
| 1 | `01_final_results_and_methods.pdf` (source: `.md`, figures in `figures/`) | The main table, both figures, what changed in the final configuration, the equations for every model, the predictive check and recovery. 10 pages. | You need any number or equation. Start here. |
| 3 | `03_code_map.pdf` | Which files make the final numbers and in what order to read them, where each equation is in the code (file and line), every function with what it takes and returns, the data files, the data in plain words, and the Kumar & Hawkins baseline explained. 25 pages. | You want to read or run the code, or understand the data and the K&H baseline. |
| 4 | `04_assassin_findings.md` | Why the assassin term adds almost nothing: model-free checks and the turns where an assassin is close to the targets. | You are writing about the board, risk or the assassin. |
| 5 | `error_analysis/` | Per-clue tables behind "which clues the model misses". See the README there. | You want examples of hits and misses. |
| 6 | `06_embedding_test_on_excluded_clues.pdf` | A word-vector speaker tested on the 105 excluded clues and on the scored clues. Analysis only; the final model is unchanged. 7 pages. | You are writing the limitation about excluded clues. |

## Headline numbers (grouped 5-fold cross-validation, 568 held-out clues, nats per clue)

| Model | Held-out log-likelihood |
|---|---|
| B+ (forward + backward + two-step SWOW memory, full board) | -4.280 |
| B+ without the board | -4.287 |
| B, K = infinity (forward memory) | -4.500 |
| A (exact speaker, no memory) | -5.225 |
| Kumar & Hawkins, shared embedding | -5.664 |
| Kumar & Hawkins, published embedding | -5.815 |
| Uniform | -9.327 |

Source: `results/spec_cv5_final/summary.csv`. The official-split version is `results/spec_team_final/summary.csv` (100 held-out clues).

## Where things are in the repository

* Code: the folder above this one. Entry point `run_spec.py`; see `03_code_map.pdf`.
* Results: `results/spec_cv5_final/`, `results/spec_team_final/`, `results/wc_checks_final/`.
* Quick check that the saved numbers are right: `python hand_check.py` (about 1 minute).
