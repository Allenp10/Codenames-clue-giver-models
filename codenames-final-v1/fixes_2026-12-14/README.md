# Codenames-specific utility / guesser tests (14 Dec 2026)

Question: is there a simple, theoretically motivated change to the guesser, the utility or the
assassin term that improves held-out fit? Memory-side changes (target combination, backward and
two-step associations, utility / n) are tested separately in `explore_memory.py`.

Data and folds are the final spec of `run_spec.py` (787 turns, 672 scorable clues, case-folded
SWOW, all-SWOW memory, grouped 5-fold CV). Intervals resample boards (leakage groups).
No shared code is edited; these scripts import it (`CM_DIR` = path to `codenames_models`).

| file | what |
|---|---|
| `common.py` | loading, recovery of the giver's other green words, all utility features |
| `build.py` | builds features for every turn, checks the base B-inf held-out LL is reproduced exactly |
| `stage1.py`, `s1_run.py` | screen: memory fixed at each fold's base fit, utility weights refitted (convex) |
| `diag.py` | model-free assassin / green-word checks |
| `stage2.py` | full joint refit (same optimiser + restart as the base) of the survivor |
| `stage1_summary.csv`, `stage1_item_ll.csv` | all 45 screened variants |
| `stage2/` | full-refit per-fold results, parameters and item-level LL |

Every model is `log P(c) = log q(c|T) + sum_j w_j f_j(c) - log Z`.

## The one change that survives: the complete board
`cultural_codes_clues.csv` lists targets, 3 assassins and the neutral words only. The giver's
other green words (0 to 7 per turn, recovered for 787/787 turns from
`cultural_codes_target_selection.csv`) are on the real board but were missing from the modelled
guesser's choice set. Putting them back as words the clue must not point to:

    U(c) = log P(L0's first n picks are the n targets | all board words) - kappa * sum_a L0(a|c)

Full refit, 672 held-out clues: -4.536 vs base -4.565, +0.028 nats/clue [0.017, 0.039], better in 5/5 folds
and on 66% of clues; kappa still goes to ~0 in 3 of 5 folds. Screen estimate was +0.025 [0.013, 0.036].
Against the no-board control the screen gives +0.033 [-0.010, +0.075], so the board effect is still not reliable.
The gain does not grow with the number of other greens on the board (flat, r = 0.00); it is larger on 3-target turns (+0.065 vs +0.017). Counting any green as a correct guess instead is clearly worse.

## What does not help (screen, nats per clue vs base B-inf; see stage1_summary.csv)
* Partial credit (expected number of targets guessed before the first miss): -0.20.
* Weakest-link / margin utilities: min similarity -0.24, margin -0.54; adding min to sum: +0.02 vs no-board, n.s.
* Assassin terms (turn-level assassin probability, log safe probability, max assassin, raw
  similarity or SWOW association with an assassin): all within +-0.01, weights change sign across folds.
* Associational guesser (Luce choice on SWOW strengths clue<->board word) instead of cosine: -0.16 to -0.33.
