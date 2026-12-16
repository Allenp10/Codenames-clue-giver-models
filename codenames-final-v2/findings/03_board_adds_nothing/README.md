# 03 Once memory is right, the board adds nothing detectable

**Claim.** B+ with the full listener ties B+ with no board at all. With the older forward-only memory the board looked worth a little, so that earlier "board effect" was partly compensating for an incomplete memory. A tie in fit is not evidence that people ignore the board (see 06 and the recovery check below).

| Contrast | 5-fold | official split |
|---|---|---|
| B+ K=16 (final model) minus B+ without the board | +0.002 [-0.042, +0.046] | +0.051 [-0.015, +0.119] |
| B+ K=∞ minus B+ without the board | +0.007 [-0.036, +0.048] | +0.055 [-0.005, +0.122] |
| B-inf minus B-inf without the board | +0.038 [-0.010, +0.085] | +0.110 [+0.028, +0.196] |

The no-board control is the K = ∞ one (memory x exp(beta x summed similarity to the targets), no guesser, no other board words); a no-board control with K = 16 sampled candidates was not fitted. With K = 1 the model is memory only and loses 0.299 [0.224, 0.372] to K = 16 (see 04), so what the 16 candidates are tested against matters little, but testing them against something does.

Power check: when data are simulated from B+, its no-board control loses by about 0.043 per clue (`results/wc_checks_final/model_recovery.csv`), so the board null has modest power.

**Files.** Contrasts: `../01_model_comparison/contrasts_cv5.csv`, `contrasts_team.csv`. AIC/BIC version of the same contrast: `../10_aic_bic/contrasts_cc.csv`.

**Made by.** `python findings/contrasts.py` (from `results/spec_*_final/item_ll.csv`).
