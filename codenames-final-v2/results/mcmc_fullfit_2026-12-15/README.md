# MCMC speaker (Model C) with its own parameters fully fitted

In the final table the MCMC rows (C-16, C-64) reuse the base model's fitted memory and utility and pick the
two parameters the chain owns, the beta factor and rho (probability of a local move), on a 3 x 5 grid using
150 training turns per fold. Here both are fitted by maximum likelihood on **all** scorable training turns
of each fold (Nelder-Mead from the best grid point, then a restart), separately for K = 16 and K = 64.
Everything else is unchanged: final configuration, 673 turns, same folds and leakage groups, base parameters
from `results/spec_<split>_final/params.csv` (train-only). Before fitting, the script was checked to
reproduce the grid run's per-clue log-likelihoods to 1e-15.

    python mcmc_fullfit/run_mcmc_fullfit.py --split cv5|team --base rich:back+two|B-inf
    python mcmc_fullfit/aic_bic_mcmc.py
    python mcmc_fullfit/make_tables.py > results/mcmc_fullfit_2026-12-15/tables.md

The final pipeline and `results/spec_*_final/` are only read.

## Result

`tables.md` has every number. On the B+ memory:

| Held-out LL/clue | B+ (exact choice) | C-16 grid | C-16 full fit | C-64 grid | C-64 full fit |
|---|---|---|---|---|---|
| 5-fold, 568 clues | -4.280 | -4.291 | -4.284 | -4.288 | -4.279 |
| official split, 100 clues | -4.615 | -4.617 | -4.630 | -4.617 | -4.623 |

Full fit minus B+ (95% interval, bootstrap over leakage groups): 5-fold C-16 -0.004 [-0.012, +0.003],
C-64 +0.001 [-0.005, +0.007]; official C-16 -0.015 [-0.038, +0.007], C-64 -0.008 [-0.025, +0.009].
On the B-inf memory the picture is the same: 5-fold C-16 -4.508 (-0.009 [-0.022, +0.005]) and C-64 -4.499
(+0.001 [-0.009, +0.012]) against B-inf -4.500; official split C-16 -4.826, C-64 -4.820 against -4.812.
Every interval includes zero. The conclusion of the grid version stands: chain-based search ties exact choice
from the same memory, and these data cannot tell the two apart.

AIC / BIC (one fit on all 568 clues, k = base parameters + 2): C-64 on B+ memory AIC 4,863.4, BIC 4,902.5;
C-16 4,866.4, 4,905.5; B+ 4,861.2, 4,891.6. The two extra parameters lower the NLL by less than 1 (C-64)
or not at all (C-16), so both criteria prefer B+. On the B-inf memory C-64 reaches AIC 5,108.5 against
B-inf 5,108.8 (equal for practical purposes) and a worse BIC (5,138.9 against 5,130.6).

## Fitted values and caveats

- Beta factor: 1.00 to 1.18 on the B+ memory and 1.05 to 1.32 on the B-inf memory (the chain wants roughly
  the base model's beta, slightly higher).
- rho is weakly identified. The likelihood is nearly flat in rho and has two shallow modes: rho near 0
  (restart moves only) and, for K = 64, rho near 0.87. For K = 16 the folds give rho between 0 and 0.56.
  The training log-likelihood differs by about 0.001 per clue between the modes, so rho should not be
  interpreted.
- 5-fold fold 2, K = 64, B+ memory: the first fit stopped in the rho = 0 mode. A second start
  (`--second_start 2,64,1.06,0.87`) reached a training NLL lower by 0.19 and is the one reported
  (`jobs/fit_2_64_s2.pkl`); the 5-fold C-64 mean moved from -4.281 to -4.279. Other folds had one start.
- The fit is two-stage: memory and utility parameters stay at the base model's optimum. A joint fit of all
  parameters through the chain was not run (each likelihood evaluation costs about a minute per fold).
- AIC / BIC treat the 568 clues as independent although clues cluster within boards, as in `aic_bic/`.
- On the official split the full fit is slightly below the grid version on the 100 test clues while being
  better on the training turns; the differences are inside the intervals.

## Files

- `Bplus/` and `B-inf/`, each with `cv5/` and `team/`: `params.csv` (fitted beta factor and rho per fold,
  training NLL before and after the restart), `grid_train.csv` (the 3 x 5 grid on all training turns),
  `item_ll.csv` (per clue: base, full fit, grid version), `item_top5.csv`, `summary.csv`.
- `aic_bic/table.csv` and `aic_bic/jobs/`.
- `tables.md`: all tables in Markdown.
