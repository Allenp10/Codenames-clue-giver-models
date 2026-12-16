# 04 Exact or approximate search?

**Claim.** An exact speaker that searches the whole vocabulary without a memory prior (A) is far worse than sampled speakers. Taking only the first thing that comes to mind (K = 1) is too few. With 16 sampled candidates (the final model, B+ K=16) the speaker already ties an unlimited one, and MCMC search or a pure random walk on the SWOW graph does not beat independent sampling. So the data favour sampling from associative memory but cannot pin down the search procedure.

| Contrast (5-fold) | Δ LL/clue [95% CI] |
|---|---|
| B-inf minus A | +0.726 [+0.607, +0.847] |
| B-1 minus B-inf | -0.315 [-0.384, -0.249] |
| B-16 minus B-inf | -0.011 [-0.023, +0.001] |
| C-16 / C-64 (MCMC) minus B-inf | -0.009 / -0.011 (CIs include 0) |
| walk-64 / walk-16 minus B-inf | -0.108 / -0.384 |
| B+ K=16 (final model) minus B+ K=inf | -0.004 [-0.012, +0.004] |
| B+ K=1 minus B+ K=inf | -0.303 [-0.375, -0.231] |
| B+ K=16 minus B+ K=1 | +0.299 [+0.224, +0.372] |

MCMC and walk rows in the main table are built on B-inf; rebuilt on the B+ memory they still tie B+ (`mcmc_on_bplus_summary_cv5.csv`).

Fitted beta is a little higher at K = 16 (1.24 to 1.39 across folds) than at K = ∞ (1.11 to 1.18); the memory weights are unchanged (`../01_model_comparison/params_bplus_k16_cv5.csv`).

**Files here.** `bplus_k16_contrasts_*.csv`, `mcmc_on_bplus_summary_cv5.csv`. B-family and C/walk rows: `../01_model_comparison/`.

**Made by.** `run_spec.py --final` (B-16, B-1, C, walk rows); `python bplus_k16/run_bplus_k.py --split cv5` and `--split team` (B+ with K = 16 and 1; output `results/bplus_k16_2026-12-15/`); MCMC on B+: `results/mcmc_on_bplus_2026-12-15/README.md`.
