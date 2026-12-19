# 12 MCMC speaker with fully fitted search parameters (appendix)

**Claim.** Fitting the MCMC speaker's move probability rho and beta factor by maximum likelihood on all training turns (instead of a grid) does not change the conclusion: it still ties its base model (B+: C-16 -4.284, C-64 -4.279 vs -4.280), and its AIC/BIC are worse than B+'s.

**Files here.** `tables.md` (held-out table, fitted parameters per fold, AIC/BIC).

**Made by.** `mcmc_fullfit/run_all.sh` (fits, resumable), `python mcmc_fullfit/aic_bic_mcmc.py`, `python mcmc_fullfit/make_tables.py > results/mcmc_fullfit_2026-12-15/tables.md`. Full output: `results/mcmc_fullfit_2026-12-15/`.
