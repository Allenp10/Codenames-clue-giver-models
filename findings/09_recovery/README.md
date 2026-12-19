# 09 Model and parameter recovery

**Claim.** Following Wilson & Collins (2019): data simulated from each final model are attributed to the right model 14 of 14 times by AIC and by BIC (B+, B+ no-board, B-inf, no-board, B-1, A, K&H; 2 simulations each). B+ parameters recover well (beta r = .95, backward weight .97, two-step weight .96) except the assassin weight kappa (r = .72; do not interpret kappa). Weak points: only 2 simulations per model; B-16 and MCMC were not included.

**Files here.** `model_recovery.csv`, `param_recovery.csv`. Full output: `results/wc_checks_final/`.

**Made by.** `WC_MEMORY=final python wc_checks/recovery_final.py` (about 80 min), `python wc_checks/plot_recovery.py`.
