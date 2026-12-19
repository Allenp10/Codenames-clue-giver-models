# 08 Posterior predictive checks and model-free facts

**Claim.** Clues simulated from B+ match human clues on similarity to the targets, lopsidedness, assassin similarity and the share that are SWOW associates. A matches human similarity but only 51% of its clues are associates of a target (human 79%), so its real failure is the kind of word it picks.

Model-free (568 scored clues): 79% of human clues are a forward SWOW associate of at least one target, 90% are a forward or backward associate, and all of the rest are reachable in two steps (computed from `../14_error_analysis/clues.csv`).

**Files here.** `ppc_summary.csv`, `ppc_stats.png`. Full output: `results/wc_checks_final/`.

**Made by.** `WC_MEMORY=final WC_RICH=back+two python wc_checks/ppc.py` then `python wc_checks/plot_ppc.py`.
