# 10 AIC, BIC and rank metrics

B+ in this folder is the K = ∞ form of the final model. AIC and BIC were not computed for K = 16: that needs one more fit on all turns. It has the same number of free parameters, and its total training log-likelihood on each cross-validation fold is within 3 nats of K = ∞ (`results/bplus_k16_2026-12-15/cv5/params.csv`), so its AIC and BIC would be expected within a few points of the B+ row.

**Claim.** In-sample AIC and BIC, top-k accuracy, median rank, perplexity and pseudo-R² give the same ordering of the main models as held-out likelihood, on Cultural Codes and on Connector. One exception among near-ties: the and/or-mix variant of B+ (`rich:back+two+pm`, one more parameter) is marginally ahead of B+ on AIC (by 6.5) and BIC (by 2.1) and 0.005 behind it on 5-fold held-out likelihood. The board contrast is not reliable by these measures either.

**Files here.** `table_cc.csv`, `table_connector.csv`, `contrasts_cc.csv`. Full output with cached fits: `aic_bic/results_cc/`, `aic_bic/results_connector/`.

**Made by.** `python aic_bic/run_aic_bic.py --data cc` (about 30 min), `--data connector` (about 10 min), then `python aic_bic/make_tables.py cc 568`.
