# Findings

One folder per finding. Each folder has a short README (the claim, the key numbers, the script and command that made them, where the full output lives) and a copy of the table or figure it rests on. The copies are snapshots; the source of truth is the `results/` folder named in each README.

All numbers are held-out log-likelihood per clue (nats) on the final data (673 Cultural Codes turns with 2 or 3 targets, 568 scorable clues), grouped 5-fold cross-validation unless stated, with 95% CIs from a bootstrap over boards (leakage groups). The official team split (100 test clues) is given in brackets where it matters.

**Final model.** B+ with K = 16 sampled candidates (`B+16`, -4.285 [-4.620]). "B+" without a K in findings 02 and 05 to 14 means its exact K = ∞ limit (`rich:back+two`, -4.280 [-4.615]), which has a closed-form likelihood and was used for those supporting analyses; the two differ by 0.004 nats per clue (CI includes 0; see 04). AIC / BIC were not computed for K = 16.

| # | Finding | Main evidence |
|---|---|---|
| 01 | Model comparison: B+ (K = 16, final model) is best; full ranking of all models | `01_model_comparison/figure_cv5.png`, `summary_cv5.csv`, `contrasts_cv5.csv` |
| 02 | A richer associative memory (backward + two-step SWOW links) is the one improvement that holds up | `02_richer_memory/summary.csv` |
| 03 | Once memory is right, the board adds nothing detectable | `01_model_comparison/contrasts_*.csv` |
| 04 | Exact vs sampled search: A loses, one sample is too few, 16 samples tie unlimited, MCMC ties | `04_search_exact_vs_sampled/` |
| 05 | Kumar & Hawkins (2025) baseline: our port reproduces their code and numbers; B+ beats it on our data | `05_kh_baseline/` |
| 06 | Why the assassin barely registers | `06_assassin/` |
| 07 | Guesser, utility and assassin variants: only the complete board helps | `07_guesser_utility_variants/stage1_summary.csv` |
| 08 | Posterior predictive checks and model-free association facts | `08_posterior_predictive/ppc_stats.png` |
| 09 | Model and parameter recovery for the final models | `09_recovery/` |
| 10 | AIC / BIC and rank metrics give the same ordering of the main models (CC and Connector) | `10_aic_bic/` |
| 11 | The final models transfer to the Connector dataset | `11_connector_transfer/` |
| 12 | MCMC speaker with fully fitted search parameters still ties B+ (appendix) | `12_mcmc_full_fit/tables.md` |
| 13 | An embedding-only speaker is far worse than B+ (limitation check) | `13_embedding_only_speaker/` |
| 14 | Error analysis: which clues B+ misses and which clues no model can score | `14_error_analysis/` |

`contrasts.py` recomputes every paired contrast quoted in 01, 03 and 04 for the final model from the saved per-clue likelihoods (seconds, no refitting).

Earlier findings that the final paper does not use are in [`../archive/findings/`](../archive/findings/README.md).
