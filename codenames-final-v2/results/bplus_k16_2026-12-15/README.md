# B+ with 16 sampled candidates (the final model) and with 1

Script: `bplus_k16/run_bplus_k.py --split cv5|team` (reads results/spec_<split>_final, never writes there).
Same data, folds, leakage groups, scoring as `run_spec.py --final`. Train-only fits, models.fit
250 + 100 restart iterations, two starts per fit (make_rich defaults and the fold's B+ optimum), lower train NLL kept.
Check: B+ (K = inf) recomputed from the final params matches results/spec_*_final/item_ll.csv to 4e-15.

Held-out LL per clue (top-5 in brackets)

| model | cv5 (568) | official split (100) |
|---|---|---|
| B+ K=16 (final model) | -4.285 (.463) | -4.620 (.40) |
| B+ K=inf (exact limit) | -4.280 (.460) | -4.615 (.41) |
| B+ K=1 (memory only) | -4.583 (.396) | -4.916 (.33) |
| B-inf (final) | -4.500 | -4.812 |
| B-16 (final) | -4.511 | -4.821 |
| B-1 (final) | -4.815 | -5.159 |

Contrasts, 95% CI from 5,000 bootstrap resamples of leakage groups

| contrast | cv5 | official |
|---|---|---|
| B+16 minus B+inf | -0.004 [-0.012, 0.004] | -0.005 [-0.019, 0.008] |
| B+16 minus B-inf | +0.215 [0.162, 0.269] | +0.193 [0.060, 0.319] |
| B+16 minus B-16 | +0.226 [0.172, 0.281] | +0.201 [0.064, 0.335] |
| B+1 minus B+inf | -0.303 [-0.375, -0.231] | -0.301 [-0.419, -0.166] |
| B+1 minus B-1 | +0.231 [0.161, 0.308] | +0.243 [0.064, 0.423] |
| B+16 minus B+1 | +0.299 [0.224, 0.372] | +0.297 [0.159, 0.417] |

Fitted parameters (cv5 fold range; official split in brackets): see params.csv (kept = start used).
B+16: beta 1.24-1.39 [1.21] (B+inf 1.11-1.18 [1.09]); memory weights fwd .67-.72, back .12-.16, two-step .14-.18
(same as B+inf); eps .001-.013; kappa 0.01-1.1 (not identified, as for B+inf).
B+1: eps .69-.76 [.68], two-step weight ~.02, backward ~.28: with the board removed from the choice, the fit leans on
the similarity fallback, as B-1 did (eps ~.85).
