# 01 Model comparison

**Claim.** The final model, B+ with K = 16 (forward + backward + two-step SWOW memory; 16 candidates sampled from memory, one chosen in proportion to exp(beta x utility)), has the best held-out likelihood, tied with its exact K = ∞ limit (clue chosen in proportion to memory x exp(beta x utility)). Ranking: B+ K=16 ≈ B+ K=∞ > B-inf ≈ B-16 ≈ C-16 ≈ C-64 > walk-64 > B-1 > walk-16 > A > K&H-shared > K&H > uniform.

| Model | 5-fold LL/clue | official split |
|---|---|---|
| **B+, K = 16 (`B+16`, final model)** | **-4.285** | **-4.620** |
| B+, K = ∞ (`rich:back+two`, exact limit) | -4.280 | -4.615 |
| B+ without the board (K = ∞) | -4.287 | -4.670 |
| B-inf | -4.500 | -4.812 |
| A (exact, no memory) | -5.225 | -5.304 |
| K&H, shared embedding | -5.664 | -6.025 |
| K&H, published embedding | -5.815 | -6.261 |
| uniform | -9.327 | -9.327 |

Key contrasts for the final model (5-fold): B+16 minus B-inf +0.215 [+0.162, +0.269]; minus B-16 (matched K) +0.226 [+0.172, +0.281]; minus A +0.940 [+0.809, +1.071]; minus K&H-shared +1.380 [+1.240, +1.514]; minus K&H +1.530 [+1.364, +1.688]; minus its K = ∞ limit -0.004 [-0.012, +0.004]. The same contrasts for B+ K = ∞: minus B-inf +0.219 [+0.167, +0.274]; minus A +0.945 [+0.812, +1.075]; minus K&H-shared +1.384 [+1.246, +1.518]. Full list in `contrasts_cv5.csv` and `contrasts_team.csv`.

**Files here.** `summary_cv5.csv`, `summary_team.csv` (the table; from `run_spec.py`), `summary_bplus_k16_cv5.csv`, `summary_bplus_k16_team.csv` and `params_bplus_k16_*.csv` (the final model's rows and fitted parameters; from `run_bplus_k.py`), `figure_cv5.png`, `figure_team.png` (the paper figure), `params_cv5.csv` (fitted parameters per fold), `contrasts_*.csv`.

**Made by.**
```
python run_spec.py --split cv5  --final --rich back+two,back+two+pm,nb-back+two
python run_spec.py --split team --final --rich back+two,back+two+pm,nb-back+two
python bplus_k16/run_bplus_k.py --split cv5
python bplus_k16/run_bplus_k.py --split team
python plot_final.py results/spec_cv5_final
python findings/contrasts.py
```
Full output: `results/spec_cv5_final/`, `results/spec_team_final/`, `results/bplus_k16_2026-12-15/` (per-clue likelihoods in `item_ll.csv`, cached fits in `jobs/`). `hand_check.py` recomputes B+ K = ∞ and A on the 100 official test clues in plain numpy and matches to 0.00000 nats; it also re-simulates B+ K = 16 with 20,000 independent draws per clue and matches the saved mean to 0.001 nats (-4.619 vs -4.620).
