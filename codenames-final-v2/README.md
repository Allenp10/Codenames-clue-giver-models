# Codenames clue-giver models

Models of how a Codenames clue-giver picks a one-word clue for two or three target words, fitted to human clues from Cultural Codes (Shaikh et al., 2023) with Small World of Words (SWOW) as the associative memory.

Every result in the paper has its own folder in [`findings/`](findings/README.md): the claim, the numbers, the table or figure, and the command that made it. The paper figure is `findings/01_model_comparison/figure_cv5.png`.

The final model is **B+ with K = 16 sampled candidates** (`B+16`): held-out log-likelihood -4.285 per clue in grouped 5-fold cross-validation and -4.620 on the official split. Its exact limit, B+ with K = ∞ (`rich:back+two`), fits the same (-4.280; difference -0.004 [-0.012, +0.004]) and has a closed-form likelihood, so the supporting checks (posterior predictive, recovery, AIC/BIC, Connector, MCMC, error analysis) were run with it.

## Models

| Name in results | Model |
|---|---|
| `B+16` | **B+, K = 16 (final model)**: memory mixes forward, backward and two-step SWOW associations; 16 candidates are sampled from memory and one is chosen in proportion to exp(beta x utility). In `results/bplus_k16_2026-12-15/` |
| `rich:back+two` | B+, K = ∞: the exact limit of the final model, clue chosen in proportion to memory x exp(beta x utility) |
| `B+1` | B+, K = 1: the first candidate that comes to mind (memory only). In `results/bplus_k16_2026-12-15/` |
| `rich:nb-back+two` | B+ without the board (control, K = ∞) |
| `B-inf`, `B-16`, `B-1` | B with forward-only memory; K = number of candidates sampled from memory |
| `no-board` | B-inf without the board (control) |
| `A` | Exact speaker over the whole vocabulary, no memory |
| `C-16`, `C-64`, `walk-16`, `walk-64` | MCMC search and pure random walk on the SWOW graph, built on B-inf |
| `K&H`, `K&H-shared` | Kumar & Hawkins (2025) baseline with its published embedding and with the shared SWOW embedding |
| `uniform` | Chance |

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # numpy, pandas, scipy, matplotlib
```

The SWOW strengths file `data/strength.SWOW-EN.R123.20180827.csv` is included, so the code runs as cloned. SWOW is licensed by its authors (https://smallworldofwords.org/en/project/research). The file is included for reproducibility only and is not ours to redistribute, so public copies of this repository should omit it.

## Reproduce the final results

```bash
python run_spec.py --split team --final --rich back+two,back+two+pm,nb-back+two   # about 16 min on 4 cores
python run_spec.py --split cv5  --final --rich back+two,back+two+pm,nb-back+two   # about 1 hour on 4 cores
python bplus_k16/run_bplus_k.py --split team   # final model B+ K = 16 (and K = 1), about 12 min on 4 cores
python bplus_k16/run_bplus_k.py --split cv5    # about 30 min on 4 cores
python plot_final.py results/spec_cv5_final
python plot_final.py results/spec_team_final
```

Results are written to `results/spec_<split>_final/`: `summary.csv` (the table), `item_ll.csv` (per clue and model), `params.csv`, `figure.png`. The final model's rows (`B+16`) are written to `results/bplus_k16_2026-12-15/<split>/` in the same format, and `plot_final.py` adds them to the figure. Fits are cached in `results/spec_<split>_final/jobs/`; move that folder away to force a true rerun. On macOS, prefix the commands with `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES`.

## Checks

```bash
python hand_check.py                    # recomputes B+ (K = ∞) and A exactly from raw matrices and re-simulates B+ K = 16, compares with saved numbers, about 1 min
python hand_check.py --row 308          # one turn in detail
WC_MEMORY=final WC_RICH=back+two python wc_checks/ppc.py     # simulated vs human clue statistics
WC_MEMORY=final python wc_checks/recovery_final.py           # model and parameter recovery, about 80 min
python assassin_checks.py
python assassin_close_cases.py
python aic_bic/run_aic_bic.py --data cc          # AIC / BIC for every model, about 30 min; tables in aic_bic/results_cc/table.csv
python aic_bic/run_aic_bic.py --data connector   # same on Connector, about 10 min
python aic_bic/make_tables.py cc 568             # rebuild the CC tables from the cached fits
python connector_final/run_connector_final.py --rule strict   # final model set on Connector
bash mcmc_fullfit/run_all.sh                     # MCMC speaker with rho and beta fitted by ML (appendix)
python findings/contrasts.py                     # every paired contrast quoted in the paper, seconds
```

`kh_repro_2026-12-15/` checks the Kumar & Hawkins port against their own code and published Table 2 (see its README; needs clones of their repositories).

## Layout

| Where | What |
|---|---|
| top level | Final pipeline: `semantics.py` (vocabulary, SWOW, similarity space), `models.py` (guesser, utility, models A and B, fitting), `explore_memory.py` (B+), `run_team_split.py` (starting values, no-board control), `run_spec.py` (driver), `baselines_kh.py` (Kumar & Hawkins), `mcmc_speaker.py` (SWOW graph, MCMC), `plot_final.py` (figure), `build_lexicon.py` (how `data/lexicon_lg.npz` was made). Checks: `hand_check.py`, `assassin_checks.py`, `assassin_close_cases.py`. These stay at the top level because every script finds `data/` and `results/` relative to `semantics.py`. |
| `findings/` | One folder per paper finding (claim, numbers, table or figure, command) |
| `wc_checks/` | Posterior predictive checks and model / parameter recovery for the final models |
| `aic_bic/` | AIC, BIC and rank metrics on CC and Connector (reads final results, changes nothing) |
| `connector_final/` | Final model set on Connector |
| `fixes_2026-12-14/` | Guesser, utility and assassin variants (source of the complete-board fix) |
| `bplus_k16/` | The final model, B+ with K = 16 sampled candidates (and K = 1) |
| `mcmc_fullfit/` | MCMC speaker with fitted search parameters (appendix) |
| `kh_repro_2026-12-15/` | Reproduction of Kumar & Hawkins's published numbers with their code |
| `demo/` | Interactive notebook: give a clue for a board and see how the final model rates it (see `demo/README.md`) |
| `data/` | Cultural Codes, Connector, SWOW strengths, vocabulary, the team split |
| `results/` | Outputs of the final runs only: `spec_cv5_final`, `spec_team_final`, `wc_checks_final`, `connector_final_strict`, `connector_final_all`, `explore_memory`, `mcmc_on_bplus_2026-12-15`, `bplus_k16_2026-12-15`, `mcmc_fullfit_2026-12-15`, `assassin_close_cases.csv` |
| `archive/` | Earlier scripts, their results and one README per earlier finding; not part of the final results (see `archive/README.md`) |

## Data sources

* Cultural Codes: Shaikh et al. (2023), github.com/SALT-NLP/codenames
* SWOW-EN18: De Deyne, Navarro, Perfors, Brysbaert & Storms (2019)
* Kumar & Hawkins (2025), github.com/hawkrobe/lexical-search-and-pragmatics
* Connector: Kumar, Steyvers & Balota (2021); github.com/hawkrobe/connector_cogsci
* SUBTLEX-US word frequencies
