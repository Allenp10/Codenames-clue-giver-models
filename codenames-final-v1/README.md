# Codenames clue-giver models

Models of how a Codenames clue-giver picks a one-word clue for two or three target words, fitted to human clues from Cultural Codes (Shaikh et al., 2023) with Small World of Words (SWOW) as the associative memory.


## Models

| Name in results | Model |
|---|---|
| `rich:back+two` | **B+**: memory mixes forward, backward and two-step SWOW associations; clue chosen in proportion to memory x exp(beta x utility) |
| `rich:nb-back+two` | B+ without the board (control) |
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

The SWOW strengths file `data/strength.SWOW-EN.R123.20180827.csv` is included, so the code runs as cloned. SWOW is licensed by its authors (https://smallworldofwords.org/en/project/research): remove this CSV from the repository before it is ever made public.

## Reproduce the final results

```bash
python run_spec.py --split team --final --rich back+two,back+two+pm,nb-back+two   # about 16 min on 4 cores
python run_spec.py --split cv5  --final --rich back+two,back+two+pm,nb-back+two   # about 1 hour on 4 cores
python plot_final.py results/spec_cv5_final
python plot_final.py results/spec_team_final
```

Results are written to `results/spec_<split>_final/`: `summary.csv` (the table), `item_ll.csv` (per clue and model), `params.csv`, `figure.png`. Fits are cached in `results/spec_<split>_final/jobs/`; move that folder away to force a true rerun. On macOS, prefix the commands with `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES`.

## Checks

```bash
python hand_check.py                    # recomputes B+ and A from raw matrices, compares with saved numbers, about 1 min
python hand_check.py --row 308          # one turn in detail
WC_MEMORY=final WC_RICH=back+two python wc_checks/ppc.py     # simulated vs human clue statistics
WC_MEMORY=final python wc_checks/recovery_final.py           # model and parameter recovery, about 80 min
python assassin_checks.py
python assassin_close_cases.py
python aic_bic/run_aic_bic.py --data cc          # AIC / BIC for every model, about 30 min; tables in aic_bic/results_cc/table.csv
python aic_bic/run_aic_bic.py --data connector   # same on Connector, about 10 min
```

## Files

Final pipeline: `semantics.py` (vocabulary, SWOW, similarity space), `models.py` (guesser, utility, models A and B, fitting), `explore_memory.py` (B+), `run_team_split.py` (starting values, no-board control), `run_spec.py` (driver), `baselines_kh.py` (Kumar & Hawkins), `mcmc_speaker.py` (MCMC), `plot_final.py` (figure).

Checks and analysis: `hand_check.py`, `wc_checks/`, `fixes_2026-12-14/`, `assassin_checks.py`, `assassin_close_cases.py`, `aic_bic/` (AIC, BIC and rank metrics; reads the final results, changes nothing).

Earlier work kept for reference, not part of the final results: `run_cv.py`, `run_experiments.py`, `run_baselines.py`, `run_mcmc*.py`, `run_spread*.py`, `risk.py`, `identifiability.py`, `recovery.py`, `toy_demo.py`, `datasets.py`, and the Connector data. See `docs/03_code_map.pdf`, section 6.

## Data sources

* Cultural Codes: Shaikh et al. (2023), github.com/SALT-NLP/codenames
* SWOW-EN18: De Deyne, Navarro, Perfors, Brysbaert & Storms (2019)
* Kumar & Hawkins (2025), github.com/hawkrobe/lexical-search-and-pragmatics
* Connector: Kumar, Steyvers & Balota (2021); github.com/hawkrobe/connector_cogsci
* SUBTLEX-US word frequencies
