# Codenames clue-giver: exact vs. sampling search

Two models of how a Codenames clue-giver picks a one-word clue for given targets
on a board. They share the same goal (make a simulated guesser pick all targets
and avoid the assassin) and differ only in the search:

* **Model A, `ExactSpeaker`**: softmax over the whole ~11.3k-word lexicon.
* **Model B, `SamplingSpeaker`**: retrieve K candidates from associative memory
  (SWOW free associations), then pick the best of those K.
  Options: `seed_mode="one"|"both"` (cue memory with one target at a time, or
  with all targets jointly), `listener="L0"|"L1"` (literal or RSA guesser),
  `retrieval="swow"|"vec"`.

Plus `risk.py`, a model of how many targets the giver goes for.

The write-up (math, results, next steps) is [`docs/codenames_models_report_v2.pdf`](docs/codenames_models_report_v2.pdf);
version 1 is `docs/codenames_models_report.pdf`.
Also in `docs/`: `codenames_code_study_guide.pdf` (walk-through of the code) and
`codenames_context.pdf` (the task, datasets and related literature).

## Where to run it

Anywhere with Python: your laptop is fine. Nothing needs a GPU or a cluster.
The quick scripts take seconds to minutes; the full cross-validation
(`run_cv.py`) is the only long job (~45 min on 4 cores, it uses all cores numpy
gives it). If your laptop is slow, run it overnight or on any lab/university
Linux machine.

## Setup

Python 3.10 or newer (tested on 3.13).

```bash
git clone https://github.com/gogogo232323/codenames-clue-giver-models.git
cd codenames-clue-giver-models
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # numpy, pandas, scipy, matplotlib
```

### SWOW data (needed for the main results)

The Small World of Words norms are **not** in this repo: they are large and you
have to request them from the authors (https://smallworldofwords.org/en/project/research).
The scripts only need one file:

* `strength.SWOW-EN.R123.20180827.csv` (~51 MB, from the SWOW-EN18 download)

Put it in **one** of these places (checked in this order):

1. the folder named by the `SWOW_DIR` environment variable, e.g.
   `export SWOW_DIR=~/data/SWOW-EN18`
2. `./data/` in this repo
3. `<repo>/../../SWOW-EN18/` (the layout of the original project folder)

Easiest: put it in `./data/` or set `SWOW_DIR`.

`data/` is gitignored for `*SWOW*` files, so dropping it there is safe.
On first run the code builds a SWOW association-vector cache
(`data/swow_vectors_R123_*.npy`, ~10 s); it is also gitignored.

Without SWOW everything still runs, but falls back to word-vector retrieval
(the version-1 setup), so numbers will not match the v2 report.

## What to run, and what it reproduces

| Command | What it does | Writes | Time |
|---|---|---|---|
| `python toy_demo.py` | Both models on one toy board; shows what Model B retrieves and how its clue distribution changes with K. Start here. | prints only | ~5 s |
| `python toy_demo.py --targets fish honey --assassin church` | Same, on your own board | prints only | ~5 s |
| `python run_cv.py` | **Main result**: held-out comparison of A vs. B variants (one/both seeding, L0/L1 guesser) on Connector and Cultural Codes | `results/cv_folds.csv`, `cv_summary.csv`, `cv_heldout.png`, `cv_lopsidedness.png` | ~45 min (4 cores) |
| `python run_cv.py --quick` | Smoke test of the same pipeline | same files | a few min |
| `python run_cv.py --replot` | Redraw the figures from saved CSVs | the two PNGs | seconds |
| `python identifiability.py` | Can K and β be told apart? Likelihood surface + parameter recovery | `results/ident_surface.{csv,png}`, `ident_recovery.csv`, `ident_fits.json` | ~15 min |
| `python risk.py --n 400` | How many targets the giver goes for (EV-optimal n vs. human) | `results/risk_summary.json` | ~3 min |
| `python run_experiments.py --quick` | Version-1 in-sample pipeline (vector retrieval) | `results/*_fits.csv`, `*_summary.{json,png}`, ... | ~10 min |
| `python recovery.py` | Version-1 K-recovery check | `results/recovery_K.csv` | a few min |
| `python build_lexicon.py` | Rebuild `data/lexicon_lg.npz` from spaCy (optional; needs `spacy` + `en_core_web_lg`) | `data/lexicon_lg.npz` | ~2 min |

Results from the report are already committed in `results/` (version-1 outputs
are in `results/v1_vector_retrieval/`), so you only need to rerun to check or
change something.

## Start here

`docs/codenames_master_guide.pdf` (source: `docs/codenames_master_guide.md`) is the up-to-date guide to the whole
project: question, models, math, data, results, next steps, and which older document to read for what.

## New today (7 Dec 2026)

* `mcmc_speaker.py`, `run_mcmc.py`, `paired_mcmc.py`, `report_mcmc.py`, `mcmc_traces.py`: Model C, an MCMC
  (chain-based) speaker. See `README_mcmc.md`. Results in `results/mcmc_explore/`.
* `run_spread.py`, `run_spread_mcmc.py`, `check_binf.py`: Model B with 1- and 2-step SWOW memory ("B-spread"), the
  control for Model C. Described in `README_mcmc.md`.
* `baselines_kh.py`, `run_baselines.py`: a faithful Kumar & Hawkins (2025) baseline on the same Cultural Codes
  2-3 target split as A and B. Results in `results/baselines/`; write-up in `docs/codenames_kh_baseline.pdf`.
  Uses `data/kh_swow_embeddings.npz`; the random-walk cache `data/kh_cache/` is rebuilt on first run.
* `results/cc_multitarget_quick/`: A and B re-fit on Cultural Codes 2-3 target turns only.

## Files

* `models.py`: `Item`, the guesser (`literal_listener`, RSA L1), `utility`, `ExactSpeaker`, `SamplingSpeaker`
* `semantics.py`: lexicon, similarity spaces (spaCy vectors or SWOW PPMI+SVD), SWOW loading
* `datasets.py`: turns Connector and Cultural Codes into `Item`s
* `risk.py`: how-many-targets model
* `run_cv.py`, `identifiability.py`, `run_experiments.py`, `recovery.py`: experiments
* `data/`: slim copies of the human datasets plus the lexicon

## Data in `data/` (cite the originals)

* Connector: Kumar, Steyvers & Balota (2021); Kumar, Garg & Hawkins (2021)
  (github.com/hawkrobe/connector_cogsci, osf.io/haes8)
* Cultural Codes clue generation and target selection: Shaikh et al. (2023)
  (github.com/SALT-NLP/codenames)
* SWOW cue list with SUBTLEX-US frequencies (`swow_vocab_subtlex.csv`)
* spaCy `en_core_web_lg` 3.8.0 vectors for those words (`lexicon_lg.npz`)

SWOW-EN18 itself: De Deyne, Navarro, Perfors, Brysbaert & Storms (2019).

## 13 Dec 2026: final comparison and controls

The table for the paper is the 5-fold cross-validation over the 1,441 Cultural Codes turns with 2 or 3 targets (1,227 scorable clues):

```
python run_team_split.py --quick                 # 30 s smoke test (writes to results/*_quick/)
python run_team_split.py --folds 5               # 60-90 min, 4 cores -> results/cv5/
python run_baselines.py --datasets cc --cv_folds 5 --models uniform,KH-grid --tag cv5   # K&H on the same folds
python make_paper_figure.py results/cv5 --kh -5.690                                      # figure
python run_team_split.py                         # team split (seed 42, 80/20) -> results/team_split/
python run_team_split.py --drop_missing          # minus the 125 turns with a target that is not a SWOW cue
python run_controls_connector.py                 # no-board control on Connector
```

### Excluding boards with words that SWOW does not have (decided 13 Dec)

Four board words have no SWOW cue row: march (SWOW has "March"), roulette, centaur, undertaker.
The paper's table uses only turns where every board word is a SWOW cue: 666 of the 1,441 turns, 564 scorable clues.
Run these three in order, one at a time (not in parallel):

```
python run_team_split.py --folds 5 --drop_missing_board      # A, B, no-board -> results/cv5_cleanboard/
python run_baselines.py --datasets cc --cv_folds 5 --drop_missing_board --models uniform,KH-grid --tag cv5_cleanboard   # K&H, same folds -> results/baselines/cv5_cleanboard/
python run_mcmc_cv5.py --drop_missing_board                  # MCMC speaker, same folds; needs results/cv5_cleanboard/params.csv from the first command
python make_paper_figure.py results/cv5_cleanboard --kh <K&H ll_per_clue from results/baselines/cv5_cleanboard/summary.csv>
```

`--drop_missing` (without `_board`) drops only the 125 turns where a target is missing.
The numbers below are from the full 1,441 turns and are to be replaced by the `cv5_cleanboard` run.

Held-out log-likelihood per clue: B (K=inf) -4.425, B (K=16) -4.430, no-board -4.431, B (K=1) -4.929, A -5.267, Kumar & Hawkins -5.690, uniform -9.328.
`run_cv.py` is now only the Connector comparison; its Cultural Codes rows include one-target turns and are superseded.
See `docs/codenames_one_hour_review_2026-12-13.pdf`, `docs/paper_draft_sections_2026-12-13.pdf` and `docs/accuracy_audit_2026-12-13.md`.
