# 13 Dec stage: no-board control ties the full model; first K&H comparison

On the team split and 5-fold CV with forward-only memory, B-inf and B-16 tied the no-board control, and K&H was well below. Superseded by the final run (findings 01 and 03), which fixed data issues and added the richer memory.

Scripts: `run_team_split.py` (still at the top level; the final run uses parts of it), `archive/run_baselines.py`, `archive/run_controls_connector.py`, `archive/run_mcmc_cv5.py`, `archive/make_paper_figure.py`, `archive/check_binf.py`. Output: `archive/results/cv5/`, `team_split/`, `team_split_clean/`, `baselines/`, `controls_connector/`.
