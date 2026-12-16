# 14 Dec pre-final run and its checks

Full model set on the corrected data before the final fixes (word-vector fallback in memory, 787 turns), with posterior predictive checks and recovery. Superseded by the final run (`run_spec.py --final`) and `results/wc_checks_final/`.

Scripts: `run_spec.py` without `--final`, `archive/plot_spec.py`, `archive/wc_checks/recovery_wc.py`, `archive/wc_checks/fallback_test.py` (showed the word-vector fallback could be dropped). Output: `archive/results/spec_cv5/`, `spec_team/`, `wc_checks/`; `spec_cv5_swowmem/` is the stub of a run that was stopped.
