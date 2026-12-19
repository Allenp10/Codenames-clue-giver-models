# Archive

Earlier scripts and results, not part of the final results. Nothing here is imported or read by the final pipeline.

* `*.py`, `README_mcmc.md`: earlier scripts (v1 and v2 models, risk stage, identifiability, MCMC exploration, 13 Dec runs, old figure scripts, toy demo).
* `wc_checks/`: two superseded Wilson & Collins scripts.
* `results/`: their outputs.
* `findings/`: one short README per earlier finding, saying which script made which output.

Archived scripts no longer run as `python archive/x.py`, because they import `semantics.py` from the top level. Run them from the repository root as `PYTHONPATH=. python archive/x.py`; their outputs then go to the top-level `results/`. The two scripts in `archive/wc_checks/` also need `wc_checks/common.py` next to them.
