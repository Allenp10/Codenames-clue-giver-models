# MCMC speaker exploration and the first two-step memory test (7 Dec)

First look at the MCMC speaker (model C): a pure local walk is rejected, and on Connector C seemed to beat B at large K. The control showed that the edge came from memory, not search: a B with a memory that mixes forward, one-step and two-step SWOW links ("B-spread") beat B-inf by about +0.25 (CC) and +0.22 (Connector) and beat MCMC; MCMC on top of it added about 0. This is the idea that became B+ (findings/02).

Scripts: `archive/run_mcmc.py`, `paired_mcmc.py`, `report_mcmc.py`, `mcmc_traces.py`, `README_mcmc.md`, `run_spread.py`, `run_spread_mcmc.py`. Output: `archive/results/mcmc_explore/` (spread_* files are the two-step memory test).
