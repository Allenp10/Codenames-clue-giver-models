# MCMC and walk rows on the B+ memory (side check, 15 Dec)

The final table's C (MCMC) and walk rows use the B-inf memory (`--mc_base` default). Here they are rerun on the B+ memory:

    python run_spec.py --split cv5  --final --rich back+two,back+two+pm,nb-back+two --mc_base rich:back+two
    python run_spec.py --split team --final --rich back+two,back+two+pm,nb-back+two --mc_base rich:back+two

Run in a separate copy of the code, so `results/spec_*_final/` is untouched. All non-MCMC columns are identical to the final run.
`cv5_*` and `team_*` are that run's outputs (in these files the C and walk columns are on the B+ base; `summary.csv` differences are still against B-inf).
`mcmc_base_comparison.csv`: each row against its own base, with intervals from the bootstrap over leakage groups.
