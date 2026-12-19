#!/bin/bash
# B+ base first (the rows asked for), then AIC/BIC, then the B-inf base. Resumable: rerun the same script.
cd "$(dirname "$0")/.."
python3 mcmc_fullfit/run_mcmc_fullfit.py --split team --base rich:back+two
python3 mcmc_fullfit/run_mcmc_fullfit.py --split cv5 --base rich:back+two
python3 mcmc_fullfit/aic_bic_mcmc.py
python3 mcmc_fullfit/run_mcmc_fullfit.py --split team --base B-inf
python3 mcmc_fullfit/run_mcmc_fullfit.py --split cv5 --base B-inf
