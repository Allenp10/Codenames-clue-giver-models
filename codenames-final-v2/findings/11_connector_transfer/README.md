# 11 Transfer to Connector

**Claim.** On Connector (Kumar, Steyvers & Balota 2021; 1,770 clues, 51 word pairs, no assassin) the same model set gives the same picture: B+ -4.72 vs B-inf -4.97 (+0.250 [+0.186, +0.315]), A -5.49, K&H -5.70. B+ with parameters fitted on Cultural Codes loses only 0.059 per clue, so the parameters transfer. Board vs no-board for B+: +0.032 [-0.009, +0.069].

**Files here.** `summary_strict.csv`, `contrasts_strict.csv` ("strict" = the same board rule as Cultural Codes; `results/connector_final_all/` keeps every pair).

**Made by.** `python connector_final/run_connector_final.py --rule strict` (see `connector_final/README.md`).
