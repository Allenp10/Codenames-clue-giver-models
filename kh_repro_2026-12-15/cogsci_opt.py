"""Does the 2025 repo's SWOW embedding have its optimum where the 2021 paper reports it?
Coarse grid of the 2021 pragmatic speaker around the published (beta 25.15, cost .0386).
usage: python cogsci_opt.py <connector_cogsci dir> <lexical-search-and-pragmatics dir>"""
import sys, runpy, io, contextlib, tempfile
import numpy as np
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], tempfile.gettempdir()]  # output of cogsci_repro.py is not needed here
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(__file__.replace("cogsci_opt.py", "cogsci_repro.py"))
best = (-1e9, None)
for beta in [15, 20, 25.15, 30, 40]:
    for cost in [0.0, 0.02, 0.0386, 0.06, 0.1]:
        _, s = g["score"]("rsa", beta, cost)
        print(beta, cost, round(s["LL"], 2), round(s["top5_tokens"], 3), flush=True)
        best = max(best, (s["LL"], (beta, cost)))
print("best", best)
