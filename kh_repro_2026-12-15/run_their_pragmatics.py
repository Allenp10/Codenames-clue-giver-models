"""Run K&H's own models/pragmatics.py (class Selector, unmodified) over their Experiment 1 grid.

Their __main__ writes one csv per grid point (and has an undefined-name bug, `exp_path`), so this
driver builds one Selector and loops over (alpha, costweight) from model_input/grid.csv, calling
their get_speaker_df() each time. Run from a directory whose ../data/<exp> is the experiment folder.

usage: python run_their_pragmatics.py <repo/models dir> <exp name> <chunk> <n chunks> <out dir>
"""
import sys, argparse, warnings
import pandas as pd
warnings.simplefilter("ignore")
sys.path.insert(0, sys.argv[1])
import pragmatics
exp, chunk, nch, out = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
grid = pd.read_csv(f"../data/{exp}/model_input/grid.csv", header=None,
                   names=["cost_type", "inf_type", "alpha", "costweight", "pid"])
grid = grid[grid.cost_type == "cdf"].reset_index(drop=True)
args = argparse.Namespace(experiment=exp, cost_type="cdf", inf_type="RSA", alpha=1, guesser_alpha=50, costweight=0.0)
sel = pragmatics.Selector(args)
parts = []
for i, r in grid.iterrows():
    if i % nch != chunk:
        continue
    sel.alpha, sel.costweight = int(r.alpha), float(r.costweight)
    d = sel.get_speaker_df()[["wordpair", "boardnames", "correctedClue", "cost_fn", "alpha", "costweight", "model", "prob"]]
    parts.append(d)
    print(i, r.alpha, r.costweight, flush=True)
pd.concat(parts).to_csv(f"{out}/speaker_df_chunk{chunk}.csv", index=False)
