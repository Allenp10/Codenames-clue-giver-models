"""Paired held-out contrasts quoted in the paper, with the same bootstrap as run_spec.py.

Reads results/spec_<split>_final/item_ll.csv and, for the final model B+ with K = 16
sampled candidates, results/bplus_k16_2026-12-15/<split>/item_ll.csv (no refitting), and
writes findings/01_model_comparison/contrasts_<split>.csv. The 95% CI resamples leakage
groups (boards), 5,000 resamples, seed 0, exactly as run_spec.py does for the
"vs B-inf" column, so the B-inf rows reproduce summary.csv.

    python findings/contrasts.py            # both splits, a few seconds
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from semantics import DATA  # noqa: E402

K16 = "B+16"                                # final model: B+ memory, K = 16 sampled candidates
PAIRS = [
    (K16, "rich:back+two"),                 # final model against its exact K = inf limit
    (K16, "B-inf"), (K16, "B-16"),          # richer memory, at K = inf and at matched K
    (K16, "rich:nb-back+two"),              # board: final model against the no-board control (control is K = inf)
    (K16, "B+1"),                           # 16 candidates against the first thing to mind
    (K16, "A"), (K16, "K&H-shared"), (K16, "K&H"),
    ("rich:back+two", "B-inf"),             # the same contrasts for the exact limit, B+ with K = inf
    ("rich:back+two", "rich:nb-back+two"),  # board, with the final memory
    ("B-inf", "no-board"),                  # board, with forward-only memory
    ("rich:back+two", "rich:back+two+pm"),  # and/or mix not worth a parameter
    ("B-16", "B-inf"),                      # finite sample of candidates
    ("C-16", "B-inf"), ("C-64", "B-inf"),   # MCMC search
    ("walk-16", "B-inf"), ("walk-64", "B-inf"),
    ("B-1", "B-inf"),                       # first thing to mind
    ("rich:back+two", "A"),                 # exact search, no memory
    ("rich:back+two", "K&H-shared"), ("rich:back+two", "K&H"),
    ("K&H-shared", "K&H"),
]


def main():
    for split in ("cv5", "team"):
        il = pd.read_csv(os.path.join(ROOT, "results", f"spec_{split}_final", "item_ll.csv"), index_col="csv_row")
        k = pd.read_csv(os.path.join(ROOT, "results", "bplus_k16_2026-12-15", split, "item_ll.csv"), index_col="csv_row")
        assert list(k.index) == list(il.index) and np.allclose(k["B+inf (final)"], il["rich:back+two"], atol=1e-12)
        il[K16], il["B+1"] = k["B+16"], k["B+1"]
        grp = pd.read_csv(os.path.join(DATA, "team_split", "rows.csv")).set_index("original_index") \
            .leakage_group.reindex(il.index).to_numpy()
        ug = np.unique(grp); gi = [np.where(grp == u)[0] for u in ug]; rng = np.random.default_rng(0)
        picks = [np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(5000)]
        rows = []
        for a, b in PAIRS:
            d = (il[a] - il[b]).to_numpy(); bs = np.array([d[ix].mean() for ix in picks])
            rows.append(dict(a=a, b=b, diff_per_clue=d.mean(), ci_lo=np.percentile(bs, 2.5),
                             ci_hi=np.percentile(bs, 97.5), win_rate=float((d > 0).mean()), n_clues=len(d)))
        out = os.path.join(ROOT, "findings", "01_model_comparison", f"contrasts_{split}.csv")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(split); print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
