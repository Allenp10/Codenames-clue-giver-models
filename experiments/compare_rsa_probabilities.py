"""Score recorded clues under the three Section 2 speakers at fixed CLI defaults."""
from pathlib import Path
from statistics import mean

import numpy as np

from cluegiver.evaluate import write_csv
from cluegiver.model import ClueGiver, load_split
from cluegiver.rsa import DEFAULT_SCALE, RSAGiver
from cluegiver.rsa_speakers import DEFAULT_FLOOR, DEFAULT_SPEAKER_BETA, GLOBAL, SPEAKERS, RSATurn
from cluegiver.sampling import DEFAULT_BUDGET
from .compare_sampling import nll


OUT = Path(__file__).resolve().parents[1] / "reports" / "rsa_probabilities"
SEED = 20261130
REPEATS = 4096


def main():
    giver = RSAGiver(ClueGiver(load_split("train")), DEFAULT_SCALE)
    predictions, summary = [], []
    for split_id, split in enumerate(("val", "test")):
        turns = load_split(split)
        for row, board in enumerate(turns, 1):
            turn = RSATurn(giver, board)
            cid = giver.base.clue_index.get(board.reference)
            covered = cid is not None and turn.q[cid] > 0
            for method in SPEAKERS:
                # Paired random inputs for the two finite speakers on a given board.
                rng = np.random.default_rng([SEED, split_id, row])
                lp = turn.log_probability(board.reference, method, rng=rng, repeats=REPEATS,
                                          budget=DEFAULT_BUDGET)
                p = float(np.exp(lp))
                if not 0 <= p <= 1 or covered != np.isfinite(lp):
                    raise ValueError(f"Invalid reference probability on {split} row {row}: {method}")
                predictions.append(dict(split=split, row=row, reference=board.reference, model=method,
                                        beta=DEFAULT_SPEAKER_BETA, listener_scale=DEFAULT_SCALE,
                                        budget="all" if method == GLOBAL else DEFAULT_BUDGET,
                                        floor="" if method == GLOBAL else DEFAULT_FLOOR,
                                        eligible=len(turn.valid), covered=int(covered), expected_match=p,
                                        covered_nll=nll(p, len(turn.valid)) if covered else ""))
        for method in SPEAKERS:
            rows = [r for r in predictions if r["model"] == method and r["split"] == split]
            losses = [r["covered_nll"] for r in rows if r["covered"]]
            summary.append(dict(split=split, model=method, turns=len(rows), covered_turns=len(losses),
                                expected_match=mean(r["expected_match"] for r in rows),
                                covered_nll=mean(losses)))
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "predictions.csv", predictions)
    write_csv(OUT / "summary.csv", summary)


if __name__ == "__main__":
    main()
