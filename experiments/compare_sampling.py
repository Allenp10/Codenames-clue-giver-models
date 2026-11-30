"""Paired Monte Carlo comparison of local retrieval and full-vocabulary choice."""
from pathlib import Path
from collections import defaultdict
import csv

import numpy as np

from cluegiver.model import ClueGiver, load_split
from cluegiver.sampling import DEFAULT_BUDGET, SampledGiver, softmax


OUT = Path(__file__).resolve().parents[1] / "reports" / "limited_sampling"
BUDGETS = (2, 4, DEFAULT_BUDGET, 16)
BETAS = (0, 2, 4, 8, 16, 32, 64)
REPEATS = 256
SEED = 73193
LAPSE = .01


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ranked_trials(giver, pool, samples):
    """Vectorized equivalent of SampledGiver.ranked for paired simulation."""
    ids = np.sort(samples, axis=1)
    base = giver.base
    ceilings = base.association[ids[..., None], pool.targets].min(axis=-1)
    rank = np.argsort(-ceilings, axis=1, kind="stable")
    ids = np.take_along_axis(ids, rank, axis=1)
    ceilings = np.take_along_axis(ceilings, rank, axis=1)
    # Full scores serve as an oracle for the study; the threshold agent only
    # inspects its prefix. The inference CLI never needs the full-score oracle.
    return ids, ceilings, base.full_scores(ids, ceilings, pool.avoid, pool.neutral)


def sample_trials(giver, pool, split, row):
    rng = np.random.default_rng([SEED, int(split == "test"), row])
    return pool.draw(rng, max(BUDGETS), repeats=REPEATS)


def nll(prob, eligible):
    # A common evaluation-only lapse makes finite simulations comparable.
    return float(-np.log((1-LAPSE)*prob + LAPSE/eligible))


def fit(giver, boards):
    loss = defaultdict(list)
    base = giver.base
    for row, board in enumerate(boards, 1):
        ref = base.clue_index.get(board.reference, -1)
        full = base.prepare(board)
        if ref not in full.order:
            continue
        fs = base.full_scores(full.order, full.ceiling[full.order], full.avoid, full.neutral)
        pool = giver.pool(board)
        samples = sample_trials(giver, pool, "val", row)[:, :DEFAULT_BUDGET]
        ids, _, scores = ranked_trials(giver, pool, samples)
        for beta in BETAS:
            local_p = np.mean((softmax(scores, beta)*(ids == ref)).sum(axis=1))
            full_p = softmax(fs, beta)[full.order == ref].item()
            for model, p in (("sample-softmax", local_p), ("full-softmax", full_p)):
                loss[model, beta].append(nll(p, len(fs)))
    sweep = [dict(model=m, beta=b, covered=len(v), mean_nll=float(np.mean(v)))
             for (m,b), v in loss.items()]
    selected = {m: min(BETAS, key=lambda b: (np.mean(loss[m,b]), b))
                for m in ("sample-softmax", "full-softmax")}
    return selected, sweep


def evaluate(giver, boards, split, betas):
    results = []
    base = giver.base
    for row, board in enumerate(boards, 1):
        pool = giver.pool(board)
        trials = sample_trials(giver, pool, split, row)
        ref = base.clue_index.get(board.reference, -1)
        full = base.prepare(board)
        full_scores = base.full_scores(full.order, full.ceiling[full.order], full.avoid, full.neutral)
        optimum = full_scores.max()
        covered = ref in full.order

        def record(model, budget, p, recalled, candidates, checked, score):
            results.append(dict(split=split, row=row, targets="|".join(board.targets),
                                target_count=len(board.targets), reference=board.reference, model=model,
                                budget=budget, local_pool=len(pool.ids), eligible=len(full.order),
                                candidates=candidates, full_checks=checked, reference_retrieved=recalled,
                                expected_match=p, mean_score_loss=max(0., optimum-score),
                                covered_nll=nll(p,len(full.order)) if covered else ""))

        for tol in (0, 0.5):
            clue, score, checks = base.search(full, tol)
            record(f"full-threshold-{tol}", "", float(clue==board.reference), int(covered),
                   len(full.order), checks, score)
        probs = softmax(full_scores, betas["full-softmax"])
        record("full-softmax", "", probs[full.order==ref].sum(), int(covered), len(full.order),
               len(full.order), probs @ full_scores)
        for budget in BUDGETS:
            ids, ceilings, scores = ranked_trials(giver, pool, trials[:, :budget])
            width = ids.shape[1]
            recalled = (ids == ref).any(axis=1).mean()
            winners = scores.argmax(axis=1)
            runs = np.arange(REPEATS)
            best = scores[runs, winners]
            record("sample-max", budget, (ids[runs,winners] == ref).mean(), recalled,
                   width, width, best.mean())
            p = softmax(scores, betas["sample-softmax"])
            record("sample-softmax", budget, ((ids == ref)*p).sum(axis=1).mean(), recalled,
                   width, width, (scores*p).sum(axis=1).mean())
            decisions = [base.search_ranked(i, c, pool.avoid, pool.neutral, .5)
                         for i,c in zip(ids, ceilings)]
            selected, utils, counts = zip(*decisions)
            if np.max(best-utils) > .5 + 1e-12:
                raise AssertionError("Local stopping guarantee failed")
            record("sample-threshold", budget, np.mean([c==board.reference for c in selected]),
                   recalled, width, np.mean(counts), np.mean(utils))
    return results


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    giver = SampledGiver(ClueGiver(load_split("train")))
    val = load_split("val")
    betas, sweep = fit(giver, val)
    write("validation_fit.csv", sweep)
    rows = evaluate(giver, val, "val", betas) + evaluate(giver, load_split("test"), "test", betas)
    write("turns.csv", rows)
    groups = defaultdict(list)
    for r in rows:
        for bucket in ("all", "single" if r["target_count"] == 1 else "multi"):
            groups[r["split"], bucket, r["model"], r["budget"]].append(r)
    summary = []
    for (split, bucket, model, budget), group in groups.items():
        record = dict(split=split, subset=bucket, model=model, budget=budget, turns=len(group))
        for field in ("expected_match", "reference_retrieved", "candidates", "full_checks",
                      "mean_score_loss", "local_pool", "covered_nll"):
            values = [r[field] for r in group if r[field] != ""]
            record[field] = np.mean(values)
        record["covered_turns"] = sum(r["covered_nll"] != "" for r in group)
        summary.append(record)
    write("summary.csv", summary)
    print("Validation-selected inverse temperatures:", betas)
    for r in summary:
        if r["split"]=="test" and r["subset"]=="all" and r["budget"] in ("", DEFAULT_BUDGET):
            print(r)


if __name__ == "__main__":
    main()
