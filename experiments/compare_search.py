"""Compare adaptive and fixed budgets and prepare the independent reviewer forms."""
import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean

from cluegiver.evaluate import write_csv
from cluegiver.model import ClueGiver, load_split

OUT = Path(__file__).resolve().parents[1] / "reports" / "search_comparison"


def benchmark(model, split):
    results, pairs = [], []
    for number, board in enumerate(load_split(split), 1):
        space = model.prepare(board)
        exact, optimum = model.exhaustive(space)
        policies = []
        for k in (1, 2, 3, 4):
            # Use the same full scorer and ranking as the exhaustive oracle.
            clue, score = model.exhaustive(replace(space, order=space.order[:k]))
            policies.append((f"fixed {k}", clue, score, k))
        for tolerance in (0, 0.05, 0.5):
            clue, score, checks = model.search(space, tolerance)
            policies.append((f"adaptive {tolerance}", clue, score, checks))
            if tolerance == 0:
                assert (clue, score) == (exact, optimum)
            elif split == "test" and tolerance == 0.5 and clue != exact:
                pairs.append((number, board, exact, clue))
        for policy, clue, score, checks in policies:
            results.append(dict(split=split, row=number, targets=len(board.targets),
                                policy=policy, clue=clue, checks=checks, loss=optimum-score,
                                agreement=int(clue == exact), reference_match=int(clue == board.reference)))
    return results, pairs


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for subset in ("all", "single" if r["targets"] == 1 else "multi"):
            groups[r["split"], subset, r["policy"]].append(r)
    totals = {}
    metrics = ("checks", "loss", "agreement", "reference_match")
    for (split, subset, policy), group in groups.items():
        totals[split, subset, policy] = dict(split=split, subset=subset, policy=policy,
                                            turns=len(group), **{k: mean(r[k] for r in group) for k in metrics})
    # Expected performance of an independent lottery between neighboring integer budgets.
    # Match effort within each reported split/subset, without selecting particular turns.
    for (split, subset, policy), adaptive in list(totals.items()):
        if not policy.startswith("adaptive"):
            continue
        budget = adaptive["checks"]
        low, high = math.floor(budget), math.ceil(budget)
        lower, upper = (totals[split, subset, f"fixed {k}"] for k in (low, high))
        p = budget - low
        name = "matched lottery for " + policy
        totals[split, subset, name] = dict(split=split, subset=subset, policy=name,
            turns=adaptive["turns"], **{k: (1-p)*lower[k]+p*upper[k] for k in metrics})
    return list(totals.values())


def review_forms(pairs, out=OUT, labels=("exact", "approximate"), prefix=""):
    rng = random.Random(81573)
    exact_on_left = [i % 2 == 0 for i in range(len(pairs))]
    rng.shuffle(exact_on_left)
    key = {}
    template = Path(__file__).with_name("review.html").read_text()
    for reviewer in ("R1", "R2"):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        items, answers = [], {}
        for j, i in enumerate(order, 1):
            number, board, exact, approx = pairs[i]
            left = exact_on_left[i] if reviewer == "R1" else not exact_on_left[i]
            item_id = f"{reviewer}-{j:02d}"
            items.append(dict(id=item_id, targets=board.targets, avoid=board.avoid, neutral=board.neutral,
                              A=exact if left else approx, B=approx if left else exact))
            answers[item_id] = dict(row=number, targets=len(board.targets), exact="A" if left else "B")
        version = hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16]
        payload = json.dumps(dict(reviewer=reviewer, version=version, items=items, prefix=prefix)).replace("<", "\\u003c")
        (out / f"{reviewer}.html").write_text(template.replace("__PAYLOAD__", payload))
        key[reviewer] = dict(version=version, answers=answers, labels=labels)
    (out / "scoring_key.json").write_text(json.dumps(key, indent=2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = ClueGiver(load_split("train"))
    val, _ = benchmark(model, "val")
    test, pairs = benchmark(model, "test")
    write_csv(OUT / "budget_turns.csv", val + test)
    summary = summarize(val + test)
    write_csv(OUT / "budget_summary.csv", summary)
    review_forms(pairs)
    for row in summary:
        if row['split'] == 'test' and row['subset'] == 'all':
            print(row)
    print(f"{len(pairs)} pairs per independent review form")


if __name__ == "__main__":
    main()
