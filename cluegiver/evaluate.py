"""Run validation, select a tolerance, then evaluate once on the test split."""
import csv
import json
import statistics
from pathlib import Path
from time import perf_counter_ns

from .model import ClueGiver, load_split


OUT = Path(__file__).resolve().parents[1] / "reports" / "cluegiver"
GRID = (0.0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 2.0)
MEAN_LOSS_BUDGET = 0.01


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def evaluate(model, split):
    rows, explorer, oracle_times = [], [], []
    for number, board in enumerate(load_split(split), 1):
        start = perf_counter_ns()
        space = model.prepare(board)
        exact, optimum = model.exhaustive(space)
        oracle_times.append((perf_counter_ns() - start) / 1000)
        trace = []
        model.search(space, 0, trace)
        explorer.append(dict(row=number, targets=board.targets, avoid=board.avoid,
                             neutral=board.neutral, reference=board.reference,
                             eligible=len(space.order), trace=trace))
        # Rotate timing order to distribute warm-cache and first-call effects.
        offset = (number - 1) % len(GRID)
        for tolerance in GRID[offset:] + GRID[:offset]:
            start = perf_counter_ns()
            space = model.prepare(board)
            clue, score, checked = model.search(space, tolerance)
            elapsed_us = (perf_counter_ns() - start) / 1000
            loss = optimum - score
            if not -1e-12 <= loss <= tolerance + 1e-12 or (tolerance == 0 and clue != exact):
                raise AssertionError(f"Search guarantee failed on {split} row {number}")
            if clue in board.targets + board.avoid + board.neutral or not clue.isalpha():
                raise AssertionError(f"Invalid output on {split} row {number}")
            rows.append(dict(split=split, row=number, targets="|".join(board.targets),
                             target_count=len(board.targets), tolerance=tolerance, clue=clue,
                             reference=board.reference, reference_match=int(clue == board.reference),
                             exact_clue=exact, score=score, score_loss=loss, checked=checked,
                             eligible=len(space.order), elapsed_us=elapsed_us))
    return rows, explorer, statistics.median(oracle_times)


def summarize(rows):
    groups = []
    for tolerance in GRID:
        subset = [r for r in rows if r["tolerance"] == tolerance]
        groups.append(dict(split=subset[0]["split"], tolerance=tolerance, turns=len(subset),
                           mean_checked=statistics.mean(r["checked"] for r in subset),
                           exact_agreement=statistics.mean(r["clue"] == r["exact_clue"] for r in subset),
                           mean_loss=statistics.mean(r["score_loss"] for r in subset),
                           max_loss=max(r["score_loss"] for r in subset),
                           reference_match=statistics.mean(r["reference_match"] for r in subset),
                           median_us=statistics.median(r["elapsed_us"] for r in subset)))
    return groups


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    model = ClueGiver(load_split("train"))
    validation, _, val_us = evaluate(model, "val")
    summary = summarize(validation)
    # Prefer fewer full evaluations within budget, then the stricter tolerance on a tie.
    chosen = min((r for r in summary if r["mean_loss"] <= MEAN_LOSS_BUDGET),
                 key=lambda r: (r["mean_checked"], r["tolerance"]))["tolerance"]
    test, boards, test_us = evaluate(model, "test")
    summary.extend(summarize(test))
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "predictions.csv", validation + test)
    data = json.dumps(dict(boards=boards, defaultTolerance=chosen), separators=(",", ":"))
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    (OUT / "explorer.html").write_text(template.replace("__MODEL_DATA__", data.replace("<", "\\u003c")), encoding="utf-8")
    print(f"{len(model.clues)} eligible training clue types; selected tolerance {chosen}.")
    print(f"Exhaustive median including preparation (microseconds): validation {val_us:.1f}, test {test_us:.1f}")
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
