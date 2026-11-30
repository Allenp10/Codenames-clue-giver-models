"""Compare the RSA speaker and existing clue giver on identical board inputs."""
from dataclasses import replace
from pathlib import Path
from statistics import mean

from .compare_search import review_forms
from cluegiver.evaluate import write_csv
from cluegiver.model import ClueGiver, load_split
from cluegiver.rsa import RSAGiver


OUT = Path(__file__).resolve().parents[1] / "reports" / "rsa"
SCALES = (1, 2, 4, 8, 16)


def select_scale(model, validation):
    sweep = []
    for scale in SCALES:
        rsa = RSAGiver(model, scale)
        hits = sum(rsa.exhaustive(rsa.prepare(b))[0] == b.reference for b in validation)
        sweep.append(dict(scale=scale, turns=len(validation), reference_matches=hits))
    # Ties go to the smaller scale.
    return max(sweep, key=lambda r: r["reference_matches"])["scale"], sweep


def evaluate(model, rsa, split, boards):
    rows = []
    for i, b in enumerate(boards, 1):
        space = model.prepare(b)
        speaker_board = rsa.prepare(b, space)
        rsa_clue, rsa_opt = rsa.exhaustive(speaker_board)
        original, _ = model.exhaustive(space)
        policies = {}
        for tol in (0, 0.05, 0.5):
            clue, score, checked = rsa.search(speaker_board, tol)
            if not -1e-10 <= rsa_opt - score <= tol + 1e-10 or (tol == 0 and clue != rsa_clue):
                raise AssertionError(f"RSA search disagrees with oracle at {split}:{i}, tol={tol}")
            policies[f"RSA {tol}"] = (clue, checked)
            clue, _, checked = model.search(space, tol)
            policies[f"original {tol}"] = (clue, checked)
        fixed, _ = model.exhaustive(replace(space, order=space.order[:2]))
        policies["fixed 2"] = (fixed, min(2, len(space.order)))
        for policy, (clue, checked) in policies.items():
            if clue in b.targets + b.avoid + b.neutral or not clue.isalpha():
                raise AssertionError(f"Ineligible clue at {split}:{i}")
            rows.append(dict(split=split, row=i, targets="|".join(b.targets), target_count=len(b.targets),
                             policy=policy, clue=clue, reference=b.reference, original_exact=original,
                             rsa_exact=rsa_clue, checked=checked, eligible=len(space.order)))
    return rows


def main():
    model = ClueGiver(load_split("train"))
    validation = load_split("val")
    scale, sweep = select_scale(model, validation)
    rsa = RSAGiver(model, scale)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "validation_scales.csv", sweep)
    test = load_split("test")
    rows = evaluate(model, rsa, "val", validation) + evaluate(model, rsa, "test", test)
    pairs = [(r["row"], test[r["row"]-1], r["original_exact"], r["clue"]) for r in rows
             if r["split"] == "test" and r["policy"] == "RSA 0" and r["clue"] != r["original_exact"]]
    review_forms(pairs, OUT, labels=("original exact", "RSA exact"), prefix="rsa-")
    write_csv(OUT / "predictions.csv", rows)
    summary = []
    for split in ("val", "test"):
        for policy in dict.fromkeys(r["policy"] for r in rows):
            group = [r for r in rows if r["split"] == split and r["policy"] == policy]
            for label, subset in (("all", group), ("single", [r for r in group if r["target_count"] == 1]),
                                  ("multi", [r for r in group if r["target_count"] > 1])):
                matches = sum(r["clue"] == r["reference"] for r in subset)
                summary.append(dict(split=split, policy=policy, subset=label, turns=len(subset),
                                    matches=matches, match_rate=matches/len(subset),
                                    same_as_original=sum(r["clue"] == r["original_exact"] for r in subset),
                                    same_as_rsa=sum(r["clue"] == r["rsa_exact"] for r in subset),
                                    mean_checked=mean(r["checked"] for r in subset)))
    write_csv(OUT / "summary.csv", summary)
    print("Validation sweep:", sweep, "selected:", scale)
    for r in summary:
        if r["split"] == "test" and r["subset"] == "all":
            print(r)


if __name__ == "__main__":
    main()
