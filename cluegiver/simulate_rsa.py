"""Section 3: generate labeled synthetic clue choices on a common training-board design."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .model import Board, ClueGiver, DATA, load_split
from .rsa import DEFAULT_SCALE, RSAGiver
from .rsa_speakers import DEFAULT_FLOOR, GLOBAL, IMPORTANCE, LOCAL, RSATurn, SPEAKERS


BETAS = (1, 3, 6, 10)
BUDGETS = (1, 3, 10, 30, 100)
CONDITIONS = [(method, beta, budget) for method in SPEAKERS for beta in BETAS
              for budget in ((None,) if method == GLOBAL else BUDGETS)]
METRICS = ("outside_local_pool", "most_retrievable", "utility_gap")
DEFAULT_OUTPUT = DATA.parents[1] / "reports" / "rsa_simulation"


def select_boards(train, count, rng):
    # Ignore within-category word order and the recorded clue when deduplicating.
    unique = {}
    for row, board in enumerate(train, start=1):
        key = tuple(tuple(sorted(words)) for words in (board.targets, board.avoid, board.neutral))
        unique.setdefault(key, row)
    if not 1 <= count <= len(unique):
        raise ValueError(f"Choose between 1 and {len(unique)} distinct boards.")
    rows = rng.choice(list(unique.values()), size=count, replace=False)
    return sorted(map(int, rows)), len(unique)


def write_csv(path, fields, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def simulate(train, rows, seed, repeats, output):
    giver = RSAGiver(ClueGiver(train), DEFAULT_SCALE)
    boards = []
    # Each replicate is one complete synthetic dataset for a known condition.
    totals = np.zeros((len(CONDITIONS), repeats, len(METRICS)))
    with (output / "choices.csv.gz").open("wb") as raw, gzip.GzipFile(
        filename="", fileobj=raw, mode="wb", mtime=0
    ) as compressed, io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("train_row", "speaker", "beta", "budget", "replicate", "synthetic_clue"))
        for row in rows:
            source = train[row - 1]
            board = Board(source.targets, source.avoid, source.neutral)
            turns = {beta: RSATurn(giver, board, beta=beta) for beta in BETAS}
            turn = turns[BETAS[0]]
            pool = turn.pool
            valid_utility = giver.candidate_utilities(turn.valid, pool.targets, pool.avoid, pool.neutral)
            gap = np.full(len(turn.q), np.nan)
            gap[turn.valid] = valid_utility.max() - valid_utility
            outside = np.ones(len(turn.q), dtype=bool)
            outside[pool.ids] = False
            most_retrievable = turn.q == turn.q.max()
            boards.append(dict(train_row=row, targets=json.dumps(board.targets), avoid=json.dumps(board.avoid),
                               neutral=json.dumps(board.neutral), eligible=len(turn.valid), local=len(pool.ids)))
            for index, (method, beta, budget) in enumerate(CONDITIONS):
                turn = turns[beta]
                rng = np.random.default_rng([seed, 1, row, SPEAKERS.index(method), beta, budget or 0])
                if method == GLOBAL:
                    # The same categorical draw as generate(), with one normalization per board.
                    choices = rng.choice(turn.valid, size=repeats, p=np.exp(turn.exact_log_probs()))
                else:
                    choices = [turn.generate(method, rng, budget)[0] for _ in range(repeats)]
                totals[index] += np.column_stack((outside[choices], most_retrievable[choices], gap[choices]))
                writer.writerows((row, method, beta, budget or "all", rep, giver.base.clues[cid])
                                 for rep, cid in enumerate(choices, start=1))
    write_csv(output / "boards.csv", boards[0].keys(), boards)
    summary = []
    for condition, replicates in zip(CONDITIONS, totals / len(rows)):
        method, beta, budget = condition
        record = dict(speaker=method, beta=beta, budget=budget or "all", boards=len(rows), replicates=repeats)
        for metric, values in zip(METRICS, replicates.T):
            record[metric] = float(values.mean())
            record[metric + "_mcse"] = float(values.std(ddof=1) / np.sqrt(repeats))
        summary.append(record)
    write_csv(output / "summary.csv", summary[0].keys(), summary)
    return summary


def draw_figure(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    styles = {GLOBAL: ("Exact global", "#343434"), LOCAL: ("Local sampling", "#166b8b"),
              IMPORTANCE: ("Importance-sampled", "#af5028")}
    for ax, metric, title in zip(axes, METRICS[:2], ("Clue outside the local pool", "Most retrievable clue chosen")):
        for method in SPEAKERS:
            label, color = styles[method]
            data = [r for r in summary if r["speaker"] == method and r["beta"] == 3]
            if method == GLOBAL:
                ax.axhline(data[0][metric], color=color, linestyle="--", label=label)
            else:
                ax.errorbar(BUDGETS, [r[metric] for r in data],
                            yerr=[2 * r[metric + "_mcse"] for r in data], marker="o",
                            color=color, capsize=2, label=label)
        ax.set(xscale="log", xticks=BUDGETS, xticklabels=BUDGETS, xlabel="Candidate draws (M)",
               title=title, ylim=(-.025, 1.025))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.25)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Share of synthetic choices")
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("Clue choices at speaker inverse temperature β = 3")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boards", default=300, type=int)
    parser.add_argument("--replicates", default=20, type=int)
    parser.add_argument("--seed", default=20261130, type=int)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.replicates < 2 or args.seed < 0:
        parser.error("Use at least two replicates and a nonnegative seed.")
    train = load_split("train")
    try:
        rows, unique = select_boards(train, args.boards, np.random.default_rng([args.seed, 0]))
    except ValueError as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temp:
        stage = Path(temp)
        summary = simulate(train, rows, args.seed, args.replicates, stage)
        draw_figure(summary, stage / "predictions.png")
        code = Path(__file__).resolve().parent
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=code, text=True,
                                capture_output=True, check=False)
        config = dict(process="Section 3 · Simulate model and experiment", split="train",
                      train_sha256=digest(DATA / "train.csv"), train_rows=len(train), unique_boards=unique,
                      git_head=commit.stdout.strip() or None,
                      source_sha256={p: digest(code / p) for p in (
                          "model.py", "rsa.py", "rsa_speakers.py", "sampling.py", "simulate_rsa.py")},
                      seed=args.seed, boards=len(rows), target_counts=dict(sorted(Counter(
                          len(train[row - 1].targets) for row in rows).items())),
                      betas=BETAS, finite_budgets=BUDGETS, speakers=SPEAKERS, conditions=len(summary),
                      listener_scale=DEFAULT_SCALE, proposal_floor=DEFAULT_FLOOR, replicates=args.replicates,
                      choices=len(rows) * len(summary) * args.replicates, numpy=np.__version__,
                      python=platform.python_version())
        (stage / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for file in stage.iterdir():
            file.replace(args.output / file.name)
    print(f"Section 3 complete. Generated {config['choices']:,} choices in {args.output}")


if __name__ == "__main__":
    main()
