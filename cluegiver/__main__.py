import argparse

import numpy as np

from .model import Board, ClueGiver, load_split
from .rsa import RSAGiver, DEFAULT_SCALE
from .rsa_speakers import DEFAULT_FLOOR, DEFAULT_SPEAKER_BETA, GLOBAL, SPEAKERS, RSATurn
from .sampling import DEFAULT_BETA, DEFAULT_BUDGET, MODELS, SampledGiver


def main():
    parser = argparse.ArgumentParser(description="Generate a clue using the training split.")
    parser.add_argument("--model", choices=("original", "rsa", *MODELS, *SPEAKERS), default="original")
    parser.add_argument("--targets", nargs="+", required=True, type=str.casefold)
    parser.add_argument("--avoid", nargs="*", default=[], type=str.casefold)
    parser.add_argument("--neutral", nargs="*", default=[], type=str.casefold)
    parser.add_argument("--tolerance", type=float, help="Allowed utility gap; defaults to 0 for original/RSA and 0.5 for sample-threshold")
    parser.add_argument("--sample-size", type=int, help=f"Retrieval budget (default {DEFAULT_BUDGET}). RSA draws with replacement.")
    parser.add_argument("--seed", type=int, help="Reproduce a sampled decision")
    parser.add_argument("--beta", type=float, help=f"Speaker inverse temperature (RSA default {DEFAULT_SPEAKER_BETA}, sample-softmax default {DEFAULT_BETA})")
    parser.add_argument("--proposal-floor", type=float, help=f"Uniform retrieval mixture for sampled RSA (default {DEFAULT_FLOOR})")
    parser.add_argument("--clue-probability", type=str.casefold, metavar="WORD", help="Report the RSA probability of a particular clue")
    parser.add_argument("--repeats", type=int, help="Monte Carlo replicates for sampled RSA clue probability (default 512)")
    parser.add_argument("--show-sample", action="store_true", help="List the retrieved clues in draw order")
    args = parser.parse_args()
    sampled = args.model in (*MODELS, *SPEAKERS[1:])
    if not sampled and (args.sample_size is not None or args.show_sample):
        parser.error("--sample-size and --show-sample require a sampled model.")
    if args.seed is not None and not (sampled or args.model == GLOBAL):
        parser.error("--seed requires a probabilistic or sampled model.")
    if args.beta is not None and args.model not in ("sample-softmax", *SPEAKERS):
        parser.error("--beta requires sample-softmax or a probabilistic RSA speaker.")
    if args.tolerance is not None and args.model not in ("original", "rsa", "sample-threshold"):
        parser.error("--tolerance applies to original, rsa, or sample-threshold.")
    if args.clue_probability is not None and args.model not in SPEAKERS:
        parser.error("--clue-probability requires a probabilistic RSA speaker.")
    if args.proposal_floor is not None and args.model not in SPEAKERS[1:]:
        parser.error("--proposal-floor applies to the sampled RSA speakers.")
    if args.repeats is not None and (args.model not in SPEAKERS[1:] or args.clue_probability is None):
        parser.error("--repeats requires a sampled RSA clue probability.")
    if args.show_sample and args.clue_probability is not None:
        parser.error("Use --show-sample when generating a clue.")

    model = ClueGiver(load_split("train"))
    board = Board(tuple(args.targets), tuple(args.avoid), tuple(args.neutral))
    try:
        if args.model in SPEAKERS:
            turn = RSATurn(RSAGiver(model, DEFAULT_SCALE), board,
                           DEFAULT_SPEAKER_BETA if args.beta is None else args.beta,
                           DEFAULT_FLOOR if args.proposal_floor is None else args.proposal_floor)
            budget = DEFAULT_BUDGET if args.sample_size is None else args.sample_size
            rng = np.random.default_rng(args.seed)
            if args.clue_probability is not None:
                repeats = 512 if args.repeats is None else args.repeats
                log_p = turn.log_probability(args.clue_probability, args.model, budget=budget,
                                             repeats=repeats, rng=rng)
                detail = "exact" if args.model == GLOBAL or budget == 1 or np.isneginf(log_p) else f"Monte Carlo, {repeats} replicates"
                print(f"{args.clue_probability}   (probability {np.exp(log_p):.8g}, log probability {log_p:.8g}, {detail})")
                return
            cid, ids = turn.generate(args.model, rng, budget)
            if args.show_sample:
                print("Sample:", ", ".join(model.clues[i] for i in ids))
            detail = f"{len(ids)} eligible clues" if args.model == GLOBAL else f"{len(ids)} draws, {len(set(ids))} distinct clues"
            print(f"{model.clues[cid]} {len(board.targets)}   ({args.model}, {detail})")
            return
        elif args.model in MODELS:
            sampler = SampledGiver(model)
            pool = sampler.pool(board)
            rng = np.random.default_rng(args.seed)
            budget = DEFAULT_BUDGET if args.sample_size is None else args.sample_size
            ids = pool.draw(rng, budget)[0]
            clue, score, checked = sampler.choose(pool, ids, args.model, rng,
                                                  .5 if args.tolerance is None else args.tolerance,
                                                  DEFAULT_BETA if args.beta is None else args.beta)
            detail = f"{len(pool.ids)} related, {len(ids)} sampled, {checked} fully checked"
            if args.show_sample:
                print("Sample:", ", ".join(model.clues[i] for i in ids))
        else:
            giver = RSAGiver(model, DEFAULT_SCALE) if args.model == "rsa" else model
            space = giver.prepare(board)
            clue, score, checked = giver.search(space, 0 if args.tolerance is None else args.tolerance)
            detail = f"checked {checked}/{len(space.order)} clues"
    except ValueError as exc:
        parser.error(str(exc))
    print(f"{clue} {len(args.targets)}   (score {score:.4f}, {detail})")


if __name__ == "__main__":
    main()
