import argparse
from .model import Board, ClueGiver, load_split


def main():
    parser = argparse.ArgumentParser(description="Generate a clue using the training split.")
    parser.add_argument("--targets", nargs="+", required=True, type=str.casefold)
    parser.add_argument("--avoid", nargs="*", default=[], type=str.casefold)
    parser.add_argument("--neutral", nargs="*", default=[], type=str.casefold)
    parser.add_argument("--tolerance", type=float, default=0, help="0 = exact, up to 2 score points")
    args = parser.parse_args()
    model = ClueGiver(load_split("train"))
    try:
        space = model.prepare(Board(tuple(args.targets), tuple(args.avoid), tuple(args.neutral)))
        clue, score, checked = model.search(space, args.tolerance)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"{clue} {len(args.targets)}   (score {score:.4f}, checked {checked}/{len(space.order)} clues)")


if __name__ == "__main__":
    main()
