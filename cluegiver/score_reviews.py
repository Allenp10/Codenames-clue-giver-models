"""Score two independently completed review ballots against the private key."""
import argparse
import json
from collections import Counter
from pathlib import Path

DEFAULT_KEY = Path(__file__).resolve().parents[1] / "reports" / "search_comparison" / "scoring_key.json"


def summarize(ballots, key):
    first, second = key['R1'].get('labels', ('exact', 'approximate'))
    votes = {}
    sizes = {}
    for ballot in ballots:
        reviewer = ballot['reviewer']
        if reviewer not in key or reviewer in votes:
            raise ValueError('Supply one ballot from each of the two different forms.')
        packet = key[reviewer]
        answers = packet['answers']
        if ballot['version'] != packet['version'] or set(ballot['votes']) != set(answers):
            raise ValueError(f'Incomplete or mismatched ballot for {reviewer}.')
        votes[reviewer] = {}
        for item, choice in ballot['votes'].items():
            if choice not in ('A', 'B', 'tie'):
                raise ValueError(f'Invalid choice for {item}.')
            pair = answers[item]
            row = pair['row']
            sizes[row] = pair['targets']
            votes[reviewer][row] = ('tie' if choice == 'tie' else
                                    'exact' if choice == pair['exact'] else 'approximate')
    if set(votes) != {'R1', 'R2'}:
        raise ValueError('Both reviewer ballots are required.')
    for group in ('all', 'single', 'multi'):
        rows = [r for r, size in sizes.items()
                if group == 'all' or (group == 'single') == (size == 1)]
        counts = Counter(v[r] for v in votes.values() for r in rows)
        agreed = sum(votes['R1'][r] == votes['R2'][r] for r in rows)
        print(f"{group}: {len(rows)} changed turns, {2*len(rows)} ratings; "
              f"{first} {counts['exact']}, {second} {counts['approximate']}, ties {counts['tie']}; "
              f"reviewers agreed on {agreed}/{len(rows)} turns.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ballots', type=Path, nargs=2)
    parser.add_argument('--key', type=Path, default=DEFAULT_KEY)
    args = parser.parse_args()
    try:
        summarize([json.loads(p.read_text()) for p in args.ballots],
                  json.loads(args.key.read_text()))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
