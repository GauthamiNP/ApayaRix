"""Command line: python -m apayarix train | score"""

import argparse

import pandas as pd

from .pipeline import load_model, score, train


def rate(text):
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def main():
    parser = argparse.ArgumentParser(prog="apayarix", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="download the data, compare the methods, save the best")
    t.add_argument("--data", default="data/creditcard.csv")
    t.add_argument("--results", default="results")
    t.add_argument("--alert-rate", type=rate, default=0.002, help="share of transactions to flag")
    s = sub.add_parser("score", help="score a CSV of transactions")
    s.add_argument("input")
    s.add_argument("--output", default="scored.csv")
    s.add_argument("--alert-rate", type=rate)
    s.add_argument("--quickstart", default="results/quickstart.npz", help="used if nothing is trained")
    for p in (t, s):
        p.add_argument("--model", default="models/apayarix.joblib")
    args = parser.parse_args()

    if args.command == "train":
        train(args.data, args.model, args.results, args.alert_rate)
    else:
        bundle = load_model(args.model, args.quickstart)
        scored = score(bundle, pd.read_csv(args.input), args.alert_rate)
        scored.to_csv(args.output, index=False)
        print(f"{scored['alert'].sum()} of {len(scored)} transactions flagged. Saved {args.output}")


if __name__ == "__main__":
    main()
