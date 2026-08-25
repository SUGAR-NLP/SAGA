#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from saga.io import load_qrels, load_ranked_run
from saga.metrics import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a retrieval run.")
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["ndcg@10", "mrr", "hit@50", "recall@50", "hit@100", "recall@100"],
    )
    args = parser.parse_args()
    result = evaluate(
        load_qrels(args.qrels), load_ranked_run(args.run), metrics=tuple(args.metrics)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
