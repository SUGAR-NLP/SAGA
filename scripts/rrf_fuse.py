#!/usr/bin/env python3
from __future__ import annotations

import argparse

from saga.io import load_ranked_run, write_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse retrieval runs with reciprocal rank fusion.")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--k", type=int, default=60)
    parser.add_argument("--top-k", type=int, default=100)
    args = parser.parse_args()
    if args.k < 0:
        parser.error("--k must be non-negative")

    fused: dict[str, dict[str, float]] = {}
    for path in args.runs:
        for qid, ranked in load_ranked_run(path).items():
            query_scores = fused.setdefault(qid, {})
            for rank, docid in enumerate(ranked, start=1):
                query_scores[docid] = query_scores.get(docid, 0.0) + 1.0 / (args.k + rank)
    write_run(fused, args.output, top_k=args.top_k)
    print(f"Wrote {len(fused)} RRF query rankings to {args.output}")


if __name__ == "__main__":
    main()
