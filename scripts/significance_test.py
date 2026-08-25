#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from saga.io import load_qrels, load_ranked_run
from saga.metrics import per_query_scores
from saga.statistics import bootstrap_mean_ci, sign_flip_pvalue


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired retrieval significance tests.")
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--run-a", required=True)
    parser.add_argument("--run-b", required=True)
    parser.add_argument("--metrics", nargs="+", default=["ndcg@10", "mrr", "hit@50", "recall@50"])
    parser.add_argument("--permutations", type=int, default=50000)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    qrels = load_qrels(args.qrels)
    run_a = load_ranked_run(args.run_a)
    run_b = load_ranked_run(args.run_b)
    output = {}
    for metric in args.metrics:
        scores_a = per_query_scores(qrels, run_a, metric)
        scores_b = per_query_scores(qrels, run_b, metric)
        common = sorted(set(scores_a) & set(scores_b))
        differences = [scores_a[qid] - scores_b[qid] for qid in common]
        low, high = bootstrap_mean_ci(differences, args.bootstrap_samples, args.seed)
        output[metric] = {
            "num_queries": len(common),
            "delta": sum(differences) / len(differences),
            "p_value": sign_flip_pvalue(differences, args.permutations, args.seed),
            "bootstrap_95_ci": [low, high],
        }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
