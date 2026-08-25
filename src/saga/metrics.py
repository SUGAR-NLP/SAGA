from __future__ import annotations

import math


def dcg_at_k(relevances: list[int], k: int) -> float:
    return sum(
        (2**relevance - 1) / math.log2(index + 2)
        for index, relevance in enumerate(relevances[:k])
        if relevance > 0
    )


def metric_for_query(metric: str, qrels: dict[str, int], ranked: list[str]) -> float:
    metric = metric.lower()
    positives = {docid for docid, relevance in qrels.items() if relevance > 0}
    if not positives:
        return 0.0
    if metric == "mrr":
        return next((1.0 / rank for rank, docid in enumerate(ranked, start=1) if docid in positives), 0.0)
    if metric.startswith("ndcg@"):
        k = int(metric.split("@", maxsplit=1)[1])
        actual = [qrels.get(docid, 0) for docid in ranked[:k]]
        ideal = sorted(qrels.values(), reverse=True)
        denominator = dcg_at_k(ideal, k)
        return dcg_at_k(actual, k) / denominator if denominator else 0.0
    if metric.startswith("hit@"):
        k = int(metric.split("@", maxsplit=1)[1])
        return float(any(docid in positives for docid in ranked[:k]))
    if metric.startswith("recall@"):
        k = int(metric.split("@", maxsplit=1)[1])
        return sum(docid in positives for docid in ranked[:k]) / len(positives)
    raise ValueError(f"Unsupported metric: {metric}")


def per_query_scores(
    qrels: dict[str, dict[str, int]],
    run: dict[str, list[str]],
    metric: str,
) -> dict[str, float]:
    return {
        qid: metric_for_query(metric, relevance, run.get(qid, []))
        for qid, relevance in qrels.items()
        if any(value > 0 for value in relevance.values())
    }


def evaluate(
    qrels: dict[str, dict[str, int]],
    run: dict[str, list[str]],
    metrics: tuple[str, ...] = (
        "ndcg@10",
        "mrr",
        "hit@1",
        "hit@5",
        "hit@10",
        "hit@50",
        "hit@100",
        "recall@1",
        "recall@5",
        "recall@10",
        "recall@50",
        "recall@100",
    ),
) -> dict[str, float | int]:
    output: dict[str, float | int] = {}
    valid_qids = [
        qid for qid, relevance in qrels.items() if any(value > 0 for value in relevance.values())
    ]
    output["num_eval_qids"] = len(valid_qids)
    for metric in metrics:
        scores = per_query_scores(qrels, run, metric)
        output[metric] = sum(scores.values()) / len(scores) if scores else 0.0
    return output

