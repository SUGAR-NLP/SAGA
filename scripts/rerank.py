#!/usr/bin/env python3
from __future__ import annotations

import argparse

from saga.frames import document_id, raw_document_text, raw_query_text
from saga.io import load_ranked_run, read_jsonl, write_run
from saga.reranking import DEFAULT_RERANK_INSTRUCTION, QwenReranker, format_pair


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank a first-stage candidate run.")
    parser.add_argument("--queries", required=True)
    parser.add_argument("--documents", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--instruction", default=DEFAULT_RERANK_INSTRUCTION)
    parser.add_argument("--candidate-top-k", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--prefer-document-name", action="store_true")
    args = parser.parse_args()

    queries = {str(row["qid"]): raw_query_text(row) for row in read_jsonl(args.queries)}
    documents = {
        document_id(row, prefer_name=args.prefer_document_name): raw_document_text(row)
        for row in read_jsonl(args.documents)
    }
    candidates = load_ranked_run(args.candidates)
    reranker = QwenReranker(
        args.model,
        device=args.device,
        use_fp16=args.fp16,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    output: dict[str, dict[str, float]] = {}
    for qid, ranked in candidates.items():
        if qid not in queries:
            continue
        docids = [docid for docid in ranked[: args.candidate_top_k] if docid in documents]
        pairs = [format_pair(args.instruction, queries[qid], documents[docid]) for docid in docids]
        output[qid] = dict(zip(docids, reranker.score(pairs)))
    write_run(output, args.output, top_k=args.candidate_top_k)
    print(f"Wrote {len(output)} reranked query rankings to {args.output}")


if __name__ == "__main__":
    main()
