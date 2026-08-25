#!/usr/bin/env python3
from __future__ import annotations

import argparse

import jieba
from rank_bm25 import BM25Okapi

from saga.frames import document_id, raw_document_text, raw_query_text
from saga.io import read_jsonl, write_run


def tokenize(text: str) -> list[str]:
    return [token.strip() for token in jieba.lcut(text) if token.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-corpus BM25 retrieval with jieba.")
    parser.add_argument("--queries", required=True)
    parser.add_argument("--documents", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--include-history", action="store_true")
    parser.add_argument("--prefer-document-name", action="store_true")
    parser.add_argument("--top-k", type=int, default=100)
    args = parser.parse_args()

    query_rows = read_jsonl(args.queries)
    document_rows = read_jsonl(args.documents)
    document_ids = [
        document_id(row, prefer_name=args.prefer_document_name) for row in document_rows
    ]
    documents = [tokenize(raw_document_text(row)) for row in document_rows]
    index = BM25Okapi(documents)
    run: dict[str, dict[str, float]] = {}
    for row in query_rows:
        qid = str(row["qid"])
        scores = index.get_scores(tokenize(raw_query_text(row, args.include_history)))
        ranked = sorted(range(len(scores)), key=lambda index_value: scores[index_value], reverse=True)
        run[qid] = {
            document_ids[index_value]: float(scores[index_value])
            for index_value in ranked[: args.top_k]
        }
    write_run(run, args.output, top_k=args.top_k)
    print(f"Wrote {len(run)} BM25 query rankings to {args.output}")


if __name__ == "__main__":
    main()
