#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from saga.frames import document_id, linearize_aaf, linearize_caf, raw_document_text, raw_query_text
from saga.io import read_jsonl, write_run
from saga.retrieval import (
    RAW_INSTRUCTION,
    STRUCTURED_INSTRUCTION,
    DenseEncoder,
    detailed_instruction,
    exact_search,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run exact full-corpus dense retrieval.")
    parser.add_argument("--queries", required=True)
    parser.add_argument("--documents", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--query-view", choices=("raw", "caf"), default="raw")
    parser.add_argument("--document-view", choices=("raw", "aaf"), default="raw")
    parser.add_argument("--include-history", action="store_true")
    parser.add_argument("--instruction", default=None)
    parser.add_argument("--instruction-config", help="Dataset JSON for query instructions only.")
    parser.add_argument("--prefer-document-name", action="store_true")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    query_rows = read_jsonl(args.queries)
    document_rows = read_jsonl(args.documents)
    query_ids = [str(row["qid"]) for row in query_rows]
    document_ids = [document_id(row, prefer_name=args.prefer_document_name) for row in document_rows]
    if any(not value for value in document_ids):
        raise ValueError("Every document must contain an id or name")
    if len(set(document_ids)) != len(document_ids):
        raise ValueError("Document identifiers must be unique")

    query_texts = [
        linearize_caf(row) if args.query_view == "caf" else raw_query_text(row, args.include_history)
        for row in query_rows
    ]
    document_texts = [
        linearize_aaf(row) if args.document_view == "aaf" else raw_document_text(row)
        for row in document_rows
    ]
    raw = args.query_view == "raw" and args.document_view == "raw"
    default_instruction = RAW_INSTRUCTION if raw else STRUCTURED_INSTRUCTION
    if args.instruction_config:
        config = json.loads(Path(args.instruction_config).read_text(encoding="utf-8"))
        key = "raw_query_instruction" if raw else "structured_query_instruction"
        default_instruction = config[key]
        if not isinstance(default_instruction, str) or not default_instruction.strip():
            raise ValueError(f"Invalid {key} in {args.instruction_config}")
    instruction = args.instruction or default_instruction
    print(f"Query instruction: {instruction!r}", flush=True)
    instructed_queries = [detailed_instruction(instruction, text) for text in query_texts]

    encoder = DenseEncoder(
        args.model,
        device=args.device,
        use_fp16=args.fp16,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    document_embeddings = encoder.encode(document_texts)
    query_embeddings = encoder.encode(instructed_queries)
    run = exact_search(query_embeddings, document_embeddings, query_ids, document_ids, args.top_k)
    write_run(run, args.output, top_k=args.top_k)
    print(f"Wrote {len(run)} query rankings to {args.output}")


if __name__ == "__main__":
    main()
