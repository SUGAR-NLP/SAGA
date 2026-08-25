#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create conversation-level train, development, and test splits for LexRAG."
    )
    parser.add_argument("--dataset", required=True, help="Path to the released dataset.json file.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--dev-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.train_ratio <= 0 or args.dev_ratio < 0:
        raise ValueError("train-ratio must be positive and dev-ratio must be non-negative")
    if args.train_ratio + args.dev_ratio >= 1:
        raise ValueError("train-ratio + dev-ratio must be less than 1")

    with Path(args.dataset).open("r", encoding="utf-8") as stream:
        dataset = json.load(stream)
    if not isinstance(dataset, list):
        raise ValueError("LexRAG dataset.json must contain a JSON array")

    case_ids = [int(sample["id"]) for sample in dataset]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("LexRAG case identifiers must be unique")
    random.Random(args.seed).shuffle(case_ids)

    train_end = int(len(case_ids) * args.train_ratio)
    dev_end = train_end + int(len(case_ids) * args.dev_ratio)
    split_ids = {
        "train": set(case_ids[:train_end]),
        "dev": set(case_ids[train_end:dev_end]),
        "test": set(case_ids[dev_end:]),
    }
    case_to_split = {
        case_id: split for split, identifiers in split_ids.items() for case_id in identifiers
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    query_streams = {
        split: (output_dir / f"queries_{split}.jsonl").open("w", encoding="utf-8")
        for split in split_ids
    }
    qrel_streams = {
        split: (output_dir / f"qrels_{split}.tsv").open("w", encoding="utf-8")
        for split in split_ids
    }
    turn_counts = {split: 0 for split in split_ids}

    try:
        for sample in dataset:
            case_id = int(sample["id"])
            split = case_to_split[case_id]
            case_type = sample.get("type", "")
            for turn_index, turn in enumerate(sample.get("conversation", []), start=1):
                qid = f"{case_id}_{turn_index}"
                gold_articles = [str(value) for value in (turn.get("article", []) or [])]
                query_row = {
                    "qid": qid,
                    "conv_id": case_id,
                    "turn_index": turn_index,
                    "type": case_type,
                    "query": turn.get("user", ""),
                }
                query_streams[split].write(json.dumps(query_row, ensure_ascii=False) + "\n")
                for document_id in gold_articles:
                    qrel_streams[split].write(f"{qid}\t{document_id}\t1\n")
                turn_counts[split] += 1
    finally:
        for stream in [*query_streams.values(), *qrel_streams.values()]:
            stream.close()

    case_counts = {split: len(identifiers) for split, identifiers in split_ids.items()}
    print(json.dumps({"cases": case_counts, "turns": turn_counts}, indent=2))


if __name__ == "__main__":
    main()
