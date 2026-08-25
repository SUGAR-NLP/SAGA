#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict

from saga.io import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build user-only conversational histories from LexRAG query JSONL."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    conversations: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(args.input):
        for field in ("qid", "conv_id", "turn_index", "query"):
            if field not in row:
                raise ValueError(f"Missing required LexRAG field: {field}")
        conversations[str(row["conv_id"])].append(row)

    output = []
    for rows in conversations.values():
        rows.sort(key=lambda row: int(row["turn_index"]))
        history: list[str] = []
        seen_turns: set[int] = set()
        for row in rows:
            turn = int(row["turn_index"])
            if turn in seen_turns:
                raise ValueError(f"Duplicate turn_index={turn} in conv_id={row['conv_id']}")
            seen_turns.add(turn)
            output.append(
                {
                    "qid": str(row["qid"]),
                    "conv_id": row["conv_id"],
                    "turn_index": turn,
                    "type": row.get("type", row.get("case_type", "")),
                    "history_queries": list(history),
                    "query": str(row["query"]),
                }
            )
            history.append(str(row["query"]))
    output.sort(key=lambda row: (str(row["conv_id"]), row["turn_index"]))
    write_jsonl(output, args.output)
    print(f"Wrote {len(output)} queries with user-only history to {args.output}")


if __name__ == "__main__":
    main()
