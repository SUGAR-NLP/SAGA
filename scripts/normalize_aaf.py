#!/usr/bin/env python3
from __future__ import annotations

import argparse

from saga.frames import normalize_aaf
from saga.io import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize an existing AAF JSONL cache.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = []
    for row in read_jsonl(args.input):
        record = dict(row)
        frame = row.get("aaf", row)
        record["aaf"] = normalize_aaf(frame, article_name=str(row.get("name", "")))
        output.append(record)
    write_jsonl(output, args.output)
    print(f"Wrote {len(output)} normalized AAFs to {args.output}")


if __name__ == "__main__":
    main()
