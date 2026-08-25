#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from saga.frames import normalize_caf
from saga.io import extract_json_object, read_jsonl
from saga.llm import ChatGenerator, history_block, load_prompt, render_template


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Case Applicability Frames (CAFs).")
    parser.add_argument("--queries", required=True, help="Input query JSONL file.")
    parser.add_argument("--output", required=True, help="Output CAF JSONL file.")
    parser.add_argument("--system-prompt", default=ROOT / "prompts/caf_system.txt")
    parser.add_argument("--user-prompt", default=ROOT / "prompts/caf_user.txt")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.queries)
    if args.limit > 0:
        rows = rows[: args.limit]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed: set[str] = set()
    if output.exists() and not args.overwrite:
        completed = {str(row["qid"]) for row in read_jsonl(output) if "qid" in row}
    elif args.overwrite:
        output.write_text("", encoding="utf-8")

    generator = ChatGenerator(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        temperature=args.temperature,
        max_retries=args.max_retries,
    )
    system_prompt = load_prompt(args.system_prompt)
    user_template = load_prompt(args.user_prompt)
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    processed = 0
    started = time.perf_counter()

    with output.open("a", encoding="utf-8") as stream:
        for row in rows:
            qid = str(row.get("qid", "")).strip()
            if not qid:
                raise ValueError("Every query row must contain a non-empty qid")
            if qid in completed:
                continue
            case_type = str(row.get("case_type", row.get("type", "未知"))).strip() or "未知"
            user_prompt = render_template(
                user_template,
                {
                    "case_type": case_type,
                    "history_queries_block": history_block(row.get("history_queries", [])),
                    "current_query": str(row.get("query", "")).strip(),
                },
            )
            text, usage = generator.generate(system_prompt, user_prompt)
            caf = normalize_caf(extract_json_object(text), fallback_case_type=case_type)
            record = dict(row)
            record["qid"] = qid
            record["caf"] = caf
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            processed += 1
            for key in totals:
                totals[key] += usage[key]

    elapsed = time.perf_counter() - started
    print(json.dumps({"generated": processed, "elapsed_seconds": elapsed, **totals}, indent=2))


if __name__ == "__main__":
    main()
