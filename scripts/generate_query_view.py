#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from saga.io import read_jsonl
from saga.llm import ChatGenerator, history_block, load_prompt, render_template


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate rewrite, summary, or HyDE query views.")
    parser.add_argument("--mode", choices=("rewrite", "summary", "hyde"), required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
    system_prompt = load_prompt(ROOT / f"prompts/{args.mode}_system.txt")
    user_template = load_prompt(ROOT / f"prompts/{args.mode}_user.txt")
    with output.open("a", encoding="utf-8") as stream:
        for row in read_jsonl(args.queries):
            qid = str(row.get("qid", "")).strip()
            if not qid or qid in completed:
                continue
            prompt = render_template(
                user_template,
                {
                    "case_type": str(row.get("case_type", row.get("type", "未知"))).strip()
                    or "未知",
                    "history_queries_block": history_block(row.get("history_queries", [])),
                    "current_query": str(row.get("query", "")).strip(),
                    "query": str(row.get("query", "")).strip(),
                },
            )
            generated, usage = generator.generate(system_prompt, prompt)
            record = {
                "qid": qid,
                "query": generated,
                "original_query": row.get("query", ""),
                "view": args.mode,
                "usage": usage,
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()


if __name__ == "__main__":
    main()
