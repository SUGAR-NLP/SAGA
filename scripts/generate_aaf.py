#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from saga.frames import document_id, normalize_aaf
from saga.io import extract_json_object, read_jsonl
from saga.llm import ChatGenerator, load_prompt, render_template


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Article Applicability Frames (AAFs).")
    parser.add_argument("--laws", required=True, help="Input statute JSONL file.")
    parser.add_argument("--output", required=True, help="Output AAF JSONL file.")
    parser.add_argument("--system-prompt", default=ROOT / "prompts/aaf_system.txt")
    parser.add_argument("--user-prompt", default=ROOT / "prompts/aaf_user.txt")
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
    rows = read_jsonl(args.laws)
    if args.limit > 0:
        rows = rows[: args.limit]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed: set[str] = set()
    if output.exists() and not args.overwrite:
        completed = {document_id(row) for row in read_jsonl(output) if document_id(row)}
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
            docid = document_id(row)
            if not docid:
                raise ValueError("Every statute row must contain a non-empty id or name")
            if docid in completed:
                continue
            article_name = str(row.get("name", docid)).strip()
            user_prompt = render_template(
                user_template,
                {
                    "article_name": article_name,
                    "article_content": str(row.get("content", "") or "").strip(),
                },
            )
            text, usage = generator.generate(system_prompt, user_prompt)
            aaf = normalize_aaf(extract_json_object(text), article_name=article_name)
            record = dict(row)
            record["aaf"] = aaf
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            processed += 1
            for key in totals:
                totals[key] += usage[key]

    elapsed = time.perf_counter() - started
    print(json.dumps({"generated": processed, "elapsed_seconds": elapsed, **totals}, indent=2))


if __name__ == "__main__":
    main()
