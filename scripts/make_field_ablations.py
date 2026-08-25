#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy

from saga.io import read_jsonl, write_jsonl


PRESETS = {
    "compact_rp": {
        "caf": ["legal_relations", "parties_roles", "procedural_stage"],
        "aaf": ["governed_relations", "target_subject", "target_subjects", "procedural_scope"],
    },
    "issue_fact": {
        "caf": ["dispute_issues", "core_facts"],
        "aaf": ["issue_tags", "prerequisites"],
    },
    "relation_subject": {
        "caf": ["legal_relations", "parties_roles"],
        "aaf": ["governed_relations", "target_subject", "target_subjects"],
    },
    "missing_evidence": {"caf": ["missing_facts"], "aaf": ["evidence_cues"]},
    "procedural": {"caf": ["procedural_stage"], "aaf": ["procedural_scope"]},
}


def blank(frame: dict, field: str) -> None:
    if field not in frame:
        return
    frame[field] = [] if isinstance(frame[field], list) else ""


def ablate(rows: list[dict], side: str, fields: list[str]) -> list[dict]:
    output = copy.deepcopy(rows)
    for row in output:
        frame = row.get(side, row)
        if not isinstance(frame, dict):
            raise ValueError(f"Expected {side} to be a JSON object")
        for field in fields:
            blank(frame, field)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Create CAF and AAF field-ablation views.")
    parser.add_argument("--preset", required=True, choices=sorted(PRESETS))
    parser.add_argument("--caf-input")
    parser.add_argument("--caf-output")
    parser.add_argument("--aaf-input")
    parser.add_argument("--aaf-output")
    args = parser.parse_args()
    preset = PRESETS[args.preset]
    processed = False
    if args.caf_input and args.caf_output:
        write_jsonl(ablate(read_jsonl(args.caf_input), "caf", preset["caf"]), args.caf_output)
        processed = True
    if args.aaf_input and args.aaf_output:
        write_jsonl(ablate(read_jsonl(args.aaf_input), "aaf", preset["aaf"]), args.aaf_output)
        processed = True
    if not processed:
        parser.error("Provide at least one complete input/output pair")


if __name__ == "__main__":
    main()
