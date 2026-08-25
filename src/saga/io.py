from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) == 3:
                qid, docid, relevance = parts
            elif len(parts) == 4:
                qid, _, docid, relevance = parts
            else:
                raise ValueError(f"Invalid qrels row at {path}:{line_number}")
            qrels[str(qid)][str(docid)] = int(relevance)
    return dict(qrels)


def load_run_scores(path: str | Path) -> dict[str, dict[str, float]]:
    run: dict[str, dict[str, float]] = defaultdict(dict)
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) == 4:
                qid, docid, _, score = parts
            elif len(parts) == 6:
                qid, _, docid, _, score, _ = parts
            else:
                raise ValueError(f"Invalid run row at {path}:{line_number}")
            run[str(qid)][str(docid)] = float(score)
    return dict(run)


def load_ranked_run(path: str | Path) -> dict[str, list[str]]:
    rows: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) == 4:
                qid, docid, rank, score = parts
            elif len(parts) == 6:
                qid, _, docid, rank, score, _ = parts
            else:
                raise ValueError(f"Invalid run row at {path}:{line_number}")
            rows[str(qid)].append((int(rank), -float(score), str(docid)))
    return {
        qid: [docid for _, _, docid in sorted(items)]
        for qid, items in rows.items()
    }


def write_run(run: dict[str, dict[str, float]], path: str | Path, top_k: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for qid in sorted(run):
            ranked = sorted(run[qid].items(), key=lambda item: (-item[1], item[0]))
            if top_k is not None:
                ranked = ranked[:top_k]
            for rank, (docid, score) in enumerate(ranked, start=1):
                stream.write(f"{qid}\t{docid}\t{rank}\t{score:.6f}\n")


def extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Model output does not contain a JSON object")
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Model output must be a JSON object")
    return value

