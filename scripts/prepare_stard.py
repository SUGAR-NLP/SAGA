"""Convert STARD's numeric-ID corpus and official train/dev files."""
import argparse
from pathlib import Path

from saga.io import read_jsonl, write_jsonl


def convert(data: Path, output: Path) -> None:
    laws = [
        {"id": str(int(row["id"])), "name": row["name"].strip(),
         "content": row["content"].replace("\\n", "\n").strip()}
        for row in read_jsonl(data / "corpus.jsonl")
    ]
    ids = {law["id"] for law in laws}
    if not ids or len(ids) != len(laws):
        raise ValueError("Empty corpus or duplicate statute IDs")
    write_jsonl(laws, output / "laws.jsonl")
    for split in ("train", "dev"):
        queries = {}
        source = data / "example" / f"{split}.query.txt"
        for line in source.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            key, text = line.split("\t", 1)
            qid = str(int(key))
            if not text.strip() or qid in queries:
                raise ValueError(f"Empty or duplicate query: {qid}")
            queries[qid] = {
                "qid": qid, "conv_id": qid, "turn_index": 1,
                "type": "一般法律咨询", "history_queries": [], "query": text.strip(),
            }
        labels = []
        source = data / "example" / f"qrels.{split}.tsv"
        for line in source.read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) == 2:
                key, article = parts
                rel = 1
            elif len(parts) == 4:
                key, _, article, rel = parts
            else:
                raise ValueError(f"Invalid qrel in {source}: {line}")
            qid, docid = str(int(key)), str(int(article))
            if qid not in queries or docid not in ids:
                raise ValueError(f"Unmatched qrel: {qid}, {docid}")
            labels.append((int(qid), docid, int(rel)))
        if not labels:
            raise ValueError(f"No qrels for {split}")
        write_jsonl(queries.values(), output / f"{split}_queries.jsonl")
        with (output / f"qrels_{split}.tsv").open("w", encoding="utf-8") as stream:
            for qid, docid, rel in sorted(labels, key=lambda item: item[0]):
                stream.write(f"{qid}\t{docid}\t{rel}\n")
        print(f"{split}: {len(queries)} queries, {len(labels)} qrels, {len(ids)} statutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    convert(args.data_dir, args.output_dir)
