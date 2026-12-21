# Data format

SAGA uses UTF-8 JSONL for queries, statutes, CAFs, and AAFs. Identifiers are treated as strings.

## Queries

Each query row contains:

```json
{
  "qid": "q1",
  "case_type": "合同纠纷",
  "history_queries": ["历史用户问题"],
  "query": "当前用户问题"
}
```

`history_queries` contains only previous user turns. Assistant responses must not be included. Raw LexRAG retrieval uses the current `query`; CAF construction uses the user-side history and current query.
The generation scripts also accept the original LexRAG field name `type` in place of `case_type`.

LexRAG is split by conversation with `scripts/prepare_lexrag_splits.py` using an 80/10/10 case-level split and seed 42. All turns from a conversation are assigned to the same split.

## STARD queries and judgments

For STARD use `scripts/prepare_stard.py` (see README). Each official query is a single turn with an empty history and the constant type `一般法律咨询`, not a label inferred from qrels. The converter accepts two-column development and four-column training judgments and writes numeric statute IDs as strings.

## Statutes

```json
{
  "id": "law-1",
  "name": "法规名称与条文编号",
  "content": "法条正文"
}
```

Document identifiers must match the identifiers used in qrels. Use `--prefer-document-name` only when qrels identify statutes by `name` rather than `id`.

## CAF

`scripts/generate_caf.py` writes rows with `qid`, `query`, and a nested `caf` object. The structured query encoder linearizes these CAF fields in a fixed order: dispute issues, core facts, legal relations, party roles, remedy goals, missing facts, and procedural stage, preceded by case type.

## AAF

`scripts/generate_aaf.py` preserves the input statute identifiers and writes a nested `aaf` object. The structured document encoder linearizes issue tags, prerequisites, legal effects, evidence cues, target subjects, governed relations, and procedural scope in a fixed order.

The reported main runs first apply the `compact_rp` preset. It removes the relation/party-role/procedural fields from CAF and the governed-relation/target-subject/procedural fields from AAF while preserving all other generated fields. This matches the cached views used to produce the reported retrieval runs.

## Qrels

Three-column and standard four-column qrels are supported:

```text
q1 law-1 1
q1 0 law-1 1
```

## Retrieval runs

Scripts write four-column TSV runs:

```text
q1 law-1 1 0.812345
```

Standard six-column TREC runs can also be read by the evaluation and fusion utilities.
