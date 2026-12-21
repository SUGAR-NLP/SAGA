#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 8 ]]; then
  echo "Usage: $0 QUERIES LAWS CAF AAF QRELS MODEL ALPHA OUTPUT_DIR" >&2
  exit 2
fi

QUERIES=$1
LAWS=$2
CAF=$3
AAF=$4
QRELS=$5
MODEL=$6
ALPHA=$7
OUTPUT_DIR=$8
DOCID_MODE=${DOCID_MODE:-id}

DOCID_ARGS=()
INSTRUCTION_CONFIG=configs/stard.json
if [[ "$DOCID_MODE" == "name" ]]; then
  DOCID_ARGS+=(--prefer-document-name)
  INSTRUCTION_CONFIG=configs/lexrag.json
elif [[ "$DOCID_MODE" != "id" ]]; then
  echo "DOCID_MODE must be 'id' or 'name'" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"

python scripts/make_field_ablations.py \
  --preset compact_rp \
  --caf-input "$CAF" \
  --caf-output "$OUTPUT_DIR/caf_compact_rp.jsonl" \
  --aaf-input "$AAF" \
  --aaf-output "$OUTPUT_DIR/aaf_compact_rp.jsonl"

python scripts/retrieve.py \
  --queries "$QUERIES" \
  --documents "$LAWS" \
  --query-view raw \
  --instruction-config "$INSTRUCTION_CONFIG" \
  --document-view raw \
  "${DOCID_ARGS[@]}" \
  --model "$MODEL" \
  --fp16 \
  --top-k 100 \
  --output "$OUTPUT_DIR/raw.tsv"

python scripts/retrieve.py \
  --queries "$OUTPUT_DIR/caf_compact_rp.jsonl" \
  --documents "$OUTPUT_DIR/aaf_compact_rp.jsonl" \
  --query-view caf \
  --instruction-config "$INSTRUCTION_CONFIG" \
  --document-view aaf \
  "${DOCID_ARGS[@]}" \
  --model "$MODEL" \
  --fp16 \
  --top-k 100 \
  --output "$OUTPUT_DIR/structured.tsv"

python scripts/fuse.py \
  --raw-run "$OUTPUT_DIR/raw.tsv" \
  --structured-run "$OUTPUT_DIR/structured.tsv" \
  --alpha "$ALPHA" \
  --output "$OUTPUT_DIR/saga.tsv"

python scripts/evaluate.py --qrels "$QRELS" --run "$OUTPUT_DIR/saga.tsv"
