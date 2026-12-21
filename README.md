# SAGA: Structured Applicability-Guided Alignment for Conversational Legal Retrieval

[![EMNLP 2026](https://img.shields.io/badge/EMNLP-2026-blue)](https://aclanthology.org/2026.emnlp-main.702/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b)](https://aclanthology.org/2026.emnlp-main.702.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/downloads/)
[![Cite SAGA](https://img.shields.io/badge/Cite-BibTeX-green)](#citation)

This repository contains the official implementation of [**SAGA**](https://aclanthology.org/2026.emnlp-main.702/), published at **EMNLP 2026**.

SAGA is a training-free, dual-stream retrieval framework. It combines:

1. a raw semantic stream between the current user query and statute text; and
2. an applicability-oriented stream between a Case Applicability Frame (CAF) and an Article Applicability Frame (AAF).

Both streams use the same frozen dense encoder. Per-query Min-Max normalization and weighted late fusion combine their scores.

## Repository layout

```text
configs/        Reproduction settings for LexRAG and STARD
data/           Local data directory (datasets are not redistributed here)
docs/           Data format and reproduction notes
outputs/        Generated frames and retrieval runs (ignored by Git)
prompts/        CAF, AAF, rewrite, summary, and HyDE prompts
scripts/        Command-line entry points
src/saga/       Reusable retrieval, fusion, evaluation, and LLM utilities
tests/          Unit tests for deterministic components
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Set credentials only in the environment. Do not commit API keys.

```bash
export OPENAI_API_KEY="your_api_key"
# Optional for an OpenAI-compatible endpoint:
export OPENAI_BASE_URL="https://your-endpoint.example/v1"
export OPENAI_MODEL="gpt-4o-mini"
```

## Data preparation

Convert each benchmark to the JSONL and qrels formats described in [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md). Small synthetic examples are provided under `data/examples/`.

- LexRAG: <https://github.com/CSHaitao/LexRAG>
- STARD: <https://github.com/oneal2000/STARD>

For LexRAG, copy the released `law_library.jsonl` to `data/lexrag/laws.jsonl`. Create SAGA's own conversation-level splits from the released dataset (not official LexRAG splits), then build user-only histories:

```bash
python scripts/prepare_lexrag_splits.py \
  --dataset data/lexrag/dataset.json \
  --output-dir data/lexrag \
  --train-ratio 0.8 --dev-ratio 0.1 --seed 42

python scripts/prepare_lexrag_queries.py \
  --input data/lexrag/queries_test.jsonl \
  --output data/lexrag/test_queries.jsonl
```

The LexRAG split is created at the conversation level, so all turns from one conversation remain in the same split.

## Generate CAF and AAF

```bash
python scripts/generate_caf.py \
  --queries data/lexrag/test_queries.jsonl \
  --output outputs/lexrag/test_caf.jsonl

python scripts/generate_aaf.py \
  --laws data/lexrag/laws.jsonl \
  --output outputs/lexrag/aaf.jsonl
```

AAF generation is an offline preprocessing step. Generated AAFs can be cached and reused across queries.
The files under `prompts/` are the complete operational prompts used by the corresponding experiment scripts; see [prompts/README.md](prompts/README.md).

The reported SAGA runs use the `compact_rp` view selected in the original experiments. Create it from the generated frames before retrieval:

```bash
python scripts/make_field_ablations.py \
  --preset compact_rp \
  --caf-input outputs/lexrag/test_caf.jsonl \
  --caf-output outputs/lexrag/test_caf_compact_rp.jsonl \
  --aaf-input outputs/lexrag/aaf.jsonl \
  --aaf-output outputs/lexrag/aaf_compact_rp.jsonl
```

## Full-corpus retrieval

The following commands reproduce the raw and structured streams with Qwen3-Embedding-4B. Replace the model path with a local checkpoint or Hugging Face identifier.

```bash
MODEL=Qwen/Qwen3-Embedding-4B

python scripts/retrieve.py \
  --queries data/lexrag/test_queries.jsonl \
  --documents data/lexrag/laws.jsonl \
  --query-view raw --document-view raw \
  --prefer-document-name \
  --model "$MODEL" --fp16 --top-k 100 \
  --output outputs/lexrag/test_raw.tsv

python scripts/retrieve.py \
  --queries outputs/lexrag/test_caf_compact_rp.jsonl \
  --documents outputs/lexrag/aaf_compact_rp.jsonl \
  --query-view caf --document-view aaf \
  --prefer-document-name \
  --model "$MODEL" --fp16 --top-k 100 \
  --output outputs/lexrag/test_structured.tsv

python scripts/fuse.py \
  --raw-run outputs/lexrag/test_raw.tsv \
  --structured-run outputs/lexrag/test_structured.tsv \
  --alpha 0.6 \
  --output outputs/lexrag/test_saga.tsv
```

The raw-stream weights were selected on LexRAG development (0.6) and STARD training (0.8). STARD official development is for reporting. Both streams retrieve 100 documents each; fusion keeps their full union. MRR is computed over the submitted ranking, not truncated at 10.

The same three-stage workflow can also be run with `scripts/run_saga.sh`. Set `DOCID_MODE=name` for LexRAG and leave the default `DOCID_MODE=id` for STARD.

### STARD

From the repository root, point STARD at the benchmark's data directory. The converter reads the official split files, not annotated query metadata.

```bash
STARD=/path/to/STARD/data
python scripts/prepare_stard.py --data-dir "$STARD" --output-dir data/stard
python scripts/generate_caf.py --queries data/stard/dev_queries.jsonl --output outputs/stard/dev_caf.jsonl
python scripts/generate_aaf.py --laws data/stard/laws.jsonl --output outputs/stard/aaf.jsonl
DOCID_MODE=id bash scripts/run_saga.sh data/stard/dev_queries.jsonl data/stard/laws.jsonl \
  outputs/stard/dev_caf.jsonl outputs/stard/aaf.jsonl data/stard/qrels_dev.tsv \
  Qwen/Qwen3-Embedding-4B 0.8 outputs/stard
```

Generation sends text to the configured API and may incur charges. Review dataset terms before sending data. Use separate output paths for different models or prompts: generation resumes by ID.

The sparse baseline is available through `scripts/bm25.py`. Rewrite, summary, and HyDE query views are generated with `scripts/generate_query_view.py`; multiple runs can be combined with `scripts/rrf_fuse.py`.

## Evaluation

```bash
python scripts/evaluate.py \
  --qrels data/lexrag/qrels_test.tsv \
  --run outputs/lexrag/test_saga.tsv

python scripts/significance_test.py \
  --qrels data/lexrag/qrels_test.tsv \
  --run-a outputs/lexrag/test_saga.tsv \
  --run-b outputs/lexrag/test_raw.tsv
```

Run the deterministic unit tests with:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Controlled two-stream ablations

All controls retain the raw query-to-statute stream. Change only the auxiliary view:

```bash
# No CAF: raw query to AAF
python scripts/retrieve.py \
  --queries data/lexrag/test_queries.jsonl \
  --documents outputs/lexrag/aaf_compact_rp.jsonl \
  --query-view raw --document-view aaf \
  --prefer-document-name \
  --model "$MODEL" --fp16 --top-k 100 \
  --output outputs/lexrag/test_no_caf_aux.tsv

# No AAF: CAF to raw statute
python scripts/retrieve.py \
  --queries outputs/lexrag/test_caf_compact_rp.jsonl \
  --documents data/lexrag/laws.jsonl \
  --query-view caf --document-view raw \
  --prefer-document-name \
  --model "$MODEL" --fp16 --top-k 100 \
  --output outputs/lexrag/test_no_aaf_aux.tsv
```

Fuse either auxiliary run with `test_raw.tsv` using `scripts/fuse.py`. Field-group ablations are generated with `scripts/make_field_ablations.py`.

## Reranking analysis

The supplementary reranking experiment applies the same Qwen3-Reranker-4B model to the top 100 candidates from Raw retrieval or SAGA. The reranker receives only the raw query and raw statute text.

```bash
python scripts/rerank.py \
  --queries data/lexrag/test_queries.jsonl \
  --documents data/lexrag/laws.jsonl \
  --candidates outputs/lexrag/test_saga.tsv \
  --model Qwen/Qwen3-Reranker-4B --fp16 \
  --prefer-document-name \
  --output outputs/lexrag/test_saga_reranked.tsv
```

LexRAG qrels identify statutes by `name`, so its commands use `--prefer-document-name`. STARD qrels use the statute `id`; omit this flag for STARD.

Additional reproduction notes are available in [docs/REPRODUCTION.md](docs/REPRODUCTION.md).
The paper's expected metrics and split sizes are listed in [docs/EXPECTED_RESULTS.md](docs/EXPECTED_RESULTS.md).

## Citation

```bibtex
@inproceedings{lv2026saga,
  title={SAGA: Structured Applicability-Guided Alignment for Conversational Legal Retrieval},
  author={Lv, Xinxuan and Li, Minghan and Zhou, Guodong},
  booktitle={Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year={2026}
}
```
