# Reproduction notes

## Main settings

The paper uses exact full-corpus retrieval with FAISS `IndexFlatIP` over L2-normalized embeddings. Qwen3-Embedding-4B encodes both streams with last-token pooling, a maximum input length of 4096, and an instruction prepended only to query inputs.

The compact query-side view centers on dispute issues, core facts, and missing facts, while retaining case type and remedy goals as contextual descriptors. This matches the cached `compact_rp` view used for the reported runs.

For LexRAG, the fusion weight is 0.6 for the raw stream and 0.4 for the structured stream. For STARD, the weights are 0.8 and 0.2. Scores are normalized independently per query and per stream before fusion.

## Main run order

1. Create the LexRAG conversation-level split with `scripts/prepare_lexrag_splits.py` using seed 42, then convert the split files to the formats in `DATA_FORMAT.md`.
2. Generate and cache CAFs and AAFs.
3. Apply the `compact_rp` preset with `scripts/make_field_ablations.py`.
4. Run raw query-to-statute retrieval.
5. Run compact CAF-to-AAF retrieval.
6. Fuse the two runs with the development-selected weight.
7. Evaluate on the final reporting split.

`generate_aaf.py` applies the list deduplication, procedural-scope mapping, and law-domain normalization used before the reported retrieval runs. For previously generated caches, apply the same step with `scripts/normalize_aaf.py` before creating the `compact_rp` view.

LexRAG qrels use statute names as document identifiers, so pass `--prefer-document-name` to retrieval and reranking commands. STARD qrels use the statute `id`, so do not pass that option for STARD.

## Label isolation

The LexRAG split assignment depends only on shuffled conversation identifiers and is independent of relevance labels. Gold statute annotations are written only to the qrels files; query JSONL files contain no gold articles. CAF generation, AAF generation, dense retrieval, and score fusion do not load qrels. Qrels are used only by evaluation and statistical-testing scripts after retrieval runs have been produced.

## Baseline query views

Use `scripts/generate_query_view.py` with `--mode rewrite`, `--mode summary`, or `--mode hyde`. The generated JSONL can be passed directly to `scripts/retrieve.py` as a raw query file.

## Controlled ablations

For the no-CAF control, pair the raw query with AAF while retaining the same raw stream and fusion procedure. For the no-AAF control, pair CAF with raw statute text. The `retrieve.py` view switches implement both controls without separate retrieval code.

## Significance tests

`scripts/significance_test.py` computes two-sided paired sign-flip randomization p-values over per-query metric differences and bootstrap confidence intervals. Set the permutation count, bootstrap sample count, and seed explicitly when reproducing a reported table.

## CAF regeneration

Run `generate_caf.py` again with the same prompt and GPT-4o-mini for run-to-run regeneration. Pass another OpenAI-compatible model identifier through `--model` to evaluate extractor sensitivity while keeping the AAFs and retrieval pipeline fixed.

## Reproducibility checklist

- Record the exact model revision and inference dtype.
- Keep query and document identifiers unchanged across views.
- Exclude assistant responses from conversational retrieval inputs.
- Select the fusion weight only on the designated selection split.
- Cache generated frames and preserve API model identifiers and generation settings.
- Report the common evaluated query count for paired statistical tests.
