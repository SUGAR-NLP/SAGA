# Expected results

The main paper reports the following full-corpus retrieval results.

| Dataset and split | N@10 | MRR | H@50 | R@50 |
| --- | ---: | ---: | ---: | ---: |
| LexRAG Test | 0.3696 | 0.3410 | 0.7086 | 0.6916 |
| STARD Official Dev | 0.5940 | 0.6190 | 0.9481 | 0.8781 |

LexRAG evaluates 477 test queries with at least one positive qrel. STARD evaluates 308 official development queries.

With the released LexRAG `dataset.json`, the conversation-level split script produces 810/101/102 conversations and 4,050/505/510 query turns for train/dev/test, respectively. After qrels normalization, the corresponding numbers of evaluated LexRAG queries are 3,817/487/477.

The reported runs use Qwen3-Embedding-4B, exact full-corpus search, the normalized `compact_rp` CAF/AAF view, and fusion weights of 0.6 on LexRAG and 0.8 on STARD. This release uses FAISS for both datasets. Equal scores may have different tie orders across implementations.

LLM-hosted generation can vary between independent API calls. Exact numerical reproduction should therefore use the cached CAF/AAF outputs from the reported experiments when redistribution is permitted. Regeneration with the released prompts supports procedural reproduction and robustness analysis, but is not guaranteed to produce byte-identical frames.

## Reference cache fingerprints

SHA-256 of archived compact JSONL files after replacing CRLF with LF. These identify local reference copies, not required outputs of fresh API calls. The caches are not distributed.

| Dataset | View | SHA-256 |
| --- | --- | --- |
| LexRAG test | CAF | `1f1be4b3f72688a150d8bb3dc8135815ab3814e9c90b3f91180c2a48bde86aad` |
| LexRAG | AAF | `8944f52514bf415880ac1433820cf376e0683c3b3a09cf49bc17ee23ac1992e4` |
| STARD dev | CAF | `01b2680331d48d4746557f802b3388bff44e9a01bb7eb1d58946ff4826f963f0` |
| STARD | AAF | `295590b2d099195e7170dbe81bf4a5ebf0bdcc4c04ec205bf391db438f40df00` |
