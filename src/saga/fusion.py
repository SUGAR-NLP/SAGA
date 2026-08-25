from __future__ import annotations


def minmax_normalize(run: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    normalized: dict[str, dict[str, float]] = {}
    for qid, documents in run.items():
        if not documents:
            normalized[qid] = {}
            continue
        scores = list(documents.values())
        minimum, maximum = min(scores), max(scores)
        if maximum == minimum:
            normalized[qid] = {docid: 1.0 for docid in documents}
        else:
            scale = maximum - minimum
            normalized[qid] = {
                docid: (score - minimum) / scale for docid, score in documents.items()
            }
    return normalized


def weighted_fusion(
    raw_run: dict[str, dict[str, float]],
    structured_run: dict[str, dict[str, float]],
    alpha: float,
) -> dict[str, dict[str, float]]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    raw = minmax_normalize(raw_run)
    structured = minmax_normalize(structured_run)
    fused: dict[str, dict[str, float]] = {}
    for qid in set(raw) | set(structured):
        raw_docs = raw.get(qid, {})
        structured_docs = structured.get(qid, {})
        fused[qid] = {
            docid: alpha * raw_docs.get(docid, 0.0)
            + (1.0 - alpha) * structured_docs.get(docid, 0.0)
            for docid in set(raw_docs) | set(structured_docs)
        }
    return fused

