from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import faiss
import numpy as np
import torch
import torch.nn.functional as functional
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


RAW_INSTRUCTION = (
    "Given a conversational legal consultation query, retrieve legal statutes that are most "
    "relevant to the user's current legal question."
)
STRUCTURED_INSTRUCTION = (
    "Given a conversational legal case description, retrieve statutes that are applicable to "
    "the user's current legal question."
)


def detailed_instruction(instruction: str, query: str) -> str:
    return f"Instruct: {instruction}\nQuery: {query}"


def last_token_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    if bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item()):
        return hidden_states[:, -1]
    lengths = attention_mask.sum(dim=1) - 1
    rows = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    return hidden_states[rows, lengths]


@dataclass
class DenseEncoder:
    model_name_or_path: str
    device: str = "cuda:0"
    use_fp16: bool = False
    batch_size: int = 8
    max_length: int = 4096

    def __post_init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=True,
            padding_side="left",
        )
        model_kwargs: dict[str, object] = {"trust_remote_code": True}
        if self.use_fp16:
            model_kwargs["dtype"] = torch.float16
        self.model = AutoModel.from_pretrained(self.model_name_or_path, **model_kwargs)
        self.model = self.model.to(self.device).eval()

    @torch.no_grad()
    def encode(self, texts: Iterable[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            raise ValueError("No texts to encode")
        embeddings = []
        for start in tqdm(range(0, len(texts), self.batch_size), desc="Encoding"):
            batch = texts[start : start + self.batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            outputs = self.model(**inputs)
            pooled = last_token_pool(outputs.last_hidden_state, inputs["attention_mask"])
            embeddings.append(functional.normalize(pooled, p=2, dim=1).float().cpu())
        return torch.cat(embeddings, dim=0).numpy().astype("float32")


def exact_search(
    query_embeddings: np.ndarray,
    document_embeddings: np.ndarray,
    query_ids: list[str],
    document_ids: list[str],
    top_k: int,
) -> dict[str, dict[str, float]]:
    if document_embeddings.shape[0] != len(document_ids):
        raise ValueError("Document embedding and identifier counts differ")
    if query_embeddings.shape[0] != len(query_ids):
        raise ValueError("Query embedding and identifier counts differ")
    index = faiss.IndexFlatIP(document_embeddings.shape[1])
    index.add(document_embeddings)
    scores, indices = index.search(query_embeddings, min(top_k, len(document_ids)))
    run: dict[str, dict[str, float]] = {}
    for row, qid in enumerate(query_ids):
        run[qid] = {
            document_ids[index_value]: float(score)
            for index_value, score in zip(indices[row], scores[row])
            if index_value >= 0
        }
    return run

