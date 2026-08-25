from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_RERANK_INSTRUCTION = (
    "Given a Chinese legal consultation query, retrieve legal statutes that are applicable to "
    "the user's current legal question."
)


def format_pair(instruction: str, query: str, document: str) -> str:
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"


class QwenReranker:
    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cuda:0",
        use_fp16: bool = False,
        max_length: int = 4096,
        batch_size: int = 4,
    ) -> None:
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, trust_remote_code=True, padding_side="left"
        )
        model_kwargs: dict[str, object] = {"trust_remote_code": True}
        if use_fp16:
            model_kwargs["dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
        self.model = self.model.to(device).eval()
        if getattr(self.model.config, "pad_token_id", None) is None:
            self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.true_id = self.tokenizer.convert_tokens_to_ids("yes")
        if self.false_id is None or self.true_id is None:
            raise ValueError("The reranker tokenizer does not define the 'yes' and 'no' tokens")
        prefix = (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query and the "
            'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
            "<|im_start|>user\n"
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)

    @torch.no_grad()
    def score(self, pairs: list[str]) -> list[float]:
        results: list[float] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            inputs = self.tokenizer(
                batch,
                padding=False,
                truncation="longest_first",
                return_attention_mask=False,
                max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens),
            )
            inputs["input_ids"] = [
                self.prefix_tokens + token_ids + self.suffix_tokens
                for token_ids in inputs["input_ids"]
            ]
            padded = self.tokenizer.pad(
                inputs, padding=True, return_tensors="pt", max_length=self.max_length
            )
            padded = {key: value.to(self.device) for key, value in padded.items()}
            logits = self.model(**padded).logits[:, -1, :]
            binary = torch.stack([logits[:, self.false_id], logits[:, self.true_id]], dim=1)
            results.extend(binary.log_softmax(dim=1)[:, 1].exp().float().cpu().tolist())
        return [float(value) for value in results]

