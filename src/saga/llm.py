from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from openai import OpenAI


def load_prompt(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def render_template(template: str, values: dict[str, Any]) -> str:
    rendered = template
    for key, value in values.items():
        rendered = rendered.replace("{" + key + "}", str(value))
    return rendered


def history_block(history: Any) -> str:
    if not isinstance(history, list):
        history = [] if history is None else [history]
    cleaned = [str(item).strip() for item in history if str(item).strip()]
    return "无" if not cleaned else "\n".join(f"{index}. {item}" for index, item in enumerate(cleaned, 1))


class ChatGenerator:
    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_retries: int = 5,
    ) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.temperature = temperature
        self.max_retries = max_retries
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Set OPENAI_API_KEY or pass --api-key")
        base_url = base_url if base_url is not None else os.getenv("OPENAI_BASE_URL", "")
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)

    def generate(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, int]]:
        error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                text = (response.choices[0].message.content or "").strip()
                if not text:
                    raise ValueError("Empty model output")
                usage = getattr(response, "usage", None)
                counts = {
                    "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                    "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                }
                return text, counts
            except Exception as exc:
                error = exc
                if attempt < self.max_retries:
                    time.sleep(min(2**attempt, 10))
        raise RuntimeError(f"Generation failed after {self.max_retries} attempts: {error}")
