"""vLLM-compatible OpenAI client wrapper."""

from __future__ import annotations

import concurrent.futures
import re
from typing import Any, Iterator

from openai import OpenAI

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class VLLMClient:
    """Thin wrapper around the OpenAI client targeting a vLLM endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "llama3",
        api_key: str = "EMPTY",
    ) -> None:
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    # ------------------------------------------------------------------
    # Single-request completion
    # ------------------------------------------------------------------

    def complete(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 512,
        enable_thinking: bool = True,
    ) -> str:
        """Send a single chat-completion request and return the response text.

        Set *enable_thinking=False* to skip Qwen3's <think> phase for faster
        latency on simple classification / JSON tasks.
        """
        full_messages = [{"role": "system", "content": system_prompt}, *messages]
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=full_messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if not enable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        response = self.client.chat.completions.create(**kwargs)
        raw = response.choices[0].message.content or ""
        return _THINK_RE.sub("", raw).strip()

    # ------------------------------------------------------------------
    # Streaming completion (with <think> block separation)
    # ------------------------------------------------------------------

    def stream_with_think(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Iterator[tuple[str, str]]:
        """Stream response, separating the <think> block from actual content.

        Yields (event_type, text) tuples:
          ('think', full_think_text)  — emitted once when </think> is found
          ('chunk', text)             — streamed content chunks after think block
        """
        full_messages = [{"role": "system", "content": system_prompt}, *messages]
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=full_messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        accumulated = ""
        think_done = False

        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if not delta:
                continue

            if not think_done:
                accumulated += delta
                if "</think>" in accumulated:
                    end_idx = accumulated.index("</think>")
                    start_idx = accumulated.find("<think>")
                    think_text = (
                        accumulated[start_idx + len("<think>"):end_idx].strip()
                        if start_idx != -1 else ""
                    )
                    after = accumulated[end_idx + len("</think>"):].lstrip("\n")
                    think_done = True
                    yield ("think", think_text)
                    if after:
                        yield ("chunk", after)
            else:
                yield ("chunk", delta)

        # No <think> block — yield everything as content
        if not think_done:
            content = _THINK_RE.sub("", accumulated).strip()
            if content:
                yield ("chunk", content)

    # ------------------------------------------------------------------
    # Batched parallel completion
    # ------------------------------------------------------------------

    def complete_batch(self, requests: list[dict[str, Any]]) -> list[str]:
        """Execute multiple completion requests in parallel via ThreadPoolExecutor.

        Each request dict may contain:
          - system_prompt (str, required)
          - messages (list[dict], required)
          - temperature (float, optional, default 0.7)
          - max_tokens (int, optional, default 512)

        Returns results in the same order as *requests*.
        """

        def _call(req: dict[str, Any]) -> str:
            return self.complete(
                system_prompt=req["system_prompt"],
                messages=req["messages"],
                temperature=req.get("temperature", 0.7),
                max_tokens=req.get("max_tokens", 512),
                enable_thinking=req.get("enable_thinking", True),
            )

        max_workers = min(len(requests), 16) if requests else 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            # map preserves order
            results = list(pool.map(_call, requests))
        return results
