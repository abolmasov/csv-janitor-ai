"""Thin structured-output wrapper around the Claude Messages API.

Every LLM call in this project goes through `StructuredLLM.generate`, which
returns a validated Pydantic object or raises `LLMError`. Nothing downstream
ever parses free-form model text.
"""
from __future__ import annotations

import copy
import os
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")


class LLMError(RuntimeError):
    """The model could not produce a usable structured answer."""


class StructuredLLM(Protocol):
    def generate(self, *, system: str, prompt: str, schema: type[T]) -> T: ...


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic schema -> self-contained JSON schema for structured outputs.

    Inlines `$defs`/`$ref`, drops cosmetic keys, and forces
    `additionalProperties: false` on every object.
    """
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                return resolve(copy.deepcopy(defs[name]))
            out = {k: resolve(v) for k, v in node.items() if k not in ("title", "default", "description")}
            if out.get("type") == "object":
                out["additionalProperties"] = False
                out["required"] = list(out.get("properties", {}).keys())
            return out
        if isinstance(node, list):
            return [resolve(n) for n in node]
        return node

    return resolve(raw)


class ClaudeLLM:
    """Production backend: Claude with JSON-schema constrained output."""

    def __init__(self, client: Any = None, model: str = DEFAULT_MODEL, effort: str = "medium"):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort

    def generate(self, *, system: str, prompt: str, schema: type[T]) -> T:
        import anthropic

        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={
                    "effort": self.effort,
                    "format": {"type": "json_schema", "schema": strict_json_schema(schema)},
                },
                # If a safety classifier declines, the API retries on a fallback model in the same call.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.APIStatusError as exc:  # includes rate limits after SDK retries
            raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"Could not reach the Claude API: {exc}") from exc

        if response.stop_reason == "refusal":
            raise LLMError("Model declined the request")
        if response.stop_reason == "max_tokens":
            raise LLMError("Model output hit max_tokens; reduce the batch size")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise LLMError("Model returned no text block")
        return schema.model_validate_json(text)
