"""Adapter from a local Ollama server's chat API to the ``LLM`` interface; the only module that
talks to Ollama.

Structured output comes from Ollama's ``format`` option: the answer's JSON schema constrains
what the model can generate. Pydantic then validates it, so a malformed answer never reaches
the agent.

The model runs on this machine, so no data leaves it and there is no API key. Client errors
become domain errors, so the agent never depends on the ollama package.
"""

import httpx
import ollama
import pydantic

from underwriting.config import DEFAULT_OLLAMA_MODEL
from underwriting.errors import InvalidLLMResponse, LLMError
from underwriting.llm import LLMResponse, Usage


class OllamaAdapter:
    """Calls one model on an Ollama server through ``client.chat``."""

    def __init__(
        self,
        client: ollama.Client,
        model: str,
        *,
        max_output_tokens: int = 16384,
        temperature: float | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature

    def __call__(
        self, *, instructions: str, prompt: str, schema: type[pydantic.BaseModel]
    ) -> LLMResponse:
        options: dict[str, int | float] = {"num_predict": self.max_output_tokens}
        if self.temperature is not None:  # unset means the model's default
            options["temperature"] = self.temperature
        try:
            response = self.client.chat(
                model=self.model,
                think=True if self.model == DEFAULT_OLLAMA_MODEL else None,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": prompt},
                ],
                format=schema.model_json_schema(),
                options=options,
            )
        # ConnectionError: the server isn't running. TransportError: a timeout or a dropped
        # connection, which the ollama client passes through from httpx unchanged.
        except (ollama.ResponseError, ConnectionError, httpx.TransportError) as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        try:
            output = schema.model_validate_json(response.message.content or "")
        except pydantic.ValidationError as exc:
            raise InvalidLLMResponse(
                f"output does not match {schema.__name__} "
                f"(done reason {response.done_reason}): {exc}"
            ) from exc
        return LLMResponse(
            output=output,
            usage=Usage(
                input_tokens=response.prompt_eval_count or 0,
                output_tokens=response.eval_count or 0,
            ),
            model=self.model,
        )
