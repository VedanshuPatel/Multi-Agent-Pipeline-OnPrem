"""Typed, validated configuration from environment variables, with defaults in code.

Each setting is read from the environment variable of the same name in upper case, e.g.
``max_output_tokens`` from MAX_OUTPUT_TOKENS. Empty values count as unset. Set them in ``.env``
(see ``.env.example``) and load it into the shell.

The prompt and the risk bands are not settings: they live in code, where changes go through
review and tests.
"""

from collections.abc import Mapping
from typing import Self

import pydantic


class Settings(pydantic.BaseModel):
    """Everything that may differ between environments. Loaded once, then read-only."""

    model_config = pydantic.ConfigDict(frozen=True)

    # The Ollama model with its tag, e.g. qwen3:8b; required. `ollama list` shows what's pulled.
    ollama_model: str
    # The Ollama server. A container reaches the host's at http://host.docker.internal:11434.
    ollama_host: str = "http://localhost:11434"
    max_output_tokens: int = pydantic.Field(default=16384, gt=0)
    # Unset means the model's default.
    temperature: float | None = pydantic.Field(default=None, ge=0, le=1)
    # Longer than for a hosted API: a local model loads on its first call and runs slower.
    llm_request_timeout_s: float = pydantic.Field(default=180.0, gt=0)

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> Self:
        """Read each setting from its environment variable and validate it.

        Fails fast with a message that names missing variables but never prints values.
        """
        fields = cls.model_fields
        values = {name: environ[name.upper()] for name in fields if environ.get(name.upper())}
        missing = [
            name.upper()
            for name, field in fields.items()
            if field.is_required() and name not in values
        ]
        if missing:
            raise ValueError(f"Missing environment variables: {', '.join(missing)}")
        return cls.model_validate(values)
