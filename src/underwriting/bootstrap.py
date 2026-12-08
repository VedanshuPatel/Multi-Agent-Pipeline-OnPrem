"""Composition root: the one place that turns ``Settings`` into concrete objects.

Swapping the model provider is a change here only: this on-prem version builds the Ollama
adapter where the AWS version builds the Bedrock one, and the agent never notices.
"""

import ollama

from underwriting.config import Settings
from underwriting.llm import LLM
from underwriting.ollama_adapter import OllamaAdapter


def build_llm(settings: Settings) -> LLM:
    """The configured model on the Ollama server.

    There is no fallback model: the likeliest failure, the server being down, would take a
    second local model down with it.
    """
    client = ollama.Client(host=settings.ollama_host, timeout=settings.llm_request_timeout_s)
    return OllamaAdapter(
        client,
        settings.ollama_model,
        max_output_tokens=settings.max_output_tokens,
        temperature=settings.temperature,
    )
