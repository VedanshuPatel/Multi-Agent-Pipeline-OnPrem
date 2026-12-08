import ollama
import pytest

from underwriting import bootstrap
from underwriting.bootstrap import build_llm
from underwriting.config import Settings
from underwriting.ollama_adapter import OllamaAdapter

MODEL = "local-model:8b"
HOST = "http://ollama.internal:11434"
SETTINGS = Settings(
    ollama_model=MODEL,
    ollama_host=HOST,
    max_output_tokens=500,
    temperature=0.0,
    llm_request_timeout_s=30,
)


@pytest.fixture
def llm():
    # Building a real client opens no connection: nothing is sent until the first call.
    return build_llm(SETTINGS)


@pytest.fixture
def client_arguments(monkeypatch):
    arguments = {}
    real_client = ollama.Client

    # Capture the constructor arguments while returning the real, offline client.
    def recording_client(**kwargs):
        arguments.update(kwargs)
        return real_client(**kwargs)

    monkeypatch.setattr(bootstrap.ollama, "Client", recording_client)
    build_llm(SETTINGS)
    return arguments


def test_build_llm_returns_the_ollama_adapter(llm):
    assert isinstance(llm, OllamaAdapter)


def test_build_llm_uses_an_ollama_client(llm):
    assert isinstance(llm.client, ollama.Client)


def test_build_llm_calls_the_configured_model_with_its_settings(llm):
    assert (llm.model, llm.max_output_tokens, llm.temperature) == (MODEL, 500, 0.0)


def test_build_llm_client_connects_to_the_configured_host(client_arguments):
    assert client_arguments["host"] == HOST


def test_build_llm_client_times_out_as_configured(client_arguments):
    assert client_arguments["timeout"] == 30
