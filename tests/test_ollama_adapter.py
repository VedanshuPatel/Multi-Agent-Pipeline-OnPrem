"""The Ollama adapter, against a real ollama client whose HTTP calls are faked.

httpx's MockTransport answers in place of the Ollama server, so each test sees the exact
/api/chat request the client sends, without a running server or any network call.
"""

import json

import httpx
import ollama
import pytest

from underwriting.errors import InvalidLLMResponse, LLMError
from underwriting.models import RiskAssessment
from underwriting.ollama_adapter import OllamaAdapter

MODEL = "local-model:8b"
ANSWER = {
    "risk_score": 22,
    "risk_factors": ["20 years licensed with a clean record"],
    "rationale": "Experienced driver with no violations or claims.",
}


class FakeOllama:
    """Answers like the Ollama server, and keeps every request it receives."""

    def __init__(self, reply):
        self.reply = reply  # an httpx.Response to send back, or an exception to raise
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    @property
    def body(self):
        return json.loads(self.requests[-1].content)


def _answering(content=None, **fields):
    reply = {
        "model": MODEL,
        "created_at": "2026-12-07T00:00:00Z",
        "message": {
            "role": "assistant",
            "content": json.dumps(ANSWER) if content is None else content,
        },
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 900,
        "eval_count": 150,
    } | fields
    return FakeOllama(httpx.Response(200, json={k: v for k, v in reply.items() if v is not None}))


def _ask(server, model=MODEL, **options):
    client = ollama.Client(host="http://localhost:11434", transport=httpx.MockTransport(server))
    adapter = OllamaAdapter(client, model, **options)
    return adapter(instructions="Score the risk.", prompt='{"case": 1}', schema=RiskAssessment)


# ---------- the request ----------
def test_ollama_adapter_posts_to_the_chat_endpoint():
    server = _answering()

    _ask(server)

    assert (server.requests[-1].method, server.requests[-1].url.path) == ("POST", "/api/chat")


def test_ollama_adapter_enables_gemma_thinking():
    server = _answering()

    _ask(server, model="gemma4:e4b")

    assert server.body["think"] is True


def test_ollama_adapter_preserves_other_models_thinking_default():
    server = _answering()

    _ask(server)

    assert "think" not in server.body


def test_ollama_adapter_calls_the_configured_model():
    server = _answering()

    _ask(server)

    assert server.body["model"] == MODEL


def test_ollama_adapter_sends_instructions_as_system_and_prompt_as_user_message():
    server = _answering()

    _ask(server)

    assert server.body["messages"] == [
        {"role": "system", "content": "Score the risk."},
        {"role": "user", "content": '{"case": 1}'},
    ]


def test_ollama_adapter_constrains_the_answer_to_the_schema():
    server = _answering()

    _ask(server)

    assert server.body["format"] == RiskAssessment.model_json_schema()


def test_ollama_adapter_waits_for_the_whole_answer():
    server = _answering()

    _ask(server)

    assert server.body["stream"] is False


def test_ollama_adapter_sends_max_tokens_and_omits_unset_temperature():
    server = _answering()

    _ask(server, max_output_tokens=500)

    assert server.body["options"] == {"num_predict": 500}


def test_ollama_adapter_sends_temperature_when_set():
    server = _answering()

    _ask(server, temperature=0.0)

    assert server.body["options"] == {"num_predict": 16384, "temperature": 0.0}


# ---------- the answer ----------
def test_ollama_adapter_returns_the_answer_as_the_schema():
    assert _ask(_answering()).output == RiskAssessment(**ANSWER)


def test_ollama_adapter_returns_token_usage_the_server_reported():
    usage = _ask(_answering()).usage

    assert (usage.input_tokens, usage.output_tokens) == (900, 150)


def test_ollama_adapter_counts_a_missing_token_count_as_zero():
    # Ollama can leave out prompt_eval_count, e.g. when the whole prompt was cached.
    usage = _ask(_answering(prompt_eval_count=None)).usage

    assert (usage.input_tokens, usage.output_tokens) == (0, 150)


def test_ollama_adapter_reports_the_model_it_called():
    assert _ask(_answering()).model == MODEL


def test_ollama_adapter_answer_that_is_not_json_raises_invalid_llm_response():
    with pytest.raises(InvalidLLMResponse, match="RiskAssessment"):
        _ask(_answering("I can't score this."))


def test_ollama_adapter_answer_off_schema_raises_invalid_llm_response():
    with pytest.raises(InvalidLLMResponse, match="RiskAssessment"):
        _ask(_answering(json.dumps({"risk_score": "high"})))


def test_ollama_adapter_answer_cut_off_at_the_token_limit_names_the_reason():
    with pytest.raises(InvalidLLMResponse, match="length"):
        _ask(_answering('{"risk_score": 2', done_reason="length"))


# ---------- errors become domain errors ----------
def test_ollama_adapter_server_not_running_raises_llm_error():
    with pytest.raises(LLMError, match="ConnectionError"):
        _ask(FakeOllama(httpx.ConnectError("connection refused")))


def test_ollama_adapter_timeout_raises_llm_error():
    with pytest.raises(LLMError, match="ReadTimeout"):
        _ask(FakeOllama(httpx.ReadTimeout("timed out")))


def test_ollama_adapter_model_not_pulled_raises_llm_error_naming_it():
    server = FakeOllama(httpx.Response(404, json={"error": f"model '{MODEL}' not found"}))

    with pytest.raises(LLMError, match="not found"):
        _ask(server)


def test_ollama_adapter_server_error_is_not_an_invalid_response():
    server = FakeOllama(httpx.Response(500, json={"error": "model runner has crashed"}))

    with pytest.raises(LLMError) as raised:
        _ask(server)

    assert not isinstance(raised.value, InvalidLLMResponse)
