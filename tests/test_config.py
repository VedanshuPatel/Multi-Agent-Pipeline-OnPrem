import pydantic
import pytest

from underwriting.config import Settings

MODEL = "local-model:8b"


def test_settings_require_the_ollama_model():
    with pytest.raises(ValueError, match="OLLAMA_MODEL"):
        Settings.from_env({})


def test_settings_read_the_ollama_model():
    assert Settings.from_env({"OLLAMA_MODEL": MODEL}).ollama_model == MODEL


def test_settings_ollama_host_defaults_to_this_machine():
    assert Settings.from_env({"OLLAMA_MODEL": MODEL}).ollama_host == "http://localhost:11434"


def test_settings_read_the_ollama_host():
    environ = {"OLLAMA_MODEL": MODEL, "OLLAMA_HOST": "http://host.docker.internal:11434"}

    assert Settings.from_env(environ).ollama_host == "http://host.docker.internal:11434"


def test_settings_defaults():
    settings = Settings.from_env({"OLLAMA_MODEL": MODEL})

    assert (settings.max_output_tokens, settings.temperature, settings.llm_request_timeout_s) == (
        16384,
        None,
        180.0,
    )


def test_settings_read_every_value_from_its_upper_case_variable():
    environ = {
        "OLLAMA_MODEL": MODEL,
        "MAX_OUTPUT_TOKENS": "500",
        "TEMPERATURE": "0",
        "LLM_REQUEST_TIMEOUT_S": "30",
    }

    settings = Settings.from_env(environ)

    assert (settings.max_output_tokens, settings.temperature, settings.llm_request_timeout_s) == (
        500,
        0.0,
        30.0,
    )


def test_settings_empty_value_counts_as_unset():
    settings = Settings.from_env({"OLLAMA_MODEL": MODEL, "TEMPERATURE": "", "OLLAMA_HOST": ""})

    assert (settings.temperature, settings.ollama_host) == (None, "http://localhost:11434")


@pytest.mark.parametrize(
    "variable", [("MAX_OUTPUT_TOKENS", "0"), ("TEMPERATURE", "1.5"), ("LLM_REQUEST_TIMEOUT_S", "0")]
)
def test_settings_reject_out_of_range_values(variable):
    name, value = variable

    with pytest.raises(pydantic.ValidationError):
        Settings.from_env({"OLLAMA_MODEL": MODEL, name: value})


def test_settings_are_read_only():
    settings = Settings.from_env({"OLLAMA_MODEL": MODEL})

    with pytest.raises(pydantic.ValidationError):
        settings.ollama_model = "another-model"
