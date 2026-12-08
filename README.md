# Risk scoring agent on a local Ollama model

This repo runs one agent from the Week 8 multi-agent underwriting pipeline, the **risk scoring agent**, on a model served by **Ollama on this machine**. It is the on-prem version of the AWS repo, which runs the same agent on Amazon Bedrock.

The agent reads a case (what the intake and enrichment agents produced), scores the applicant's risk of future claims from 0 to 100, and writes the result.

```
data/cases/APP-100x.json  ──►  risk_scoring_agent(intake, enrichment, llm)  ──►  {risk_score, risk_level,
  {case_id, intake,             │                                                 risk_factors, rationale,
   enrichment}                  └─ llm = OllamaAdapter(local model)                model, usage, latency_ms}
```

## Adapter pattern

The agent depends only on the `LLM` interface in [llm.py](src/underwriting/llm.py). [ollama_adapter.py](src/underwriting/ollama_adapter.py) is the only module that talks to Ollama, and [bootstrap.py](src/underwriting/bootstrap.py) is the only place that picks it.

Compared with the AWS version:
- **The same:** the agent ([agents/risk_scoring.py](src/underwriting/agents/risk_scoring.py), unchanged from Week 8), its prompt and guardrails, the `LLM` interface, the command line and the cases.
- **Different:**
  - the adapter;
  - the wiring;
  - the settings;
  - storage, which reads and writes local files only.

Structured output comes from Ollama's `format` option: the answer's JSON schema constrains what the model can generate, and pydantic then validates it.

Nothing leaves this machine. The model, the cases and the results are all local, and there is no API key.

There is no fallback model. The likeliest failure, the Ollama server being down, would take a second local model down with it. The result's `fallback_error` is therefore always `null`.

## Layout

| Path | What |
|---|---|
| `src/underwriting/agents/risk_scoring.py` | The agent: one LLM call, then code checks the score and sets the level |
| `src/underwriting/ollama_adapter.py` | Ollama's chat API with the answer's schema as `format`; client errors become `LLMError` |
| `src/underwriting/storage.py` | Read and write JSON files |
| `src/underwriting/cli.py` | Container entry point that reads a case and writes the result |
| `data/cases/` | The three Week 8 test cases as the agent receives them. **APP-1003** is the shared test input |
| `Dockerfile` | Builds the agent image with Python 3.15 and a non-root user |
| `.env.example` | Template for your git-ignored `.env`: the model and the server. No keys |
| `.github/workflows/ci.yml` | Runs `ruff` and `pytest` on every pull request and every push to `main` |

## Run with Docker

Start Docker Desktop and Ollama on the host. Run these commands from the repository root
in a macOS terminal. Docker supplies the Python runtime and dependencies. Ollama runs the model
on the host.

Download the model once and build the image. Rebuild the image after changing the agent or its prompt.

```bash
ollama pull gemma4:e4b
docker build -t underwriting-onprem .
```

Score the shared test case:

```bash
mkdir -p output/local
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  -e OLLAMA_MODEL=gemma4:e4b \
  -v "$PWD/data/cases:/cases:ro" \
  -v "$PWD/output/local:/output" \
  underwriting-onprem \
  /cases/APP-1003.json /output/APP-1003.json
```

The container reaches Ollama through Docker Desktop's host address. It reads the case from
the read-only input mount, prints the result, and saves it to
`output/local/APP-1003.json` on the host.

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_MODEL` | `gemma4:e4b` | The model to call. The default Gemma model runs with thinking enabled |
| `OLLAMA_HOST` | `http://localhost:11434` | The Ollama server |
| `MAX_OUTPUT_TOKENS` | `16384` | Output token cap per call |
| `TEMPERATURE` | unset (the model's default) | 0–1 |
| `LLM_REQUEST_TIMEOUT_S` | `180` | How long to wait for one answer. A local model loads on its first call and runs slower than a hosted API |
