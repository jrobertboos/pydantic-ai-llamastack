# pydantic-ai-llamastack

[![PyPI version](https://badge.fury.io/py/pydantic-ai-llamastack.svg)](https://badge.fury.io/py/pydantic-ai-llamastack)
[![Python](https://img.shields.io/pypi/pyversions/pydantic-ai-llamastack.svg)](https://pypi.org/project/pydantic-ai-llamastack/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Pydantic AI provider for [Llama Stack](https://github.com/llamastack/llama-stack) — Meta's open-source platform for building AI applications.

## What is Llama Stack?

Llama Stack provides a standardized API for AI model inference, agents, tool use, safety, and more. It supports:

- **OpenAI-compatible APIs** at `/v1/chat/completions` and `/v1/responses` — works with any OpenAI client
- **Multiple backends**: Ollama, vLLM, Together, Fireworks, AWS Bedrock, and more
- **Full agentic features**: tool calling, structured outputs, streaming, safety shields

## What is this extension?

`pydantic-ai-llamastack` provides a `LlamaStackProvider` for [Pydantic AI](https://github.com/pydantic/pydantic-ai) that works with both `OpenAIChatModel` and `OpenAIResponsesModel`. It supports two modes:

1. **Server mode** — connect to a running Llama Stack server via HTTP (with a `base_url`)
2. **Library mode** — run Llama Stack in-process via `AsyncLlamaStackAsLibraryClient` (no server needed)

## Installation

```bash
pip install pydantic-ai-llamastack
```

For library mode, also install Llama Stack:

```bash
pip install 'pydantic-ai-llamastack[library]'
```

## Quick Start

### Server Mode

Start a Llama Stack server, then point the provider at it:

```bash
# Install & run Llama Stack with Ollama
pip install llama-stack
llama stack run ~/.llama/distributions/ollama/ollama-run.yaml
```

```python
import asyncio
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai_llamastack import LlamaStackProvider

async def main():
    provider = LlamaStackProvider()  # defaults to http://localhost:8321/v1
    model = OpenAIChatModel("meta-llama/Llama-3.2-3B-Instruct", provider=provider)
    agent = Agent(model)
    result = await agent.run("What is the capital of France?")
    print(result.output)

asyncio.run(main())
```

### Library Mode

No separate server — Llama Stack runs directly in your Python process:

```python
import asyncio
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai_llamastack import LlamaStackProvider
from llama_stack.core.library_client import AsyncLlamaStackAsLibraryClient

async def main():
    async with AsyncLlamaStackAsLibraryClient("starter") as ls_client:
        provider = LlamaStackProvider(library_client=ls_client)
        model = OpenAIChatModel("meta-llama/Llama-3.2-3B-Instruct", provider=provider)
        agent = Agent(model)
        result = await agent.run("What is the capital of France?")
        print(result.output)

asyncio.run(main())
```

## Usage

### Using `LlamaStackProvider` directly

`LlamaStackProvider` implements `Provider[AsyncOpenAI]`, so it plugs directly into
`OpenAIChatModel` and `OpenAIResponsesModel`:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai_llamastack import LlamaStackProvider

# --- Server mode ---
provider = LlamaStackProvider(base_url="http://localhost:8321/v1")

chat_model = OpenAIChatModel("meta-llama/Llama-3.2-3B-Instruct", provider=provider)
responses_model = OpenAIResponsesModel("meta-llama/Llama-3.2-3B-Instruct", provider=provider)

agent = Agent(chat_model)

# --- Library mode ---
from llama_stack.core.library_client import AsyncLlamaStackAsLibraryClient

async with AsyncLlamaStackAsLibraryClient("starter") as ls_client:
    provider = LlamaStackProvider(library_client=ls_client)
    model = OpenAIChatModel("meta-llama/Llama-3.2-3B-Instruct", provider=provider)
    agent = Agent(model)
    result = await agent.run("Hello!")
```

### Using the Responses API

```python
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai_llamastack import LlamaStackProvider

provider = LlamaStackProvider()
model = OpenAIResponsesModel("meta-llama/Llama-3.2-3B-Instruct", provider=provider)
```

### Connecting to a Remote Server

```python
from pydantic_ai_llamastack import LlamaStackProvider

provider = LlamaStackProvider(
    base_url="https://llama.example.com/v1",
    api_key="your-api-key",
)
```

### Structured Outputs

```python
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai_llamastack import LlamaStackProvider

class City(BaseModel):
    name: str
    country: str
    population: int

provider = LlamaStackProvider()
model = OpenAIChatModel("meta-llama/Llama-3.2-3B-Instruct", provider=provider)
agent = Agent(model, output_type=City)

result = await agent.run("Tell me about Paris")
print(f"{result.output.name} has {result.output.population:,} people")
```

### Using Tools

```python
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai_llamastack import LlamaStackProvider

provider = LlamaStackProvider()
model = OpenAIChatModel("meta-llama/Llama-3.2-3B-Instruct", provider=provider)
agent = Agent(model)

@agent.tool
async def get_weather(ctx: RunContext[None], city: str) -> str:
    """Get the weather for a city."""
    return f"The weather in {city} is sunny!"

result = await agent.run("What is the weather in Paris?")
```

## Configuration

### `LlamaStackProvider` constructor

| Parameter | Type | Description |
|-----------|------|-------------|
| `base_url` | `str \| None` | Llama Stack server URL. Defaults to `LLAMA_STACK_BASE_URL` env var, then `http://localhost:8321/v1`. |
| `api_key` | `str \| None` | API key. Defaults to `LLAMA_STACK_API_KEY` env var, then `"not-needed"`. |
| `library_client` | `AsyncLlamaStackAsLibraryClient \| None` | Library client for in-process mode. Mutually exclusive with `base_url`, `api_key`, and `http_client`. |
| `http_client` | `httpx.AsyncClient \| None` | Custom httpx client for server mode. |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `LLAMA_STACK_BASE_URL` | Default base URL for the Llama Stack server |
| `LLAMA_STACK_API_KEY` | Default API key for authentication |

## Model Names

Model names depend on how models are registered in your Llama Stack server:

```python
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai_llamastack import LlamaStackProvider

provider = LlamaStackProvider()

# Meta Llama models
model = OpenAIChatModel("meta-llama/Llama-3.2-3B-Instruct", provider=provider)
model = OpenAIChatModel("meta-llama/Llama-3.3-70B-Instruct", provider=provider)
model = OpenAIChatModel("meta-llama/Llama-4-Scout-17B-16E-Instruct", provider=provider)
```

List available models on a running server:

```bash
curl http://localhost:8321/v1/models
```

## How It Works

### Server Mode

Llama Stack exposes an OpenAI-compatible API at `/v1/chat/completions`. Server mode creates a standard `AsyncOpenAI` client pointed at the Llama Stack server URL. All Pydantic AI features (tools, structured outputs, streaming, etc.) work out of the box.

### Library Mode

Library mode uses a custom `httpx.AsyncBaseTransport` that intercepts the OpenAI SDK's HTTP requests and dispatches them through the `AsyncLlamaStackAsLibraryClient`'s in-process route handlers. This means:

- No network overhead — requests never leave your process
- The same `AsyncOpenAI` client type is used, so `OpenAIChatModel` and `OpenAIResponsesModel` work unchanged
- The caller manages the `AsyncLlamaStackAsLibraryClient` lifecycle (typically via `async with`)

## Troubleshooting

### Connection Errors in Server Mode

1. Make sure the Llama Stack server is running
2. Verify the base URL matches your server configuration (default port is 8321)

### Model Not Found

Check that the model is registered in your Llama Stack server:

```bash
curl http://localhost:8321/v1/models
```

### Library Mode Not Working

Install the required extras:

```bash
pip install 'pydantic-ai-llamastack[library]'
```

Make sure the distribution you reference (e.g., `"starter"`) is available and its dependencies are installed:

```bash
llama stack list-deps starter | xargs -L1 uv pip install
```

### Authentication Issues

For remote servers that require authentication, set the API key:

```python
provider = LlamaStackProvider(api_key="your-key")
# or
export LLAMA_STACK_API_KEY=your-key
```

## Resources

- [Llama Stack GitHub](https://github.com/llamastack/llama-stack)
- [Llama Stack Documentation](https://llama-stack.readthedocs.io/)
- [Llama Stack Client Python](https://github.com/llamastack/llama-stack-client-python)
- [Using Llama Stack as a Library](https://llamastack.github.io/docs/distributions/importing_as_library)
- [Pydantic AI Documentation](https://ai.pydantic.dev/)
- [Pydantic AI GitHub](https://github.com/pydantic/pydantic-ai)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License — see [LICENSE](LICENSE) file for details.
