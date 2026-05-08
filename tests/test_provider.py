"""Tests for pydantic_ai_llamastack provider — server mode and library mode."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel

from pydantic_ai_llamastack import LlamaStackProvider


# ---------------------------------------------------------------------------
# Server-mode provider construction
# ---------------------------------------------------------------------------


class TestLlamaStackProviderServerMode:
    def test_default_construction(self) -> None:
        provider = LlamaStackProvider()
        assert provider.name == "llama-stack"
        assert "localhost:8321" in provider.base_url
        assert isinstance(provider.client, AsyncOpenAI)

    def test_explicit_base_url(self) -> None:
        provider = LlamaStackProvider(base_url="http://my-server:9999/v1")
        assert "my-server:9999" in provider.base_url

    def test_explicit_api_key(self) -> None:
        provider = LlamaStackProvider(api_key="secret-key")
        assert provider.client.api_key == "secret-key"

    def test_default_api_key_is_not_needed(self) -> None:
        provider = LlamaStackProvider()
        assert provider.client.api_key == "not-needed"

    def test_env_var_base_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLAMA_STACK_BASE_URL", "http://env-host:1234/v1")
        provider = LlamaStackProvider()
        assert "env-host:1234" in provider.base_url

    def test_env_var_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLAMA_STACK_API_KEY", "env-key")
        provider = LlamaStackProvider()
        assert provider.client.api_key == "env-key"

    def test_custom_http_client(self) -> None:
        custom = httpx.AsyncClient()
        provider = LlamaStackProvider(http_client=custom)
        assert isinstance(provider.client, AsyncOpenAI)

    def test_repr(self) -> None:
        provider = LlamaStackProvider()
        r = repr(provider)
        assert "LlamaStackProvider" in r
        assert "llama-stack" in r


# ---------------------------------------------------------------------------
# Library-mode provider construction
# ---------------------------------------------------------------------------


class TestLlamaStackProviderLibraryMode:
    def test_rejects_base_url_with_library_client(self) -> None:
        from llama_stack.core.library_client import AsyncLlamaStackAsLibraryClient

        client = AsyncLlamaStackAsLibraryClient.__new__(AsyncLlamaStackAsLibraryClient)
        with pytest.raises(AssertionError, match="base_url"):
            LlamaStackProvider(library_client=client, base_url="http://nope")

    def test_rejects_api_key_with_library_client(self) -> None:
        from llama_stack.core.library_client import AsyncLlamaStackAsLibraryClient

        client = AsyncLlamaStackAsLibraryClient.__new__(AsyncLlamaStackAsLibraryClient)
        with pytest.raises(AssertionError, match="api_key"):
            LlamaStackProvider(library_client=client, api_key="nope")

    def test_rejects_http_client_with_library_client(self) -> None:
        from llama_stack.core.library_client import AsyncLlamaStackAsLibraryClient

        client = AsyncLlamaStackAsLibraryClient.__new__(AsyncLlamaStackAsLibraryClient)
        with pytest.raises(AssertionError, match="http_client"):
            LlamaStackProvider(library_client=client, http_client=httpx.AsyncClient())

    def test_library_mode_creates_openai_client(self) -> None:
        from llama_stack.core.library_client import AsyncLlamaStackAsLibraryClient

        client = AsyncLlamaStackAsLibraryClient.__new__(AsyncLlamaStackAsLibraryClient)
        client.provider_data = None
        client.route_impls = None
        provider = LlamaStackProvider(library_client=client)
        assert provider.name == "llama-stack"
        assert isinstance(provider.client, AsyncOpenAI)
        assert "llama-stack-library" in provider.base_url


# ---------------------------------------------------------------------------
# Provider used with both model types
# ---------------------------------------------------------------------------


class TestProviderWithModels:
    def test_chat_model_with_provider(self) -> None:
        provider = LlamaStackProvider(base_url="http://localhost:8321/v1")
        model = OpenAIChatModel("meta-llama/Llama-3.2-3B-Instruct", provider=provider)
        assert model.model_name == "meta-llama/Llama-3.2-3B-Instruct"
        assert model.system == "llama-stack"

    def test_responses_model_with_provider(self) -> None:
        provider = LlamaStackProvider(base_url="http://localhost:8321/v1")
        model = OpenAIResponsesModel("meta-llama/Llama-3.2-3B-Instruct", provider=provider)
        assert model.model_name == "meta-llama/Llama-3.2-3B-Instruct"
        assert model.system == "llama-stack"


# ---------------------------------------------------------------------------
# Library transport — unit-level
# ---------------------------------------------------------------------------


class TestLlamaStackLibraryTransport:
    def test_uninitialized_client_raises(self) -> None:
        from llama_stack.core.library_client import AsyncLlamaStackAsLibraryClient

        from pydantic_ai_llamastack._transport import LlamaStackLibraryTransport

        client = AsyncLlamaStackAsLibraryClient.__new__(AsyncLlamaStackAsLibraryClient)
        client.route_impls = None
        client.provider_data = None
        transport = LlamaStackLibraryTransport(client)

        request = httpx.Request("POST", "http://llama-stack-library/v1/chat/completions")

        with pytest.raises(RuntimeError, match="not initialized"):
            asyncio.get_event_loop().run_until_complete(
                transport.handle_async_request(request)
            )


# ---------------------------------------------------------------------------
# End-to-end (requires a running Llama Stack server or library deps)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    True,  # flip to False when you have a Llama Stack server running
    reason="Requires a running Llama Stack server with a registered model",
)
class TestEndToEnd:
    """Smoke tests that actually run inference. Skipped by default."""

    MODEL = "meta-llama/Llama-3.2-3B-Instruct"

    @pytest.mark.asyncio
    async def test_server_mode_chat(self) -> None:
        from pydantic_ai import Agent

        provider = LlamaStackProvider()
        model = OpenAIChatModel(self.MODEL, provider=provider)
        agent = Agent(model)
        result = await agent.run("Say hello in one word.")
        assert isinstance(result.output, str)
        assert len(result.output) > 0

    @pytest.mark.asyncio
    async def test_library_mode_chat(self) -> None:
        from pydantic_ai import Agent
        from llama_stack.core.library_client import AsyncLlamaStackAsLibraryClient

        async with AsyncLlamaStackAsLibraryClient("starter") as ls_client:
            provider = LlamaStackProvider(library_client=ls_client)
            model = OpenAIChatModel(self.MODEL, provider=provider)
            agent = Agent(model)
            result = await agent.run("Say hello in one word.")
            assert isinstance(result.output, str)
            assert len(result.output) > 0
