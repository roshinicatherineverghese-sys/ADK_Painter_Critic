"""Check real LiteLlm request construction, stopping before any network call."""
import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from google.adk.models.llm_request import LlmRequest
from google.genai import types

from agents import create_bedrock_model, build_agent, VisionHooks


def test_bedrock_adapter_and_sequential_request(monkeypatch, tmp_path):
    # Never load the user's actual credentials during tests.
    monkeypatch.setattr("dotenv.load_dotenv", lambda **kwargs: None)
    monkeypatch.setenv("BEDROCK_API_KEY", "offline-placeholder")
    model = create_bedrock_model()
    root = build_agent(model, VisionHooks(tmp_path), max_rounds=30)
    assert all(agent.model is model for agent in root.sub_agents)
    assert root.max_iterations == 30

    class RequestCaptured(Exception):
        pass

    captured = {}

    async def capture(**kwargs):
        captured.update(kwargs)
        raise RequestCaptured()

    monkeypatch.setattr(type(model.llm_client), "acompletion", AsyncMock(side_effect=capture))
    request = LlmRequest(contents=[types.Content(role="user", parts=[types.Part(text="Draw.")])],
        config=types.GenerateContentConfig(tools=[types.Tool(function_declarations=[
            types.FunctionDeclaration(name="draw_rectangle", description="Draw a rectangle")
        ])]))

    async def run():
        with pytest.raises(RequestCaptured):
            async for _ in model.generate_content_async(request):
                pass
    asyncio.run(run())
    assert captured["model"] == "openai/google.gemma-4-31b"
    assert captured["api_base"] == "https://bedrock-mantle.eu-central-1.api.aws/openai/v1"
    assert captured["api_key"] == "offline-placeholder"
    assert captured["parallel_tool_calls"] is False
    assert captured["tools"]


def test_missing_bedrock_key(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda **kwargs: None)
    monkeypatch.delenv("BEDROCK_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="BEDROCK_API_KEY is missing"):
        create_bedrock_model()


def test_loads_project_dotenv(monkeypatch):
    def load_local(**kwargs):
        assert kwargs["dotenv_path"] == Path(__file__).resolve().parents[1] / ".env"
        assert kwargs["override"] is False
        monkeypatch.setenv("BEDROCK_API_KEY", "offline-dotenv-placeholder")
    monkeypatch.delenv("BEDROCK_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", load_local)
    assert create_bedrock_model().model == "openai/google.gemma-4-31b"
