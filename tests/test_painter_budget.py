"""Exercise the real ADK Runner and callbacks with an offline, tool-hungry model."""
import asyncio
import io
import os
import sys
from pathlib import Path

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from PIL import Image
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

import canvas_tools
from agents import MAX_PAINTER_OPERATIONS, VisionHooks, build_agent


class OfflineModel(BaseLlm):
    model: str = "offline"
    role: str = "Painter"
    batch_size: int = 1
    calls: int = 0
    images: list[bytes] = []
    exit_after: int = 0
    finish_early: bool = False
    critique_batch: int = 1
    exit_via_tool: bool = False
    prompts: list[str] = []
    improve_from_feedback: bool = False
    score_by_round: bool = False

    async def generate_content_async(self, llm_request, stream=False):
        self.calls += 1
        # A runaway Painter would fail deterministically, without network.
        assert self.calls <= 100, "Painter failed to relinquish control"
        image = llm_request.contents[-1].parts[-1].inline_data
        assert image.mime_type == "image/png"
        with Image.open(io.BytesIO(image.data)) as png:
            assert png.size == (200, 200)
        self.images.append(image.data)
        self.prompts.append(llm_request.contents[-1].parts[0].text)
        if self.role == "Painter" and self.finish_early:
            parts = [types.Part(text="Canvas ready for review.")]
        elif self.role == "Painter":
            refinement = self.improve_from_feedback and "add moon at 150,30" in self.prompts[-1]
            parts = [types.Part(function_call=types.FunctionCall(
                name="draw_ellipse" if refinement else "draw_rectangle",
                args=({"x0": 140, "y0": 20, "x1": 160, "y1": 40, "color": "yellow"}
                      if refinement else
                      {"x0": 10, "y0": 10, "x1": 30, "y1": 30, "color": "red"}),
            )) for _ in range(self.batch_size)]
        else:
            # Never voluntarily finish: keep trying to submit feedback on
            # every model call, with conflicting scores in a duplicate batch.
            parts = [types.Part(function_call=types.FunctionCall(
                name="submit_critique", args={"what_works": "red shape",
                    "needs_improvement": "more detail", "next_steps": "add moon at 150,30",
                    "quality_score": (min(10, 7 + canvas_tools.BOARD.round_number)
                                      if self.score_by_round else 8) if index == 0 else 2,
                    "drawing_complete": bool(not self.exit_via_tool and self.exit_after and
                        canvas_tools.BOARD.round_number >= self.exit_after)},
            )) for index in range(self.critique_batch)]
            if self.exit_via_tool and self.exit_after and canvas_tools.BOARD.round_number >= self.exit_after:
                parts.append(types.Part(function_call=types.FunctionCall(name="exit_loop", args={})))
        yield LlmResponse(content=types.Content(role="model", parts=parts))


@pytest.mark.parametrize("batch_size", [1, 25])
@pytest.mark.parametrize("exit_after", [0, 1, 2, 3])
@pytest.mark.parametrize("exit_via_tool", [False, True])
def test_hard_budget_and_native_handoff(tmp_path, batch_size, exit_after, exit_via_tool):
    async def run():
        canvas_tools.reset_board()
        painter = OfflineModel(batch_size=batch_size)
        critic = OfflineModel(role="Critic", exit_after=exit_after, exit_via_tool=exit_via_tool)
        hooks = VisionHooks(tmp_path)
        agent = build_agent(painter, hooks, max_rounds=4)
        agent.sub_agents[1].model = critic
        service = InMemorySessionService()
        await service.create_session(app_name="offline", user_id="test", session_id="test")
        runner = Runner(agent=agent, app_name="offline", session_service=service)
        events = [event async for event in runner.run_async(
            user_id="test", session_id="test",
            new_message=types.Content(role="user", parts=[types.Part(text="Paint.")]),
        )]
        rounds = exit_after or 4
        assert canvas_tools.BOARD.round_number == rounds
        assert canvas_tools.BOARD.total_operations == rounds * MAX_PAINTER_OPERATIONS
        assert painter.calls == rounds * (MAX_PAINTER_OPERATIONS if batch_size == 1 else 1)
        assert len(list((tmp_path / "images").glob("*.png"))) == rounds
        for index in range(rounds):
            saved = (tmp_path / "images" / f"round_{index + 1:03d}.png").read_bytes()
            assert critic.images[index] == saved
        assert critic.calls == rounds
        assert any(e.author == "Critic" for e in events)
        assert any(e.actions.escalate for e in events) == bool(exit_after)
        session = await service.get_session(app_name="offline", user_id="test", session_id="test")
        assert "add moon" in session.state["critic_feedback"]
        assert session.state["round_draw_operations"] == MAX_PAINTER_OPERATIONS
    asyncio.run(run())


def test_round_limit(tmp_path):
    model = OfflineModel()
    hooks = VisionHooks(tmp_path)
    assert build_agent(model, hooks, max_rounds=30).max_iterations == 30
    with pytest.raises(ValueError):
        build_agent(model, hooks, max_rounds=31)


def test_early_completion_still_saves_and_reviews(tmp_path):
    async def run():
        canvas_tools.reset_board()
        painter = OfflineModel(finish_early=True)
        critic = OfflineModel(role="Critic")
        agent = build_agent(painter, VisionHooks(tmp_path), max_rounds=2)
        agent.sub_agents[1].model = critic
        service = InMemorySessionService()
        await service.create_session(app_name="offline", user_id="test", session_id="test")
        runner = Runner(agent=agent, app_name="offline", session_service=service)
        async for _ in runner.run_async(user_id="test", session_id="test",
                new_message=types.Content(role="user", parts=[types.Part(text="Paint.")])):
            pass
        assert painter.calls == 2
        assert canvas_tools.BOARD.total_operations == 0
        assert canvas_tools.BOARD.round_number == 2
        assert len(list((tmp_path / "images").glob("*.png"))) == 2
        assert len(critic.images) == 2
    asyncio.run(run())


@pytest.mark.parametrize("rounds", [1, 3])
@pytest.mark.parametrize("batch", [1, 12])
def test_repeating_critic_finishes_and_hands_back(tmp_path, rounds, batch):
    async def run():
        canvas_tools.reset_board()
        painter = OfflineModel(batch_size=25)
        critic = OfflineModel(role="Critic", critique_batch=batch)
        agent = build_agent(painter, VisionHooks(tmp_path), max_rounds=rounds)
        agent.sub_agents[1].model = critic
        service = InMemorySessionService()
        await service.create_session(app_name="offline", user_id="test", session_id="test")
        runner = Runner(agent=agent, app_name="offline", session_service=service)
        events = [e async for e in runner.run_async(user_id="test", session_id="test",
            new_message=types.Content(role="user", parts=[types.Part(text="Paint.")]))]
        results = [p.function_response.response for e in events if e.content
                   for p in e.content.parts if p.function_response and
                   p.function_response.name == "submit_critique"]
        accepted = [r for r in results if r.get("status") == "feedback_saved"]
        assert len(accepted) == rounds
        assert all(r["quality_score"] == 8 for r in accepted)
        assert len(results) == rounds * batch
        assert critic.calls == painter.calls == rounds
        assert not any(e.actions.escalate for e in events)
        assert canvas_tools.BOARD.round_number == rounds
        assert len(list((tmp_path / "images").glob("*.png"))) == rounds
        for i in range(rounds):
            assert critic.images[i] == (tmp_path / "images" / f"round_{i+1:03d}.png").read_bytes()
        for prompt in painter.prompts[1:]:
            assert "add moon at 150,30" in prompt
        session = await service.get_session(app_name="offline", user_id="test", session_id="test")
        assert session.state["critic_score"] == 8
        assert '"round": ' + str(rounds) in session.state["critic_feedback"]
    asyncio.run(run())
