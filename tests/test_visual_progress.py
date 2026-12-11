"""Offline visual-change and early-completion regressions through ADK Runner."""
import asyncio

import pytest
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

import canvas_tools
from agents import VisionHooks, build_agent
from test_painter_budget import OfflineModel


async def run_workflow(tmp_path, *, rounds, complete=0, refine=False, zero=False):
    canvas_tools.reset_board()
    painter = OfflineModel(batch_size=25, improve_from_feedback=refine, finish_early=zero)
    critic = OfflineModel(role="Critic", exit_after=complete, score_by_round=True)
    agent = build_agent(painter, VisionHooks(tmp_path), max_rounds=rounds)
    agent.sub_agents[1].model = critic
    service = InMemorySessionService()
    await service.create_session(app_name="offline", user_id="test", session_id="test")
    runner = Runner(agent=agent, app_name="offline", session_service=service)
    events = [e async for e in runner.run_async(user_id="test", session_id="test",
        new_message=types.Content(role="user", parts=[types.Part(text="Paint.")]))]
    feedback = [p.function_response.response for e in events if e.content
                for p in e.content.parts if p.function_response and
                p.function_response.name == "submit_critique"]
    return painter, critic, events, feedback


@pytest.mark.parametrize("zero", [False, True])
def test_identical_canvas_cannot_gain_score(tmp_path, capsys, zero):
    painter, critic, events, feedback = asyncio.run(run_workflow(tmp_path, rounds=3, zero=zero))
    assert [f["quality_score"] for f in feedback] == [8, 8, 8]
    assert [f["requested_quality_score"] for f in feedback] == [8, 9, 10]
    assert [f["image_unchanged"] for f in feedback] == [False, True, True]
    assert len({f["image_sha256"] for f in feedback}) == 1
    assert "No visual improvement occurred" in capsys.readouterr().out
    assert "No visual improvement occurred" in feedback[-1]["needs_improvement"]
    assert not any(e.actions.escalate for e in events)


def test_completion_in_round_two_has_no_extra_snapshot(tmp_path):
    painter, critic, events, feedback = asyncio.run(run_workflow(tmp_path, rounds=5, complete=2))
    assert painter.calls == critic.calls == 2
    assert canvas_tools.BOARD.round_number == 2
    assert sorted(p.name for p in (tmp_path / "images").glob("*.png")) == [
        "round_001.png", "round_002.png"]
    assert any(e.author == "Critic" and e.actions.escalate for e in events)
    assert feedback[-1]["drawing_complete"] is True


def test_feedback_drives_observable_refinement(tmp_path):
    painter, critic, events, feedback = asyncio.run(run_workflow(tmp_path, rounds=2, refine=True))
    assert "add moon at 150,30" in painter.prompts[1]
    assert painter.images[1] == critic.images[0]
    assert critic.images[1] != critic.images[0]
    assert feedback[1]["image_unchanged"] is False
    assert feedback[1]["quality_score"] == 9
    assert feedback[1]["image_sha256"] != feedback[0]["image_sha256"]


def test_native_loop_reaches_thirty_round_cap(tmp_path):
    painter, critic, events, feedback = asyncio.run(run_workflow(tmp_path, rounds=30))
    assert painter.calls == critic.calls == 30
    assert canvas_tools.BOARD.round_number == 30
    assert len(list((tmp_path / "images").glob("*.png"))) == 30
    assert not any(e.actions.escalate for e in events)
