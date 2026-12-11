"""Check real ADK constructors and vision callback wiring WITHOUT any network calls.

Use after installing requirements.txt on the user's computer. The placeholder
key is never sent anywhere: we do not create an ADK Runner or call the model.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from PIL import Image
from google.adk.agents import LlmAgent, LoopAgent
from google.adk.models.lite_llm import LiteLlm

import canvas_tools
from agents import BEDROCK_MODEL, BEDROCK_API_BASE, VisionHooks, build_agent


def main():
    with TemporaryDirectory() as temp:
        canvas_tools.reset_board()
        model = LiteLlm(model=BEDROCK_MODEL,
                        api_base=BEDROCK_API_BASE,
                        api_key="offline-placeholder-not-a-key",
                        parallel_tool_calls=False)
        hooks = VisionHooks(Path(temp))
        root = build_agent(model, hooks, max_rounds=3)
        assert isinstance(root, LoopAgent)
        assert len(root.sub_agents) == 2
        painter, critic = root.sub_agents
        assert isinstance(painter, LlmAgent) and isinstance(critic, LlmAgent)
        assert painter.name == "Painter" and critic.name == "Critic"
        assert len(painter.tools) >= 3, "Painter has fewer than three draw tools"
        ctx = SimpleNamespace(state={})
        req = SimpleNamespace(contents=[])
        hooks.painter_before_model(ctx, req)
        part = req.contents[-1].parts[-1]
        assert part.inline_data is not None and part.inline_data.mime_type == "image/png"
        with Image.open(__import__("io").BytesIO(part.inline_data.data)) as img:
            assert img.size == (200, 200)
        canvas_tools.draw_ellipse(130, 25, 173, 68, "#ffde84")
        hooks.before_critic(ctx)
        req = SimpleNamespace(contents=[])
        hooks.critic_before_model(ctx, req)
        part = req.contents[-1].parts[-1]
        assert part.inline_data is not None and part.inline_data.mime_type == "image/png"
        assert (Path(temp) / "images" / "round_001.png").exists()
        assert "critic_feedback" not in ctx.state  # no artificial model output
    
    


if __name__ == "__main__":
    main()
