"""ADK-native two-agent Painter -> Critic iterative raster illustration."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from google.adk.agents import LlmAgent, LoopAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import exit_loop
from google.adk.tools.tool_context import ToolContext
from google.genai import types

import canvas_tools

MAX_PAINTER_OPERATIONS = 15
BEDROCK_MODEL = "openai/google.gemma-4-31b"
BEDROCK_API_BASE = "https://bedrock-mantle.eu-central-1.api.aws/openai/v1"


def create_bedrock_model() -> BaseLlm:
    """Build the shared OpenAI-compatible adapter without contacting Bedrock."""
    from dotenv import load_dotenv
    from google.adk.models.lite_llm import LiteLlm

    load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=False)
    api_key = os.getenv("BEDROCK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("BEDROCK_API_KEY is missing. Add it to your local .env file.")
    return LiteLlm(
        model=BEDROCK_MODEL,
        api_base=BEDROCK_API_BASE,
        api_key=api_key,
        parallel_tool_calls=False,
    )


SUBJECT = (
    "Make a clear, charming, flat-color pixel-style night scene on a 200x200 canvas. "
    "The scene has a dark blue sky, a large warm yellow crescent-like moon "
    "(a yellow circle with a smaller dark overlay is acceptable), 3-5 tiny stars, "
    "layered distant blue hills, dark pine trees, and a small cozy cabin "
    "with one glowing window in the foreground. Use bold simple geometric shapes."
)


class VisionHooks:
    """Save at critic turn start and attach real image bytes to both agents."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.images_dir = output_dir / "images"
        self.delivery_log = output_dir / "image_delivery_log.jsonl"
        self.delivery_log.parent.mkdir(parents=True, exist_ok=True)
        self._painter_calls = 0
        self._critique_reserved = False

    def before_painter(self, callback_context) -> None:
        """Reset once per agent turn, not once per model request."""
        self._painter_calls = 0

    def painter_before_tool(self, tool, args, tool_context) -> dict | None:
        """Reserve a slot before execution, including calls in a parallel batch.

        ADK 2.14.1 uses a non-None return as the tool result and skips the
        tool body. This synchronous check has no await between check/reserve.
        Count attempts so invalid drawing requests cannot evade the budget.
        """
        if self._painter_calls >= MAX_PAINTER_OPERATIONS:
            return {"status": "drawing_budget_exhausted", "limit": MAX_PAINTER_OPERATIONS}
        self._painter_calls += 1
        return None

    def before_critic(self, callback_context) -> None:
        """Runs once for each Critic turn (i.e., once after each Painter turn)."""
        self._critique_reserved = False
        changed = canvas_tools.BOARD.operations_since_snapshot
        digest = hashlib.sha256(canvas_tools.BOARD.png_bytes()).hexdigest()
        previous_digest = callback_context.state.get("current_image_sha256")
        unchanged = previous_digest == digest
        callback_context.state["image_unchanged"] = unchanged
        callback_context.state["current_image_sha256"] = digest
        path = canvas_tools.BOARD.save_round(self.images_dir)
        callback_context.state["current_round"] = canvas_tools.BOARD.round_number
        callback_context.state["current_image"] = str(path)
        callback_context.state["round_draw_operations"] = changed
        print(f"[Round {canvas_tools.BOARD.round_number:03d}] Saved: {path} (drawing operations: {changed})", flush=True)
        if unchanged:
            print("[Visual comparison] No visual improvement occurred: PNG SHA-256 unchanged.", flush=True)
        return None

    def _deliver(self, callback_context, llm_request, *, role: str) -> None:
        """Inject a separate user message to ensure LiteLLM keeps image parts.

        Don't put `inline_data` inside a tool-function-response Content; some
        LiteLLM adapters drop extra parts when that Content holds tool replies.
        """
        if role == "Painter":
            png = canvas_tools.BOARD.png_bytes()
            feedback = (callback_context.state.get("critic_feedback") or
                        callback_context.state.get("critic_summary") or
                        "No previous critique: this is the first round.")
            prompt = (
                f"CURRENT 200x200 CANVAS (real PNG attached). Round being painted: "
                f"{canvas_tools.BOARD.round_number + 1}. "
                f"Subject: {SUBJECT}\n"
                f"PREVIOUS CRITIC FEEDBACK: {feedback}\n"
                "See the pixels yourself. Draw with tools at precise coordinates. "
                "Keep useful existing shapes; change only what needs improving. "
                "After using tools, describe what changed briefly."
            )
        else:
            path = callback_context.state.get("current_image")
            if not path:
                raise RuntimeError("Critic invoked before a round image was saved")
            png = Path(path).read_bytes()
            prompt = (
                f"ACTUAL PAINTED IMAGE for completed round "
                f"{canvas_tools.BOARD.round_number}, attached as PNG. "
                f"Subject: {SUBJECT}\n"
                f"UNCHANGED FROM PREVIOUS ROUND: {callback_context.state.get('image_unchanged', False)}. "
                "Review the VISUAL image, not just the tool history. "
                "Use submit_critique to pass specific coordinate-based next steps "
                "to Painter. Set drawing_complete=true in that call only if "
                "the picture is sufficiently complete. The tool ends your turn."
            )

        # Place a fresh USER turn after any ADK function_response messages.
        # The model receives the actual PNG, not a filepath or textual caption.
        llm_request.contents.append(types.Content(role="user", parts=[
            types.Part(text=prompt),
            types.Part(inline_data=types.Blob(mime_type="image/png", data=png)),
        ]))

        with self.delivery_log.open("a", encoding="utf-8") as file:
            file.write(json.dumps({
                "agent": role,
                "round": (canvas_tools.BOARD.round_number + (role == "Painter")),
                "mime_type": "image/png",
                "canvas": [200, 200],
                "bytes": len(png),
                "sha256": hashlib.sha256(png).hexdigest(),
                "image_part_injected": True,
            }) + "\n")
        return None

    def painter_before_model(self, callback_context, llm_request) -> LlmResponse | None:
        if self._painter_calls >= MAX_PAINTER_OPERATIONS:
            # A final text response ends only this LlmAgent turn. Do not set
            # escalate (which exits LoopAgent) or end_invocation (which can
            # prevent the Critic from running). No further model call occurs.
            return LlmResponse(content=types.Content(role="model", parts=[
                types.Part(text="Painter drawing budget reached; canvas ready for Critic.")
            ]))
        return self._deliver(callback_context, llm_request, role="Painter")

    def critic_before_model(self, callback_context, llm_request) -> None:
        return self._deliver(callback_context, llm_request, role="Critic")

    def critic_before_tool(self, tool, args, tool_context) -> dict | None:
        if tool.name == "submit_critique":
            # Synchronous reservation also protects against duplicate batches.
            if self._critique_reserved:
                tool_context.actions.skip_summarization = True
                return {"status": "critique_already_submitted"}
            self._critique_reserved = True
        elif tool.name == "exit_loop":
            if (not self._critique_reserved or
                    tool_context.state.get("critic_score", 0) < 8):
                return {"status": "exit_not_eligible"}
        return None


def submit_critique(what_works: str, needs_improvement: str,
                    next_steps: str, quality_score: int,
                    tool_context: ToolContext,
                    drawing_complete: bool = False) -> dict[str, Any]:
    """Give Painter structured visual feedback about the latest image.

    next_steps MUST list precise changes with approximate 200x200 coordinates.
    Score is a subjective 1..10 estimate, not a computed quality metric.
    drawing_complete requests exit_loop after saving satisfactory feedback.
    """
    score = max(1, min(10, int(quality_score)))
    requested_score = score
    unchanged = bool(tool_context.state.get("image_unchanged", False))
    if unchanged:
        score = min(score, tool_context.state.get("critic_score", score))
        needs_improvement = (
            "No visual improvement occurred: image identical to previous round. "
            + needs_improvement
        )
    feedback = {
        "round": canvas_tools.BOARD.round_number,
        "what_works": what_works,
        "needs_improvement": needs_improvement,
        "next_steps": next_steps,
        "quality_score": score,
        "requested_quality_score": requested_score,
        "image_unchanged": unchanged,
        "image_sha256": tool_context.state.get("current_image_sha256"),
        "drawing_complete": drawing_complete,
    }
    tool_context.state["critic_feedback"] = json.dumps(feedback, ensure_ascii=False)
    tool_context.state["critic_score"] = score
    tool_context.state["critic_summary"] = json.dumps(feedback, ensure_ascii=False)
    # ADK 2.14.1 Event.is_final_response treats this tool result as final.
    # This ends only the LlmAgent turn; escalation exits the parent LoopAgent.
    tool_context.actions.skip_summarization = True
    if drawing_complete and score >= 8:
        exit_loop(tool_context)
    print(f"[Critic] {feedback['round']}: {score}/10 | Next: {next_steps}", flush=True)
    return {"status": "feedback_saved", **feedback}


def build_agent(model: BaseLlm, hooks: VisionHooks, max_rounds: int = 8):
    if max_rounds < 1 or max_rounds > 30:
        raise ValueError("max_rounds must be between 1 and 30")

    painter = LlmAgent(
        name="Painter",
        description="Draws and revises pixels on a shared 200x200 canvas using tools.",
        model=model,
        instruction=(
            "You are Painter, a geometric pixel illustrator. You SEE the actual "
            "current PNG on every model call. Draw by calling canvas tools; "
            "don't give drawing instructions without using tools. "
            "Coordinates: (0,0)=top-left, x increases right, y increases down, "
            "range 0..199. Background already starts dark navy. "
            "Five tools: fill_background, draw_rectangle, draw_ellipse, "
            "draw_line, draw_triangle. Draw in layers (background first, "
            "foreground last). One tool changes many pixels. "
            "For the opening round make several visually obvious shapes. "
            "In later rounds read the critic_feedback and refine existing pixels "
            "Prioritize the critic's next_steps with observable pixel changes: "
            "layer hill silhouettes in distinct blues, build pine trunks with "
            "stacked triangular foliage, and give the cabin a roof and glowing window. "
            "Do not repeat a shape at identical coordinates/colors or finish "
            "without changes while feedback still requests improvements. "
            "Don't redraw the background during refinements because it erases "
            "everything. Work for the SUBJECT in the newest image request. "
            "Avoid text and avoid pixel-perfect complexity. "
            "Your final text should concisely describe changes actually made."
            f" You have at most {MAX_PAINTER_OPERATIONS} drawing calls per turn; prioritize useful changes."
            " Call one drawing tool at a time and wait for its result."
        ),
        tools=canvas_tools.DRAW_TOOLS,
        before_agent_callback=hooks.before_painter,
        before_tool_callback=hooks.painter_before_tool,
        before_model_callback=hooks.painter_before_model,
    )

    critic = LlmAgent(
        name="Critic",
        description="Visually reviews each saved PNG and directs the next painter iteration.",
        model=model,
        instruction=(
            "You are Critic, a careful visual art reviewer. Inspect the ACTUAL "
            "PNG image provided with your model input. You do not draw. "
            "Check EVERY requirement of the original subject against the pixels. "
            "In what_works and needs_improvement explicitly assess: (1) warm "
            "crescent-like moon and 3-5 distinct stars against dark blue sky; "
            "(2) distinct overlapping blue hill layers with depth; (3) recognizable "
            "pine silhouettes with trunks and layered/tapered foliage; (4) a cozy "
            "cabin with a readable roof and glowing window; (5) foreground, "
            "balance, contrast, spacing, occlusion and overall visual quality. "
            "Technical presence alone is insufficient: assess recognizability, "
            "arrangement and reasonable detail within the simple flat-color style. "
            "Do not award 8+ or approve completion if any required element is "
            "missing, ambiguous, poorly arranged or still needs substantial refinement. "
            "Scores 9-10 require a coherent polished scene, not merely basic shapes. "
            "An unchanged image cannot earn a higher score; acknowledge no visual "
            "improvement. Pixel changes alone do not prove better visual quality. "
            "ALWAYS call submit_critique once for every image you review, "
            "with: what_works, needs_improvement, next_steps, quality_score. "
            "Make next_steps a prioritized list of specific visual edits with "
            "tool names, coordinates, colors and layering order, feasible in 15 calls. "
            "Your feedback is passed to the Painter in the next round. "
            "submit_critique ends your turn immediately. In that same call, "
            "set drawing_complete=true to request the built-in exit_loop "
            "ONLY if the art looks complete, has key subject elements, "
            "the subjective quality score is at least 8. Completion is allowed "
            "in ANY round; do not wait for a minimum round count. Otherwise finish normally to "
            "allow another round. The LoopAgent also enforces a hard maximum. "
            "Keep a short human-readable critique in your final response."
        ),
        tools=[submit_critique, exit_loop],
        output_key="critic_summary",
        before_agent_callback=hooks.before_critic,
        before_tool_callback=hooks.critic_before_tool,
        before_model_callback=hooks.critic_before_model,
    )

    # Native ADK control of all turns. Never call painter/critic in a manual loop.
    return LoopAgent(
        name="PainterCriticLoop",
        sub_agents=[painter, critic],
        max_iterations=max_rounds,
    )
