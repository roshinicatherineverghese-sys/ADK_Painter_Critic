"""Run one ADK-managed Painter+Critic conversation, saving all round PNGs."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


def _event_as_dict(event) -> dict[str, Any]:
    """Serialize event content without embedding binary artifacts or secrets."""
    author = getattr(event, "author", None) or "unknown"
    result: dict[str, Any] = {"author": author, "parts": []}
    for part in getattr(getattr(event, "content", None), "parts", None) or []:
        if getattr(part, "text", None):
            result["parts"].append({"type": "text", "text": part.text})
        if getattr(part, "function_call", None):
            fc = part.function_call
            result["parts"].append({"type": "tool_call", "name": fc.name,
                                    "args": dict(fc.args or {})})
        if getattr(part, "function_response", None):
            fr = part.function_response
            result["parts"].append({"type": "tool_result", "name": fr.name,
                                    "result": fr.response})
        if getattr(part, "inline_data", None):
            result["parts"].append({"type": "image", "mime_type": part.inline_data.mime_type})
    actions = getattr(event, "actions", None)
    if actions and getattr(actions, "escalate", False):
        result["exit_loop_called"] = True
    return result


def _format_event(event_dict: dict[str, Any]) -> str:
    sections: list[str] = []
    for part in event_dict["parts"]:
        kind = part["type"]
        if kind == "text":
            sections.append(part["text"])
        elif kind == "tool_call":
            sections.append(f"CALL {part['name']}({json.dumps(part['args'], ensure_ascii=False)})")
        elif kind == "tool_result":
            sections.append(f"RESULT {part['name']}: {json.dumps(part['result'], ensure_ascii=False, default=str)}")
        elif kind == "image":
            sections.append(f"[inline image {part['mime_type']}]")
    if event_dict.get("exit_loop_called"):
        sections.append("[ADK exit_loop signal received]")
    return "\n".join(sections)


async def run(output_dir: Path, rounds: int) -> None:
    # ADK/LiteLLM imports occur only in live mode; offline tool tests need no API.
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types
    from agents import SUBJECT, VisionHooks, build_agent, create_bedrock_model
    import canvas_tools

    # Protect previous runs and their required round PNGs from accidental overwrite.
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"Output folder is not empty: {output_dir}. Choose a fresh --output directory.")

    canvas_tools.reset_board()
    model = create_bedrock_model()
    hooks = VisionHooks(output_dir)
    agent = build_agent(model, hooks, max_rounds=rounds)
    service = InMemorySessionService()
    app_name, user_id, session_id = "painter_critic_demo", "student", "art_session"
    await service.create_session(app_name=app_name, user_id=user_id, session_id=session_id)
    runner = Runner(agent=agent, app_name=app_name, session_service=service)
    message = types.Content(role="user", parts=[types.Part(text=(
        f"Create and refine the artwork described below. Subject: {SUBJECT} "
        "Work in ADK Painter/Critic rounds, until Critic calls exit_loop "
        f"or the {rounds} round cap is reached."
    ))])

    output_dir.mkdir(parents=True, exist_ok=True)
    logfile = output_dir / "conversation_log.txt"
    eventfile = output_dir / "conversation_events.jsonl"
    had_events = False
    try:
        with logfile.open("w", encoding="utf-8") as log, eventfile.open("w", encoding="utf-8") as ev:
            log.write("PAINTER + CRITIC — full ADK event conversation\n")
            log.write(f"Subject: {SUBJECT}\nMax rounds: {rounds}\n")
            log.write("Both agents received actual PNG bytes before model calls; ")
            log.write("see image_delivery_log.jsonl for image SHA-256 evidence.\n\n")
            async for event in runner.run_async(user_id=user_id, session_id=session_id,
                                                new_message=message):
                had_events = True
                item = _event_as_dict(event)
                ev.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
                ev.flush()
                formatted = _format_event(item)
                if formatted:
                    line = f"\n[{item['author']}]\n{formatted}\n"
                    log.write(line)
                    log.flush()
                    print(line[:700], flush=True)
        if not had_events:
            raise RuntimeError("No ADK events received; check model connectivity and credentials")
    finally:
        # Even if the run fails, any completed rounds and transcript remain.
        print(f"Saved {canvas_tools.BOARD.round_number} round PNG(s) in {output_dir / 'images'}")
        print(f"Conversation log: {logfile}")
        print(f"Image delivery log: {hooks.delivery_log}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ADK Painter+Critic multimodal drawing assignment")
    parser.add_argument("--max-rounds", type=int, default=8,
                        help="ADK LoopAgent cap, 1..30 (default 8)")
    parser.add_argument("--output", type=Path, default=Path("outputs"),
                        help="Directory for round PNGs and conversation logs")
    args = parser.parse_args()
    if not 1 <= args.max_rounds <= 30:
        parser.error("--max-rounds must be within 1..30")
    load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=False)
    asyncio.run(run(args.output, args.max_rounds))


if __name__ == "__main__":
    main()
