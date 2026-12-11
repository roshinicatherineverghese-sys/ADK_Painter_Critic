"""Offline structural validation without importing unavailable remote model libs."""
from pathlib import Path
import ast

root = Path(__file__).resolve().parents[1]

def test_native_adk_used():
    src = (root / "agents.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "LoopAgent(" in src
    assert "LlmAgent(" in src
    assert "exit_loop" in src
    assert "types.Blob(mime_type=\"image/png\", data=png)" in src
    assert "max_iterations=max_rounds" in src
    assert "before_model_callback" in src
    assert "submit_critique" in src

def test_one_runner_call():
    src = (root / "main.py").read_text(encoding="utf-8")
    assert src.count("runner.run_async(") == 1
    assert "--max-rounds" in src
    assert "create_bedrock_model()" in src
