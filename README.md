# Google ADK Painter-Critic: submission report

## Overview and objective

Two vision-enabled agents iteratively create and review a 200x200 RGB raster night scene. Painter changes real pixels with geometric tools; Critic inspects the saved image, provides actionable feedback and decides when to stop. The objective is to demonstrate native Google ADK collaboration, multimodal tool use, bounded refinement and evidence of improvement.

The implementation uses **google-adk==2.14.1**, **litellm==1.109.1**, Pillow and Amazon Bedrock Gemma 4 31B (`google.gemma-4-31b`). The professor supplied the replacement Bedrock endpoint because the original Lehmus endpoint was timing out (provider-change rationale supplied by the student; the successful-run logs do not independently establish the earlier timeouts).

## Exact drawing subject

The following is the literal `SUBJECT` in `agents.py`, also recorded in the successful conversation log:

> Make a clear, charming, flat-color pixel-style night scene on a 200x200 canvas. The scene has a dark blue sky, a large warm yellow crescent-like moon (a yellow circle with a smaller dark overlay is acceptable), 3-5 tiny stars, layered distant blue hills, dark pine trees, and a small cozy cabin with one glowing window in the foreground. Use bold simple geometric shapes.

## Architecture and orchestration choice

```text
User subject -> ADK Runner (one invocation)
                  LoopAgent(max_iterations=1..30)
                    Painter LlmAgent -> shared Pillow canvas
                    save PNG -> Critic LlmAgent
                         | feedback -> next Painter turn
                         + exit_loop -> stop native loop
```

Both Painter and Critic are actual ADK `LlmAgent` instances created by `build_agent`. `LoopAgent(sub_agents=[painter, critic])` fixes the turn order and owns repetition. This pattern suits iterative visual refinement: every drawing turn gets a review, feedback can change the next turn, and Critic can finish early. `main.py` calls `runner.run_async` once. Its `async for` consumes and logs ADK events; it does not manually call the agents or implement turn-taking.

Painter has a strict **15 drawing-attempt limit per turn**. A synchronous before-tool callback reserves slots and blocks excess calls, including oversized batches. A before-model callback then supplies a final response without another provider call. The budget resets at Painter turn start. Critic accepts one critique per turn; duplicates are blocked. These controls prevent the repeated-tool-call failures encountered during development.

## Drawing tools and canvas

`canvas_tools.py` exposes five tools, exceeding the requirement for three:

| Tool | Purpose and reason for selection |
|---|---|
| `fill_background` | Establish a uniform sky in one operation. |
| `draw_rectangle` | Cabin body, window and tree trunks. |
| `draw_ellipse` | Moon, crescent overlay and small stars. |
| `draw_line` | Optional narrow strokes and outlines; available although unused in this successful run. |
| `draw_triangle` | Cabin roof, hill silhouettes and pine foliage. |

Pillow edits a shared 200x200 RGB image. Coordinates are clamped to 0..199; line width is bounded. Simple primitives produce many pixels per call, are easy for a tool-calling model to specify, and make changes inspectable. They do not automatically generate finished artwork.

## Actual image input and feedback

`VisionHooks._deliver` appends a fresh user `Content` with text and a `Part(inline_data=Blob(mime_type="image/png", data=png))`. These are actual image bytes, not a path or caption. Painter receives the latest in-memory PNG before each actual model call. At Critic turn start, the round PNG is saved; Critic receives its bytes before its model call. A separate user image message avoids losing image parts in tool-response conversion.

`submit_critique` stores structured `what_works`, `needs_improvement`, `next_steps` and accepted score in ADK session state. The next Painter image request includes this latest feedback alongside the current PNG. `image_delivery_log.jsonl` records role, round, dimensions, byte count and SHA-256 for each injection. This is application-side delivery evidence, not independent proof of a model's internal visual attention.

The Critic instructions assess moon/stars, layered hills, recognizable pine trees, cabin roof/window and overall composition. They require recognizable, arranged details rather than mere object presence, and prioritize edits with tool names, coordinates, colors and layering order. Scores remain subjective model assessments.

## Completion and maximum rounds

Successful critique sets `skip_summarization=True`, which ends only the Critic agent turn without another model request. If `drawing_complete=true` and the accepted score is at least 8, `submit_critique` calls ADK's built-in `exit_loop(tool_context)`. This sets the escalation signal that `LoopAgent` observes. There is **no minimum-round requirement**, so completion in round 2 prevents round 3. Critic also retains the explicit `exit_loop` tool with eligibility checks.

`--max-rounds` accepts 1..30 (default 8), becomes `LoopAgent.max_iterations`, and is a ceiling rather than a required duration. Snapshot creation also rejects more than 30 rounds. SHA-256 comparison detects identical consecutive PNGs: their accepted quality score cannot rise and feedback records no visual improvement. A round that actually executes still saves its PNG; changed pixels alone do not prove improved quality.

## Setup for a new user (Windows / Conda / VS Code)

From the submitted project directory, create a Python 3.11 environment:

```powershell
conda create -n adk_painter_submission python=3.11 -y
conda activate adk_painter_submission
python --version
python -m pip install -r requirements.txt
python -c "from importlib.metadata import version; print(version('google-adk')); print(version('litellm'))"
```

The package versions must print `2.14.1` and `1.109.1`. In VS Code select this same Conda interpreter. `requirements.txt` pins those two packages exactly; Pillow, python-dotenv and pytest have bounded version ranges, so the file is not a full transitive dependency lock.

For a fresh checkout only, copy `.env.example` to `.env` and edit the placeholder locally. Do not overwrite an existing credential file:

```powershell
Copy-Item .env.example .env
```

The only required application credential variable is `BEDROCK_API_KEY`. Supply the professor-authorized key privately. Never submit `.env`, print the key, or put it in source control. The local project `.env` is loaded with `override=False`, so an existing environment variable takes precedence.

`create_bedrock_model()` configures both agents with:

```text
model = openai/google.gemma-4-31b
api_base = https://bedrock-mantle.eu-central-1.api.aws/openai/v1
api_key = BEDROCK_API_KEY read from environment / local .env
parallel_tool_calls = False
```

This is Bedrock's OpenAI-compatible API-key route through ADK's LiteLlm adapter, not the AWS SDK credential chain. No AWS access key, secret key or additional endpoint variable is required by this application. Painter requests one tool at a time; the request disables parallel tool calls for this provider.

To run a new experiment when authorized:

```powershell
python main.py --max-rounds 3 --output outputs_new_run
```

For the maximum allowed ceiling:

```powershell
python main.py --max-rounds 30 --output outputs_new_run_30
```

Always choose a new output directory; `main.py` rejects a nonempty directory. The successful run used a ceiling of 3, as recorded in its log, and stopped after 2. These commands are instructions only; no live request was made while preparing this submission.

## Verified successful experiment

Original evidence: `outputs_bedrock_trial_4/`. Submission copies: `submission_evidence/`.

| Evidence | Round 1 | Round 2 |
|---|---|---|
| Accepted Critic score | 6/10 | 9/10 |
| Drawing operations | 12 | 9 |
| Completion requested | false | true |
| Visible stars | 2 | 4 |
| Pine trees | 1 basic tree | 3 trees with additional foliage tiers |

Round 1 establishes the navy sky, crescent moon, two blue hill silhouettes, brown cabin with roof and yellow window, and one tree. Critic asks for more stars and pine trees, layered foliage, and more distinct hill layering. The next Painter performs two star ellipses, adds foliage to the original tree, and creates two additional trunks with stacked triangular foliage. The trace therefore supports a concrete feedback-to-tool-change relationship.

Visual inspection confirms the second image is different and more populated. Both PNGs are RGB, 200x200. The round-1 digest matches the Critic's input and the first Painter input of round 2. Round-2 digest matches the second Critic input. Delivery records contain 13 Painter inputs in round 1, 10 in round 2, and one Critic input per round (25 entries). The event trace contains 50 records and exactly one exit signal, on the final Critic event. There is no `round_003.png`.

Remaining limitations: the hills are angular triangles with basic depth, the foreground is sparse, tree silhouettes are very geometric and some foliage tiers have small gaps. Cabin detail is limited. The Critic's 9/10 is its assessment, not an independently measured quality score. Its final claim of '4-5' stars is imprecise: four are visible. Painter's text says it added three stars, but the actual tool trace shows two additions. The PNGs and tool results take precedence over those textual claims. The optional third hill layer requested in round 1 was not implemented.

## Finding and checking evidence

```text
submission_evidence/
  images/round_001.png
  images/round_002.png
  conversation_log.txt
  conversation_events.jsonl
  image_delivery_log.jsonl
```

The text log contains the complete recorded Painter/Critic text, tool calls, results and exit marker. The JSONL event log is the machine-readable counterpart. The image-delivery log records callback image injection. These logs do not contain raw provider HTTP exchanges or hidden model reasoning. Binary image payloads are represented by PNGs and hashes, not embedded in the text transcript.

SHA-256 of the PNGs:

```text
round_001.png  7e96ce496b8d05e2e3b8042ad09c2ee8d1a36ef5699b84fcaef76bb2af24ca27
round_002.png  261da9f6431f0250b86fc05b2728aba45e7fd48e0434f4acf1c425e2e5fb349f
```

Use `Get-FileHash submission_evidence/images/*.png -Algorithm SHA256` to compare. Copies were checked against the originals; previous experiment folders were preserved.

## Offline testing

```powershell
python -m pytest -q -p no:cacheprovider tests
```

The verified suite has **34 tests**. It covers raster tools and PNG dimensions, native orchestration structure, Painter turn bounds, duplicate critiques, image input, feedback handoff, unchanged-image scoring, immediate completion, a full 30-round ceiling and Bedrock request construction with parallel calls disabled. Model doubles and intercepted adapter calls make no live requests. ADK 2.14.1 emits a `LoopAgent` deprecation warning; the pinned assignment implementation retains the requested native orchestration.

## Final audit against the lecturer's original criteria (15-point assignment)

The lecturer's 12 criteria supplied for the final audit are checked below.
PASS records evidence of compliance; individual point weights were not given,
so this does not predict the lecturer's numerical grade. The actual original
ZIP was extracted and audited, including syntax checks and offline tests.

| # | Lecturer requirement | Status | Supporting packaged file or test |
|---|---|---|---|
| 1 | Two distinct ADK LlmAgents with role instructions | PASS | `agents.py:build_agent` constructs Painter and Critic separately with their own instructions; `tests/test_structure.py:test_native_adk_used`. |
| 2 | 200x200 canvas | PASS | `canvas_tools.py:SIZE` and `Board`; both evidence PNGs are verified RGB 200x200; `tests/test_canvas.py:test_tools_create_progress`. |
| 3 | At least three drawing tools | PASS | `canvas_tools.py:DRAW_TOOLS` registers five; four tool types are used in the live trace. |
| 4 | Clearly documented subject | PASS | README exact drawing subject, `agents.py:SUBJECT` and the complete conversation-log header agree. |
| 5 | Actual PNG input to both agents | PASS | `agents.py:VisionHooks._deliver` appends PNG bytes in multimodal user messages; image-delivery records match saved PNG hashes; model doubles validate image bytes. |
| 6 | Structured feedback and iterative refinement | PASS | `agents.py:submit_critique` and `_deliver`; round-1 critique followed by round-2 star/tree tools in `submission_evidence/conversation_log.txt`; `tests/test_visual_progress.py:test_feedback_drives_observable_refinement`. |
| 7 | Up to 30 rounds, Critic early stopping | PASS | `main.py` validates 1..30; `agents.py` sets max_iterations and calls built-in exit_loop; `tests/test_visual_progress.py:test_native_loop_reaches_thirty_round_cap` and `test_completion_in_round_two_has_no_extra_snapshot`. |
| 8 | ADK-native orchestration | PASS | `agents.py:build_agent` uses LoopAgent; `main.py:run` invokes Runner once and only consumes its events; `tests/test_structure.py:test_one_runner_call`. |
| 9 | PNG from every completed round | PASS | `agents.py:VisionHooks.before_critic` saves each completed painting; both round_001.png and round_002.png are packaged; no third round completed. |
| 10 | Full Painter-Critic conversation log | PASS | Packaged conversation_log.txt and conversation_events.jsonl are byte-identical to the complete originals (50 event records), ending with Critic completion. |
| 11 | Exact dependency pins | PASS | `requirements.txt`: google-adk==2.14.1 and litellm==1.109.1; installed audit environment matches both. |
| 12 | README setup, execution, architecture, design, tools, observations | PASS | README sections above cover every item and distinguish observable changes from model claims. |

Additional archive checks:

| Check | Status | Evidence |
|---|---|---|
| No .env or API credentials | PASS | Explicit ZIP inventory excludes .env; .env.example contains a placeholder. Selected files were checked against private credential values and common key/private-key patterns, without displaying secrets. |
| Required source and successful PNGs | PASS | agents.py, canvas_tools.py, main.py and both successful PNGs are included. |
| Full logs rather than excerpts | PASS | All three packaged logs match the originals byte for byte; event log has 50 records and delivery log has 25. |
| Setup instructions | PASS | Python 3.11, pinned requirements, local BEDROCK_API_KEY, documented model/base URL, and fresh-output CLI arguments match the code. No fresh package installation or live provider call was performed in this audit. |
| Final Critic actually stops | PASS | Final packaged event has author Critic and exit_loop_called=true; exactly one exit flag, two PNGs, no third PNG. |
| Packaged Python syntax | PASS | All eight Python files compiled successfully without executing main.py. |
| Offline tests | PASS | All 34 tests pass from the ZIP's extracted copy with ADK 2.14.1 and LiteLLM 1.109.1. |
| No unnecessary diagnostic scripts | PASS | check_lehmus_api.py, check_model.py and self_check.py are excluded; originals remain in the workspace. |

## What to submit

Submit **painter_critic_submission_final.zip**. It contains README.md,
agents.py, canvas_tools.py, main.py, requirements.txt, .env.example,
.gitignore, five test modules and the five files in submission_evidence
(two successful PNGs plus all three full logs). It excludes private .env,
credentials, diagnostic scripts, caches, virtual environments and earlier trials.
The original painter_critic_submission.zip and experiment folders are preserved.
Only README documentation was revised for this final audit; executable source,
tests and evidence were carried over unchanged from the audited ZIP.

No failing requirements were found. Remaining limitations are the documented
subjective artistic score, simple geometry, and the pinned ADK LoopAgent
deprecation warning. The successful logs do not independently record installed
versions or provider configuration; packaged source, installed package checks
and the student's experiment provenance support these details. No live model
requests were made during the audit. Lecturer scoring remains at the lecturer's
discretion; all supplied technical criteria have supporting evidence.
