# Autonomous Web Testing Agent

An AI-driven end-to-end web testing and verification system built with **Python 3.11**, **Playwright Chromium**, and a **4-Agent Pipeline** (`Planner -> Navigator -> Auditor -> Reporter`). It works with **local Ollama models (`llama3.2`)** out of the box or cloud LLM providers (OpenAI, Anthropic, Gemini, Groq), streams live browser execution to a local dashboard, and exports both human audit reports and deterministic Playwright tests.

---

## Table of Contents
- [Live Screenshots](#live-screenshots)
- [How It Works (4-Agent Architecture)](#how-it-works-4-agent-architecture)
- [Key Capabilities](#key-capabilities)
- [Honest Scope & Current Limitations](#honest-scope--current-limitations)
- [Quick Start](#quick-start)
- [LLM Providers & Configuration](#llm-providers--configuration)
- [Running Modes (Web UI, CLI, Docker)](#running-modes-web-ui-cli-docker)
- [Testing & Verification](#testing--verification)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)

---

## Live Screenshots

### 1. Live Execution & DOM Control Highlighting (`app.py`)
*Analyzing controls on `saucedemo.com`, flagging external links (`X`, `Facebook`, `LinkedIn`), hovering the selected product link with a live cursor HUD overlay, and streaming the browser viewport:*

![Live Web Control Center — Mid-Run](docs/screenshots/live_running.png)

### 2. Completed Run, Auditor Verdict & Export Options
*Full 4-stage progression (`Planner -> Navigator -> Auditor -> Reporter`), Auditor verdict, reasoning log, and report export buttons including `.html`, `.md`, `.json`, and deterministic Playwright `.py`:*

![Live Web Control Center — Completed Run](docs/screenshots/live_completed.png)

### 3. Generated HTML Audit Report (`ReporterAgent`)
*Step-by-step control audit table showing analyzed buttons, AI reasoning, page transitions, and final verdict:*

![Autonomous Web Testing HTML Report](docs/screenshots/html_report.png)

---

## How It Works (4-Agent Architecture)

Rather than relying on a single unverified prompt loop, execution is split into four specialized stages coordinated by `agents/orchestrator.py`:

```mermaid
flowchart LR
    U["Target URL + Plain-English Goal"] --> P["01 Planner<br/>agents/planner.py"]
    M[("SiteMemory<br/>recon_memory/")] <--> P
    P -->|"Goal, Subgoals & Site Hints"| N["02 Navigator<br/>agents/navigator.py"]
    N <-->|"DOM Controls, @eN Refs, Safety Guards"| B["Playwright Chromium<br/>automation_engine.py"]
    N -->|"Trajectory, Final DOM & Stopped Reason"| A["03 Auditor<br/>agents/auditor.py"]
    A -->|"PASS / FAIL / BLOCKED / UNVERIFIABLE"| R["04 Reporter<br/>agents/reporter.py"]
    R --> M
    R --> OUT["HTML / Markdown / JSON Reports<br/>+ Playwright .py Test Export"]
```

### Stage Responsibilities

| Stage | Module | What It Does |
| :--- | :--- | :--- |
| **01 Planner** | `agents/planner.py` | Loads persisted `SiteMemory` for the target origin, performs a lightweight cold-start site scan (`reconnaissance.py`) when needed, and breaks a plain-English goal into ordered subgoals (or proposes initial goals automatically if left blank). |
| **02 Navigator** | `agents/navigator.py` + `automation_engine.py` | Inspects rendered DOM + open Shadow DOM + accessible same-origin `<iframe>` controls, stamps unique `data-agent-id` attributes, assigns compact `@eN` refs, prunes clutter on large pages, enforces origin/safety boundaries, executes Playwright actions, and reflects on stalled or no-op transitions. |
| **03 Auditor** | `agents/auditor.py` | Independently evaluates the full action trajectory, `stopped_reason`, final URL, visible page text, and controls to emit a grounded verdict (`PASS`, `FAIL`, `BLOCKED`, or `UNVERIFIABLE`) with confidence and evidence. |
| **04 Reporter** | `agents/reporter.py` | Persists sanitized cross-run learnings to `SiteMemory` (never storing credentials/tokens) and writes HTML, Markdown, JSON reports plus a runnable Python Playwright test (`_playwright_test.py`) with goal-derived assertions. |

---

## Key Capabilities

### Grounded DOM Perception & Action Execution
- **Live Element Extraction (`DOM_EXTRACT_JS`)**: Discovers visible interactive controls (including open Shadow DOM elements and accessible same-origin child frames) alongside `role`, `container` dialog context, disabled state, and occlusion (`elementFromPoint`) status.
- **Short `@eN` Ref Mapping & Pre-Pruning**: On dense pages (`> 12` controls), high-noise items (off-domain social links, unprompted destructive controls, unlabeled duplicate catalog buttons) are pruned before LLM selection, and controls are tagged `@e1`, `@e2`, ... so smaller models (`llama3.2` 3B) do not fail by mis-copying long button strings.
- **Stale DOM Rerender Guard**: Every element is stamped per observation (`data-agent-id`). If the DOM rerenders between discovery and click execution, stale selectors are rejected cleanly instead of clicking the wrong fallback element.
- **State-Graph Hashing & Loop Guard**: Computes a structural hash per state (`URL + visible options`) to penalize futile no-op clicks (`+50`) and halt credential-less login oscillations (`STOPPED_NEEDS_CREDENTIALS -> BLOCKED`).

### Deterministic Safety Controls
- **Pre-Navigation Origin Route Guard (`page.route`)**: Intercepts and aborts off-domain top-level redirects (including JS `window.location.href` redirects triggered by same-origin buttons) before the browser leaves the target site (`BLOCKED_EXTERNAL_REDIRECT`).
- **Destructive Action Confirmation Gates**: In `interactive` / `confirm` modes, pauses execution and requests explicit approval in the UI/CLI before destructive or financial-commit actions (`logout`, `delete`, `place order`, etc.).
- **Policy-Gated Overlays & Boundaries**: Confirmation/consent overlays are not blindly closed with `Escape`; protected modals (`BLOCKED_BY_PROTECTED_OVERLAY`) and unreachable DOM boundaries such as closed Shadow DOM or cross-origin iframes (`BLOCKED_BY_UNSUPPORTED_BOUNDARY`) halt cleanly as `BLOCKED`.
- **Sensitive Input Protection**: Password/token fields are masked (`[redacted]` / `sensitive:present`) across observations, reports, `SiteMemory`, and exported Playwright tests (`os.environ.get("TEST_PASSWORD", "")`).

### Deterministic Playwright Test Export
- Completed runs generate `<run_id>_playwright_test.py` (also downloadable via **Export Playwright .py** in the Web UI or `/api/report?run_id=...&format=py`) using `playwright.sync_api` and `expect(...)` assertions derived from the original goal rather than blind click replay.

---

## Honest Scope & Current Limitations

To be transparent about current validation coverage:
- **Live External Sites**: End-to-end testing against a real external web app has so far focused on **`saucedemo.com`** alongside offline unit suites and local Playwright HTML fixture apps.
- **Not Yet Battle-Tested Across Arbitrary Production Sites**: Complex React/Angular SPAs with heavy hydration churn, anti-bot/CAPTCHA gates, multi-factor logins, and complex multi-page checkout forms beyond SauceDemo still require additional testing and hardening.
- **Unsupported Boundaries Halt Cleanly**: Closed-mode Shadow DOM (`attachShadow({ mode: "closed" })`) and cross-origin `<iframe>` elements cannot be inspected by Playwright locators and are explicitly flagged `BLOCKED` rather than guessed.

---

## Quick Start

### Prerequisites
- **Python 3.11** (tested with `3.11.x`)
- **Playwright Chromium** (`playwright==1.60.0`)
- **Ollama** running locally (`llama3.2` pulled) **or** a cloud API key (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`)

### 1. Create Virtual Environment & Install Dependencies
**Windows (PowerShell):**
```powershell
python -m venv venv311
.\venv311\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
```

**macOS / Linux:**
```bash
python3.11 -m venv venv311
source venv311/bin/activate
pip install -r requirements.txt
playwright install chromium
# Linux only (installs browser shared libraries):
sudo playwright install-deps chromium
```

### 2. Pull Local Ollama Model (if using local inference)
```bash
ollama pull llama3.2
ollama ps
```

---

## Running Modes (Web UI, CLI, Docker)

### Option A: Live Web Control Center (`app.py`)
```powershell
.\venv311\Scripts\python.exe app.py --ui --port 8765
```
*(On Windows you can also double-click `launch_agent.bat`, which starts Ollama if needed and opens `http://127.0.0.1:8765/`.)*

In the Web UI you get:
- Goal, optional login credentials, safety mode (`interactive`, `auto`, `confirm`, `readonly`), and LLM provider selection
- **Live Website View**: Real-time JPEG frames with green target outlines and hover cursor overlay
- **Live Reasoning & Button Inventory**: Every clickable control inspected at each step, AI rankings, reflections, and safety approval prompts
- **Saved Reports**: View/download `.html`, `.md`, `.json`, and `.py` Playwright tests

### Option B: CLI Mode
```powershell
# Cold-start run (Planner proposes goals automatically)
.\venv311\Scripts\python.exe app.py --url "https://www.saucedemo.com/"

# Plain-English goal with headless browser and custom provider
.\venv311\Scripts\python.exe app.py --url "https://www.saucedemo.com/" --goal "Add Sauce Labs Bolt T-Shirt to cart and checkout" --username standard_user --password secret_sauce --headless --safety auto
```

### Option C: Docker Container
A container-ready `Dockerfile` (Python 3.11 + Chromium + headless cloud defaults via `FORCE_HEADLESS=1`) is included:
```bash
docker build -t autonomous-web-testing-agent .
docker run -p 7860:7860 -e GROQ_API_KEY=your_key_here autonomous-web-testing-agent
```
Optional container/server environment variables:
- `HOST` / `PORT` (default `127.0.0.1:8765`, overridden to `0.0.0.0:7860` in Docker)
- `FORCE_HEADLESS=1` (clamps browser runs to headless on servers without a display)
- `UI_ACCESS_PASSWORD` / `UI_ACCESS_USER` (enables HTTP Basic Auth protection on the Web UI when set)

---

## LLM Providers & Configuration

When `provider` is set to `auto` (default), `automation_engine._resolve_llm_settings()` selects the first available backend in order:

| Priority | Provider | Default Model | Environment Variable |
| :--- | :--- | :--- | :--- |
| 1 | `ollama` (if local `127.0.0.1:11434` reachable) | `llama3.2` | `OLLAMA_HOST` |
| 2 | `openai` | `gpt-4o-mini` | `OPENAI_API_KEY` |
| 3 | `anthropic` | `claude-haiku-4-5-20251001` | `ANTHROPIC_API_KEY` |
| 4 | `gemini` | `gemini-2.5-flash` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` |
| 5 | `groq` | `openai/gpt-oss-120b` (rotates to `openai/gpt-oss-20b` / `llama-3.1-8b-instant` on 404/429) | `GROQ_API_KEY` |

Override anytime via CLI flags (`--provider`, `--model`) or `LLM_PROVIDER` / `LLM_MODEL` / `LLM_BASE_URL` environment variables.

---

## Testing & Verification

Run the test suite cleanly inside `venv311`:
```powershell
# Full repository test discovery
.\venv311\Scripts\python.exe -m unittest discover -s tests

# Targeted 4-agent pipeline & upgrade tests (including 5-case Playwright fixture matrix)
.\venv311\Scripts\python.exe -m unittest tests.test_four_agent_pipeline tests.test_reddit_upgrades -v
```

Latest verified suite totals (`unittest discover -s tests`):
- **1,256 tests discovered** -> **1,245 passed**, **0 failures**, **0 errors**, **11 skipped** (live Ollama E2E checks in `tests/test_u2_action_selection_e2e.py` gated off by default unless enabled).
- **Local Playwright Fixture Matrix (`tests/test_reddit_upgrades.py`)**:
  - Duplicate buttons across different dialogs -> `PASS`
  - Mid-step DOM rerender between discovery & click -> `PASS`
  - Accessible same-origin `<iframe>` controls -> `PASS`
  - Cross-origin `<iframe>` boundary -> `BLOCKED`
  - Open Shadow DOM controls -> `PASS`
  - Closed Shadow DOM boundary -> `BLOCKED`
  - Protected confirmation/consent overlay (no blind `Escape`) -> `BLOCKED`
  - Outbound off-domain JS redirect blocked via `page.route` -> `BLOCKED`

---

## Project Structure

```text
Autonomous-Web-Testing-Agent/
├── app.py                         # Live Web Control Center server, REST API & CLI entry point
├── automation_engine.py           # Core Playwright DOM extractor, grounding, LLM router & loop engine
├── reconnaissance.py              # Budgeted site mapping and persistent per-site SiteMemory
├── launch_agent.bat               # Windows one-click launcher (starts Ollama + Web UI)
├── agents/
│   ├── __init__.py
│   ├── orchestrator.py            # Coordinates Planner -> Navigator -> Auditor -> Reporter
│   ├── planner.py                 # Site exploration, memory lookup & goal/subgoal planning
│   ├── navigator.py               # @eN refs, candidate pruning, safety guards & live actions
│   ├── auditor.py                 # Independent verification & grounded verdict assignment
│   └── reporter.py                # HTML / Markdown / JSON reports & Playwright .py export
├── tests/                         # Unit, contract, 4-agent pipeline, oracle & fixture-matrix tests
├── benchmark/                     # Local synthetic benchmark fixtures & oracle graders
├── fixtures/                      # Static HTML/JSON test fixtures
├── Dockerfile & .dockerignore     # Headless Playwright Python container setup
└── requirements.txt               # Pinned Python 3.11 dependency manifest
```

---

## Troubleshooting

- **Ollama not connecting or slow**: Run `ollama ps` and `ollama list` to confirm the daemon is running and `llama3.2` is pulled. Set `OLLAMA_HOST=http://127.0.0.1:11434` if using a custom port, or pass a smaller/faster model (`--model llama3.2:1b`) or cloud provider key.
- **Playwright Chromium missing**: Inside `venv311`, run `playwright install chromium` (and `sudo playwright install-deps chromium` on Linux).
- **Running on a headless Linux server**: Pass `--headless` or set `FORCE_HEADLESS=1` so Chromium does not try to open a desktop window.
