# Gemini Study & Code Mentor

A lightweight, stateful AI study & code mentor built with the **Google Gemini API (`google-genai`)**, combining:

- **Interactions API (`gemini-helium`)** — Streaming responses (`stream=True`) and server-side multi-turn memory (`previous_interaction_id`).
- **Decisions API (`gemini-decision-2`, `v1beta`)** — Calibrated rubric evaluation (`noul` yes/no accuracy probability + 1–5 `score` clarity rubric) with 0 output tokens.

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Add your GEMINI_API_KEY to .env
```

## Usage

### Web UI
```bash
python server.py
# Open http://127.0.0.1:8000 in your browser
```

### CLI
```bash
python mentor.py
```

### CLI Commands
- Ask any CS, Python, SQL, or AI/ML question for a streaming explanation.
- `/eval <topic>` — Submit your own explanation and get a calibrated accuracy probability & 1–5 clarity score.
- `/reset` — Start a fresh conversation.
- `/quit` — Exit.

## Run Tests

```bash
pytest -v
```
