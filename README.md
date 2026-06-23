# ITeach / ProtegeAI Backend MVP

Early backend MVP for a learning-by-teaching loop:

1. The user teaches a concept.
2. The Fact-Checker evaluates the explanation against a lesson rubric.
3. The State Manager updates mastery progress.
4. The Protege Agent asks one naive follow-up question if gaps remain.

This version intentionally avoids UI, database, auth, file upload, network calls, and OpenAI API calls. The current fact-checker is heuristic-only and deterministic so the project can run locally without an API key.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH="src"
```

## Run the CLI demo

```powershell
python -m iteach.cli
```

## Run tests

```powershell
$env:PYTHONPATH="src"
python -m pytest -q
```
