# VisualContextEngine — M1 Project Foundation

This archive contains the initial Python service skeleton. Copy its contents into the root of your cloned repository.

## Requirements

- Python 3.12
- Linux (development target: Pop!_OS)
- Git

## Setup

```bash
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env
```

## Run tests

```bash
pytest
```

## Start the API

```bash
vce-api
```

The API binds to `127.0.0.1:8000` by default. Check:

```bash
curl http://127.0.0.1:8000/health
```

Interactive API documentation: http://127.0.0.1:8000/docs

## Current scope

Only the application foundation and health endpoint are implemented. No camera access, MediaPipe inference, session management, or Dify integration exists yet.

## Security note

The development server binds to loopback only. Do not expose it to a network until authentication and deployment settings have been designed.
