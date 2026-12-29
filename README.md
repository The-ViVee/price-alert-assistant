# Price Alert Assistant

A Python-based AI agent that understands user requests for price alerts, extracts the required information, and checks whether the requested conditions match available market data.

## Features

- Extracts price alert requests from natural language.
- Identifies supported assets and price conditions.
- Validates user requests using Pydantic.
- Asks clarification questions when information is missing.
- Rejects unsupported assets or requests.
- Checks matching price conditions using the market module.

## Technologies

- Python
- OpenAI Agents SDK
- Pydantic
- Groq API

## Project Structure

```text
PR1/
├── alert_agent.py
├── market.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd PR1
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

Set the required environment variables before running the application.

```powershell
$env:LLM_BASE_URL="YOUR_API_BASE_URL"
$env:LLM_MODEL="YOUR_MODEL_NAME"
$env:LLM_API_KEY="YOUR_API_KEY"
```

Replace the placeholder values with your actual provider configuration.

**Never commit API keys or other secrets to GitHub.**

## Run

```bash
python alert_agent.py
```

## Notes

This project was developed as part of an Agenthon learning exercise.

