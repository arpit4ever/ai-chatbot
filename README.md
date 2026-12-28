# AI Chatbot

A command-line chatbot that answers questions about local CSV datasets using a LangChain pandas dataframe agent and an OpenRouter-compatible chat model.

The project loads every CSV file in `sample_csv/` and lets you ask questions in natural language, such as "What is the standard shipping time?" or "What are the credit card annual fees?"

## Features

- Answers natural-language questions using local CSV data
- Loads all `.csv` files from `sample_csv/` automatically
- Uses LangChain's pandas dataframe agent
- Uses OpenRouter through the OpenAI-compatible LangChain integration
- Supports configurable OpenRouter chat models
- Keeps model temperature at `0.0` for more predictable responses

## Technology Stack

- Python
- LangChain
- LangChain OpenAI integration
- LangChain experimental pandas agent
- pandas
- python-dotenv
- OpenRouter

## Project Structure

```text
ai-chatbot/
├── chatbot.py          # CLI application entry point
├── requirements.txt    # Python dependencies
├── .env.example        # Example environment configuration
├── sample_csv/         # CSV datasets loaded by the chatbot
└── test_streamlit.py   # Streamlit prototype/reference code
```

###TODO: Generate sample CSV files.

## Prerequisites

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/) or `pip`
- An [OpenRouter API key](https://openrouter.ai/keys)

## Installation

### Option 1: Using uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/arpit4ever/ai-chatbot.git
cd ai-chatbot

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

cp .env.example .env
```

### Option 2: Using a virtual environment and pip

```bash
git clone https://github.com/arpit4ever/ai-chatbot.git
cd ai-chatbot

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

cp .env.example .env
```

## Configuration

Add your credentials to `.env`:

```dotenv
OPENROUTER_API_KEY=your-openrouter-api-key
OPENROUTER_CHAT_MODEL=openrouter/free
```

| Variable | Required | Description |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | Yes | API key used to authenticate with OpenRouter |
| `OPENROUTER_CHAT_MODEL` | No | OpenRouter model ID. Defaults to `openrouter/free` |

You can replace `openrouter/free` with a specific model available in your OpenRouter account.

## Usage

Run the chatbot from the project root:

```bash
python chatbot.py
```

If a valid API key is configured, the application prompts for question.

Type `exit` or `end` to stop the application.

## Working With Your Own CSV Files

Place CSV files in `sample_csv/`. The application loads every file matching `*.csv` and passes all loaded dataframes to the pandas dataframe agent.

For predictable results:

- Use concise column names
- Keep one type of record per row
- Avoid merged or repeated header rows
- Review CSV encoding and separators before loading

## Current Behavior

The CLI currently supports one question per run. The question limit is controlled by `max_loops` in `chatbot.py`.

Responses are generated from the loaded data, but LLM output should still be reviewed for accuracy. The agent can execute pandas code as part of its workflow, so only use trusted CSV files and code environments.

## Troubleshooting

### `Missing API key`

Confirm that `.env` exists in the project root and contains a valid `OPENROUTER_API_KEY`.

### Model or API errors

Verify that:

- The API key is active
- `OPENROUTER_CHAT_MODEL` is an available model ID
- Your OpenRouter account has sufficient credits or access

### CSV loading errors

Run the chatbot from the project root so that `sample_csv/` resolves correctly. Also verify that each CSV file is valid and readable.

### Python dependency issues

Recreate the environment if packages are missing or conflicts occur:

```bash
rm -rf .venv
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## License

No license is currently specified. All rights are reserved unless a license is added to this repository.

