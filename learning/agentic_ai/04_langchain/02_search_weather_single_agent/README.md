# Single agent

A LangChain v1 single agent with two tools:

- **Web search** via Tavily (`tavily_search`)
- **Current weather** via Weatherstack (`get_weather_data`)

## Files

- `research_agent.py` — defines the tools and `build_agent()`
- `main.py` — minimal CLI demo
- `app.py` — Streamlit chat UI with streamed answers, reasoning, and tool-call steps
- `research/agent_demo.ipynb` — scratch notebook used to explore the pieces

## Setup

Run `uv sync` from the repository root.

Copy `.env.example` to `.env` and fill in:

- `GROQ_API_KEY`
- `TAVILY_API_KEY`
- `WEATHERSTACK_API_KEY`

## Run

CLI, from the repository root:

```bash
uv run python learning/agentic_ai/04_langchain/02_single_agent/main.py "What's the current weather in Jakarta?"
```

Streamlit UI:

```bash
uv run streamlit run learning/agentic_ai/04_langchain/02_single_agent/app.py
```
