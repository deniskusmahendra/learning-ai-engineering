"""Single research agent used by the CLI demo and the Streamlit app."""

import os
from typing import Any

import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

load_dotenv()

MODEL_NAME = "openai/gpt-oss-20b"
WEATHER_API_URL = "https://api.weatherstack.com/current"

SYSTEM_PROMPT = (
    "You are a helpful research assistant. Use the web search tool for current "
    "events and factual lookups, and the weather tool for current weather. "
    "Cite the sources returned by web search when you use them."
)


@tool
def get_weather_data(city: str) -> str:
    """Fetch the current weather for a city.

    Args:
        city: City name to look up, e.g. "Jakarta".
    """
    api_key = os.getenv("WEATHERSTACK_API_KEY")
    if not api_key:
        return "Error: weather lookup needs WEATHERSTACK_API_KEY to be set."

    try:
        response = requests.get(
            WEATHER_API_URL,
            params={"access_key": api_key, "query": city},
            timeout=10,
        )
    except requests.RequestException:
        return f"Error: could not reach the weather service for {city}."

    try:
        data: Any = response.json()
    except ValueError:
        return f"Error: the weather service returned an invalid response for {city}."

    if not isinstance(data, dict):
        return f"Error: the weather service returned an unexpected response for {city}."

    if not response.ok or "current" not in data:
        error_info = (data.get("error") or {}).get("info")
        detail = error_info or f"weather service returned HTTP {response.status_code}"
        return f"Error: could not fetch weather data for {city} ({detail})."

    current = data["current"]
    descriptions = current.get("weather_descriptions") or []
    weather = descriptions[0] if descriptions else "unknown"

    return (
        f"City: {city}\n"
        f"Temperature: {current.get('temperature', 'unknown')}°C\n"
        f"Weather: {weather}\n"
        f"Humidity: {current.get('humidity', 'unknown')}%"
    )


def build_agent():
    """Create the single research agent with web search and weather tools."""
    search_tool = TavilySearch(max_results=3)
    llm = ChatGroq(model=MODEL_NAME, temperature=0, reasoning_format="parsed")
    return create_agent(
        model=llm,
        tools=[search_tool, get_weather_data],
        system_prompt=SYSTEM_PROMPT,
    )
