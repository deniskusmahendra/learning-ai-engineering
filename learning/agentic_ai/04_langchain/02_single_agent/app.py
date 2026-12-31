# MODULES & PACKAGES

import os

import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_classic import hub
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

load_dotenv()


# TOOLS

search_tool = TavilySearch(max_results=3)


@tool
def get_weather_data(city: str) -> str:
    """
    Fetch current weather information for a city.
    """

    url = f"https://api.weatherstack.com/current?access_key={os.getenv('WEATHERSTACK_API_KEY')}&query={city}"

    response = requests.get(url)
    data = response.json()

    if "current" not in data:
        return f"Could not fetch weather data for {city}"

    return (
        f"City: {city}\n"
        f"Temperature: {data['current']['temperature']}°C\n"
        f"Weather: {data['current']['weather_descriptions'][0]}\n"
        f"Humidity: {data['current']['humidity']}%"
    )


tools = [search_tool, get_weather_data]


# LLM

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    reasoning_format="parsed",
)


# AGENT

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a helpful research assistant. Use the tools provided when needed.",
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "What's the current weather in Jakarta",
            }
        ]
    }
)

print(result["messages"][-1].content)
