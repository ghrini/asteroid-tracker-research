import os


from agno.agent import Agent
from agno.models.google import Gemini
from agno.tools.duckduckgo import DuckDuckGoTools

INSTRUCTIONS = """ You are Scout, an astronomy assistant.
When the user asks for current facts (dates, current programs, latest discoveries),
use web search and cite the sources as bullet points at the end.
Be concise and practical."""

agent = Agent(
    name= "Scout-web",
    instructions=INSTRUCTIONS.strip(),
    model=Gemini(id="gemini-3.5-flash-lite"),
    tools=[DuckDuckGoTools()],
    markdown= True,
)

agent.print_response(" What is ZTF (Zwicky Transient Facility) and where can I access its public data products?")