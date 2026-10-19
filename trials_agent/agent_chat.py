from agno.agent import Agent
from agno.models.google import Gemini


INSTRUCTIONS = """
You are Scout, an astronomy assistant for a beginner building an asteroid-tracking project.
Be concise and practical.
If you are unsure, say so."""

agent= Agent(
    name="Scout",
    instructions=INSTRUCTIONS.strip(),
    model=Gemini(id="gemini-3.5-flash-lite"),
    markdown=True,
)

agent.print_response(
    "In one paragraph, what is an asteroid and why do we track near-Earth asteroids?"
)