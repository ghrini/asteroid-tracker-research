import re

from agno.agent import Agent
from agno.models.google import Gemini


def slugify_target_name(name: str) -> str:
    """
    Convert an asteroid/target name into a safe folder name (slug).
    Examples:
    - "Ceres (1)"   -> "ceres-1"
    - "2024 AB-1"   -> "2024-ab-1"
    - "Asteroid#42" -> "asteroid-42"
    """

    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "-", name)
    name = re.sub(r"-+", "-", name).strip("-")
    return name


agent = Agent(
    name="Scout-Tool",
    instructions="""
You are Scout.
If the user asks for a safe dataset or folder name, call the tool
`slugify_target_name` and return ONLY the result.
""".strip(),
    model=Gemini(id="gemini-3.5-flash-lite"),
    tools=[slugify_target_name],
    markdown=False,
)

agent.print_response("Make a safe dataset folder name for: Ceres (1)")