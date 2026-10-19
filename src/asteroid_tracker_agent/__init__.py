# Asteroid Tracker Agent - Core Library
"""
The asteroid_tracker_agent package provides tools for autonomous detection
of near-Earth objects using ZTF survey data.

Submodules:
- interfaces: Raw API wrappers (ZTF, Vision, Orbit)
- agents: Agno AI agents that orchestrate the interfaces
- utils: Shared utilities
"""

from asteroid_tracker_agent.interfaces.ztf_interface import ZTFInterface

__version__ = "0.1.0"
__all__ = ["ZTFInterface"]
