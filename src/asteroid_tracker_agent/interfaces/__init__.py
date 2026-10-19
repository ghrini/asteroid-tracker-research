# Interfaces module - Raw API wrappers (no AI/LLM)
"""
This module contains pure Python wrappers for external services:
- ZTFInterface: Query and download ZTF survey data from IRSA
- VisionPipeline: DeepStreaks CNN for streak detection (TODO)
- OrbitTools: Find_Orb wrapper for orbit determination (TODO)
"""

from asteroid_tracker_agent.interfaces.ztf_interface import ZTFInterface

__all__ = ["ZTFInterface"]
