"""
Archive Agent - LLM-powered ZTF data ingestion specialist.

This agent wraps the ZTFInterface as tools, allowing natural language
queries like "Find images near Ceres from the last 30 days".

Design choices:
- Tools return compact, index-tagged summaries (not 45-column raw rows) to keep the LLM context
  small, and the LLM refers to results by index. It never has to echo raw rows back.
- The model ID comes from asteroid_tracker_agent.config (override with ASTEROID_AGENT_MODEL).
"""

import requests
from agno.agent import Agent
from agno.models.google import Gemini
from agno.tools import tool

from asteroid_tracker_agent import config
from asteroid_tracker_agent.interfaces.ztf_interface import ZTFInterface


class ArchiveAgent(Agent):
    """
    ZTF Data Specialist Agent.

    This Agno agent provides tools to:
    - Query public ZTF metadata for survey images
    - Find exposures that actually covered a moving target (asteroid, comet)
    - Download FITS files or small cutouts for analysis
    """

    def __init__(self, ztf_interface: ZTFInterface = None, model_id: str | None = None):
        """
        Args:
            ztf_interface: Optional pre-configured ZTFInterface. If None, creates a new one.
            model_id: Optional Gemini model ID; defaults to config.DEFAULT_MODEL_ID.
        """
        self.ztf = ztf_interface or ZTFInterface()
        self.model_id = model_id or config.DEFAULT_MODEL_ID

        super().__init__(
            name="ArchiveAgent",
            role="ZTF Data Specialist",
            model=Gemini(id=self.model_id),
            instructions=[
                "You are a ZTF data specialist. Help users find and download telescope images.",
                "Public ZTF images are released about 60 days after observation, so the newest "
                "available images are ~2 months old. Say so if the user asks for 'latest' data.",
                "For general survey images call query_recent_data(lookback_days, seeing_limit, max_results).",
                "For a specific asteroid/comet call query_target_data(target_name, lookback_days, max_results); "
                "this returns only exposures that actually covered the object.",
                "Results are numbered by 'index'. To download, call download_selected_images with a list of indices. "
                "Prefer cutout_arcsec (e.g. 157) for targets; full frames are ~38 MB each.",
                "Always report how many images were found and their properties (field, seeing, filter).",
            ],
            tools=[
                self._query_recent_data_tool(),
                self._query_target_data_tool(),
                self._get_last_rows_tool(),
                self._download_selected_images_tool(),
            ],
            markdown=True,
        )

    @staticmethod
    def _guarded(fn):
        """Run a tool body; return a readable error the model can act on instead of raising."""
        try:
            return fn()
        except (ValueError, KeyError, requests.RequestException) as exc:
            return [{"error": f"{type(exc).__name__}: {exc}"}]

    def _query_recent_data_tool(self):
        @tool(
            name="query_recent_data",
            description="Search the most recent public ZTF survey images (about 60 days old at best). "
                        "Returns a compact numbered summary."
        )
        def _t(lookback_days: float, seeing_limit: float, max_results: int) -> list[dict]:
            return self._guarded(lambda: self.ztf.summarize_rows(
                self.ztf.query_recent_data(lookback_days, seeing_limit, max_results)))
        return _t

    def _query_target_data_tool(self):
        @tool(
            name="query_target_data",
            description="Find ZTF exposures that actually covered a specific object "
                        "(e.g. 'Ceres', 'Vesta', '2024 YR4') in the lookback window. "
                        "Returns a compact numbered summary."
        )
        def _t(target_name: str, lookback_days: float = 30.0, max_results: int = 100) -> list[dict]:
            return self._guarded(lambda: self.ztf.summarize_rows(
                self.ztf.query_target_data(target_name, lookback_days, max_results)))
        return _t

    def _get_last_rows_tool(self):
        @tool(name="get_last_rows", description="Compact numbered summary of the most recent query results.")
        def _t() -> list[dict]:
            return self.ztf.summarize_rows(self.ztf.get_last_rows())
        return _t

    def _download_selected_images_tool(self):
        @tool(
            name="download_selected_images",
            description="Download products for results of the last query. file_indices is a list of ints "
                        "like [0,1,2] (the 'index' field). product: 'science' or 'difference'. "
                        "cutout_arcsec (optional) downloads a small cutout centred on the target instead of the "
                        "whole frame. Returns the saved file paths."
        )
        def _t(
            file_indices: list[int] | None = None,
            product: str = "science",
            cutout_arcsec: float | None = None,
        ) -> list[str]:
            suffix = "scimrefdiffimg.fits.fz" if product == "difference" else "sciimg.fits"
            return self._guarded(lambda: self.ztf.download_selected_images(
                self.ztf.get_last_rows(), file_indices or [0],
                suffix=suffix, cutout_arcsec=cutout_arcsec,
            ))
        return _t
