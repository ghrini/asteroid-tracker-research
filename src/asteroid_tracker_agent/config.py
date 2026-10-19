"""Central settings. Everything here can be overridden with environment variables."""
import os
from pathlib import Path

# LLM model IDs. Google retires model IDs often (gemini-2.0-flash was shut down 2026-06-01),
# so never hard-code them elsewhere. Verify an ID with the google-genai `models.list()` call
# before changing the defaults. The exact ID used should be logged with every experiment run.
DEFAULT_MODEL_ID = os.getenv("ASTEROID_AGENT_MODEL", "gemini-3.8-flash")
CHEAP_MODEL_ID = os.getenv("ASTEROID_AGENT_CHEAP_MODEL", "gemini-3.5-flash-lite")

# Data locations (gitignored).
DATA_DIR = Path(os.getenv("ASTEROID_DATA_DIR", "data"))
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = DATA_DIR / "output"
SNAPSHOT_DIR = DATA_DIR / "snapshots"

# IRSA / ZTF.
IRSA_IBE_SEARCH = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
IRSA_IBE_DATA = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci"
# Public ZTF images are released on a 60-day sliding window (ipac_pub_date = obsdate + 60 d).
PUBLIC_EMBARGO_DAYS = 60.0

# JPL small-body database (name -> designation resolution).
SBDB_API = "https://ssd-api.jpl.nasa.gov/sbdb.api"
