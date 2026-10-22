"""Central settings. Everything here can be overridden with environment variables."""
import os
from pathlib import Path


def load_env_file(path: str | Path = ".env") -> list[str]:
    """Load KEY=VALUE lines from a .env file into os.environ without overriding existing values.

    Understands '#' comments, blank lines, an optional 'export ' prefix and single/double quotes.
    Returns the names that were set (never their values). Missing file: does nothing.
    """
    p = Path(path)
    if not p.is_file():
        return []
    set_names = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        line = line.removeprefix("export ")
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            set_names.append(key)
    return set_names


# The .env file is looked up in the working directory (the project root when running scripts/tests).
load_env_file()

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
