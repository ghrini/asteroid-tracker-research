"""ZTF image access via IRSA (public data, no login).

Design notes (verified against IRSA on 2026-10-18):
- Public ZTF images appear ~60 days after observation. "Recent" therefore means "most recent
  public"; anything real-time must come from the alert stream, not from here.
- Metadata search uses IRSA's IBE endpoint anonymously; no password is needed or stored.
- Target searches use IRSA's Moving Object Search Tool (MOST), which returns only exposures that
  actually covered the object at the time. Searching around today's position does NOT work for
  a moving object (Ceres moves ~29 degrees in 90 days).
- Rows are per CCD quadrant (about 58 per exposure), not per exposure.
"""
from __future__ import annotations

import io
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from asteroid_tracker_agent import config

log = logging.getLogger(__name__)

# Columns worth showing to humans / LLMs (the raw rows have ~45 columns).
SUMMARY_COLUMNS = [
    "obsjd", "obsdate", "field", "ccdid", "qid", "filtercode", "seeing", "maglimit",
    "exptime", "filefracday", "ra_obj", "dec_obj", "vmag", "dist_ctr", "_target_name",
]


class ZTFInterface:
    def __init__(self, data_dir: str | Path | None = None,
                 session: requests.Session | None = None):
        """
        Args:
            data_dir: where downloads go (default: data/raw).
            session: injectable HTTP session (used by tests).
        """
        self.data_dir = Path(data_dir) if data_dir else config.RAW_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.http = session or requests.Session()
        self._last_rows: list[dict[str, Any]] | None = None

    # ------------------------------------------------------------------ helpers
    def get_cookie_setup(self) -> str:
        """Kept for backward compatibility. Public ZTF data needs no login."""
        return "Public ZTF data: no login required (credentials are not used or stored)"

    @staticmethod
    def _jd_now() -> float:
        """Julian Date now (UTC)."""
        return 2440587.5 + datetime.now(UTC).timestamp() / 86400.0

    @staticmethod
    def _jd_to_datetime(jd: float) -> datetime:
        return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=jd - 2440587.5)

    def _public_window(self, lookback_days: float, embargo_days: float):
        jd_end = self._jd_now() - float(embargo_days)
        return jd_end - float(lookback_days), jd_end

    def _ibe_query(self, where: str) -> pd.DataFrame:
        """Anonymous IBE metadata search; returns a DataFrame (possibly empty)."""
        resp = self.http.get(config.IRSA_IBE_SEARCH, params={"WHERE": where, "ct": "csv"},
                             timeout=120)
        resp.raise_for_status()
        text = resp.text.strip()
        if not text:
            return pd.DataFrame()
        return pd.read_csv(io.StringIO(text))

    # ------------------------------------------------------------------ queries
    def query_recent_data(self, lookback_days: float, seeing_limit: float, max_results: int,
                          embargo_days: float = config.PUBLIC_EMBARGO_DAYS,
                          field: int | None = None,
                          one_quadrant_per_exposure: bool = True):
        """
        Most recent *public* ZTF science-image metadata inside the lookback window.

        The window ends `embargo_days` before now (public release delay), so with the default
        the newest result is ~2 months old. Walks backward one day at a time until
        `max_results` rows are found, so cost stays bounded.

        Args:
            one_quadrant_per_exposure: keep only ccdid=1, qid=1 (about 1 row per exposure
                instead of ~58) for a quick generic sample of the survey.
            field: optionally restrict to one ZTF field.

        Returns:
            List[dict] (newest first) or None if nothing matched.
        """
        jd_start, jd_end = self._public_window(lookback_days, embargo_days)
        frames: list[pd.DataFrame] = []
        found = 0
        hi = jd_end
        while hi > jd_start and found < int(max_results):
            lo = max(hi - 1.0, jd_start)
            where = f"obsjd>{lo:.5f} AND obsjd<{hi:.5f} AND seeing<{float(seeing_limit)} AND infobits=0"
            if one_quadrant_per_exposure:
                where += " AND ccdid=1 AND qid=1"
            if field is not None:
                where += f" AND field={int(field)}"
            df = self._ibe_query(where)
            if len(df):
                frames.append(df)
                found += len(df)
            hi = lo
        if not frames:
            return None
        df = pd.concat(frames, ignore_index=True).sort_values("obsjd", ascending=False)
        rows = df.head(int(max_results)).to_dict(orient="records")
        self._last_rows = rows
        return rows

    def _resolve_designation(self, target_name: str, attempts: int = 3,
                             pause_s: float = 1.0) -> str:
        """Name -> unambiguous designation via JPL SBDB ("Ceres" -> "1").

        MOST rejects ambiguous names such as "Ceres" or "Vesta" with HTTP 400. SBDB occasionally
        answers without an object (transient errors, rate limits), so an empty answer is retried;
        if it still fails, the error carries SBDB's own message.
        """
        last_msg = ""
        for attempt in range(attempts):
            resp = self.http.get(config.SBDB_API, params={"sstr": target_name}, timeout=30)
            status = getattr(resp, "status_code", 200)
            try:
                data = resp.json() or {}
            except ValueError:
                data = {}
            obj = data.get("object")
            if obj and obj.get("des"):
                return str(obj["des"])
            if data.get("list"):
                options = ", ".join(str(m.get("name")) for m in data["list"][:5])
                raise ValueError(f"Ambiguous target {target_name!r}; candidates: {options}")
            last_msg = str(data.get("message") or f"HTTP {status}, no object in the answer")
            if attempt < attempts - 1 and pause_s:
                time.sleep(pause_s * (attempt + 1))
        raise ValueError(f"Could not resolve target {target_name!r} in JPL SBDB: {last_msg}")

    def query_target_data(self, target_name: str, lookback_days: float = 30.0,
                          max_results: int = 100,
                          embargo_days: float = config.PUBLIC_EMBARGO_DAYS):
        """
        ZTF exposures that actually covered a moving target, via IRSA MOST.

        The search window ends `embargo_days` before now because newer images are not public.

        Returns:
            List[dict] (newest first) or None. Extra keys per row: _target_name,
            _target_designation, _target_ra_deg, _target_dec_deg (position at that exposure),
            _target_jd.
        """
        from astroquery.ipac.irsa.most import Most

        designation = self._resolve_designation(target_name)
        jd_start, jd_end = self._public_window(lookback_days, embargo_days)
        begin = self._jd_to_datetime(jd_start).strftime("%Y-%m-%d")
        end = self._jd_to_datetime(jd_end).strftime("%Y-%m-%d")

        table = Most.query_object(
            catalog="ztf", input_mode="name_input", obj_name=designation,
            obs_begin=begin, obs_end=end, ephem_step=0.25, output_mode="Brief",
        )
        if table is None or len(table) == 0:
            return None

        df = table.to_pandas().sort_values("obsjd", ascending=False).head(int(max_results))
        rows = df.to_dict(orient="records")
        for r in rows:
            r["_target_name"] = target_name
            r["_target_designation"] = designation
            r["_target_ra_deg"] = r.get("ra_obj")
            r["_target_dec_deg"] = r.get("dec_obj")
            r["_target_jd"] = r.get("obsjd")
        self._last_rows = rows
        return rows

    def get_last_rows(self):
        """Return the most recent query rows (or None)."""
        return self._last_rows

    @staticmethod
    def summarize_rows(rows: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Compact, index-tagged view of rows (keeps LLM context small)."""
        out = []
        for i, r in enumerate(rows or []):
            item = {"index": i}
            for col in SUMMARY_COLUMNS:
                if col in r and r[col] is not None and not (isinstance(r[col], float) and r[col] != r[col]):
                    v = r[col]
                    item[col] = round(v, 4) if isinstance(v, float) else v
            out.append(item)
        return out

    # ------------------------------------------------------------------ downloads
    @staticmethod
    def _filter_code(row: dict[str, Any]) -> str:
        filt = row.get("filtercode")
        if filt is None:
            filt = {1: "zg", 2: "zr", 3: "zi"}.get(int(row.get("fid", 0)), "zg")
        return str(filt)

    def _construct_filename(self, row: dict[str, Any], suffix: str = "sciimg.fits"):
        """Expected IRSA file name for a product of this row (None if row is incomplete)."""
        if row.get("filefracday") is None:
            return None
        ffd = str(int(row["filefracday"]))
        return (f"ztf_{ffd}_{int(row['field']):06d}_{self._filter_code(row)}"
                f"_c{int(row['ccdid']):02d}_o_q{int(row['qid'])}_{suffix}")

    def _construct_url(self, row: dict[str, Any], suffix: str = "sciimg.fits"):
        """IRSA download URL for a product of this row (None if row is incomplete)."""
        name = self._construct_filename(row, suffix)
        if name is None:
            return None
        ffd = str(int(row["filefracday"]))
        return f"{config.IRSA_IBE_DATA}/{ffd[:4]}/{ffd[4:8]}/{ffd[8:]}/{name}"

    def download_selected_images(self, rows, file_indices, suffix: str = "sciimg.fits",
                                 cutout_arcsec: float | None = None):
        """
        Download selected ZTF products into the data directory (anonymous, public data).

        Args:
            rows: rows returned by a query.
            file_indices: indices into rows.
            suffix: "sciimg.fits" (science) or "scimrefdiffimg.fits.fz" (difference image).
            cutout_arcsec: if set, download a server-side cutout of this width centred on the
                row's target position (_target_ra_deg/_target_dec_deg or ra_obj/dec_obj)
                instead of the whole ~38 MB frame.

        Returns:
            list[str] paths of the selected files (also those that already existed).
        """
        if not rows or not file_indices:
            return []
        selected = [rows[int(i)] for i in file_indices if 0 <= int(i) < len(rows)]
        paths: list[str] = []
        for row in selected:
            url = self._construct_url(row, suffix)
            name = self._construct_filename(row, suffix)
            if not url or not name:
                log.warning("Could not construct filename/URL for row: %s", row)
                continue
            params = None
            if cutout_arcsec:
                ra = row.get("_target_ra_deg", row.get("ra_obj"))
                dec = row.get("_target_dec_deg", row.get("dec_obj"))
                if ra is None or dec is None:
                    log.warning("No position for cutout; skipping %s", name)
                    continue
                params = {"center": f"{ra},{dec}", "size": f"{int(cutout_arcsec)}arcsec",
                          "gzip": "false"}
                name = name.replace(".fits", f"_cutout{int(cutout_arcsec)}.fits", 1)
            filepath = self.data_dir / name
            if filepath.exists():
                paths.append(str(filepath))
                continue
            try:
                resp = self.http.get(url, params=params, stream=True, timeout=120)
                resp.raise_for_status()
                with open(filepath, "wb") as f:
                    f.writelines(resp.iter_content(chunk_size=8192))
                paths.append(str(filepath))
            except Exception as exc:  # network errors should not kill a batch
                log.error("Failed to download %s: %s", name, exc)
                if filepath.exists():
                    filepath.unlink()
        return paths
