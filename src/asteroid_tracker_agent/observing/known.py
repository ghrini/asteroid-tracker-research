"""Which of the moving objects found are asteroids that are already known?

A source of known objects lists the catalogued asteroids near the measured positions at one time (position,
rate on the sky, brightness). Every object found is compared with each of them: the known object's position
is carried to every measurement time with its rate, and the measured motion is compared with its rate.

Sources:
- `JplSmallBodyIdent`: NASA JPL's Small-Body Identification service (sb_ident, second pass: positions from
  numerically integrated orbits, as seen from the observatory). Network; answers are cached on disk.
  The observatory is given as an MPC code, or as a site whose coordinates are ROUNDED (0.1 deg, about
  10 km, by default) before they leave this computer: enough for the parallax of asteroids (an error under
  0.02" for the main belt, about 1.5" for an object as close as 0.01 au) without sending the exact location.
- `SimulatedKnownObjects`: the planted asteroids of a simulation, a chosen subset "known", with orbit errors.

Result per object (`identification`):
- "known": exactly one known object within `match_arcsec` of the measured positions, moving the same way;
- "ambiguous": more than one does;
- "possibly_known": none that close, but one within `loose_arcsec` moving the same way, and an alignment
  that close is unlikely by chance (`max_chance`, from how many known objects moving that way are in the
  searched area). A poorly known orbit, or a wrong match: check before relying on it;
- "unknown": no known object matches. NOT the same as new: the list stops at `vmag_lim`, orbits of
  recently found objects can be far off, and the catalogue lags. The Minor Planet Center decides;
- "unchecked": no source, or the source failed (never silently "unknown").
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import (
    angular_sep_arcsec,
    offset_to_sky,
    sky_offsets_arcsec,
)

KNOWN_COLUMNS = ["name", "designation", "permID", "provID", "ra", "dec", "ra_rate", "dec_rate", "vmag", "jd"]
# ra, dec: degrees (astrometric, ICRF) at Julian date `jd` (UTC); ra_rate, dec_rate: arcsec per hour on the sky
# (ra_rate includes cos(dec)); vmag: predicted V magnitude.

IDENT_COLUMNS = ["identification", "known_as", "permID", "provID", "known_sep_arcsec",
                 "known_rate_diff_arcsec_h", "known_vmag", "known_chance", "identification_note"]
# known_chance: probability that a known object moving the same way lies this close by chance


class KnownObjectSource(Protocol):
    def objects_in_field(self, ra_deg: float, dec_deg: float, half_width_deg: float, jd: float) -> pd.DataFrame:
        """Known objects within about `half_width_deg` of (ra, dec) at time `jd`, columns KNOWN_COLUMNS."""
        ...


@dataclass
class IdentifyConfig:
    match_arcsec: float = 10.0              # "known": median distance from the known object's position
    loose_arcsec: float = 60.0              # "possibly_known": a poorly known orbit ...
    max_chance: float = 0.05                # ... if a chance alignment that close is this unlikely
    rate_abs_tol_arcsec_h: float = 8.0      # rates agree within the largest of these three
    rate_rel_tol: float = 0.2
    rate_sigmas: float = 3.0                # ... and this many times the measured rate's uncertainty
    margin_deg: float = 0.05                # added to the searched area around the measured positions


# ------------------------------------------------------------------ names
def parse_sb_name(name: str) -> tuple[str, str, str]:
    """JPL's object name -> (designation, permID, provID).
    '1800 Aguilar (1950 RJ)' -> ('1800', '1800', ''); '(2019 AB12)' -> ('2019 AB12', '', '2019 AB12');
    '661321 (2004 OX15)' -> ('661321', '661321', '')."""
    s = name.strip()
    first = s.split()[0] if s else ""
    if first.isdigit():
        return first, first, ""
    m = re.search(r"\(([^)]+)\)", s)
    prov = m.group(1).strip() if m else s
    return prov, "", prov


# ------------------------------------------------------------------ JPL
def _sexagesimal(ra: float, dec: float) -> tuple[str, str]:
    """sb_ident wants hh-mm-ss.ss and dd-mm-ss.s with an M prefix for negative declinations."""
    ra = ra % 360.0
    tot = round(ra / 15.0 * 3600.0 * 100.0)                  # hundredths of a second of time
    hh, rest = divmod(tot, 360000)
    mm, ss = divmod(rest, 6000)
    sign = "M" if dec < 0 else ""
    tot = round(abs(dec) * 3600.0 * 10.0)                    # tenths of an arcsecond
    dd, rest = divmod(tot, 36000)
    dm, ds = divmod(rest, 600)
    return f"{hh % 24:02d}-{mm:02d}-{ss / 100.0:05.2f}", f"{sign}{dd:02d}-{dm:02d}-{ds / 10.0:04.1f}"


def _hms_to_deg(text: str) -> float:
    h, m, s = (float(x) for x in text.strip().split(":"))
    return (h + m / 60.0 + s / 3600.0) * 15.0


def _dms_to_deg(text: str) -> float:
    t = text.strip().replace("'", " ").replace('"', " ")
    sign = -1.0 if t.startswith("-") else 1.0
    d, m, s = (abs(float(x)) for x in t.lstrip("+-").split())
    return sign * (d + m / 60.0 + s / 3600.0)


class SourceError(RuntimeError):
    """The known-object source could not answer (network, service, or an answer it could not read)."""


class JplSmallBodyIdent:
    """Known asteroids in a field from JPL's Small-Body Identification API (two-pass, second pass only)."""

    URL = "https://ssd-api.jpl.nasa.gov/sb_ident.api"

    def __init__(self, mpc_code: str | None = None, site: astro.Site | None = None, vmag_lim: float = 22.0,
                 cache_dir: str | Path | None = None, session=None, timeout_s: float = 180.0,
                 site_rounding_deg: float = 0.1):
        if (mpc_code is None) == (site is None):
            raise ValueError("give exactly one of mpc_code or site")
        if mpc_code is not None and (not re.fullmatch(r"[A-Za-z0-9]{3}", mpc_code) or mpc_code == "500"):
            raise ValueError("mpc_code must be a 3-character topocentric code (not 500, geocentric)")
        self.mpc_code, self.site, self.vmag_lim = mpc_code, site, float(vmag_lim)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.session, self.timeout_s, self.site_rounding_deg = session, float(timeout_s), float(site_rounding_deg)
        self.queries = 0                         # network requests actually made (cache hits not counted)

    def _observer(self) -> dict:
        if self.mpc_code is not None:
            return {"mpc-code": self.mpc_code}
        q = self.site_rounding_deg

        def rnd(x):
            return round(round(x / q) * q, 6) if q > 0 else x

        lon = ((self.site.lon_deg + 180.0) % 360.0) - 180.0
        return {"lat": f"{rnd(self.site.lat_deg):.6f}", "lon": f"{rnd(lon):.6f}",
                "alt": f"{round(self.site.alt_m / 1000.0, 1):.1f}"}

    def params(self, ra_deg: float, dec_deg: float, half_width_deg: float, jd: float) -> dict:
        ra_s, dec_s = _sexagesimal(ra_deg, dec_deg)
        hw_dec = min(max(half_width_deg, 0.01), 10.0)
        hw_ra = min(hw_dec / max(math.cos(math.radians(dec_deg)), 0.05), 180.0)   # generous at high dec
        return {**self._observer(), "obs-time": f"{jd:.6f}", "fov-ra-center": ra_s, "fov-dec-center": dec_s,
                "fov-ra-hwidth": f"{hw_ra:.4f}", "fov-dec-hwidth": f"{hw_dec:.4f}", "sb-kind": "a",
                "two-pass": "true", "suppress-first-pass": "true", "mag-required": "true",
                "vmag-lim": f"{self.vmag_lim:g}"}

    def _get(self, params: dict) -> dict:
        key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
        path = self.cache_dir / f"sbident_{key}.json" if self.cache_dir is not None else None
        if path is not None and path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        import requests

        sess = self.session or requests
        try:
            r = sess.get(self.URL, params=params, timeout=self.timeout_s)
        except Exception as exc:                                    # network
            raise SourceError(f"JPL sb_ident unreachable: {type(exc).__name__}: {exc}") from exc
        self.queries += 1
        if r.status_code != 200:
            raise SourceError(f"JPL sb_ident HTTP {r.status_code}: {r.text[:200]}")
        try:
            data = r.json()
        except ValueError as exc:
            raise SourceError("JPL sb_ident: answer is not JSON") from exc
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
        return data

    def objects_in_field(self, ra_deg: float, dec_deg: float, half_width_deg: float, jd: float) -> pd.DataFrame:
        data = self._get(self.params(ra_deg, dec_deg, half_width_deg, jd))
        return self.parse(data, jd)

    @staticmethod
    def parse(data: dict, jd: float) -> pd.DataFrame:
        if "error" in data or ("message" in data and "data_second_pass" not in data):
            raise SourceError(f"JPL sb_ident: {data.get('error') or data.get('message')}")
        version = str(data.get("signature", {}).get("version", ""))
        if not version.startswith("1."):
            raise SourceError(f"JPL sb_ident: unexpected API version {version!r}")
        rows = data.get("data_second_pass") or []
        if not rows:
            return pd.DataFrame(columns=KNOWN_COLUMNS)
        fields = data.get("fields_second") or []
        col = {name: k for k, name in enumerate(fields)}

        def idx(prefix: str) -> int:
            hits = [k for name, k in col.items() if name.startswith(prefix)]
            if not hits:
                raise SourceError(f"JPL sb_ident: no column {prefix!r} in {fields}")
            return hits[0]

        i_ra, i_dec, i_v = idx("Astrometric RA"), idx("Astrometric Dec"), idx("Visual magnitude")
        i_rr, i_dr = idx("RA rate"), idx("Dec rate")
        for k in (i_rr, i_dr):                    # the rate units have been "/h; refuse anything else
            if '"/h' not in fields[k]:
                raise SourceError(f"JPL sb_ident: unexpected rate unit in {fields[k]!r}")
        out = []
        for r in rows:
            desig, perm, prov = parse_sb_name(r[0])
            out.append({"name": r[0], "designation": desig, "permID": perm, "provID": prov,
                        "ra": _hms_to_deg(r[i_ra]), "dec": _dms_to_deg(r[i_dec]),
                        "ra_rate": float(r[i_rr]), "dec_rate": float(r[i_dr]),
                        "vmag": float(r[i_v]) if str(r[i_v]).strip() not in ("", "n.a.") else np.nan, "jd": float(jd)})
        return pd.DataFrame(out, columns=KNOWN_COLUMNS)


# ------------------------------------------------------------------ simulation
@dataclass
class SimulatedKnownObjects:
    """Planted asteroids (imaging.synth.Mover) as a catalogue of known objects. `known`: names that count as
    known (None: all). `orbit_error_arcsec`: per name, how far the catalogue's position is off (direction
    random but fixed per object); `default_error_arcsec` for the rest. `numbered_from`: give the catalogue
    entries numbers like numbered asteroids ("900001 (F1-slow)"), in the order of `movers`."""
    movers: tuple
    known: set[str] | None = None
    orbit_error_arcsec: dict[str, float] = field(default_factory=dict)
    default_error_arcsec: float = 1.0
    numbered_from: int | None = None
    seed: int = 0
    queries: int = 0

    def objects_in_field(self, ra_deg: float, dec_deg: float, half_width_deg: float, jd: float) -> pd.DataFrame:
        self.queries += 1
        out = []
        for k, m in enumerate(self.movers):
            if self.known is not None and m.name not in self.known:
                continue
            ra, dec = m.position(jd)
            err = self.orbit_error_arcsec.get(m.name, self.default_error_arcsec)
            ang = np.random.default_rng([self.seed, k]).uniform(0.0, 2.0 * np.pi)
            ra, dec = offset_to_sky(float(ra), float(dec), err * np.sin(ang), err * np.cos(ang))
            if angular_sep_arcsec(ra, dec, ra_deg, dec_deg) > half_width_deg * 3600.0 * math.sqrt(2.0):
                continue
            name = f"{self.numbered_from + k} ({m.name})" if self.numbered_from is not None else m.name
            desig, perm, prov = parse_sb_name(name)
            out.append({"name": name, "designation": desig, "permID": perm, "provID": prov,
                        "ra": float(ra), "dec": float(dec), "ra_rate": m.rate_east * 3600.0,
                        "dec_rate": m.rate_north * 3600.0, "vmag": m.mag, "jd": float(jd)})
        return pd.DataFrame(out, columns=KNOWN_COLUMNS)


# ------------------------------------------------------------------ matching
def measured_motion(g: pd.DataFrame) -> dict:
    """Straight-line fit of one object's measurements: mean time, position and rate ("/h east, north) with the
    rate's 1-sigma uncertainty."""
    jd = g["jd_mid"].to_numpy(float)
    ra0, dec0 = float(g["ra"].iloc[0]), float(g["dec"].iloc[0])
    x, y = sky_offsets_arcsec(g["ra"].to_numpy(float), g["dec"].to_numpy(float), ra0, dec0)
    t = (jd - jd.mean()) * 24.0                                   # hours
    sig = np.maximum(g["sigma_arcsec"].to_numpy(float), 0.05) if "sigma_arcsec" in g else np.full(len(g), 0.3)
    if len(g) < 2 or np.ptp(t) <= 0:
        return {"jd": float(jd.mean()), "rate_e": np.nan, "rate_n": np.nan, "rate_sigma": np.inf}
    a = np.column_stack([np.ones_like(t), t])
    w = 1.0 / sig
    cx = np.linalg.lstsq(a * w[:, None], x * w, rcond=None)[0]
    cy = np.linalg.lstsq(a * w[:, None], y * w, rcond=None)[0]
    resid = np.hypot(x - a @ cx, y - a @ cy)
    s_pos = max(float(np.median(sig)), float(np.sqrt(np.mean(resid ** 2))) if len(g) > 2 else 0.0)
    s_rate = s_pos / math.sqrt(float(np.sum((t - t.mean()) ** 2)))
    return {"jd": float(jd.mean()), "rate_e": float(cx[1]), "rate_n": float(cy[1]), "rate_sigma": s_rate}


def _predict(k: pd.Series, jd: np.ndarray):
    dt_h = (np.asarray(jd, float) - float(k["jd"])) * 24.0
    return offset_to_sky(float(k["ra"]), float(k["dec"]), float(k["ra_rate"]) * dt_h, float(k["dec_rate"]) * dt_h)


def match_object(g: pd.DataFrame, known: pd.DataFrame, cfg: IdentifyConfig | None = None,
                 area: tuple[float, float, float] | None = None) -> dict:
    """Compare one object's measurements (jd_mid, ra, dec, sigma_arcsec) with every known object.
    `area` = (ra, dec, half_width_deg) of the searched box, used for the chance of an alignment."""
    cfg = cfg or IdentifyConfig()
    mot = measured_motion(g)
    base = {"identification": "unknown", "known_as": "", "permID": "", "provID": "", "known_sep_arcsec": np.nan,
            "known_rate_diff_arcsec_h": np.nan, "known_vmag": np.nan, "known_chance": np.nan,
            "identification_note": ""}
    if known is None or known.empty:
        return {**base, "identification_note": "no known object near"}
    cands = []
    for _, k in known.iterrows():
        pra, pdec = _predict(k, g["jd_mid"].to_numpy(float))
        sep = float(np.median(angular_sep_arcsec(g["ra"].to_numpy(float), g["dec"].to_numpy(float), pra, pdec)))
        drate = float(np.hypot(mot["rate_e"] - k["ra_rate"], mot["rate_n"] - k["dec_rate"]))
        tol = max(cfg.rate_abs_tol_arcsec_h, cfg.rate_rel_tol * float(np.hypot(k["ra_rate"], k["dec_rate"])),
                  cfg.rate_sigmas * mot["rate_sigma"])
        cands.append((sep, drate, bool(drate <= tol) or not np.isfinite(drate), k))
    cands.sort(key=lambda c: c[0])

    def chance(sep: float) -> float:
        """P(a known object moving this way lies within `sep` by chance), from their density in the area."""
        if area is None:
            return float("nan")
        ra_c, dec_c, hw = area
        same_way = [c[3] for c in cands if c[2]]
        if not same_way:
            return 0.0
        dx, dy = sky_offsets_arcsec(np.array([k["ra"] for k in same_way]), np.array([k["dec"] for k in same_way]),
                                    ra_c, dec_c)
        n = int(np.sum((np.abs(dx) <= hw * 3600.0) & (np.abs(dy) <= hw * 3600.0)))
        density = max(n, 1) / (2.0 * hw * 3600.0) ** 2
        return float(1.0 - math.exp(-density * math.pi * sep ** 2))

    tight = [c for c in cands if c[0] <= cfg.match_arcsec and c[2]]
    loose = [c for c in cands if c[0] <= cfg.loose_arcsec and c[2]]
    best = tight[0] if tight else (loose[0] if loose else cands[0])
    sep, drate, _, k = best
    p = chance(sep)
    out = {**base, "known_sep_arcsec": round(sep, 2), "known_rate_diff_arcsec_h": round(drate, 2)
           if np.isfinite(drate) else np.nan, "known_vmag": k["vmag"], "known_chance": round(p, 4)}
    if tight:
        status = "known" if len(tight) == 1 else "ambiguous"
        note = "" if len(tight) == 1 else "also within the match radius: " + ", ".join(c[3]["name"] for c in tight[1:])
        return {**out, "identification": status, "known_as": k["name"], "permID": k["permID"],
                "provID": k["provID"], "identification_note": note}
    if loose and not p > cfg.max_chance:
        return {**out, "identification": "possibly_known", "known_as": k["name"],
                "identification_note": f"{sep:.0f}\" from the predicted position: orbit poorly known, or not this object"}
    if loose:
        return {**out, "identification_note": f"{k['name']} {sep:.0f}\" away moves the same way, but an alignment "
                                              f"that close happens by chance (p = {p:.2f}) here"}
    note = (f"nearest known object {k['name']} {sep:.0f}\" away"
            + (f", moving differently ({drate:.0f}\"/h)" if not best[2] else ""))
    return {**out, "identification_note": note}


def identify(measurements: pd.DataFrame, source: KnownObjectSource | None, cfg: IdentifyConfig | None = None,
             id_col: str = "object", group_col: str | None = "field", log=None) -> pd.DataFrame:
    """One row per object (`id_col`) with IDENT_COLUMNS. Objects are grouped (`group_col`, e.g. the field)
    and one query is made per group, covering all its measurements, at the group's mean time."""
    cfg = cfg or IdentifyConfig()
    say = log or (lambda text: None)
    ids = list(dict.fromkeys(measurements[id_col])) if len(measurements) else []
    if not ids:
        return pd.DataFrame(columns=[id_col, *IDENT_COLUMNS])
    unchecked = {"identification": "unchecked", "known_as": "", "permID": "", "provID": "",
                 "known_sep_arcsec": np.nan, "known_rate_diff_arcsec_h": np.nan, "known_vmag": np.nan,
                 "known_chance": np.nan}
    if source is None:
        return pd.DataFrame([{id_col: i, **unchecked, "identification_note": "no known-object source"} for i in ids])
    groups = measurements.groupby(group_col) if group_col and group_col in measurements else [(None, measurements)]
    rows = []
    for _, gm in groups:
        ra = gm["ra"].to_numpy(float)
        dec = gm["dec"].to_numpy(float)
        ra_c = float(np.degrees(np.arctan2(np.sin(np.radians(ra)).mean(), np.cos(np.radians(ra)).mean())) % 360.0)
        dec_c = float(dec.mean())
        hw = float(np.max(angular_sep_arcsec(ra, dec, ra_c, dec_c))) / 3600.0 + cfg.loose_arcsec / 3600.0 + cfg.margin_deg
        jd = float(gm["jd_mid"].mean())
        try:
            known = source.objects_in_field(ra_c, dec_c, hw, jd)
        except Exception as exc:                           # a failed check is "unchecked", never "unknown"
            say(f"known-object check failed: {exc}")
            rows += [{id_col: i, **unchecked, "identification_note": f"check failed: {exc}"[:300]}
                     for i in dict.fromkeys(gm[id_col])]
            continue
        for i, g in gm.groupby(id_col, sort=False):
            rows.append({id_col: i, **match_object(g.sort_values("jd_mid"), known, cfg, (ra_c, dec_c, hw))})
    out = pd.DataFrame(rows, columns=[id_col, *IDENT_COLUMNS])
    order = {i: n for n, i in enumerate(ids)}
    return out.sort_values(id_col, key=lambda s: s.map(order)).reset_index(drop=True)
