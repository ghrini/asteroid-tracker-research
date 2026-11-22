"""A night of automatic observing: choose fields, visit each twice, link what moves, report.

1. `choose_fields` picks fields along the ecliptic (where asteroids are), high enough during the next hours,
   away from the Moon, as close to opposition as possible.
2. `run_night` visits every field `visits_per_field` times, at least `min_revisit_s` apart. Every visit is
   one closed loop (`observe_and_measure`: safety gate, pictures, plate solving, moving objects).
   - Weather or roof not safe: park, wait `weather_wait_s`, try again (until the night ends).
   - The Sun up: the night is over. A field too low or too near the Moon: skipped this round.
   - A field about to cross the meridian (German mount): its visit starts after the meridian flip
     (`validators.mount_safe_start`), so the mount never follows it into the pier.
   - Supervised mode lives in the gate (`SafeTelescope(approver=...)`): a refused visit is just skipped.
   - A mount that does not follow the commanded motion (seen in the plate-solved pictures): the night stops.
   - A gate that requires a watchdog (`guardrails.watchdog`) and has none, or whose watchdog had to park the
     mount: the night stops (a person should look first).
   At the end (or when stopped) the mount is parked.
3. `measure_fields` runs the imaging chain on ALL solved pictures of a field together (every visit), so
   motion is measured over the whole time between visits. That is what finds ordinary main-belt asteroids
   near opposition (about 0.25 deg/day: only about 1.5 arcsec during one 2.5-minute visit, too little to see
   inside a visit, but about 20 arcsec between visits). An object detected in two or more visits is
   "confirmed"; one detected in a single visit is a "candidate" (fast objects that left the field, or a chance
   alignment; not yet checked).
4. `identify_objects` asks a source of known objects (JPL Small-Body Identification, or the simulation's)
   which found objects are known asteroids: known / possibly_known / ambiguous / unknown / unchecked
   (`observing/known.py`). "unknown" is not "new": the Minor Planet Center decides.
5. Outputs for any software: objects.csv (one line per object, with the identification), measurements.csv
   (one line per position), report.psv (ADES, TEST ONLY: confirmed objects, with the designation of the
   "known" ones; never sent anywhere), night_log.jsonl, summary.json.

Not done here: orbit fitting. No LLM is involved.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from asteroid_tracker_agent.guardrails.safe_telescope import SafeTelescope
from asteroid_tracker_agent.guardrails.validators import mount_safe_start
from asteroid_tracker_agent.imaging import pipeline
from asteroid_tracker_agent.imaging.projection import radec_to_std
from asteroid_tracker_agent.interfaces.solving_telescope import CatalogFor
from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest
from asteroid_tracker_agent.observing.known import (
    IDENT_COLUMNS,
    IdentifyConfig,
    KnownObjectSource,
    identify,
)
from asteroid_tracker_agent.observing.loop import observe_and_measure
from asteroid_tracker_agent.pipeline import ades
from asteroid_tracker_agent.utils import astro

WEATHER_CODES = {"weather_unsafe", "roof_closed", "safety_unreadable", "safety_stale"}
OBLIQUITY_DEG = 23.4393


@dataclass(frozen=True)
class NightConfig:
    exposures_per_visit: int = 5
    exposure_s: float = 30.0
    filter_name: str = "r"
    visits_per_field: int = 2
    min_revisit_s: float = 1800.0           # time between visits of a field
    start_delay_s: float = 20.0             # how far ahead each request is planned
    weather_wait_s: float = 600.0           # how long to wait before asking again after bad weather
    position_uncertainty_arcsec: float = 60.0
    station: str = "XXX"
    telescope: ades.Telescope = ades.SIMULATED_TELESCOPE   # for the reports: what takes the pictures


@dataclass(frozen=True)
class Field:
    name: str
    ra_deg: float
    dec_deg: float


@dataclass
class Visit:
    field: str
    number: int
    request_id: str
    status: str                          # completed | aborted | rejected | not_approved | skipped
    reason: str
    jd: float
    pictures: int = 0
    movers: int = 0
    tracklets: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)
    picture_paths: list[str] = field(default_factory=list, repr=False)


@dataclass
class NightResult:
    visits: list[Visit]
    objects: pd.DataFrame
    measurements: pd.DataFrame
    ended: str
    outputs: dict = field(default_factory=dict)

    @property
    def confirmed(self) -> pd.DataFrame:
        return self.objects[self.objects["status"] == "confirmed"] if len(self.objects) else self.objects


# ------------------------------------------------------------------ choosing fields
def ecliptic_to_equatorial(lon_deg: float, lat_deg: float = 0.0) -> tuple[float, float]:
    lam, beta, eps = (math.radians(v) for v in (lon_deg, lat_deg, OBLIQUITY_DEG))
    dec = math.asin(math.sin(beta) * math.cos(eps) + math.cos(beta) * math.sin(eps) * math.sin(lam))
    ra = math.atan2(math.sin(lam) * math.cos(eps) - math.tan(beta) * math.sin(eps), math.cos(lam))
    return math.degrees(ra) % 360.0, math.degrees(dec)


def choose_fields(site: astro.Site, jd: float, n: int = 3, hours: float = 2.0, min_alt_deg: float = 40.0,
                  min_moon_deg: float = 40.0, spacing_deg: float = 5.0) -> list[Field]:
    """Fields on the ecliptic that stay above `min_alt_deg` for the next `hours`, away from the Moon,
    closest to opposition first, at least `spacing_deg` apart."""
    sun_ra, sun_dec = astro.sun_radec_deg(jd)
    cands = []
    for lon in np.arange(0.0, 360.0, 1.0):
        ra, dec = ecliptic_to_equatorial(float(lon))
        times = (jd, jd + hours / 48.0, jd + hours / 24.0)
        if min(astro.altitude_deg(ra, dec, t, site) for t in times) < min_alt_deg:
            continue
        if min(astro.moon_separation_deg(ra, dec, t) for t in times) < min_moon_deg:
            continue
        cands.append((astro.separation_deg(ra, dec, sun_ra, sun_dec), ra, dec))
    chosen: list[tuple[float, float]] = []
    for _, ra, dec in sorted(cands, reverse=True):          # largest elongation from the Sun first
        if all(astro.separation_deg(ra, dec, r, d) >= spacing_deg for r, d in chosen):
            chosen.append((ra, dec))
        if len(chosen) == n:
            break
    return [Field(f"F{k + 1}", ra, dec) for k, (ra, dec) in enumerate(chosen)]


# ------------------------------------------------------------------ the night
def run_night(safe: SafeTelescope, fields: list[Field], catalog_for: CatalogFor, out_dir: str | Path,
              cfg: NightConfig | None = None, night_end_jd: float | None = None,
              imaging_cfg: pipeline.ImagingConfig | None = None, log=None,
              known: KnownObjectSource | None = None, identify_cfg: IdentifyConfig | None = None) -> NightResult:
    """Observe every field `visits_per_field` times, measure each field's pictures together, identify known
    objects (`known`; None leaves them "unchecked"), write the night's outputs, park."""
    cfg = cfg or NightConfig()
    if night_end_jd is None:                                # never run open-ended: dawn ends it anyway
        night_end_jd = safe.now_jd() + 0.5
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "night_log.jsonl"
    say = log or (lambda text: None)

    def note(event: dict):
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"utc": ades.jd_to_iso(safe.now_jd()), **event}) + "\n")

    sequence_s = cfg.exposures_per_visit * (cfg.exposure_s + 30.0) + 120.0   # rough length of one visit
    last_visit: dict[str, float] = {}
    visits: list[Visit] = []
    weather_waits = 0
    ended = "all visits done"
    stop = False
    for number in range(1, cfg.visits_per_field + 1):
        for f in fields:
            while True:                                     # retried only while waiting out the weather
                now = safe.now_jd()
                if now + sequence_s / 86400.0 > night_end_jd:
                    ended, stop = "no time left before the end of the night", True
                    break
                start = now + cfg.start_delay_s / 86400.0
                if f.name in last_visit:
                    start = max(start, last_visit[f.name] + cfg.min_revisit_s / 86400.0)
                req = ObservationRequest(f"{f.name}-v{number}", f.name, f.ra_deg, f.dec_deg, start, 0.0, 0.0,
                                         tuple(Exposure(cfg.exposure_s, cfg.filter_name)
                                               for _ in range(cfg.exposures_per_visit)),
                                         position_uncertainty_arcsec=cfg.position_uncertainty_arcsec,
                                         reason=f"night survey: field {f.name}, visit {number}")
                flip = mount_safe_start(req, start, safe.cfg)
                if flip > start:                            # it would cross the meridian: start after the flip
                    if flip + sequence_s / 86400.0 > night_end_jd:
                        ended, stop = "no time left before the end of the night", True
                        break
                    if not weather_waits:
                        say(f"{f.name} visit {number}: waiting {(flip - start) * 1440.0:.0f} min for the field to "
                            "pass the meridian (the mount must not follow it into the pier)")
                    note({"event": "meridian_wait", "field": f.name, "minutes": round((flip - start) * 1440.0, 1)})
                    start = flip
                    req = replace(req, start_jd=start)
                if (start - now) * 86400.0 > safe.cfg.max_wait_for_start_s - 60.0:
                    safe.idle_until(start - 60.0 / 86400.0)
                res = observe_and_measure(safe, req, catalog_for, out / f.name / f"visit{number}", imaging_cfg,
                                          cfg.station, cfg.telescope)
                codes = {v.code for v in res.report.violations}
                status = "not_approved" if "not_approved" in codes else res.report.status
                tr = res.sequence.tracklets if res.sequence is not None and len(res.sequence.tracklets) else pd.DataFrame()
                if len(tr):
                    tr = tr.assign(field=f.name, visit=number)
                v = Visit(f.name, number, req.request_id, status, res.report.reason or "; ".join(res.problems),
                          start, len(res.pictures), res.movers, tr, list(res.pictures))
                note({"event": "visit", **_plain(v)})
                if not weather_waits:                   # while waiting out the weather, say it once
                    say(f"{f.name} visit {number}: {status}; {v.pictures} pictures, {v.movers} moving objects"
                        + (f" ({v.reason})" if status != "completed" else ""))
                if "sun_up" in codes:                  # checked first: dawn ends the night, whatever the weather
                    ended, stop = "the Sun is up", True
                    visits.append(v)
                    break
                if "tracking_wrong" in codes:          # a mount or driver fault: every later visit would fail too
                    ended, stop = f"stopped: {res.report.reason}", True
                    visits.append(v)
                    break
                problem = safe.watchdog_problem()
                if problem:                            # no watchdog, or it had to park the mount: a person looks
                    ended, stop = f"stopped: {problem}", True
                    visits.append(v)
                    break
                weather = (codes & WEATHER_CODES) or (status == "aborted" and not _weather_ok(safe))
                if weather:
                    visits.append(v)
                    safe.end_session("bad weather: parked while waiting")
                    note({"event": "weather_wait", "seconds": cfg.weather_wait_s})
                    weather_waits += 1
                    say(f"  bad weather: parked, waiting {cfg.weather_wait_s / 60:.0f} min" if weather_waits == 1 else
                        f"  still bad weather ({weather_waits * cfg.weather_wait_s / 60:.0f} min so far)")
                    safe.idle_until(safe.now_jd() + cfg.weather_wait_s / 86400.0)
                    continue
                if weather_waits:
                    say(f"  weather safe again after {weather_waits * cfg.weather_wait_s / 60:.0f} min")
                    weather_waits = 0
                    say(f"{f.name} visit {number}: {status}; {v.pictures} pictures, {v.movers} moving objects")
                visits.append(v)
                if status == "completed":
                    last_visit[f.name] = safe.now_jd()
                break
            if stop:
                break
        if stop:
            break
    end = safe.end_session("end of night")
    note({"event": "end_of_night", "reason": ended, "park_verified": end.park_verified})
    say(f"night ended ({ended}); mount parked: {end.park_verified}")
    objects, measurements = measure_fields(visits, fields, catalog_for, imaging_cfg)
    objects = identify_objects(objects, measurements, known, identify_cfg, log=say)
    counts = objects["identification"].value_counts().to_dict() if len(objects) else {}
    if counts:
        say("identified: " + ", ".join(f"{n} {k}" for k, n in counts.items()))
    note({"event": "identification", "counts": counts})
    outputs = write_night(objects, measurements, out, cfg.station, cfg.telescope)
    summary = {"ended": ended, "park_verified": end.park_verified, "fields": [asdict(f) for f in fields],
               "visits": [_plain(v) for v in visits],
               "objects": len(objects), "confirmed": int((objects["status"] == "confirmed").sum()) if len(objects) else 0,
               "identification": counts, **outputs}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    return NightResult(visits, objects, measurements, ended, outputs)


def _plain(v: Visit) -> dict:
    return {k: val for k, val in asdict(v).items() if k not in ("tracklets", "picture_paths")}


def _weather_ok(safe: SafeTelescope) -> bool:
    try:
        d = safe.describe()
    except Exception:
        return False
    return bool(d.get("weather_ok")) and bool(d.get("roof_open"))


# ------------------------------------------------------------------ linking visits
def _motion(g: pd.DataFrame, ra0: float, dec0: float):
    """(jd_mean, position at jd_mean, velocity) of one tracklet on the tangent plane about (ra0, dec0)."""
    jd = g["jd_mid"].to_numpy(float)
    xi, eta = radec_to_std(g["ra"].to_numpy(float), g["dec"].to_numpy(float), ra0, dec0)
    jm = float(jd.mean())
    t = (jd - jm) * 86400.0
    a = np.column_stack([np.ones_like(t), t])
    cx = np.linalg.lstsq(a, xi, rcond=None)[0]
    ce = np.linalg.lstsq(a, eta, rcond=None)[0]
    return jm, np.array([cx[0], ce[0]]), np.array([cx[1], ce[1]])


def measure_fields(visits: list[Visit], fields: list[Field], catalog_for: CatalogFor,
                   imaging_cfg: pipeline.ImagingConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the imaging chain on all solved pictures of each field (all visits together). Returns
    (objects, measurements); an object seen in two or more visits is "confirmed", else a "candidate"."""
    from asteroid_tracker_agent.imaging.frames import read_fits

    tracks, obj_rows, meas = [], [], []
    for f in fields:
        paths = [(v.number, p) for v in visits if v.field == f.name for p in v.picture_paths]
        if len(paths) < 3:
            continue
        frames = [read_fits(p) for _, p in paths]
        visit_of_frame = {k: number for k, (number, _) in enumerate(paths)}
        jd = float(np.mean([fr.jd_mid for fr in frames]))
        seq = pipeline.process_sequence(frames, catalog_for(frames[0].ra0, frames[0].dec0, jd), imaging_cfg)
        if seq.tracklets.empty:
            continue
        tr = seq.tracklets.assign(field=f.name, visit=seq.tracklets["frame"].map(visit_of_frame))
        tracks += [g.sort_values("jd_mid") for _, g in tr.groupby("track_id")]
    for k, rows in enumerate(sorted(tracks, key=lambda g: float(g["jd_mid"].min()))):
        oid = f"N{k + 1:04d}"
        nvis = int(rows["visit"].nunique())
        ra0, dec0 = float(rows["ra"].mean()), float(rows["dec"].mean())
        jm, p, vel = _motion(rows, ra0, dec0)
        jd = rows["jd_mid"].to_numpy(float)
        xi, eta = radec_to_std(rows["ra"].to_numpy(float), rows["dec"].to_numpy(float), ra0, dec0)
        t = (jd - jm) * 86400.0
        rms = float(np.sqrt(np.mean((xi - p[0] - vel[0] * t) ** 2 + (eta - p[1] - vel[1] * t) ** 2)))
        meas.append(rows.assign(object=oid, object_index=k + 1))
        obj_rows.append({"object": oid, "status": "confirmed" if nvis >= 2 else "candidate",
                       "field": rows["field"].iloc[0], "visits": nvis, "measurements": len(rows),
                       "first_utc": ades.jd_to_iso(jd.min()), "last_utc": ades.jd_to_iso(jd.max()),
                       "arc_minutes": round((jd.max() - jd.min()) * 1440.0, 1),
                       "ra_deg": round(float(rows["ra"].iloc[0]), 6), "dec_deg": round(float(rows["dec"].iloc[0]), 6),
                       "rate_deg_per_day": round(float(np.hypot(*vel)) * 86400.0 / 3600.0, 4),
                       "pa_deg": round(float(np.degrees(np.arctan2(vel[0], vel[1])) % 360.0), 1),
                       "mag": round(float(rows["mag"].mean()), 2), "line_fit_rms_arcsec": round(rms, 3)})
    objects = pd.DataFrame(obj_rows, columns=["object", "status", "field", "visits", "measurements", "first_utc",
                                              "last_utc", "arc_minutes", "ra_deg", "dec_deg", "rate_deg_per_day",
                                              "pa_deg", "mag", "line_fit_rms_arcsec"])
    measurements = pd.concat(meas, ignore_index=True) if meas else pd.DataFrame()
    return objects, measurements


def identify_objects(objects: pd.DataFrame, measurements: pd.DataFrame, known: KnownObjectSource | None,
                     cfg: IdentifyConfig | None = None, log=None) -> pd.DataFrame:
    """`objects` with the known-object columns added (one query per field)."""
    if objects.empty:
        return objects.reindex(columns=[*objects.columns, *IDENT_COLUMNS])
    ident = identify(measurements, known, cfg, id_col="object", group_col="field", log=log)
    return objects.merge(ident, on="object", how="left")


def write_night(objects: pd.DataFrame, measurements: pd.DataFrame, out: Path, station: str = "XXX",
                telescope: ades.Telescope = ades.SIMULATED_TELESCOPE) -> dict:
    """objects.csv, measurements.csv and a TEST-only ADES file of the confirmed objects (with the designation
    of the objects identified as "known")."""
    if "identification" not in objects:
        objects = objects.assign(identification="unchecked", known_as="", permID="", provID="")
    objects.to_csv(out / "objects.csv", index=False)
    if measurements.empty:
        pd.DataFrame(columns=["object", "status", "identification", "known_as", "field", "visit", "obs_time_utc",
                              "ra_deg", "dec_deg", "sigma_arcsec", "mag", "band"]).to_csv(out / "measurements.csv",
                                                                                         index=False)
        (out / "report.psv").write_text("", encoding="utf-8")
        return {"objects_file": str(out / "objects.csv"), "ades_rows": 0, "ades_problems": []}
    status = dict(zip(objects["object"], objects["status"], strict=True))
    ident = objects.set_index("object")
    m = measurements.sort_values(["object", "jd_mid"])
    pd.DataFrame({"object": m["object"], "status": m["object"].map(status),
                  "identification": m["object"].map(ident["identification"]),
                  "known_as": m["object"].map(ident["known_as"]).fillna(""), "field": m["field"], "visit": m["visit"],
                  "obs_time_utc": [ades.jd_to_iso(j) for j in m["jd_mid"]], "ra_deg": m["ra"].round(7),
                  "dec_deg": m["dec"].round(7), "sigma_arcsec": m["sigma_arcsec"].round(3), "mag": m["mag"].round(2),
                  "band": m["band"]}).to_csv(out / "measurements.csv", index=False)
    conf = m[m["object"].map(status) == "confirmed"]
    if conf.empty:
        (out / "report.psv").write_text("", encoding="utf-8")
        return {"objects_file": str(out / "objects.csv"), "ades_rows": 0, "ades_problems": []}
    rows = pipeline.ades_rows(conf.assign(track_id=conf["object_index"]), stn=station)
    known = objects[objects["identification"] == "known"]
    if len(known):                       # the designation of each object identified as known
        trk = {f"L{int(o[1:]):05d}": o for o in known["object"]}
        perm = dict(zip(known["object"], known["permID"].fillna(""), strict=True))
        prov = dict(zip(known["object"], known["provID"].fillna(""), strict=True))
        rows.insert(0, "provID", [prov.get(trk.get(t, ""), "") for t in rows["trkSub"]])
        rows.insert(0, "permID", [perm.get(trk.get(t, ""), "") for t in rows["trkSub"]])
    psv = ades.to_psv(rows, station, "TEST ONLY", "TEST ONLY", "TEST ONLY", telescope=telescope,
                      comment_lines=("TEST FILE generated offline; not submitted; review before any use",))
    (out / "report.psv").write_text(psv, encoding="utf-8")
    return {"objects_file": str(out / "objects.csv"), "ades_rows": len(rows), "ades_problems": ades.validate_psv(psv)}
