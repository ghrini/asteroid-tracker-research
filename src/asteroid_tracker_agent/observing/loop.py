"""The closed loop: one observation request -> safety gate -> telescope -> pictures -> moving objects -> reports.

1. The request goes through `SafeTelescope` (dry run, then execution: wait, unpark, slew, rates, exposures with
   safety and sky checks, back to sidereal). Nothing reaches the telescope any other way.
2. Pictures that were really plate-solved (`ExposureResult.solved`, set by `PlateSolvingTelescope`) go to the
   imaging chain; unsolved ones are dropped and reported.
3. The imaging chain finds moving objects and writes `measurements.csv` (any software) and `report.psv`
   (ADES, TEST ONLY: never sent anywhere).

No LLM is involved. Pointing sidereal (rates 0, 0) is the detection mode: stars stay still and anything that
moves shows up as a mover.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from asteroid_tracker_agent.guardrails.safe_telescope import ExecutionReport, SafeTelescope
from asteroid_tracker_agent.imaging import pipeline
from asteroid_tracker_agent.imaging.frames import read_fits
from asteroid_tracker_agent.interfaces.solving_telescope import CatalogFor
from asteroid_tracker_agent.interfaces.telescope import ObservationRequest


@dataclass
class LoopResult:
    report: ExecutionReport                       # what the safety gate and the telescope did
    pictures: list[str] = field(default_factory=list)          # solved pictures used
    dropped: list[str] = field(default_factory=list)           # pictures not used, and why
    sequence: pipeline.SequenceResult | None = None
    outputs: dict = field(default_factory=dict)                 # counts and the ADES check
    problems: list[str] = field(default_factory=list)

    @property
    def movers(self) -> int:
        return int(self.outputs.get("tracklets", 0))


def observe_and_measure(safe: SafeTelescope, request: ObservationRequest, catalog_for: CatalogFor,
                        out_dir: str | Path, imaging_cfg: pipeline.ImagingConfig | None = None,
                        station: str = "XXX", telescope=None) -> LoopResult:
    """Run one request through the gate and measure what moves in its pictures."""
    dry = safe.submit(request, dry_run=True)
    if dry.status != "dry_run_ok":
        return LoopResult(dry, problems=[f"refused by the safety gate: {dry.reason}"])
    rep = safe.submit(request, dry_run=False)
    res = LoopResult(rep)
    if rep.status != "completed":
        res.problems.append(f"the observation did not complete ({rep.status}): {rep.reason}")
    for i, e in enumerate(rep.exposures, start=1):
        if e.ok and e.solved and e.image_path:
            res.pictures.append(e.image_path)
        else:
            res.dropped.append(f"exposure {i}: {e.message}")
    cfg = imaging_cfg or pipeline.ImagingConfig()
    if len(res.pictures) < cfg.link.min_detections:
        res.problems.append(f"only {len(res.pictures)} solved pictures; at least {cfg.link.min_detections} "
                            "are needed to find moving objects")
        return res
    frames = [read_fits(p) for p in res.pictures]
    jd = float(np.mean([f.jd_mid for f in frames]))
    catalog = catalog_for(frames[0].ra0, frames[0].dec0, jd)
    res.sequence = pipeline.process_sequence(frames, catalog, cfg)
    res.problems += res.sequence.problems
    res.outputs = pipeline.write_outputs(res.sequence, out_dir, stn=station,
                                         **({"telescope": telescope} if telescope is not None else {}))
    return res
