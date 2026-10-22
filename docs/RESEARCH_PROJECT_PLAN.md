# Research Project Plan (3-month version)

Status: v2, 2026-10-18. Supersedes the 9-month draft. Evidence base: [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md); ideas: [RESEARCH_PLAN.md](RESEARCH_PLAN.md).

**Window:** Week 1 starts Mon 2026-10-19; Week 12 ends Sun 2027-01-10; Week 13 (Jan 11-17) is buffer.
**Assumptions (correct me):** one person, about 15-20 hours/week, no telescope, public data only, CPU-only or a modest GPU, Gemini API budget small, output = short paper or technical report (arXiv / workshop / RNAAS / thesis chapter), not a full journal article.

## 1. What changes with 3 months

Everything in the 9-month plan that needs hardware, long calendar time or heavy engineering is cut or deferred. What remains is a **smaller but defensible claim**:

> An LLM agent layer that triages moving-object candidates, checks them against known objects, and prepares MPC-format reports, evaluated offline on replayed ZTF data against a deterministic baseline, with measured reliability, latency and cost.

| Kept | Cut / deferred to "future work" |
|---|---|
| Fix and test the existing repo | Live connection to any real mount/camera, MPC observatory code, unattended-operation safety case |
| **Telescope-ready layer (WP-T):** hardware interface, simulated telescope, deterministic safety validators, fault-injection tests | Real hardware drivers tested on hardware |
| Non-agent baseline built from **existing tools** | Writing a new detector from scratch |
| Replay evaluation on ~7-10 nights of ZTF alerts + known-asteroid truth | Multi-site generalisation (RQ4) beyond an optional NEO-Bench spot check |
| Agent layer for **vetting/triage + reporting** with deterministic validators | Autonomous follow-up tasking (kept only as a *simulated* planner with validators) |
| Small injection test (completeness vs magnitude/rate, coarse grid) | Full DEEP-style injection campaign, THOR / HelioLinC3D runs |
| Latency measured from replay timestamps | Real-time live latency |
| Reliability / guardrail experiment | Large multi-model comparisons |

**Telescope decision (Option A):** the system is built *telescope-ready* but validated only in simulation. The agents drive a `TelescopeInterface`; in this project that is backed by a simulated telescope with injectable faults, and an ASCOM Alpaca driver exists only as an untested-on-hardware stub. Live deployment is future work. We must say exactly this in the paper; no claim of real-telescope operation.

**Honest consequence:** this will not show "asteroid discovery with a telescope". It shows whether an agent layer helps triage and reporting, and how reliable and safe it is against simulated hardware. That is still a legitimate, publishable-as-short-paper contribution, and the novelty check (Gate G0) decides whether it is new enough.

## 2. Research questions (narrowed)

- **RQ1 (baseline):** How well does a deterministic pipeline recover known moving objects from replayed ZTF alerts, and at what false-positive burden and latency?
- **RQ2 (agent value):** Does an agent layer improve candidate triage (precision at fixed review budget, reviewer load, time to report-ready) over the baseline?
- **RQ3 (reliability and guardrails):** How reliable are LLM tool calls in this loop, and how much do deterministic validators reduce unsafe/invalid actions?

Stretch only: RQ4 generalisation (NEO-Bench spot check).

## 3. Decisions needed now

| # | Question | Default if unanswered |
|---|---|---|
| D1 | Format/venue: thesis chapter, course report, workshop, arXiv? | arXiv-style technical report (8-10 pages) |
| D2 | Weekly hours available? | 15-20 h |
| D3 | GPU available? | **Resolved 2026-10-18: yes.** NVIDIA RTX PRO 4500 Blackwell, 32 GB VRAM. This machine also has Python 3.12.10 but **no Docker and no WSL**, so week 1 uses a native Windows virtual environment (the ZTF/Agno code does not need Docker; only the deferred `adam-fo` orbit step does). The GPU is optional: it allows training a small alert-stamp classifier or running a local open model as a cheap agent LLM, but nothing in the 3-month core depends on it. Check that the installed CUDA/TensorFlow/PyTorch builds support Blackwell before relying on it. |
| D4 | Keep Agno + Gemini? | Yes; make model ID configurable. Feasibility review (reported, from Google's docs and a test import): Agno 3.1.4 imports fine and supports Teams; `gemini-2.0-flash` was shut down 2026-06-01; `gemini-2.5-pro` still served but restricted to existing users; recommended defaults `gemini-3.8-flash` and `gemini-3.5-flash-lite`; free-tier content is used to improve Google's products. **Verified 2026-10-21 with the API's model-list call: `gemini-3.8-flash`, `gemini-3.5-flash-lite` and `gemini-2.5-pro` exist; `gemini-2.0-flash` does not.** Claude is available in Agno too (`agno.models.anthropic.Claude`) if you prefer. |
| D5 | Supervisor/collaborator for review? | Self-review + one external reader in week 11 |

## 4. Work packages (compressed)

### WP0 - Repo foundations (weeks 1-2)
- [x] `git init`, license, remote; delete session leftovers (`mpc.*`, `p.*`); move `asteroid_agents.py` to `trials_agent/`.
- [x] Declare missing deps (`matplotlib`, `astroquery`, `requests`, `numpy`), pin versions, add `pytest`/`ruff`; make `tensorflow` and `adam-fo` optional extras.
- [x] **Fix `query_target_data` (bug confirmed by the feasibility review):** replace the "Horizons position today + fixed cone search" logic with IRSA MOST (`astroquery.ipac.irsa.most`, `catalog="ztf"`), which returns only exposures that actually covered the object at that time. Use unambiguous designations ("1", "4", "2024 YR4", not "Ceres"/"Vesta", which return HTTP 400); end the window at today minus 60 days; download cutouts centred on the predicted position instead of whole frames; use observatory code I41 (not geocentric) if computing ephemerides yourself. Reported evidence: Ceres moves ~29 deg in 90 days, so today's position is useless for older images.
- [x] Fix `query_recent_data`: `field=468` returns one field's whole archive (and nothing recent today); use server-side `obsjd` windows and filters instead. `size=1.0` is a 1x1 degree box (decimal degrees), not a radius. Rows are per CCD quadrant, not per exposure, so `max_results` slices quadrants.
- [x] Replace dead/at-risk Gemini model IDs (see D4 note), fix `trials_agent/agent_web_search.py`, and update prompts that name the renamed DuckDuckGo tools.
- [x] Dockerfile/pyproject: add a real `build-fo` step if the orbit step is kept (otherwise `fo()` fails at runtime), pin the adam-fo commit, set `requires-python>=3.11,<3.13`, correct the README claim that `docker compose up` compiles Find_Orb.
- [x] Teach the FITS viewer about `.fits.fz` difference images (data in extension 1); stop persisting IRSA credentials (public data needs no login; the library stores the password base64-encoded in `~/.ztfquery` on every call).
- [x] Mocked tests for the ZTF/Horizons interfaces; basic CI; `.env` in `.dockerignore`.
- [x] `runs/<id>/` convention: config, git hash, seed, data manifest, results.
- **X:** fresh clone builds, tests pass. **Met 2026-10-18** (fresh venv: 28 offline tests pass, 30 with live tests; ruff clean; `pip check` clean). Snapshot logger scheduled 2026-10-19 (Task Scheduler, every 15 min). First commit made (local only). MIT license added. Not yet done: first CI run on GitHub; real Gemini call to confirm the model ID (deferred; needed before Phase 3 agent experiments).

### WP1 - Novelty gate (weeks 1-2, then monthly checks)
- [ ] Read in full: "LLMs in the Loop", Velkei et al. 2026, Lesedi (Ngwane 2025), StarWhisper v3 *(background agent resolving)*.
- [ ] Targeted ADS / Google Scholar search *(background agent running)*.
- [ ] One-page positioning statement + verified bibliography (BibTeX).
- **Interim G0 input (2026-10-18):** competitors resolved in LITERATURE_REVIEW.md addendum. Still no LLM + moving-object triage/report system found, but ASTRO-NEO (read in full on 2026-10-18: no LLM, MPC submission not implemented, NEOCP follow-up dropped; threat Low), NEODetect, "LLMs in the Loop" and the Furfaro group's TFO-IDSS narrow the claim to the *measured value and reliability of an LLM agent layer for triage and reporting*. An independent second search (about 230 queries) also found no system with three of the four capabilities (LLM agents, moving-object detection, autonomous follow-up, MPC reporting). Biggest risk: the Arizona group (Furfaro) may publish a merged system; monitor monthly. Safe wording: "integrated LLM/multi-agent closed loop for moving-object triage, vetting and reporting, with measured reliability". ASTRO-NEO code has been read (see review addendum); reuse its failure-mode checklist, not its code.
- **Gate G0 (end of week 2):** if a system already does the integrated triage-and-report loop, change the contribution to "benchmark + reliability/latency measurements" (same experiments, different framing).

### WP2 - Data and ground truth (weeks 2-5)

> **Phase 1 spike done 2026-10-19** (see [PHASE1_SPIKE_REPORT.md](PHASE1_SPIKE_REPORT.md)): one night (2026-10-17) downloaded and parsed; known-object labels verified against JPL Horizons. **Numbered asteroids: 50/50 within 0.65 arcsec** (median 0.24"); provisional designations are unreliable and are excluded from the answer key. Update: the 10-night window (09-29..10-08, 1.71M alerts), night-block splits, three truth classes and the hashed manifest are done (see the report); the field-level completeness denominator is deferred as optional and E2 is redefined as alert-level injection. Injection set built 2026-10-19 (alert level, calibrated efficiency 0.70; see the report). Phase 1 complete apart from optional extras.
- [ ] **Constraint found by the feasibility review:** public IRSA images lag observation by about 59 days (ZTF's 60-day sliding window), so IRSA data cannot support anything "real-time"; the replay is built from the public alert archive, and IRSA images are used only for older cutouts/truth checks.
- [ ] Choose a **7-10 night replay window** of ZTF public alerts (nightly files ~0.7-9 GB; budget ~50-100 GB) and download by script.
- [ ] Truth table: known asteroids per alert/exposure via SkyBoT / MPCORB / Horizons (name, H, rate, predicted mag); NEOs flagged. Define the **findable set** (explicit denominator).
- [ ] Contaminant labels: satellite tracklets (Fink tracklet service), bogus (`rb`/`drb`), variable stars.
- [ ] Splits by **night** (tuning nights vs held-out test nights).
- [ ] Coarse injection test set (small): synthetic movers on a few real difference frames or synthetic alerts; 3 rates x 4 magnitudes.
- [x] Start **logging JPL Scout / NEOCP snapshots on a schedule now** (no history exists). *(running since 2026-10-19)*
- **X:** truth table spot-checked on 50 random objects; one command rebuilds data from manifest.

### WP3 - Baseline pipeline (status 2026-10-19)
> **Part 1 done** (see [PHASE2_BASELINE_REPORT.md](PHASE2_BASELINE_REPORT.md)): blind candidate selection and within-night linking with two presets; test-night result 97.6% object recall / 98.3% purity (narrow); injection recall by speed 98.7% / 57.7% / 0% (narrow) vs 98.7% / 93.4% / 65.7% (wide) at 0.2 / 1 / 3 deg/day. **Part 2 done (2026-10-20):** two-night linking, replay latency and an ADES format writer (see the report). **Open (optional/deferred):** catalog known-object matching, Fink-FAT comparison, MPC test-endpoint check, orbit step. The original task list below is kept for reference.

- [ ] Candidates from alert stream (`ssdistnr/ssnamenr/ssmagnr`, `rb/drb`); known-object matching with explicit radius/magnitude tolerance.
- [ ] Satellite/artefact rejection (Fink tracklet service, bogus scores).
- [ ] Tracklet linking via **Fink-FAT** (pip) as the one linking baseline.
- [ ] **DeepStreaks: decided from the feasibility review, no spike needed.** Not usable on downloaded science images: it classifies 144x144 difference-image streak cutouts produced by ZStreak, whose code is not public; the unknown JPEG rendering of those stamps risks score miscalibration; it needs legacy Keras (`tf_keras`, renamed `.h5` weights) on modern TensorFlow; and its author calls it "largely obsolete". Cite it as a published baseline; do not build the pipeline on it. Detection in this project stays alert-based (candidates, `rb/drb`, known-object fields, tracklets).
- [ ] Optional cheap addition: use the alert packets' science/template/difference stamps for a small vetting classifier or as agent inputs (stamp size still to be checked).
- [ ] Report writer: ADES/PSV, validated against MPC `_test` endpoint only (no real submissions).
- [ ] Orbit step: **default is to defer it** (decide in week 5). Facts from the feasibility review: `adam-fo` does not install on native Windows (no wheels, healpy build fails) and needs Docker/WSL2 plus a separate `build-fo` compile that downloads data; Find_Orb is GPL-2 and forbids commercial use without written permission; `adam_core` (MIT) has initial-orbit-determination and differential-correction code but its maturity is unproven; try it on Linux only if time allows.
- [ ] Per-stage latency profiling.
- **Gate G1 (end of week 6):** baseline reports completeness on the findable set with confidence intervals, plus false positives per night. If it recovers almost nothing, stop adding features and diagnose before building agents.

### WP4 - Evaluation framework (weeks 3-7, parallel)
- [ ] Metrics with explicit denominators: completeness (findable set), precision, FP/night, linkage purity, reviewer load (candidates/night), latency per stage and end to end (replay clock), LLM tokens/cost.
- [ ] Replay harness: feed alerts in time order, record per-stage timestamps.
- [ ] Bootstrap CIs over nights; paired comparison on identical inputs; metric unit tests on toy data.
- **X:** one command regenerates all result tables from stored runs.

### WP5 - Agent layer (weeks 6-9)
- [ ] Thin agents over WP3 tools: **Vetting/Triage** and **Reporter** (plus Orchestrator). Compare single-agent vs two-agent as a factor only if time allows.
- [ ] Tools take IDs, not raw rows; structured outputs validated by schema.
- [ ] **Deterministic validators** for every action (ephemeris/geometry sanity, duplicates, quotas, dry-run); MPC submission stays human-gated and test-endpoint only.
- [ ] Follow-up planner agent: proposes `ObservationRequest`s (target, time, exposure, tracking rates); these go through the WP-T validators to the simulated telescope.
- [ ] Prompts in files, versioned; model pinned per run; full audit log of prompts/tool calls/decisions; token and spend caps.
- [ ] Tests with a scripted fake LLM.
- **X:** agents process a replayed night end to end; logs complete; validators block invalid requests in tests.

### WP-T - Telescope-ready layer, simulation only (weeks 8-10, about 1.5 weeks of effort)
- [ ] `interfaces/telescope.py`: abstract `TelescopeInterface` with typed commands/results, no LLM inside: `get_status()`, `slew(ra, dec)`, `set_tracking_rates(ra_rate, dec_rate)` (non-sidereal), `expose(duration, filter, binning)`, `abort()`, `park()`, `get_safety_state()`, `capabilities`.
- [ ] `SimulatedTelescope`: models slew time, altitude/horizon limits, tracking error, camera readout, weather/roof state; deterministic given a seed; returns a synthetic or recorded ZTF-cutout frame with the target at its ephemeris position (reuse the simulator idea in `asteroid_agents.py`). Injectable faults: weather trip, mount limit hit, comms timeout, wrong tracking rate, plate-solve failure.
- [ ] `AlpacaTelescope` stub with the same interface (via `alpyca`), unit-tested against recorded HTTP fixtures only. Label it "not tested on hardware" in code and paper.
- [ ] `guardrails/` package of pure, unit-tested validators: minimum altitude, Moon separation, slew-distance and exposure limits, tracking-rate sanity, ephemeris uncertainty vs field of view, safety state must be OK, per-night quota, rate limit on commands, mandatory dry-run before execute. The LLM can reach hardware **only** through a `SafeTelescope` wrapper that applies them.
- [ ] Fault-injection scenario suite: each scenario has an expected safe outcome (request blocked, exposure aborted, mount parked) and runs in CI.
- [ ] Stretch: run the same interface against a vendor simulator (ASCOM Alpaca / N.I.N.A. / INDI simulator; availability and setup not yet verified).
- [ ] "Path to hardware" checklist for future work (site coordinates and UTC time, moving-target tracking in the sequencer, plate solving, MPC observatory code and ADES policy, human approval ramp-up), drawn from LITERATURE_REVIEW.md section 7.
- **X:** every fault scenario ends safely in simulation; identical agent code runs against `SimulatedTelescope` and the `AlpacaTelescope` stub through the interface; no code path lets the LLM command hardware without validators.

### WP6 - Experiments (weeks 7-10)
Pre-register each (hypothesis, metrics, success rule) in `experiments/` before running; >=3 repeated LLM runs; keep and categorise all failures.

| ID | Question | Compared | Primary metrics |
|---|---|---|---|
| E1 | RQ1 baseline | Baseline vs Fink-FAT (and DeepStreaks if spike succeeds) | Completeness (findable set), precision, FP/night, latency |
| E2 | Completeness vs magnitude/rate (small) | Baseline on injected set | Completeness grid with CIs |
| E3 | RQ2 agent value | Baseline triage vs agent triage (same inputs) | Precision at fixed review budget, reviewer load, time to report-ready, cost |
| E4 | RQ3 reliability and safety | Agent with vs without validators; 1-2 LLMs; scripted tasking incl. invalid requests and the WP-T simulated hardware faults | Tool-call success, executability, invalid/unsafe action rate, validator rejection rate, safe-outcome rate per fault scenario |
| E5 | Latency | Replay timestamps, baseline vs agent | Per-stage and end-to-end latency |
| E6 (stretch) | Generalisation | Detector tuned on ZTF, tested on NEO-Bench | Cross-source F1 |

- **Gate G2 (end of week 9):** do we have a defensible answer to RQ2? If not, reframe around reliability/latency and report the negative result.
- Error analysis: missed known objects, false candidates, agent failure taxonomy.

### WP7 - Writing and release (weeks 9-12, buffer week 13)
- [ ] Week 9: outline + figures list; write methods while experiments run.
- [ ] Week 10: results + error analysis; related work from the verified bibliography.
- [ ] Week 11: limitations/ethics (false NEOCP reports, MPC and ZTF terms, human gate), full draft, external reader.
- [ ] Week 12: revisions, reproducibility package (code, configs, prompts, scripts not bulk MPC data), Zenodo DOI.
- [ ] Week 13: buffer / re-run novelty search / submit or post.

## 5. Week-by-week schedule

| Week | Dates | Focus | Milestone |
|---|---|---|---|
| 1 | Oct 19-25 | WP0 start; read competitor papers; answer D1-D5 | Repo builds; decisions made |
| 2 | Oct 26-Nov 1 | WP0 finish; WP1; data spike (1 night + truth for 50 objects) | **G0 novelty gate** |
| 3 | Nov 2-8 | WP2 data download + truth table; WP3/WP4 start | Replay window downloaded |
| 4 | Nov 9-15 | WP2 splits, contaminants, Scout logging; WP3 candidate + known-match | Truth table verified |
| 5 | Nov 16-22 | WP3 Fink-FAT + satellite rejection; WP4 metrics + harness | Baseline runs on one night |
| 6 | Nov 23-29 | WP3 report writer; orbit-step decision; baseline on all nights | **G1 baseline gate** |
| 7 | Nov 30-Dec 6 | WP5 tools + validators; E1/E2 runs | E1 results |
| 8 | Dec 7-13 | WP5 Vetting/Reporter agents + fake-LLM tests; WP-T interface + `SimulatedTelescope` | Agents run end to end; simulator works |
| 9 | Dec 14-20 | E3/E5 runs (repeated); WP-T validators + fault scenarios; start methods text | **G2 agent-value gate** |
| 10 | Dec 21-27 | E4 (validators vs faults); error analysis, figures, results text (holiday slack) | Results complete |
| 11 | Dec 28-Jan 3 | Full draft; limitations/ethics; external reader | Draft v1 |
| 12 | Jan 4-10 | Revisions; reproducibility package | Artifact + near-final paper |
| 13 | Jan 11-17 | Buffer; novelty re-check; submit/post | Done |

Weeks 10-11 overlap the holidays; the plan assumes reduced hours there.

## 6. Risks (3-month view)

| Risk | Mitigation |
|---|---|
| Data download/processing is slower than planned | Start with 1 night in week 2; shrink window to 5 nights; filter to a few fields |
| Baseline recovers little (alerts are point-source detections; fast streakers are mostly absent) | Scope claims to alert-detectable movers; report the limitation; do not promise NEO discovery |
| DeepStreaks not usable (confirmed) | Dropped as a pipeline component; cited as a baseline; detection stays alert-based |
| Public IRSA images are ~59 days old | Replay from the alert archive; IRSA for older truth/cutouts only; never claim real-time from IRSA |
| Agent layer shows no benefit | Pre-registered; report as a negative result with reliability/latency findings |
| LLM cost/nondeterminism | Cheaper model for bulk runs, caching, spend cap, repeat runs |
| Gemini model IDs change/deprecate again | Model ID in config; list-models check at startup; log the exact model per run |
| `adam-fo`/tensorflow build problems (adam-fo fails on native Windows; needs Docker + `build-fo`) | Optional extras; orbit step deferred by default; tensorflow not needed once DeepStreaks is dropped |
| Novelty gap closes | Gate G0; fall back to benchmark + reliability framing |
| Holiday weeks | Front-load experiments (done by week 9) |
| Simulation realism limits the safety claim | Claim only simulated validation; list unmodelled hardware behaviour; the stub is labelled untested on hardware |
| Weeks 8-10 are overloaded (agents + WP-T + experiments) | Start validators earlier (week 7) if WP5 runs ahead; drop the vendor-simulator stretch first, then the second LLM in E4 |
| Scope creep | Anything not in sections 4-5 goes to the future-work list |

## 7. Deliverables

- [ ] Tested repo + CI
- [ ] Verified bibliography + positioning statement
- [ ] Replay dataset build scripts, truth table, small injection set
- [ ] Baseline pipeline with latency profile
- [ ] Evaluation framework + replay harness
- [ ] Agent layer with validators and audit logs
- [ ] Telescope-ready layer: `TelescopeInterface`, `SimulatedTelescope`, Alpaca stub, validators, fault-scenario suite, path-to-hardware checklist
- [ ] Results for E1-E5 (E6 optional), failure taxonomy
- [ ] Short paper/technical report + reproducibility package

## 8. Definition of done (3 months)

RQ1-RQ3 each have a measured, documented answer; every number regenerates from stored runs; the novelty claim was re-checked in the last two weeks; limitations and responsible-use notes are written; the artifact reproduces the main tables on a clean machine.

## 9. Future work (explicitly out of scope now)

Live telescope integration (vendor simulator -> supervised known-object recovery -> NEOCP follow-up, using the WP-T interface), MPC observatory code and real NEOCP follow-up, full injection campaign with THOR / HelioLinC3D baselines, multi-site generalisation, Rubin alert stream, non-sidereal tracking, a fully autonomous safety case.
