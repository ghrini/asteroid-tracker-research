# Project Phases (3-month roadmap)

The short, readable version of [RESEARCH_PROJECT_PLAN.md](RESEARCH_PROJECT_PLAN.md) (which has every task, experiment and risk). Start Mon 2026-10-19, finish Sun 2027-01-10, with week 13 as buffer.

**One-sentence goal:** find out whether an LLM agent layer helps triage and report moving-object candidates better than a plain pipeline, and how reliable and safe it is, using replayed ZTF data and a simulated telescope.

```
Phase 0  Setup + novelty check      weeks 1-2   ##
Phase 1  Data + ground truth        weeks 2-5      ####
Phase 2  Baseline pipeline          weeks 3-6        ####
Phase 3  Agents + telescope-ready   weeks 6-10          #####
Phase 4  Experiments                weeks 7-10           ####
Phase 5  Writing + release          weeks 9-13              #####
```

---

## Phase 0 - Setup and novelty check (weeks 1-2)
**Goal:** a repo that works, and confirmation the idea is still new enough.
- Create a Windows Python environment (no Docker needed yet); `git init`; declare missing dependencies; add tests.
- Fix the known bugs: target search (switch to IRSA's Moving Object Search Tool), the one-field "recent images" query, dead Gemini model names, the FITS viewer for `.fits.fz` files.
- Delete session leftovers; move the prototype into `trials_agent/`.
- Competitors already read (ASTRO-NEO code, Velkei/NEODetect, Lesedi, "LLMs in the Loop" abstract); still to obtain in full: "LLMs in the Loop".
- Start logging JPL Scout / NEOCP snapshots on a schedule (no history exists).

**Done when:** a fresh clone installs and tests pass; you can state the contribution in one sentence.
**Gate G0 (end of week 2):** still novel? If not, reframe as a benchmark + reliability study (same experiments).

## Phase 1 - Data and ground truth (weeks 2-5)
**Goal:** a fixed, reproducible dataset with a trustworthy answer key.
- Download 7-10 nights of ZTF public alerts (about 50-100 GB; start with one night).
- Build the answer key: known asteroids per exposure from SkyBoT / MPCORB / Horizons, with magnitude and motion rate.
- Define the "findable set" (what a method could reasonably detect). This is the denominator for every completeness number.
- Label contaminants (satellites, bogus detections); split by night, never randomly.
- Make a small injection test set (fake movers at 3 rates x 4 magnitudes).

**Done when:** one command rebuilds the data; 50 random answer-key entries spot-checked by hand.
**Note:** public IRSA images are about 59 days old, so the replay uses the alert archive, not IRSA images.

## Phase 2 - Baseline pipeline, no LLM (weeks 3-6)
**Goal:** the thing the agents must beat.
- Candidates from the alert stream; match against known objects; reject satellites and bogus detections.
- Link tracklets with Fink-FAT; write ADES reports and check them only against the MPC test endpoint.
- Evaluation tools alongside it: completeness, precision, false positives per night, latency per stage, with confidence intervals and a replay harness.
- DeepStreaks is not used (it needs inputs the project doesn't have); orbit fitting is postponed.

**Done when:** the baseline runs end to end on all nights and reports numbers.
**Gate G1 (end of week 6):** does it recover anything? If almost nothing, diagnose before building agents.

## Phase 3 - Agents and telescope-ready layer (weeks 6-10)
**Goal:** add the LLM layer, safely, and make it ready for a telescope without needing one.
- Agents for vetting/triage and reporting, plus an orchestrator; tools take IDs, not raw database rows.
- Deterministic safety checks between the LLM and any action; MPC submission stays human-gated and test-only.
- Telescope-ready layer: a hardware interface, a simulated telescope with injectable faults (weather, mount limit, timeout, wrong tracking rate), an untested-on-hardware ASCOM Alpaca stub.
- A fault-test suite; a follow-up planner that must pass the safety checks.
- Everything logged (prompts, tool calls, decisions) with spend caps.

**Done when:** agents process a replayed night end to end, and every simulated fault ends safely.

## Phase 4 - Experiments (weeks 7-10)
**Goal:** measured answers, with failures kept.
- Write down each experiment's hypothesis and success rule *before* running it.
- E1 baseline performance; E2 small completeness test; E3 agents versus baseline; E4 reliability and safety against simulated faults; E5 latency.
- Repeat LLM runs at least 3 times; categorise every failure.
- Stretch: E6 transfer to another dataset.

**Done when:** all result tables regenerate from stored runs.
**Gate G2 (end of week 9):** is there a defensible answer on whether agents help? If not, the paper reports that honestly and focuses on reliability and latency.

## Phase 5 - Writing and release (weeks 9-13)
**Goal:** a short report anyone can reproduce.
- Week 9 outline; week 10 results; week 11 full draft, limitations and responsible-use section, one outside reader; week 12 revisions and reproducibility package; week 13 buffer, novelty re-check, post or submit.
- Limitations to state: single-reviewer literature search, simulated hardware only, alert-detectable movers only.
- Do not redistribute MPC data; ship scripts and keep NEOCP data private.

**Done when:** a clean machine reproduces the main tables from the released package.

---

## Beyond 3 months (future phases)
- **Phase 6 - Vendor simulator:** run the same interface against an ASCOM / N.I.N.A. / INDI simulator.
- **Phase 7 - Supervised known-object recovery** on a real telescope (needs hardware, plate solving, moving-target tracking), then register an MPC observatory code.
- **Phase 8 - Supervised NEOCP follow-up,** reducing human oversight step by step.
- **Phase 9 - Wider tests:** Rubin alerts, other sites, THOR / HelioLinC3D baselines, orbit fitting.

## Where you are now (2026-10-19)
**Phase 0 is complete (the Gemini check was done on 2026-10-21: both default model IDs exist and `gemini-3.8-flash` ran the archive agent end to end with a real key; see below).** First commit made (author Ghrinisai Jella, local only; nothing pushed). MIT license added.
1. ~~A real Gemini API call to confirm the default model ID~~ Done 2026-10-21: the key is in the gitignored `.env`; `client.models.list()` shows `gemini-3.8-flash`, `gemini-3.5-flash-lite` and `gemini-2.5-pro` available and `gemini-2.0-flash` gone; the archive agent answered a real Vesta query via tool calls (31 exposures). The key was pasted into the chat, so rotate it before sharing the transcript or the repository.

Done: repo fixed and tested (target search uses IRSA MOST, verified live on Ceres), dependencies declared, model IDs in a settings file, FITS viewer handles `.fits.fz`, run-record helper, CI workflow written (not yet run on GitHub), competitors read, and **the NEOCP/Scout snapshot logger is scheduled** (Windows Task Scheduler task `AsteroidTracker-NEOCP-Snapshot`, every 15 minutes, log at `data/snapshots/snapshot_log.txt`; about 80 MB/month). To stop it: `Unregister-ScheduledTask -TaskName "AsteroidTracker-NEOCP-Snapshot" -Confirm:$false`.

**Gate G0 (novelty): provisional pass** with the narrowed claim. Re-check monthly.

**Draft contribution sentence (for your approval):** an integrated LLM multi-agent loop for moving-object triage, vetting and reporting, evaluated against a deterministic baseline on replayed ZTF data with measured reliability, latency and cost, and validated against a simulated telescope with injected faults.

Next: Phase 1 (data and ground truth). **Spike done (2026-10-19):** one night parsed (40,723 alerts), answer key verified for numbered asteroids (50/50 within 0.65 arcsec of JPL); details in [PHASE1_SPIKE_REPORT.md](PHASE1_SPIKE_REPORT.md). **Replay window built (2026-10-19):** 10 nights, 1.71M alerts, splits, truth classes and a hashed manifest; **injection set built** (600 synthetic movers, calibrated against real known asteroids). Phase 1 is complete apart from optional extras (tier B denominator, object-disjoint split, tarball cleanup). Next: Phase 2, the baseline pipeline. **Phase 2 part 1 done (2026-10-19):** blind candidate selection + within-night tracklet linking, tuned on tune nights and tested once on test nights (97.6% object recall, 98.3% purity); injection shows the main-belt-tuned version is blind above 1 deg/day, so a wide variant is kept; see [PHASE2_BASELINE_REPORT.md](PHASE2_BASELINE_REPORT.md). **Part 2 done (2026-10-20):** two-night linking (test: 96.1% recall, 99.4% purity, coverage of known alerts 77.6% -> 82.1%), replay latency (software adds about half a minute; the survey's own ~66-minute revisit dominates) and a test-only ADES writer. Phase 2 is complete apart from optional items (catalog matching, Fink-FAT, MPC test-endpoint check). **Phase 3 (2026-10-21), in progress:** the agent layer and the telescope-ready layer are built and tested offline (272 tests); see [PHASE3_AGENTS_REPORT.md](PHASE3_AGENTS_REPORT.md). Done: LLM client with budgets, audit logs and schema validation; tracklet-vetting agent (prompt v1 hedged on two-point tracklets, AUC 0.795; prompt v2, tuned on tune nights and frozen, AUC 0.990 on the small tune sample); safety layer plus a fault-injecting simulated telescope plus an untested-on-hardware Alpaca stub; follow-up planners; E4 complete for the cheap model (guardrails: 0 limit violations versus 28% / 14% without them, every fault ends parked; a free-form LLM planner left the target position unadvanced in 11 of 15 plans, a parameters-only planner reached 93% usable science). **Waiting on quota, not code:** the E3 LLM comparison on the 900-case test sample needs about 4 days of free-tier requests (about 480 per day) and runs unattended via `scripts/run_triage_campaign.py`; E5 and the cascade analysis follow from it. Gate G2 cannot be judged until those results are in.
