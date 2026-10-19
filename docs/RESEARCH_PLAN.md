# Multi-Agent Real-Time Asteroid Detection: Research Plan

Evidence legend: **[V]** = verified by the deep-research run (cited). **[S]** = my suggestion / background knowledge, NOT verified; check before relying on it.

## 1. Research question and proposed contribution
**RQ:** Can a multi-agent system (detect -> vet -> follow-up -> report) find and confirm moving objects/NEOs in near-real time with fewer humans and lower latency than today's human-in-the-loop streak triage, while staying safe when tasking a real telescope?

**Novelty gap [V, medium confidence]:** No verified system combines multi-agent/LLM orchestration + moving-object/NEO detection + autonomous live-telescope follow-up + MPC astrometry. Pieces exist:
- StarWhisper Telescope (arXiv 2412.06412): LLM agents on 10 live amateur telescopes via N.I.N.A., but stationary transients only; asteroids are contaminants. Tool-call success ~70%, plan loading ~30%.
- DeepStreaks (MNRAS 486, 4158) / 2025 ZTF CNN (arXiv 2504.11918) / StreakMind (arXiv 2609.27676): ML streak triage, humans in the loop, no autonomous follow-up.
- Xiao & Wang (arXiv 2606.26585): pre-execution validation of LLM telescope schedules, simulation only (executability 69.2% -> 100%).
- CTAO agents (2503.00821), AstroReview (2512.24754): adjacent, not detection.

**Caveat:** this is absence-of-evidence from limited search. Do a systematic literature search (ADS, arXiv, Google Scholar: "LLM agent" + asteroid/NEO/streak/telescope) before claiming it in a paper. Also check JW-ASTClaw (2607.13549) and NEO-Bench (2609.06774), seen only as snippets.

**Candidate contributions (my inference):**
1. Agentic detect -> vet -> follow-up -> report loop specialized for moving objects.
2. Guardrail-gated telescope tasking: LLM proposes, deterministic validators approve (SWT's unreliable tool calls motivate this).
3. A reproducible benchmark with explicit denominators, plus end-to-end latency and human-effort metrics that prior papers don't report.
4. Ablation: multi-agent vs single pipeline vs classic CNN/linker baselines.

## 2. State of the art / baselines to beat [V]
| System | Result | Caveat |
|---|---|---|
| THOR linker (2105.01056) | 97.4% recovery of known a>1.7 au objects (5+ obs), 97.7-100% purity, 2-week ZTF slice | NEO-region (a<1.7) completeness only 18.8%; recovery of known objects, not blind discovery |
| Pan-STARRS1 MOPS (1302.7281) | >99.5% single-night tracklets; ~80% multi-night orbits (~75% NEOs, n=24) | 2011-12 data, synthetic injections |
| DeepStreaks (1904.05920) | 96-98% TPR, <1% FPR; 0.5% of raw streaks passed vs 25% for RF | 2019, cutouts only, human still vets |
| 2025 ZTF CNN (2504.11918) | 0.843 completeness, 0.820 precision; recovered 80% of 317 scanner streaks, +697 new | Small test set; >80% of streaks are satellites; recall vs humans, not truth |
| Non-linear digital tracking (2503.08854) | Theoretical sqrt(N) SNR gain | Not feasible for NEOs (inner system); no discoveries, no FPR yet |

**Not verified / open:** Rubin SSP + HelioLinC3D specifics, ATLAS, NEOCP, linear synthetic tracking. Several Rubin claims were refuted or split. Re-research from primary Rubin/HelioLinC docs.

## 3. Datasets [S: not verified, to be confirmed in phase 0]
- **ZTF public alerts + difference images** (IRSA / alert brokers like ANTARES, Fink, ALeRCE): real moving-object candidates, free.
- **MPC observation archive + MPCORB**: ground truth for known objects and astrometry format.
- **JPL SBDB / Horizons, IMCCE SkyBoT**: ephemerides to label which detections are known asteroids.
- **Pan-STARRS, Catalina, DECam NEO survey archives**: extra real imagery; check access terms.
- **Synthetic injection**: inject fake moving sources (or streaks) into real frames. Needed for completeness vs magnitude and rate-of-motion. Tools: astropy/photutils, SkyBoT-driven injection, or MOPS-style S3M populations.
- Own telescope frames once live (needs labelling via known-object cross-match).

## 4. Methods and evaluation
**Agents (extend asteroid_agents.py):** Ingest, Calibrate/Detect, Linker, Vetter (CNN + rules + LLM reasoning on artifacts/satellites), Known-object matcher (SkyBoT/MPC), Planner (proposes follow-up), Safety validator (deterministic), Telescope controller, Astrometry/Reporter (MPC 80-column or ADES).

**Metrics (state denominators explicitly [V: prior papers' denominators differ]):**
- Completeness vs H magnitude, rate of motion, SNR (injected objects)
- Recovery of known objects (SkyBoT/MPC cross-match), purity / FPR
- Precision/recall vs human scanner labels where available
- End-to-end latency: exposure end -> candidate -> follow-up tasked -> MPC-ready report
- Astrometric residuals vs Gaia/MPC (RMS arcsec)
- Human effort: candidates per night needing review
- Agent reliability: tool-call success, validator rejection rate, executability

**Baselines:** THOR, DeepStreaks-style CNN, simple threshold+linker (our prototype), classic MOPS-style linking; human scanner labels from ZTF if obtainable.

## 5. Path to a live telescope [S: unverified except SWT/N.I.N.A.]
1. **Replay mode:** feed archived frames in real time (ZTF/own data) through the same agent interfaces.
2. **Hardware-in-the-loop sim:** N.I.N.A. or INDI simulators with ASCOM Alpaca.
3. **Live observing:** N.I.N.A. plugin / ASCOM Alpaca / INDI for control (SWT used a custom N.I.N.A. plugin over UDP/HTTP; LLM never drives hardware directly). Plate solve with astrometry.net or ASTAP.
4. **No own telescope?** Check programmatic research access at Las Cumbres Observatory, iTelescope, Slooh (unverified; confirm API/terms). Contact an amateur/university observatory.
5. **Reporting:** MPC observer code, astrometry format, NEOCP follow-up rules; needs an MPC observatory code to submit.

## 6. Phased plan
- **Phase 0 (2-3 wks):** Systematic literature review; confirm novelty; resolve open questions (datasets, Rubin/HelioLinC, MPC/NEOCP, telescope access); pick venue (e.g. Astronomy & Computing, PASP, AJ, RNAAS for a short note).
- **Phase 1 (4-6 wks):** Offline benchmark on ZTF difference images + injections; reproduce a baseline (simple linker + CNN); define metrics and denominators.
- **Phase 2 (4-6 wks):** Multi-agent architecture with vetting + known-object matching + MPC-format reporting; ablations vs baselines; measure latency/human effort.
- **Phase 3 (4-6 wks):** Planner + safety validator + simulated telescope (N.I.N.A./INDI sim); measure executability and guardrail effect.
- **Phase 4 (open-ended):** Live telescope pilot; real follow-up of NEOCP/known targets first, then blind detections; submit astrometry.
- **Phase 5:** Write-up, release code + benchmark.

## 7. Risks
- Novelty claim rests on limited search; LLM agents may be seen as overkill for detection. Frame the LLM role as orchestration/vetting/planning, with classical algorithms doing detection.
- Real NEO discovery needs wide fields, fast cadence, and good sky; small telescopes will mainly do follow-up/known-object recovery. Set expectations accordingly.
- LLM tool-call unreliability (~70% in SWT) means deterministic safety layers are required.
- Several cited 2026 sources are preprints; verify before citing.

---
## Update 2026-10-03: systematic review completed
See [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md). Changes to this plan:
- **Novelty:** still no verified system combining multi-agent control + moving-object detection + autonomous follow-up + MPC reporting, but this is absence-of-evidence from a capped search. Autonomous NEOCP follow-up (Lesedi, Hoffmann, NEOExchange) is NOT novel by itself; claim the integrated loop plus measured reliability/latency. Resolve Velkei et al. 2026 and "LLMs in the Loop" before claiming.
- **Datasets (section 3):** now backed by the review: ZTF public alert archive (replay), ZTF DR24 + IRSA MOST (injection/truth), Fink SSO services, NEO-Bench (streak-only), DEEP/DESTNOSIM injection method. No public labelled ZTF streak set exists.
- **Live path (section 5):** N.I.N.A. lacks a moving-object instruction; observatory code needs ADES test submissions; NEOCP data must not be redistributed; agent-only ADES header policy unverified.
- **Rubin/HelioLinC baseline:** requires >=3 tracklets on >=3 nights within 14-15 days (days of latency); no refereed HelioLinC3D paper.
- Items in this file marked [S] remain unverified unless covered by the review.
