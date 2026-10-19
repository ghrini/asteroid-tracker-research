# Systematic Literature Review: Multi-Agent Real-Time Asteroid / NEO Detection

Date: 2026-10-03. Companion to [RESEARCH_PLAN.md](RESEARCH_PLAN.md).

**Research question (RQ):** Can a multi-agent (LLM-agent) system detect, vet, autonomously follow up and report moving objects / NEOs in near-real time with a live telescope?

**How to read this document.** Five search agents each covered one stream (A-E). Their findings are merged here. Every record was meant to be opened and checked, and each agent flagged records it could not open. **Nothing here has been re-checked by me or a human;** treat numbers as "as reported by the review agents" and re-verify anything you cite in a paper. Section 9 lists the limitations that matter most.

## 1. Protocol and honest deviations from PRISMA

| Item | What was done |
|---|---|
| Streams | A: LLM/agent systems in astronomy (novelty check). B: ML detection of moving objects/streaks. C: classical linking, survey pipelines, latency. D: datasets, benchmarks, injection tools. E: live-telescope path and MPC reporting. |
| Sources | arXiv, OpenAlex, Crossref, Semantic Scholar (heavily rate-limited), publisher pages, GitHub, Zenodo, HuggingFace, official data/doc sites. |
| Volume | Roughly 40-130 queries per stream (A ~130 incl. arXiv/GitHub/OpenAlex; B ~45 web + ~35 title lookups; C 46 web; D 32 web + ~35 API; E 44 web). Records opened: A ~48, B 49, C ~55, D 48 datasets + 24 tools, E ~70. |
| Window | 2015 to 2026-10-03 for ML (B); 2022+ for LLM agents (A); older foundational items kept for baselines. |
| Inclusion | Quantitative results on moving-object/streak detection, linking, or LLM/agent systems for observatory operations. Exclusions logged per stream. |
| Verification | Agents opened each paper/page; "partial" or "not opened" flagged. IOP, ScienceDirect, A&A, MDPI, AIAA, SPIE and ADS were blocked by bot protection (not bypassed). |

**Deviations from a true PRISMA review (be explicit about these if you publish):**
- Single reviewer per stream (an AI agent); no dual screening, no inter-rater agreement.
- **All five streams shared one 200-call WebSearch budget, and it ran out.** Several planned queries were never run (see section 9).
- Google Scholar, ADS and Bing were unavailable; Semantic Scholar search returned HTTP 429 often. Coverage of 2026 preprints and citation snowballing is therefore thin.
- No risk-of-bias scoring of included studies.
- Not searched: SPIE/ADASS/AMOS 2026 proceedings, Chinese-language literature (CNKI), theses, patents, industry blogs.

## 2. Novelty verdict (the headline result)

**No source found combines LLM/multi-agent orchestration with NEO or moving-object detection, autonomous live-telescope follow-up and MPC reporting as one system.** Evidence: zero arXiv hits for LLM + near-Earth / minor planet / solar-system small bodies / streak queries; zero GitHub hits; forward citations of the four NEO baselines (Lesedi, Hoffmann, StreakMind, NEOExchange) show no LLM or agent follow-ons. This is **absence of evidence from a capped search, not proof.**

Each capability exists separately:

| Capability | Where it exists | What is missing there |
|---|---|---|
| LLM agent + live telescope control | StarWhisper (2412.06412), JW-ASTClaw (solar, 2607.13549), AI4S Telescope (solar), "LLMs in the Loop" (AIAA 2026), hobby MCP servers (LUNA, NINA MCP, seestar-mcp, nina.autopilot) | Static, solar or satellite targets only; humans approve plans |
| Moving-object / streak detection | ZTF stack (ZStreak, DeepStreaks, Tails, 2025 CNN), ATLAS classifier, StreakMind | No agents, no autonomous follow-up |
| Autonomous NEOCP follow-up | SAAO Lesedi (>200 NEAs since Feb 2023), Hoffmann KStars/Ekos pipeline, NEOExchange (LCO), NINA NEOCP Helper plugin | No LLM; follows community discoveries, no own detection |
| MPC-format output | StreakMind Workbench, Hoffmann | No agents; submission human-gated |
| LLM vetting of asteroid candidates | AstroAlertBench (2605.05573) | Benchmark only; best model 60.6% on a 5-class ZTF task |

**Closest threats (read these in full before claiming novelty):**
1. **StarWhisper Telescope** (Commun. Eng. 4:184, 2025). LLM central agent, N.I.N.A./ASCOM control, real-bogus model (99.12% validation accuracy), 10 amateur telescopes. But asteroids/comets are excluded by manual inspection, a human reviews the observation list, and tool-call success is ~70.5%.
2. **"LLMs in the Loop: AI Agents for Precision Telescope Command"** (AIAA SciTech 2026). MCP agent with satellite-pass prediction, observation submission, astrometric reporting. **Only the abstract was readable; unclear whether it ran on-sky or reports to the MPC.** Highest-priority paper to obtain.
3. **Non-LLM autonomous NEO follow-up** (Lesedi, Hoffmann, NEOExchange). Autonomous NEOCP follow-up per se is *not* novel.
4. **Velkei et al. 2026, "Real-time discovery of NEOs via accelerated image analysis with AI methods"** (Acta Astronautica 241:547). Konkoly NEO survey, ESA-supported. **Found only as a search snippet; could not be opened.** Could be a close competitor on real-time AI discovery (not necessarily agentic). Resolve this first.

**Defensible claim (inference, not verified):** the *integrated* loop (detect -> vet -> follow-up -> report for moving objects) with *measured* agent reliability and latency. Do **not** claim individually: LLM telescope control, autonomous NEOCP follow-up, MPC-format output. New competitors appear within weeks (a relevant repo was pushed on 2026-10-03/04).

## 3. State of the art: ML detection of moving objects (Stream B)

**Fast movers / streaks (deployed):**

| System | Result (as reported) | Notes |
|---|---|---|
| ZStreak RF (Ye 2019, PASP) | TPR 0.98 / FPR 0.15 at cutoff 0.05; completeness ~72% for V=15-20, >12 deg/day; 45 new NEAs in 232 nights | Pre-deep-learning, operational |
| DeepStreaks (Duev 2019, MNRAS 486:4158) | TPR 96-98% at FPR <1%; 33k of 7M raw streaks passed (0.5%) vs 1.7M for RF; human time hours -> <10 min/day | Training data not public; code/models on GitHub |
| Wang 2022 (MNRAS 516:5785) | Trained on *simulated* streaks only: 97.4% completeness on past ZTF streaks; 6 new NEOs | Synthetic-only training works |
| Irureta-Goyena 2025 (PASP 137:054503) | Completeness 0.843, precision 0.820 (mean of 3 models); real/synthetic/mixed training statistically equivalent; found 80% of 317 scanner streaks + 697 extra | Small test set (115 images); >80% of streaks are satellites |
| ATLAS two-stage classifier (Rabeendran & Denneau 2021) | Real tracklets 99.6% correct, bogus 90.8%; NEO candidates needing astronomer screening cut ~90% | Deployed |
| Tails (Duev 2021, AJ 161:218) | FPR = FNR = 1.7% on test set; ~5 h/night on 32 vCPUs; first AI-assisted comet discovery | Abstract's 0.01% FPR is the empirical production rate |
| PTF streak system (Waszczak 2017) | 10 NEAs; streak recognised typically within ~1 h | Closest closed-loop precedent (human scanner triggers follow-up) |

**Small-telescope / amateur-class:** StreakMind (La Sagra, A&A 708:A211): P 94% / R 97% on a 206-image test split. NEARBY ensemble (INT, 11k images): recall 0.88. SORT-RTDETR (Antarctic AST3-2): accuracy 97.7%, recall 88.4%. Nanshan non-sidereal: 94.7% accuracy at 0.66 s/frame. **Cross-instrument generalisation is weak:** on VST, a synthetic-trained CNN gave 65% completeness / 44% precision on real trails (a second-stage classifier lifted precision to 0.990 while keeping 97% of true positives); NEO-Bench leave-one-source-out F1 dropped in 14 of 20 pairs. Implication: per-site retraining/calibration is needed for a live agent.

**Slow movers / shift-and-stack (offline):** KBMOD + CNN recovered 22/26 known objects (84.6%); YOSO recovered 45/73 DEEP TNOs; a CFHT CNN reached 91% recall / 90% precision. None is near-real-time.

**Comparable metrics?** Only TPR/FPR at a declared threshold and completeness against external truth (MPC-known, injections, human scanners) are roughly comparable. Per-image vs per-streak vs per-pixel (IoU) scores, balanced synthetic accuracy, and different truth-set qualities are not. **Latency is rarely reported** (Tails ~5 h/night; 0.66 s/frame; 162 FPS; DeepStreaks and ATLAS report human-time reduction instead).

**Discrepancies noted by the agent:** DeepStreaks text says "false negative" where "false positive" is meant; Tails' abstract and body error rates differ as above.

## 4. Classical linking and survey pipelines (Stream C)

Baselines to run and compare (as reported):

| Baseline | Reported performance | Caveat |
|---|---|---|
| THOR (Moeyens 2021) | 97.4% of findable known objects (a>1.7 au, 5+ obs), purity 97.7-100% | NEO region (a<1.7 au) only 18.8% serendipitous; offline; ~7 h on 30 cores |
| HelioLinC3D (Rubin SSP) | Needs >=3 tracklets on >=3 nights within 14-15 d (docs vs OSS-REQ-0159); DP1 settings: >=3 detections/tracklet, >=5" motion | **No refereed HelioLinC3D paper exists** as of the Rubin DP1 paper (only abstracts/repo). Poor close-NEO behaviour (Tonry). Routine discovery takes days |
| MOPS-style (PS1/ATLAS/CSS) | NEO linking efficiency 93.6% (>=3 nights in 12 d, Vereš); derived-object efficiency 99.26% (idealised); false-orbit rate <0.1% | No public MOPS release verified; PS1 abandoned automatic derived-object submission (too many false orbits) |
| PUMA/PUMALINK | Two-night linking from short-interval pairs | ATLAS-oriented; heavy compute on LSST nights |
| Fink-FAT | Purity 72.5% (97.0% with orbit errors), efficiency 45.4% (24.5%) | Near-zero NEO efficiency; nightly batch |
| Synthetic tracking | ~20.5 mag limit for an 11-inch (S/N 7.5); GPU ~440 s per cube | No agreed benchmark; non-linear multi-year tracking not viable for inner-system objects |

**Latency, detection to MPC (published):** Catalina ~10 min reporting latency after last image; ATLAS requirement <1 h shutter-to-results; Pan-STARRS NEOCP submission ~10 h (human czar); ZTF streaks posted 20-40 min after acquisition; Konkoly candidates known ~12 min after last exposure, MPC report ~8-10 min later; Meerkat alert ~56 s after an NEOCP update. **Rubin: design/requirements only (alerts within 1 min, SSObjects public within 24 h of linkage); no measured routine detection-to-MPC latency published.** The MPC publishes no NEOCP posting latency.

## 5. LLM / agent systems in astronomy (Stream A)

26 LLM/agent records plus 9 non-LLM follow-up baselines and 13 GitHub items. Relevant takeaways:
- **Autonomy is capped in practice.** StarWhisper: planning time cut from 1-1.5 h to <1 min, but tool-call success is ~70.5% (plan loading ~30%) and a human approves plans. JW-ASTClaw reports 100% cloud detection with zero false positives over 10 dates (solar).
- **Guardrails help:** Xiao & Wang (arXiv 2606.26585, simulation only) raised the pass rate from ~79-84.5% to ~94.4% with pre-execution validation. (The earlier deep-research run quoted 69.2% -> 100% executability for the same paper; the figures differ, so check the paper before citing either.)
- **LLM vetting of asteroids is weak:** AstroAlertBench best 60.6% five-class accuracy.
- **Hobby-space autonomy is arriving:** nina.autopilot (rule-based safety supervisor, LLM only as fault diagnostician, spend circuit breaker), seestar-mcp "autonomous-night" skill, LUNA. All target static objects.
- Tool-use reliability was the main determinant of agent success in "LLMs in the Loop" (GPT-4o, Claude Opus 4.5 and Kimi K2 ran tool sequences reliably; others failed on argument generation).

## 6. Datasets, benchmarks and tools (Stream D)

**Best real-time replay source:** ZTF public alert archive (6,060 nightly files, 2018-06 to 2026-10-03; 0.66-9 GB per good night; alerts carry `ssdistnr`, `ssnamenr`, `ssmagnr`, `rb`/`drb`). Free; weak labels only (known-SSO flag from MPC).

| Need | Source (verified by Stream D unless noted) | Caveat |
|---|---|---|
| Real images for injection | ZTF DR24 science/difference images (IRSA); Catalina PDS4 (234 GB); PS1 DR2 (MAST) | No moving-object labels; ZTF has no explicit licence, acknowledge Masci 2018 |
| Known-object truth | IRSA MOST, MPCORB, JPL SBDB/Horizons, IMCCE SkyBoT/Miriade, CATCH, ATLAS SSCAT v3 (>200M obs) | MPC bulk data: do not redistribute without asking; ship scripts instead |
| Labelled streaks | NEO-Bench (8,376 images, 5 sources, public), StreaksYoloDataset (2,388, CC BY 4.0), Hubble Asteroid Hunter (1,701 trails) | **No public labelled ZTF streak set.** NEO-Bench mixes meteors/satellites/HST, has LLM-generated UAEMMN boxes and some all-positive test splits; completeness vs H cannot be measured with it |
| Baseline alert streams | Fink SSO services, Fink-FAT, tracklet (satellite) endpoint, livestream (registration, 4-7 day retention) | Fink docs/API moved to `doc.ztf.fink-broker.org` / `api.ztf.fink-portal.org`; old URLs fail |
| Rubin | DP1 (431 SSOs), DP0.3 (simulated catalogs only, no images), live alert stream (public via brokers since 2026-02) | DP1/DP0.3 need data rights |
| Injection / simulation | Sorcha (catalog-level, LSST docs only), DESTNOSIM (DECam; DEEP III method), KBMOD `FakeDataSet`, `lsst.source.injection` ("Trail" source), GalSim/photutils (trailed PSF needs a custom kernel) | Using Sorcha for ZTF is the agent's inference, not documented |
| Scoring linking | difi v2 | needs ground-truth labels |

**Recommended benchmark design (Stream D, condensed):**
1. ZTF alert archive + Fink SSO services for stream replay and baselines.
2. ZTF DR24 images + MOST/MPCORB/SBDB for known-NEA truth, plus DEEP-style image injection (inject after calibration with per-frame PSF; trailed PSF = PSF convolved with a line of length rate x exposure; log-uniform rate; fit logistic completeness over magnitude and rate).
3. A third cross-instrument set (DEEP/DECam, Rubin DP1 if you have data rights, or NEO-Bench for domain shift only).
4. Baselines: Fink-FAT, DeepStreaks (model only), HelioLinC3D, THOR.
5. Ground-truth clock: poll MPC `neocp.txt`/`get-obs-neocp`; **log JPL Scout from day one** (no history; ephemerides limited to 30 days).

## 7. Path to a live telescope and MPC reporting (Stream E)

Items marked **[U]** were not verified.

**Reality check on scale (verified numbers):** a 16-inch reaches ~19.4 mag in 60 s (Hoffmann); NEOExchange targets V 19-22 and sends V>=20.5 to 1 m telescopes. A small telescope will mainly do **follow-up and known-object recovery**, not volume discovery. How many NEOCP objects are bright enough for a given aperture was not extracted **[U]**.

**Minimum viable setup:**
1. Accurate site coordinates (0.1") and UTC time (MPC: "extremely important").
2. Device layer: ASCOM Alpaca (Windows) or INDI/INDIGO (Linux).
3. Sequencer: N.I.N.A. + Advanced API, KStars/Ekos (D-Bus), or Astra. **N.I.N.A. has no moving-object tracking instruction;** the ASCOM `RightAscensionRate`/`DeclinationRate` properties exist in the standard, but the plugin workaround is **[U]**. Ekos' scheduler uses fixed coordinates (Hoffmann refreshes ephemerides before each capture).
4. Agent interface: MCP/REST wrappers exist (N.I.N.A. MCP, mcp-server-ascom, Ekos MCP read-only); none documents hard limits, so add your own policy layer in front.
5. Plate solving: ASTAP (Gaia DB) or local astrometry.net; NEOExchange reached 0.08-0.21" with astrometry.net + SCAMP + Gaia-DR2. Per-image solve latency in seconds was not found **[U]**.
6. Detection/measurement: Astrometrica, Tycho Tracker, PP, ASTAP Track & Stack. The MPC warns against submitting marginal detections.
7. Vetting: digest2 -> combined Find_Orb fit -> known-object check (the MPChecker step is **[U]**).
8. Reporting: ADES PSV/XML with uncertainties; `submit_psv`/`submit_xml` with `_test` endpoints first; separate NEOCP and non-NEOCP submissions. **Whether an LLM-only pipeline is acceptable in ADES headers (named human observer/measurer) was not checked [U].**
9. Observatory code: code `XXX` first; the MPC asks for 10 numbered NEAs fainter than mag 16, each on two nights, in ADES, then a request form (weekly, manual). An older newsletter gives laxer rules, so re-check the live page. Hoffmann got G01 from 61 measurements of 8 minor planets. Whether `XXX` observations can support NEOCP follow-up is **[U]**.
10. NEOCP loop: targets from NEOCP/`get-obs-neocp`, Scout (500-record cap, 30-day window), NEOfixer, ESA priority list; refresh the ephemeris before each exposure; 2-4 measurements per object per night. **NEOCP data are for personal use; do not redistribute logs.** There is no verified public NEOCP ephemeris endpoint, and the MPC discourages scripted access.
11. Guardrails: ASCOM SafetyMonitor/ObservingConditions; Astra's design (1 s safety poll, 15 min safe window before reopening, watchdog never reopens, roof-collision flag, external heartbeat). No formal published safety standard found **[U]**.
12. Human gate: auto-submission to the MPC is irreversible, and the MPC warns false NEOCP tracklets can cause objects to be lost. Verified practice keeps manual checks for marginal detections.

**Access options (ranked for an agent system):** (1) own/hosted telescope with Alpaca/INDI: fully autonomous operation allowed, but the MPC step still needs a named human contact; (2) LCO Observation Portal API (token, `RAPID_RESPONSE`, `MPC_MINOR_PLANET` targets; needs an allocation; terms on non-human agents not found **[U]**); (3) iTelescope (no public API found; ACP scripts); (4-6) Skynet, Telescope Live, Slooh, GRAS, Unistellar: no API confirmed.

## 8. Gaps this project can fill (candidate contributions, inference)

1. **Closed-loop detect -> vet -> follow-up -> report for moving objects with agents.** Only PTF (human-triggered) comes close in the ML literature; StarWhisper does it for stationary transients.
2. **End-to-end latency benchmark** (exposure end -> candidate -> follow-up tasked -> MPC-ready report). Almost no paper reports this.
3. **Public labelled real-sky benchmark with explicit denominators** (completeness vs H and rate of motion, with injection + known-object truth). None exists beyond the streak-only NEO-Bench.
4. **Guardrail-gated tasking of a real telescope for moving targets** (deterministic validators between the LLM and hardware; reliability measured, e.g. tool-call success, validator rejection rate).
5. **Cross-site generalisation / per-site adaptation** of small-telescope streak detectors.
6. **Agent-vs-no-agent ablation** against DeepStreaks-style and rule-based follow-up pipelines (Hoffmann, Lesedi) on the same replay data.

Risk to state up front: LLM agents may be judged overkill for detection. Frame them as orchestration/vetting/planning around classical detectors, and quantify what the agent layer adds.

## 9. Limitations and open items (read before relying on this)

- **Shared 200-call WebSearch cap exhausted by all streams.** Planned-but-unrun queries include: GTC troubleshooter agent, T-Guardian, Rubin ToO agents, Gemini/GPT zero-shot asteroid vetting, LLM + MPC, DECam NEO survey (Allen/Trilling), PS1 difference images, and several ML-stream topics (Pan-STARRS/Catalina/Rubin ML, Tomo-e Gozen, Chinese-language work).
- **Not opened (partial/blocked):** Velkei et al. 2026 (Acta Astronaut. 241:547) and Astro-YOLO-TE (snippet-only metrics); "LLMs in the Loop" (abstract only); the Lesedi paper (abstract only); ATLAS Virtual Research Assistant (OpenAlex only); several MNRAS/PASP/A&A items verified from abstracts only.
- **Fetch-tool summaries were wrong at least twice** (seestar-mcp and a GOSIM repo were claimed to support moving objects; corrected by grepping raw READMEs). Other summary-derived numbers are only moderately confident.
- **Preprint risk:** many 2026 sources (IDs 2605-2609) are not peer-reviewed.
- **Earlier deep-research run vs this one:** that run refuted a "MOPS >99.5% on simulated PS4 population" claim. This review's MOPS figures come from Stream C's own sources (Vereš, Jones); check them against the originals.
- **Single-reviewer AI screening**, no inter-rater check, no risk-of-bias assessment.
- Several statements are the agents' own *inference* (e.g. Sorcha for ZTF, the N.I.N.A. plugin workaround, the contribution list); I marked them where I could.

## 10. Recommended next steps

1. Obtain and read in full: StarWhisper (v3), "LLMs in the Loop", Velkei et al. 2026, Lesedi (Ngwane 2025), Hoffmann 2022, NEOExchange 2021, AstroAlertBench.
2. Re-run a *targeted* novelty search on ADS and Google Scholar (the engines this review lacked) for "LLM" + {asteroid, NEO, NEOCP, minor planet, moving object, streak}, and for Velkei et al.'s group.
3. Decide scope given telescope aperture: follow-up/recovery first, discovery later.
4. Pull a 2-4 week ZTF alert slice, build the replay harness, and measure the existing prototype and the Fink-FAT / DeepStreaks baselines on it (Phase 1 of the plan).
5. Check the MPC observatory-code requirements on the live page, and whether an agent-only pipeline is acceptable in ADES headers.
6. Confirm access and terms with LCO or a hosted-telescope provider if there is no own telescope.

---

## Addendum 2026-10-18: competitor papers resolved (partially)

Source: a follow-up agent that tried to read the four previously unopened papers. **None of the four journal papers could be read in full** (ScienceDirect and AIAA returned 403; no open copies). Substantive facts come from the authors' own talk slides, an MSc thesis and a companion paper. Treat as moderately confident.

| Item | What it is | LLM/agent? | Moving objects / NEO? | Live telescope? | MPC reporting | Threat |
|---|---|---|---|---|---|---|
| Velkei et al. 2026 (Acta Astronaut. 241:547), "NEODetect" | Spatiotemporal U-Net on 64x64 tiles of 3 consecutive frames; 31.7M synthetic slow + 323k synthetic fast NEOs, 2,874 real images; <4 s per 25 MPix image on an 8-core CPU server; ESA-supported cloud/on-prem service | No (word absent from slides and companion papers) | Yes (fast and slow NEOs) | Survey telescope (Konkoly K88); human observer decides and follows up | Slide shows a "Report -> MPC" box with a question mark; in the survey baseline coordinates are reported to the MPC by humans (~8-10 min after discovery in two impactor cases) | **Medium** |
| "LLMs in the Loop" (AIAA SciTech 2026) | Single-agent MCP command translator over a "Telescope Automation Pipeline"; tools: metadata, satellite-pass prediction, observation submission, astrometric reporting; GPT-4o, Claude Opus 4.5, Kimi K2 ran tool sequences reliably | Yes | Appears satellite-only; detection/vetting listed as future work | Not stated in abstract | "Astrometric reporting" undefined | **Medium (borderline High)**; upgrade if the full text shows ADES/MPC submission or NEO targets on a live telescope |
| Lesedi follow-up (Acta Astronaut. 238:668) | Scripts poll JPL Scout/MPC every 15 min and auto-schedule SAAO 1 m (latency from discoverer's last observation: 61% within a day, fastest 57 min); ~230 NEAs, ~60% of executed observations gave usable data | No | Yes | Yes (robotic) | **Reduction, astrometry and MPC submission are manual** (title says "fully-automated") | **Low** for LLM novelty; must-cite for autonomous follow-up |
| Astro-YOLO-TE (Adv. Space Res. 78:6429) | YOLO + temporal transformer on simulated injections; metrics unverified (a snippet quoted 95.56% / 2.83%) | No | Yes | No | No | **Low** |

**New prior art found:**
- **bryanjonas/ASTRO-NEO** (GitHub, 2025-11 to 2026-09, no licence, 0 stars): **corrected after reading the code (2026-10-18).** No LLM at runtime on any branch (63 commits carry AI-coding-assistant co-author trailers, and `LLM_SYSTEM_DESCRIPTION.md` is a context file for coding assistants, not an agent prompt). **MPC submission is not implemented** (a mock on `main`, manual PSV export on `direct_hardware`), and the project **dropped NEOCP follow-up**; the live branch targets known numbered asteroids to qualify for an MPC observatory code. The documented six-factor scorer is dead code; the telescope stays sidereal (no non-sidereal rates; exposures are shortened to limit trailing); weather gating is a forecast API that fails open; no tracklet linking; no evaluation or tests of science logic; first real-hardware run 2026-09-20 with erratic pointing and unverified astrometry. Threat to novelty: **Low**. Useful as related work and as a failure-mode checklist (Horizons frame mismatch, fail-open safety gates, a park command wrongly blocked in bad weather). It is not prior art for autonomous follow-up plus MPC submission, so my earlier statement that it was is withdrawn.
- **Furfaro group (Arizona), NEO Surveyor TFO-IDSS:** Bayesian networks + orbit propagation + "LLM-driven interfaces" to rank dangerous objects and schedule ground follow-up (colloquium abstract only, 2025-09; same lab as "LLMs in the Loop"). Watch closely.
- Adjacent, non-LLM: Verdoes Kleijn et al. (arXiv 2604.02999), ATLAS Virtual Research Assistant (gradient-boosted triage), ESA Meerkat/Aegis automation chain (arXiv 2609.01722).

**Effect on the novelty claim.** Still no verified system that combines LLM/multi-agent reasoning with moving-object vetting, follow-up and reporting. But follow-up + ADES/MPC automation without LLMs exists (Lesedi, Hoffmann; ASTRO-NEO only partially), and the closest LLM + telescope work (LLMs in the Loop, TFO-IDSS) is from a lab that may extend it. **Defensible contribution:** the measured value and reliability of an LLM agent layer for moving-object *triage and reporting* versus a deterministic baseline. Do not claim automated follow-up or MPC output as novel.

### Independent falsification search (second agent, 2026-10-18)

About 230 queries across arXiv, OpenAlex, Crossref, Google Scholar (reachable, low recall for exact phrases), a web-search tool, HuggingFace, GitHub repo search, and scans of ADASS 2024/ADASSx 2025 programmes, AMOS 2025/2026, EPSC abstracts and MPC newsletters (zero LLM/AI/agent mentions). Blocked: Semantic Scholar (429), ADS (401/empty shell), CORE, DuckDuckGo (bot challenge, not bypassed). Not enumerable: SPIE AT+I 2026, IAC/PDC 2025, DPS 2025, ML4PS.

**Verdict: no system found that does LLM/multi-agent orchestration + moving-object detection + autonomous follow-up + MPC reporting, and no single record with even three of the four.** Best two-capability records:
- Furfaro (Arizona) TFO-IDSS: LLM interfaces + NEO follow-up tasking; no detection, no MPC statement, no paper (one colloquium abstract).
- "LLMs in the Loop" (same lab): MCP agent with an astrometric-reporting tool; appears satellite-only.
- SAAO Lesedi: automated follow-up; astrometry reaches MPECs (but submission is manual per the thesis/PSJ text, see above); no LLM, no detection.
- AsteroidNET v0.2 (HuggingFace Space, non-LLM, archival data): ingest -> SkyBoT removal -> tracklet linking -> RF/CNN vetting -> Gauss orbit -> MPC 80-column records.

Additional records: Fluxor (GitHub, 2026-08, LangGraph 5-agent triage -> catalog -> RAG -> hypothesis -> follow-up & report skeleton, for transients with a human in the loop); Rubin automated MPC submission (~20,000 candidates / ~246k observations on 2026-02-05) and the MPC's NEOCP Automatic Processing (non-LLM); RADAR (LLM turns requests into VLA scheduling blocks); Stoppa et al. (LLM real/bogus vetting, 93% from 15 examples); AstroAlertBench (includes an asteroid class); StarWhisper (transients only); catalog-only "NEO agent" repos (NeoWs data, no imagery).

**Risks to the claim as worded:**
1. The Arizona group holds LLM telescope agents, LLM NEO follow-up tasking and AMOS LLM work; a merged paper within months is plausible. Watch AMOS 2026, SPIE AT+I 2026, PDC 2027, AIAA 2027 for Furfaro, Noriega-Atala, Scorsoglio.
2. Every building block is published (LLM telescope control, LLM vetting, alert-to-LLM-to-request, non-LLM follow-up to MPC, detect to MPC-format). A reviewer will say each piece exists.
3. Safe wording: "an integrated LLM/multi-agent closed loop for moving-object triage, vetting and reporting, with measured reliability". Avoid "first LLM for asteroids" and "first agentic telescope".

**Gate G0 input is now complete** (both searches done). Conclusion: novelty survives with a narrowed, integration-plus-measurement claim; re-check monthly and again two weeks before submission.

