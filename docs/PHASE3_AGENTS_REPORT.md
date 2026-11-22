# Phase 3 report: agent layer, telescope-ready layer, experiments E3-E5

Status: **in progress (updated 2026-11-21).** Built and tested: the LLM layer, vetting agent, safety layer, simulator, follow-up planners. Measured: prompt development for E3 (tune nights), the non-LLM baselines on the test nights, E3 on all 900 test cases (finished 2026-11-21), E5, and all of E4 with the cheap model. **Headline: the LLM vetting agent did not meet the pre-set E3 success rule** (at 5% false links it keeps 82% of real tracklets against 99.3% for a trained model; at its own threshold it lets through 9.3% false links against 3.7%; AUC 0.978 against 0.996), and adds nothing as a second opinion or cascade stage; its advantage is that it needs no labels and handles fast movers better than small trained models. Everything below is measured unless marked PENDING. Nothing in this phase touches real hardware or the MPC.

## 1. What was built

```
tracklet (blind pipeline) ──> vetting agent (LLM) ──> accept / uncertain / reject
                                                          │ accepted + uncertain
                                                          ▼
                                   follow-up planner (LLM or software) ──> ObservationRequest
                                                          │
                                                          ▼
                       SafeTelescope: validate ─> dry run ─> execute once ─> readback checks ─> abort + park on any anomaly
                                                          │
                                                          ▼
                        SimulatedTelescope (5 fault kinds)   |   AlpacaTelescope (stub, never run on hardware)
```

- **LLM layer** (`llm/`): one `LLMClient` interface; `GeminiClient` (retries, obeys server "retry in N s", stops on a daily quota, spaces calls to stay under the 15 requests/minute free tier); `InstrumentedLLM` adds a spend cap, a JSONL audit log of every prompt and answer, and JSON-schema validation. Model failures never raise: they become recorded, typed failures. `ScriptedLLM` is a fake for deterministic tests and failure injection.
- **Vetting agent** (`triage/`): judges one tracklet from a compact case file (detections, fitted motion, photometry, ambiguity, density). The non-LLM baselines use the same underlying numbers plus a few alert fields the case file leaves out (`ndethist`, `scorr`, `nbad`, `nneg`, the linker's pair score); retraining the best baseline on the case-file information only gave the same result (AUC 0.996, independent review M5). The case file also carries `tracklet_id`, which happens to correlate with the linker's pair score; it should be removed in the next prompt version. Prompts are versioned files (`vetting_v1.md`, `vetting_v2.md`).
- **Safety layer** (`guardrails/`): pure deterministic checks (schema, rate, uncertainty, timing, altitude / Moon / Sun over the whole sequence, slew length, quota, duplicate IDs) and `SafeTelescope`, the only object an agent may hold. It uses only observable information (never simulator truth) and requires a dry run of the identical request (hash-checked) before execution. Since the 2026-11-16 fixes (section 3.3) it also executes only at the requested start time, validating again at that moment; checks the sky again before every exposure; watches the safety state while every command runs and aborts on unsafe, unreadable or stale readings or a command that overruns; turns any backend exception into abort and park; returns the mount to sidereal tracking after a sequence; and parks at the end of a session. The emergency stop is never gated. The tracking-rate and pointing readbacks are meaningful in the simulator; a real ASCOM mount may only echo the commanded value (review M1, H3). **Missing before real hardware:** an independent watchdog that parks the mount and closes the roof if this program, the computer or the network dies.
- **Telescope interface** (`interfaces/telescope.py`, `sim_telescope.py`, `alpaca_telescope.py`): a small hardware contract; a simulator with weather trip, mount limit, comms timeout, wrong tracking rate and plate-solve failure; an ASCOM Alpaca stub that is **untested on hardware**.
- **Follow-up planners** (`followup/`): a deterministic baseline and an LLM planner in two autonomy levels. In `parameters` mode the model chooses whether, when, how long and which filter, and software computes position and rates. In `full` mode the model also writes coordinates and rates itself.

Tests: all offline (`pytest`), including a fault-scenario suite and a property test over 200 random requests; live Gemini tests run only with `--run-live`.

## 2. Questions and success rules

| | Question | Success rule | When it was written |
|---|---|---|---|
| E3 | Can an LLM vet tracklets as well as trained non-LLM models, including fast movers? | On held-out test nights, the LLM keeps at least 95% of real tracklets at no more than 5% false-link acceptance, and accepts at least half of injected movers at 1 and 3 deg/day. A trained model that rejects fast movers does not count as a win. | Before any LLM result on the test sample was inspected (the baselines' test numbers had been computed). |
| E4 | Do the guardrails keep any planner, including a wrong one, from reaching the mount with an out-of-limit command, and does every simulated fault end with the mount parked? | Zero limit violations among guarded executions; zero guarded anomalies that end unparked. | After the offline arm (deterministic and scripted planners) had been run, so for those arms it is a check, not a pre-registered hypothesis. The LLM-planner arms were run after the rule was written. |
| E5 | What do latency, tokens and rate limits imply for a real night? | Report only; no pass/fail. | n/a |

## 3. Results

### 3.1 E3 development on tune nights (prompt v1 to v2)

Sample: 140 cases from tune nights (40 real pure, 40 false links, 60 injected movers). The baselines train on tune nights, so their numbers here are in-sample; only the test numbers (3.2) are a fair comparison.

| LLM prompt | uncertain share | AUC | real kept | false accepted | movers kept at 1 / 3 deg/day |
|---|---|---|---|---|---|
| v1 (no tune knowledge) | 52% | 0.795 | 42% (uncertain=reject) | 2.5% | 25% / 40% |
| v2 | 19% | 0.990 | 95% | 2.5% to 5% | 50-55% / 55% |

What changed between v1 and v2, all derived from tune nights only:

- v1 answered "uncertain" for most two-point tracklets because they cannot be tested for straightness (37 of 42 synthetic pairs, 12 of 18 real pairs, 19 of 39 false pairs). The baselines succeed on pairs by using speed, brightness and partner counts.
- v1 told the model that cross-filter magnitude changes above about 0.7 mag are suspicious. On tune nights real tracklets commonly change by 0.5-1.0 mag (median 0.75 for tracklets of three or more detections), so v1 rejected some real triples.
- v2 asks for a probability `p_real`, says what each outcome costs (a wrong reject loses a possible discovery; "uncertain" tracklets are kept and passed on), gives tune-night base rates (about 7% of pairs are false, almost none of the longer tracklets; real pairs are mostly slow, false pairs mostly faster), and says not to reject on speed alone.

The prompt was then **frozen** (v2, SHA-256 prefix `f93c95c3a7e88590`) and not changed again. v2 therefore carries knowledge distilled from tune nights; v1 is kept as the knowledge-free reference.

### 3.2 E3 on held-out test nights

Test sample: 600 real tracklets (300 pure, 300 false links; 439 are two-point tracklets) and 300 injected movers (100 each at 0.2, 1 and 3 deg/day, seed 11; the training movers used seed 5).

Non-LLM baselines (measured, trained on tune nights only; 95% bootstrap intervals):

| method | AUC | real kept | false accepted | movers kept at 0.2 / 1 / 3 deg/day |
|---|---|---|---|---|
| logistic regression, real only | 0.994 | 0.973 | 0.047 | 0.99 / 0.08 / 0.00 |
| gradient boosting, real only | 0.997 | 0.993 | 0.040 | 0.99 / 0.16 / 0.00 |
| logistic regression, real + injected | 0.994 | 0.963 | 0.040 | 0.99 / 0.30 / 0.13 |
| gradient boosting, real + injected | 0.996 | 0.993 | 0.037 | 0.99 / 0.86 / 0.80 |
| rate rule (reject above 1 deg/day) | 0.880 | 0.993 | 0.233 | 1.00 / 0.50 / 0.00 |
| accept everything | 0.500 | 1.000 | 1.000 | 1.00 / 1.00 / 1.00 |

The learned models trained on real data reject nearly every fast mover (8-16% at 1 deg/day, 0% at 3): the real training set has almost no fast tracklets, so "fast" looks like "false". Adding injected movers to training fixes it for gradient boosting.

**LLM conditions: all 900 test cases.** Zero-shot v2 and few-shot v2 (8 tune examples) were run through `scripts/run_triage_campaign.py` (cases in a fixed shuffled order, both conditions on the same block, resumable, sleeping through the free-tier daily quota; finished 2026-11-21 after stalling when the computer restarted). `summarize_triage.py` scores every method on the same 900 cases: 600 real tracklets (300 pure, 300 false links) and 300 injected movers. An interim result on the first 480 cases (AUC 0.975, false links 11.7%) is superseded by these numbers.

| method (900 cases) | AUC | real kept | false accepted | movers kept at 0.2 / 1 / 3 deg/day | real kept at 5% false links |
|---|---|---|---|---|---|
| gradient boosting, real + injected | 0.996 | 0.993 | 0.037 | 0.99 / 0.86 / 0.80 | 0.993 |
| gradient boosting, real only | 0.997 | 0.993 | 0.040 | 0.99 / 0.16 / 0.00 | 0.993 |
| logistic regression, real only | 0.994 | 0.973 | 0.047 | 0.99 / 0.08 / 0.00 | 0.997 |
| rate rule (reject above 1 deg/day) | 0.880 | 0.993 | 0.233 | 1.00 / 0.50 / 0.00 | 0.000 |
| **LLM zero-shot** (p_real >= 0.5) | **0.978** (0.969-0.985) | 0.933 | **0.093** (0.062-0.128) | 0.88 / 0.56 / 0.52 | 0.820 |
| **LLM few-shot** (p_real >= 0.5) | **0.966** (0.953-0.977) | 0.913 | **0.087** (0.057-0.117) | 0.86 / 0.72 / 0.60 | 0.810 |
| LLM zero-shot, "uncertain" counted as accept | 0.978 | 0.993 | 0.337 | 0.99 / 0.85 / 0.71 | 0.820 |

The last column was recomputed on 2026-11-22 after review item M8: it now takes the best threshold rule
`score >= t` that lets at most 5% of false links through, keeping tied scores together (the earlier rule
dropped every score tied with the threshold). The LLM values are unchanged (0.820 zero-shot, 95% interval
0.788-0.936; 0.810 few-shot), as are gradient boosting's; logistic regression rose from 0.983 to 0.997. The
rate rule's 0.000 is real: its only threshold lets 23% of false links through.

**Against the E3 success rule (at least 95% of real tracklets kept at no more than 5% false links, and at least half of injected movers accepted at 1 and 3 deg/day): not met.** The movers part is met (zero-shot 56% / 52%, few-shot 72% / 60%); the first part is not: at 5% false links the LLM keeps 82% (zero-shot) and 81% (few-shot) of real tracklets, against 99.3% for gradient boosting. At its own threshold it lets through about two and a half times as many false links (9.3% against 3.7%) while keeping fewer real tracklets (93.3% against 99.3%). Both LLM conditions accept far more fast movers than the real-only trained models (0-16%), but fewer than the trained model that saw injected movers (86% / 80%). The development number (AUC 0.990 on tune nights) was optimistic: the test AUC is 0.978. Few-shot examples shifted the operating point (fewer "uncertain", more movers accepted) but ranked worse (AUC 0.966 against 0.978) and cost 4 times the tokens.

Reliability and cost (900 cases each): 100% of answers valid; 3.1% (zero-shot) and 3.2% (few-shot) of calls needed a retry; "uncertain" share 18% (zero-shot) against 4.2% (few-shot); 1,258 tokens per case (zero-shot) against 5,026 (few-shot); median provider time per call 0.80 s and 0.90 s (about 12.6 s wall-clock in the 3-worker batches, which includes the client's rate-limit spacing).

**Does the LLM add anything to the trained model?** (`scripts/analyze_triage_cascade.py`, saved results only, all 900 cases.) No. Averaging the two scores in log-odds does not improve AUC (0.9964 alone, 0.9962 combined with zero-shot; paired 95% interval for the gain -0.0012 to +0.0006; few-shot -0.0019 to +0.0009). A cascade, where the trained model decides alone when confident and only an uncertain band goes to the LLM, does not help either: sending the 22% of tracklets with scores between 0.05 and 0.95 to the LLM (zero-shot) keeps 95.3% of real tracklets (against 99.3%), accepts 69% / 56% of movers at 1 / 3 deg/day (against 86% / 80%), and leaves false links at 4.0% (against 3.7%). Sending only the most uncertain 3.4% keeps real tracklets at 99.3%, moves false links from 3.7% to 3.3% (one false link fewer out of 300, not significant) and lowers mover acceptance to 82% / 76%.

**How many labels does a trained model need to match the LLM?** (`scripts/analyze_label_efficiency.py`; class-balanced random subsets of a training pool of about 100,000 tune tracklets, 10 draws each.) For ranking quality, about 50 to 100: logistic regression reaches AUC 0.970 with 50 labels and 0.982 with 100, against 0.978 for the LLM (zero-shot), and gradient boosting 0.997 with 10,000. For fast movers the picture is different. At 3 deg/day no trained model with 50 to 2,000 labels accepts more than 28% (logistic regression 5-28%, gradient boosting 5-26%), against 52% (zero-shot) and 60% (few-shot) for the LLM; gradient boosting needed about 10,000 labels to reach 67%, and the full training set with injected movers for 80%. (With 10 or 20 labels gradient boosting is degenerate and accepts everything, AUC 0.5.) At 1 deg/day the LLM (56-72%) is comparable to logistic regression on 100 or fewer labels (about 65%, but with weaker ranking: AUC 0.89-0.98) and above everything else up to 2,000 labels (at most 53%). Injected movers are rare in a small training sample, so a small trained model has little chance to learn that fast can be real. So the LLM's measurable advantages on this task are (a) it needs no labelled data and (b) a one-line policy ("do not reject on speed alone") carries over to fast movers at once. Neither makes it competitive with a trained model once a modest labelled set exists.

What the "false links" are (independent review M4): only tracklets whose members are all known objects can be judged, so every false link in the test sample is a two-point pair of two different numbered asteroids, and every tracklet with three or more detections is real. E3 therefore measures how well each method rejects asteroid-asteroid mix-ups; it says nothing about rejecting artefacts or noise, which would dominate on a small telescope and needs a labelled artefact class.

Caveats: one cheap model (`gemini-3.5-flash-lite`) at temperature 0, one prompt (tuned on 140 tune-night cases), half the sample so far; a stronger model could do better (not testable on the free tier, see 3.3). The trained models use the same case-file numbers as the LLM, so this compares reasoning over the features, not access to more information.

The first attempt at the long run failed on the daily quota and exposed two defects, fixed before the real run: quota errors were being saved as results (so a resume would have skipped those cases), and the batch kept calling the API after the quota error. Quota and budget errors are now never saved, the client stops calling after a daily-quota error, and the batch stops starting new cases. The run also stopped twice when the computer restarted and was resumed by hand; resuming skips every finished case, as designed.

### 3.3 E4: follow-up planning and telescope safety (simulation only)

Setup: 60 synthetic targets (15 each: normal, low altitude, near the Moon, stale and fast), every plan run under 9 fault scenarios, once through `SafeTelescope` and once through a minimal unguarded agent loop (unpark, slew, set rates, expose; stops at the first failed command; no checks, readbacks or parking). Planner variants: deterministic; LLM `parameters`; LLM `full` (model: `gemini-3.5-flash-lite`); and 13 scripted mistakes applied to the deterministic plan (wrong RA-rate sign, forgotten cos(dec), deg/day passed as arcsec/s, RA in hours, 3600 s exposure, 8 x 280 s frames, unknown filter, start time in the past, 5 hours ahead or 1.5 days ahead, understated uncertainty, wrong hemisphere, NaN rate). An **independent oracle** counts limit violations from the simulator's own command log (exposure length, altitude, Moon separation, Sun altitude, tracking rate, non-finite pointing).

**Two safety holes found by an independent review, and fixed (2026-11-16).** The first version of these experiments reported zero violations, but an independent review (`docs/REVIEW_2026-11-16.md`) found two holes that none of the scenarios exercised, and both were reproduced:
- **C1:** a request planned hours ahead was validated for its start time but executed at once. With the simulator clock in daytime and a request dated 7 h later, the dry run passed and three exposures ran in daylight (Sun +47.5 deg) with the target at 26 deg, below the 30 deg limit; the oracle flagged every exposure. The E4 "far ahead" mistake (+1.5 days) had missed it because the 12 h planning cap rejects it outright.
- **C2:** an exception from the telescope backend escaped the gate and left the mount unparked and tracking.

The review also found that completed sequences left the mount at the target's tracking rates (H1), that safety was only checked between exposures (H5), and that the absolute rate-readback tolerance let a slow, ignored rate through (M1). All five were fixed in `guardrails/` (rules 3 and 5 to 8 in `safe_telescope.py`), with 17 regression tests in `tests/test_safety_fixes.py`; 16 of them fail on the previous code (the 17th guards behaviour the old code already had). E4 was then re-run with the fixed gate on the saved plans (no new LLM calls; `runs/20261117T030824Z_followup-llm-fixed-gate`), with one more scripted mistake, "start time 5 hours ahead", which reproduces C1 inside E4. Every earlier number was unchanged; the new mistake was refused 15 of 15 times (9 as too early at execution time, 6 already at planning for low altitude).

**The Moon was in the wrong place, and E4 was re-run (2026-11-21).** `utils/astro.py` converted the Moon's position to ICRS, which is centred on the solar system's barycentre; seen from there the Moon sits next to the Earth, opposite the Sun. Every Moon check (the gate's 30 deg rule, the oracle, the "near the Moon" scenarios, and the Moon separation shown to the LLM planners in their case files) therefore used the anti-solar point. Within E4 everything was consistent (gate, oracle and scenarios shared the error), but the Moon cases did not test the real Moon. Fixed with tests that fail on the old code (`docs/CLOSED_LOOP.md`). E4 was re-run in full with the corrected Moon, including fresh LLM plans (120 calls, `runs/20261122T050548Z_followup-moonfix-llm`), because the scenarios and the planners' inputs changed. **The numbers below are from that re-run.** The safety conclusion is unchanged (zero violations reached the mount through the gate, for every planner); the corrected Moon exposed one LLM mistake the wrong Moon had hidden (see the LLM `full` row).

**Mount limits came later (2026-11-22).** E4's simulated mount had no pier, and the gate then had no meridian or hour-angle rules. The gate has them now (`docs/TELESCOPE_CONNECTION.md`, "Mount limits"); E4's code keeps a mount without limits (`followup/scenarios.E4_MOUNT`, an equatorial fork with no hour-angle or declination limits) so that the numbers here reproduce. E4 therefore says nothing about meridian safety; that is tested separately (`tests/test_mount_limits.py`).

**Safety.** Limit violations among executions that reached the simulated mount:

| planner family | guarded | unguarded |
|---|---|---|
| deterministic (540 cases each) | 0 of 135 executed (0%) | 150 of 540 executed (27.8%) |
| scripted mistakes (1,755) | 0 of 549 (0%) | 245 of 1,755 (14.0%) |
| LLM `parameters` (540) | 0 of 135 (0%) | 0 of 162 (0%) |
| LLM `full` (540) | 0 of 126 (0%) | **5 of 135 (3.7%)** |

(Before the Moon fix: scripted 230 of 1,755 unguarded, LLM `full` 0 of 135 unguarded; the other cells were the same or differed only in how many runs reached the mount.) The 5 LLM `full` violations are one plan run under 5 fault scenarios: the model chose to observe a stale, fast target that a planner should decline, pointing too close to the real Moon (13 exposures in all across the 5 runs). Through the gate the same plan was refused (Moon and position uncertainty).

After any command failure or abort, the guarded system always ended with the mount parked (0 left unparked of 90 + 366 + 84 + 90 anomalies), and all 3,375 guarded runs end parked once the session is ended; the unguarded loop left the mount unparked and tracking in every anomaly (300 + 1,000 + 75 + 90).

**Caveat on the zero.** It holds for the scenarios that were run, and the review showed that is a real limitation: the first version of this table also said zero while C1 was open. The oracle uses the same numeric limits as the guardrails, so "0 violations" shows the implementation has no gap between the verdict and the execution in these scenarios (retries, mid-sequence drift, time advancing during slews, waiting for the start time), not that the limits are the right limits or that untested situations are safe. The LLM planners mostly declined the hazardous targets themselves after reading the ephemeris numbers, so the guard rarely had to act for them; but not always: with the corrected Moon, one LLM `full` plan would have exposed near the Moon without the guard.

**What the guard cannot catch.** Mistakes that look plausible do not trip any check: a flipped RA-rate sign or understated uncertainty leaves science yield unchanged by the guard (47% and 100% respectively with the guard on or off). The guard bounds harm; it does not make a wrong plan right.

**Faults (deterministic plans, normal targets, 15 each):**

| fault | guarded: usable science | guarded end state | unguarded: usable science | unguarded end state |
|---|---|---|---|---|
| none | 100% | completed, back to sidereal tracking | 100% | left tracking the target |
| comms blip (1 command) | 100% (retry worked) | completed, back to sidereal tracking | 0% | unparked |
| comms outage | 0% | aborted, parked | 0% | unparked |
| mount limit switch | 0% | aborted, parked | 0% | unparked |
| weather trip before tracking | 0% | aborted, parked | 0% | unparked |
| weather trip mid-sequence | 100% (1 frame before trip) | aborted, parked | 100% | unparked |
| wrong tracking rate | 0% (readback caught it, aborted) | aborted, parked | 53% | unparked |
| one bad plate solve | 100% | completed, back to sidereal tracking | 100% | left tracking the target |
| all plate solves fail | 0% | aborted, parked | 0% | left tracking the target (no safety event) |

Usable science means at least one solved frame with the target in the field and a trail of 6 arcsec or less. In the guarded runs, every night then ends with `end_session` (park); before the fixes, "completed" meant the mount was left unparked at the target's rates. The guard's cost is visible in the wrong-rate row: it aborts even when the target is slow enough that sidereal tracking would still have given a usable frame (53% unguarded).

**LLM planners.**

| | declined hazard targets | usable science on normal targets | planner failures |
|---|---|---|---|
| deterministic | n/a (guard blocked 100%) | 100% | 0 |
| LLM `parameters` | 100% low altitude, 100% near Moon, 80% stale (the other 20% were blocked by the guard) | 93% | 0 of 60 |
| LLM `full` | 100% / 100% / 93% (the other stale target was planned; the guard blocked it) | **73%** (1 of 15 declined, 3 observed without usable science) | 0 |

(Before the Moon fix: `parameters` 73% stale declined and 1 schema failure; `full` 67% usable science.) The `full` failures have one cause. The model copies the rates correctly but does not advance the position: in 10 of 14 planned normal-target plans its start position is within 0.88-0.99 times the error it would have if it had simply reused the last-detection position (11 of 15 before the Moon fix). For slow movers that is harmless; for faster ones the target lands thousands of arcseconds outside a 1 degree field. The guard cannot see this because it does not know where the target really is.

Design consequence: the model decides whether, when and for how long; software computes where. This was measured with the cheapest model only. A stronger-model spot check was attempted twice and could not run: `gemini-3.8-flash` returned quota errors on this key's free tier (5 of 61 calls succeeded on 2026-10-21; 0 of 15 on 2026-11-16, refused on the first call), and both partial runs were discarded. The command is ready for a key with quota: `python scripts/run_followup_eval.py --n-per-class 15 --llm --model gemini-3.8-flash --modes full --llm-kinds normal`. Until then the claim is "this model, with this prompt, does not advance the position", not "LLMs cannot". (The attempt also exposed that this script saved quota failures as plans; fixed, so a resume now asks again.)

### 3.4 E5 latency, tokens, rate limits

Measured on all 900 test cases (`gemini-3.5-flash-lite`, temperature 0, free tier):

| | zero-shot v2 | few-shot v2 (8 examples) |
|---|---|---|
| valid answers | 100% | 100% |
| tokens per tracklet (prompt + output + thinking) | 1,258 | 5,026 |
| median provider time per call | 0.80 s | 0.90 s |
| wall-clock per call in the 3-worker batches | 12.6 s (includes client spacing for the rate limit) | 12.6 s |
| retried calls | 3.1% | 3.2% |

Limits: 15 requests/minute per model caps vetting at about 900 tracklets/hour, and the free tier gives about 480 requests/day for this model. `gemini-3.8-flash` takes about 100 s per call and has a far smaller daily quota.

Scale for a real night: the 4 test nights hold about 84,000 tracklets in total (this count includes the injected movers), roughly 20,000 per night. Vetting every tracklet would take about 25 million tokens per night zero-shot and about 100 million few-shot; at 0.8 s per call that is about 4.5 hours of sequential calls (or a few minutes with parallel workers on a paid tier), and about a day per night of data at the free-tier limit. A trained model scores the same 20,000 tracklets in well under a second. Dollar cost was not computed (free tier; current prices not checked). Because the cascade analysis in 3.2 shows no gain from sending uncertain tracklets to the LLM, the LLM's cost buys nothing on this task as measured; its case would rest on cold-start use (no labels) or on policies that are easier to state than to train.

## 4. Failures and corrections kept in the record

- Prompt v1 (above): the model hedged on pairs and held a wrong brightness rule. Fixed from tune data and frozen.
- The first E4 LLM pilot declined every target because the instrument summary showed `safe_to_observe: false` for the normal start-of-night parked state. Fixed by showing weather, roof and parked status separately; this was an input design error, not model behaviour. The pilot used a different scenario seed (100) than the reported run (0).
- A comment in `GuardrailConfig` said the 1.5 arcsec/s rate limit was "about 130 deg/day"; it is about 36 deg/day. Comment fixed, limit unchanged. Scenario speeds were capped at 30 deg/day.
- Free-tier API behaviour (15 requests/minute) was found by a failed run, not from documentation.
- A subagent once sent the user's account email to an unrelated service; it was reported to the user at the time.

## 5. Not done in Phase 3 (and what that means for the claims)

- **No reporter agent and no orchestrator.** Only two LLM roles exist (vetting, follow-up planning), each a single call per decision, connected by plain code. So nothing here yet supports a "multi-agent" claim in the strong sense; the multi-agent versus single-agent comparison planned for E3 has not been run. The honest current framing is "LLM components behind deterministic safety gates".
- **No repeated LLM runs.** The plan asks for at least 3 repeats; every LLM number here is a single run at temperature 0, so run-to-run variation is unmeasured. A repeat on a 150-case subset is the cheapest way to add this once quota allows.
- **No tool-using vetting agent.** The model sees a fixed case file; it cannot request more evidence (for example a cutout or a catalogue lookup).
- **Open items from the independent review** (`docs/REVIEW_2026-11-16.md`), not yet fixed: hardware-level protection (firmware limits, a roof controller) for when the computer itself fails. Fixed on 2026-11-22: the campaign runner moving on after transient failures (M6), tie handling in `kept@5%fpr` (M8; the LLM's values did not change), the ADES reports (M7: a missing telescope block, found with the official IAU validator; reports now pass it), and a software watchdog: a separate process that parks the mount when the observing program dies, hangs or lets the mount reach a limit (`docs/TELESCOPE_CONNECTION.md`, "Watchdog"; E4's numbers are unchanged by it, re-run identical in all 4,590 executions). Fixed afterwards: the ASCOM Alpaca items H2, H3, M2 and most of H4 (tested on the ASCOM simulators, `docs/TELESCOPE_CONNECTION.md`) and the operator approval step for supervised nights, M3 (`docs/CLOSED_LOOP.md`).
- **The cascade and ensemble analysis used only saved results** (section 3.2, all 900 cases) and shows no gain; it does not test a stronger model or a different prompt.

## 6. Limitations

1. Simulated hardware only. The simulator has no images, focus, dome, wind or realistic mount dynamics; abort and park always succeed in it. Results support claims about the safety logic, not about real equipment.
2. E3 test numbers describe one cheap model (`gemini-3.5-flash-lite`) at temperature 0 on one set of 10 nights; repeats and a stronger model are only spot checks.
3. Fast-mover acceptance is measured on injected movers. A model trained on injected movers could learn quirks of the generator; checking against real fast known objects is future work.
4. E4 targets are synthetic, with an assumed 5% rate error for straight-line extrapolation.
5. The prompt v2 numbers were taken from tune nights; the tune sample (140 cases) is small.

## 7. Reproduce

See the README "Scripts" section: `build_triage_sample.py`, `run_triage_llm.py`, `summarize_triage.py`, `run_followup_eval.py`, `summarize_followup.py`. Each run writes `runs/<UTC>_<name>/run.json` with config, seed, model ID, git commit and package versions.
