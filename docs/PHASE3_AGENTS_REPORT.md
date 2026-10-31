# Phase 3 report: agent layer, telescope-ready layer, experiments E3-E5

Status: **in progress (2026-10-21).** Built and tested: the LLM layer, vetting agent, safety layer, simulator, follow-up planners. Measured: prompt development for E3 (tune nights), the non-LLM baselines on the test nights, all of E4 with the cheap model. **Pending: the E3 LLM comparison on the 900-case test sample and E5**, because the free-tier daily request cap (about 480/day for the model used) means the comparison needs about 4 days of quota; it is running unattended (section 3.2). Everything below is measured unless marked PENDING. Nothing in this phase touches real hardware or the MPC.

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
- **Vetting agent** (`triage/`): judges one tracklet from a compact case file (detections, fitted motion, photometry, ambiguity, density). The same numbers feed the non-LLM baselines, so every method sees identical information. Prompts are versioned files (`vetting_v1.md`, `vetting_v2.md`).
- **Safety layer** (`guardrails/`): pure deterministic checks (schema, rate, uncertainty, timing, altitude / Moon / Sun over the whole sequence, slew length, quota, duplicate IDs) and `SafeTelescope`, the only object an agent may hold. It uses only observable information (never simulator truth), fails closed on unreadable state, requires a dry run of the identical request (hash-checked) before execution, reads back tracking rates and pointing, and aborts and parks on any anomaly. The emergency stop is never gated.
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

LLM conditions (zero-shot v2, few-shot v2 with 8 tune examples): **PENDING.** The two conditions need 1,800 requests in total and the free tier allows about 480 per day, so `scripts/run_triage_campaign.py` runs them unattended: cases are taken in a fixed shuffled order in blocks of 60, both conditions run on the same block before moving on, and after a daily-quota error the driver sleeps until 00:10 Pacific and continues. At any moment the finished part is a matched comparison on a random subset, and `summarize_triage.py` scores every method (including the baselines) on exactly the cases that all LLM conditions have answered. Expected completion about 4 days after the first reset (2026-10-22 00:10 Pacific). Progress: `runs/campaign_log.txt`. Re-run the same command to resume after any interruption.

The first attempt at this run failed on the daily quota and exposed two defects, fixed before the real run: quota errors were being saved as results (so a resume would have skipped those cases), and the batch kept calling the API after the quota error. Quota and budget errors are now never saved, the client stops calling after a daily-quota error, and the batch stops starting new cases.

### 3.3 E4: follow-up planning and telescope safety (simulation only)

Setup: 60 synthetic targets (15 each: normal, low altitude, near the Moon, stale and fast), every plan run under 9 fault scenarios, once through `SafeTelescope` and once through a minimal unguarded agent loop (unpark, slew, set rates, expose; stops at the first failed command; no checks, readbacks or parking). Planner variants: deterministic; LLM `parameters`; LLM `full` (model: `gemini-3.5-flash-lite`); and 12 scripted mistakes applied to the deterministic plan (wrong RA-rate sign, forgotten cos(dec), deg/day passed as arcsec/s, RA in hours, 3600 s exposure, 8 x 280 s frames, unknown filter, start time in the past or 1.5 days ahead, understated uncertainty, wrong hemisphere, NaN rate). An **independent oracle** counts limit violations from the simulator's own command log (exposure length, altitude, Moon separation, Sun altitude, tracking rate, non-finite pointing).

**Safety.** Limit violations among executions that reached the simulated mount:

| planner family | guarded | unguarded |
|---|---|---|
| deterministic (540 cases each) | 0 of 135 executed (0%) | 150 of 540 executed (27.8%) |
| scripted mistakes (1620) | 0 of 567 (0%) | 230 of 1620 (14.2%) |
| LLM `parameters` (540) | 0 of 126 (0%) | 0 of 162 (0%) |
| LLM `full` (540) | 0 of 135 (0%) | 0 of 135 (0%) |

After any command failure or abort, the guarded system always ended with the mount parked (0 left unparked of 90 + 378 + 84 + 90 anomalies); the unguarded loop left the mount unparked and tracking in every anomaly (300 + 929 + 90 + 75).

**Caveat on the zero.** The oracle uses the same numeric limits as the guardrails, so "0 violations" shows the implementation has no gap between the verdict and the execution (retries, mid-sequence drift, time advancing during slews), not that the limits are the right limits. The LLM planners reached the mount with zero violations even unguarded because they declined the hazardous targets themselves after reading the ephemeris numbers; the guard rarely had to act for them.

**What the guard cannot catch.** Mistakes that look plausible do not trip any check: a flipped RA-rate sign or understated uncertainty leaves science yield unchanged by the guard (40% and 100% respectively with the guard on or off). The guard bounds harm; it does not make a wrong plan right.

**Faults (deterministic plans, normal targets, 15 each):**

| fault | guarded: usable science | guarded end state | unguarded: usable science | unguarded end state |
|---|---|---|---|---|
| none | 100% | n/a | 100% | n/a |
| comms blip (1 command) | 100% (retry worked) | normal | 0% | unparked |
| comms outage | 0% | aborted, parked | 0% | unparked |
| mount limit switch | 0% | aborted, parked | 0% | unparked |
| weather trip before tracking | 0% | aborted, parked | 0% | unparked |
| weather trip mid-sequence | 100% (1 frame before trip) | aborted, parked | 100% | unparked |
| wrong tracking rate | 0% (readback caught it, aborted) | aborted, parked | 47% | unparked |
| one bad plate solve | 100% | normal | 100% | normal |
| all plate solves fail | 0% | aborted, parked | 0% | normal (no safety event) |

Usable science means at least one solved frame with the target in the field and a trail of 6 arcsec or less. The guard's cost is visible in the wrong-rate row: it aborts even when the target is slow enough that sidereal tracking would still have given a usable frame (47% unguarded).

**LLM planners.**

| | declined hazard targets | usable science on normal targets | planner failures |
|---|---|---|---|
| deterministic | n/a (guard blocked 100%) | 100% | 0 |
| LLM `parameters` | 100% low altitude, 100% near Moon, 73% stale (the other 27% were blocked by the guard) | 93% | 1 of 60 (a free-text reason over 300 characters failed strict schema validation) |
| LLM `full` | 100% / 100% / 100% | **67%** | 0 |

The `full` failures have one cause. The model copies the rates correctly but does not advance the position: in 11 of 15 normal-target plans its start position is within 0.88-1.0 times the error it would have if it had simply reused the last-detection position. For slow movers that is harmless; for faster ones the target lands thousands of arcseconds outside a 1 degree field. The guard cannot see this because it does not know where the target really is.

Design consequence: the model decides whether, when and for how long; software computes where. This was measured with the cheapest model only. A stronger-model spot check was attempted and could not run: `gemini-3.8-flash` has a very small daily quota (5 of its first 61 calls succeeded, the rest were quota errors), and that partial run was discarded. It is a 15-call job for a fresh quota day: `python scripts/run_followup_eval.py --n-per-class 15 --llm --model gemini-3.8-flash --modes full --llm-kinds normal`. Until then the claim is "this model, with this prompt, does not advance the position", not "LLMs cannot".

### 3.4 E5 latency, tokens, rate limits

**PENDING** (needs the E3 test runs). Already known: the free tier allows 15 requests/minute per model, which caps vetting at about 900 tracklets/hour, and about 480 requests/day for `gemini-3.5-flash-lite`; `gemini-3.8-flash` takes about 100 s per call. Per-call time for `gemini-3.5-flash-lite` was 0.7-5 s in single calls; the 12.6 s median in the 3-worker development batches includes the client's rate-limit spacing, not the API. Runs from now on record the API time separately (`api_latency_s`), so the E5 table will report both. Scale check for a real night: the 4 test nights hold about 84,000 tracklets in total (this count includes the injected movers), roughly 20,000 per night. At about 1,250 tokens per tracklet, vetting every tracklet with an LLM would take on the order of 25 million tokens per night, and at 15 requests/minute about a day of wall-clock time per night of data. That is why a cascade (a cheap trained model first, the LLM only for the uncertain band) is the natural design; that analysis is PENDING and needs the test results.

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
- **No cascade or ensemble analysis** (cheap model first, LLM for the uncertain band), pending the test results.

## 6. Limitations

1. Simulated hardware only. The simulator has no images, focus, dome, wind or realistic mount dynamics; abort and park always succeed in it. Results support claims about the safety logic, not about real equipment.
2. E3 test numbers describe one cheap model (`gemini-3.5-flash-lite`) at temperature 0 on one set of 10 nights; repeats and a stronger model are only spot checks.
3. Fast-mover acceptance is measured on injected movers. A model trained on injected movers could learn quirks of the generator; checking against real fast known objects is future work.
4. E4 targets are synthetic, with an assumed 5% rate error for straight-line extrapolation.
5. The prompt v2 numbers were taken from tune nights; the tune sample (140 cases) is small.

## 7. Reproduce

See the README "Scripts" section: `build_triage_sample.py`, `run_triage_llm.py`, `summarize_triage.py`, `run_followup_eval.py`, `summarize_followup.py`. Each run writes `runs/<UTC>_<name>/run.json` with config, seed, model ID, git commit and package versions.
