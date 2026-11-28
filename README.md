# Asteroid Tracker Agent

Software that finds asteroids automatically with an amateur telescope: it points the telescope, takes pictures,
finds what moves between them, checks which moving objects are known asteroids, and writes the measurements in the
Minor Planet Center's (MPC) report format and as plain tables. It is also a research project on where AI language
models help in such a pipeline and where plain, tested code must stay in charge.

The target instrument is a Celestron C8 (8-inch Schmidt-Cassegrain) on a Celestron Advanced VX mount, controlled
from Windows through ASCOM Alpaca ([docs/MY_TELESCOPE.md](docs/MY_TELESCOPE.md)).

> **Status: research software, not yet run on a real telescope.** Everything below was tested in simulation, on
> public archive pictures from the ZTF sky survey, and against the ASCOM software simulators.
> **Nothing is ever submitted to the MPC:** report files are marked TEST ONLY and a person must review and send them.

## What works

| Part | Tested result | Details |
|---|---|---|
| Finding asteroids in pictures: star detection, plate solving against Gaia DR3, moving-object detection, positions at mid-exposure | On 39 real ZTF pictures of known asteroids, positions 0.09" from NASA JPL's on average (worst 0.5") | [docs/IMAGING_REPORT.md](docs/IMAGING_REPORT.md) |
| Blind plate solving with ASTAP when the mount's pointing is far off | Found simulated C8-sized pictures of a real star field 10' and 45' off, to 0.1", in 1-2 s | [docs/IMAGING_REPORT.md](docs/IMAGING_REPORT.md) |
| Naming known asteroids before anything is called new (JPL Small-Body Identification) | 10 of 10 named correctly on real ZTF data; no false names in a control test | [docs/CLOSED_LOOP.md](docs/CLOSED_LOOP.md) |
| Reports: CSV for any software, and the MPC's ADES format | ADES files pass the official IAU validator for submissions | [docs/CLOSED_LOOP.md](docs/CLOSED_LOOP.md) |
| Telescope control through ASCOM Alpaca | Tested against the ASCOM Alpaca Simulators | [docs/TELESCOPE_CONNECTION.md](docs/TELESCOPE_CONNECTION.md) |
| Safety layer: darkness, Moon, weather, altitude, the mount's meridian and pier limits, pointing and tracking checked from the pictures, optional operator approval | Zero limit violations across all simulated scenarios and injected faults | [docs/TELESCOPE_CONNECTION.md](docs/TELESCOPE_CONNECTION.md) |
| Watchdog: a separate process parks the mount if the program crashes, hangs or lets the mount reach a limit | Parked the simulated mount within seconds of a killed or hung program | [docs/TELESCOPE_CONNECTION.md](docs/TELESCOPE_CONNECTION.md) |
| A whole automatic night: fields, two visits each, weather waits, detection, naming, reports, park at dawn | 10 of 10 planted asteroids found and named in simulation | [docs/CLOSED_LOOP.md](docs/CLOSED_LOOP.md) |

## Research findings

- **E3: can a language model judge whether a detected track is a real asteroid?** Not well enough: at 5% false
  accepts Gemini kept 82% of real tracks, a conventional trained model 99%. A negative result, reported as such
  ([docs/PHASE3_AGENTS_REPORT.md](docs/PHASE3_AGENTS_REPORT.md)).
- **E4: can an AI planner direct a telescope safely?** Only behind a deterministic safety layer: with it, zero limit
  violations; without it, 14% of executions broke a limit. Let the model decide whether, when and how long; let
  software compute where to point.
- An independent review of the project and what was fixed after it: [docs/REVIEW_2026-11-16.md](docs/REVIEW_2026-11-16.md).
  The roadmap: [docs/PROJECT_PHASES.md](docs/PROJECT_PHASES.md); the literature: [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md).

## Safety notice

This software moves a telescope mount. It has not been used on real hardware. If you try it on your own equipment:
start with a daylight test with the lens covers on, set the mount's own firmware limits (they remain the last line of
protection if the computer, its power or the network fails), stay with the telescope, and use supervised mode, in
which every move needs your yes. Provided under the MIT licence, without warranty of any kind.

## Quickstart (no Docker needed)

Requires Python 3.11 or 3.12.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -e ".[dev]"
pytest                    # offline tests, no network, no API keys
pytest --run-live         # also hit the real IRSA / JPL services (a few seconds)
ruff check src tests scripts
```

Only the LLM agents need a key. Copy `.env.example` to `.env` and set `GOOGLE_API_KEY` for those (`.env` is gitignored and is loaded automatically by `asteroid_tracker_agent.config`; variables already set in the environment win). **No IRSA login is needed**: public ZTF data is read anonymously and no password is stored.

## Scripts

```bash
# Which ZTF exposures actually covered an asteroid? (IRSA Moving Object Search Tool)
python scripts/query_ztf.py --target Ceres --lookback 60 --max 5 --verbose

# Download a small server-side cutout (157 arcsec) instead of a ~38 MB frame
python scripts/query_ztf.py --target Ceres --lookback 60 --max 5 --cutout 157 --download 0

# Generic recent public survey images
python scripts/query_ztf.py --recent --lookback 30 --seeing 2.5 --max 10

# View / save downloaded FITS (plain .fits and compressed .fits.fz)
python scripts/view_fits.py --list
python scripts/view_fits.py --all

# LLM archive agent (needs GOOGLE_API_KEY)
python scripts/run_archive_agent.py --prompt "Find images of Ceres from the last 90 days"

# Snapshot JPL Scout + the MPC NEO Confirmation Page (neither keeps public history).
# Run on a schedule to build the history the latency experiments need.
python scripts/log_scout_snapshot.py

# Replay data (see docs/PHASE1_SPIKE_REPORT.md)
python scripts/build_alert_table.py --list                       # newest ZTF alert nights and sizes
python scripts/build_alert_table.py --night 20260929 20260930    # download + parse (2-11 GB per night)
python scripts/build_manifest.py                                 # data/manifest.json with hashes
python scripts/spot_check_truth.py --night 20261017 --n 50       # verify known-object labels vs JPL
python scripts/build_injection.py --per-cell 10                  # synthetic movers into the alert stream
python scripts/calibrate_injection.py                            # injection efficiency vs real asteroids

# Blind baseline (see docs/PHASE2_BASELINE_REPORT.md)
python scripts/run_baseline.py --split tune                      # candidates + tracklets, scored on truth
python scripts/run_baseline.py --split test --preset wide        # frozen parameters; use test sparingly
python scripts/tune_baseline.py                                  # one-at-a-time sweep, tune nights only
python scripts/run_injection_eval.py --per-cell 100 --preset wide   # recall vs speed/brightness (E2)
python scripts/run_multinight.py --split tune                    # two-night linking, scored
python scripts/tune_multinight.py                                # sweep its tolerances (tune blocks)
python scripts/run_replay.py --night 20260929 --update-minutes 1 # stream a night, measure latency

# Tracklet vetting, LLM versus trained baselines (E3; needs GOOGLE_API_KEY in .env)
python scripts/build_triage_sample.py --split tune --n-per-class 40 --n-per-rate 20   # prompt development sample
python scripts/run_triage_llm.py --sample data/triage/tune_sample.parquet --prompt vetting_v2 --label dev
python scripts/build_triage_sample.py --split test --n-per-class 300 --n-per-rate 100 # held-out, use after freezing the prompt
# The free tier caps requests per day, so the 900-case test comparison runs unattended over several days:
python scripts/run_triage_campaign.py --sample data/triage/test_sample.parquet --prompt vetting_v2   # resumable; log in runs/
python scripts/summarize_triage.py --sample data/triage/test_sample.parquet \
    --results runs/<zero-shot dir>/results.jsonl runs/<few-shot dir>/results.jsonl --names zero-shot few-shot

# From pictures to asteroid positions (see docs/IMAGING_REPORT.md)
python scripts/demo_imaging.py                                   # synthetic: docs/figures/imaging_demo.png, CSV + ADES test file
python scripts/eval_imaging.py --fields 20                       # synthetic: recovery, accuracy and false movers
python scripts/eval_imaging_ztf.py --target 2700 --night 2461285 # real ZTF pictures of a known asteroid vs JPL (downloads ~5 MB)
python scripts/eval_imaging_ztf.py --collect                     # table of all real-picture runs
python scripts/eval_known_ztf.py                                 # name the movers found in them with JPL sb_ident

# The whole loop in simulation: point, take pictures, plate-solve, find the asteroids, write reports
python scripts/demo_full_loop.py                                 # offline, a few seconds (see docs/CLOSED_LOOP.md)
python scripts/demo_night.py                                     # a whole automatic night, offline (about a minute)
python scripts/demo_night.py --supervised                        # ... asking you before every observation

# See the simulated telescope and the safety gate (no API key needed)
python scripts/demo_telescope.py                                 # text log + docs/figures/telescope_demo.png
python scripts/make_telescope_animation.py                       # docs/figures/telescope_animation.html (open in a browser)

# Follow-up planning and telescope safety in simulation (E4; --llm adds the model planners)
python scripts/run_followup_eval.py --n-per-class 15 [--llm]
python scripts/summarize_followup.py runs/<dir>
```

## Telescope simulator (ASCOM Alpaca)

The hardware path is developed against the free **ASCOM Alpaca Simulators** ("OmniSim", MIT licence): a simulated
mount, camera, dome, focuser, filter wheel, rotator, safety monitor and weather station behind the same Alpaca
network interface a real observatory uses. Download `ascom.alpaca.simulators.windows-x64.zip` from
[the ASCOM Initiative's releases](https://github.com/ASCOMInitiative/ASCOM.Alpaca.Simulators/releases) (v0.5.0
is used here; SHA-256 `f808dc0d…7a0`), unzip it anywhere and run `ascom.alpaca.simulators.exe`. Then open
`http://localhost:32323` to watch the devices.

Keep it on this computer only: in `~/.ascom/Alpaca/ASCOM-Alpaca-Simulator/Server/v1/Instance-0.xml` set
`AllowRemoteAccess` and `AllowDiscovery` to `False` and `ServerPort` to `32323` (or start it once with
`--set-no-browser` to stop it opening a browser).

```bash
python scripts/demo_alpaca_sim.py          # watch the safety-gated telescope drive the simulator (about 30 s)
python scripts/demo_full_loop.py --backend omnisim   # the whole loop on the simulator (about 1.5 min)
python scripts/demo_watchdog.py            # kill, hang and mislead the observing program: the watchdog parks
pytest --run-sim                           # also run the tests against the simulator (about 2 min)
```

On a real night, start the watchdog first, in its own window, and give the observing program the same heartbeat
file (`SafeTelescope(..., heartbeat=Heartbeat(path, require_watchdog=True))`; it refuses to move the mount
without a watchdog):

```bash
python scripts/run_watchdog.py --url http://localhost:11111 --heartbeat runs/watchdog/heartbeat.json --safetymonitor 0
```

`AlpacaTelescope` (in `interfaces/alpaca_telescope.py`) must `connect()` before anything moves: it checks the
mount's coordinate frame (and converts J2000 to the mount's "JNow" when needed), compares the mount's site,
clock and sidereal time with the configured site, and reads what the mount can do. After every slew it checks
the mount's own altitude/azimuth against the target; park and abort count only when the mount confirms them.
What was tested and what is still open: [docs/TELESCOPE_CONNECTION.md](docs/TELESCOPE_CONNECTION.md).

## Things to know

- **Public ZTF images lag by about 60 days** (`ipac_pub_date = obsdate + 60 days`). "Recent" means "most recent public". Anything real-time must come from the ZTF alert stream, not IRSA images.
- **Moving targets need MOST.** Searching around an asteroid's position today finds empty sky in older images (Ceres moves about 29 degrees in 90 days). `query_target_data` uses IRSA MOST, which returns only exposures that covered the object. Names must be unambiguous; the code resolves them to designations through JPL SBDB ("Ceres" becomes "1").
- Rows are per CCD quadrant (about 58 per exposure), not per exposure.
- **Model IDs** live in `src/asteroid_tracker_agent/config.py` and can be overridden with `ASTEROID_AGENT_MODEL`. Google retires IDs often; verify with the API's model-list call before changing them. Verified 2026-10-21 with a real key: `gemini-3.8-flash` and `gemini-3.5-flash-lite` exist and `gemini-3.8-flash` drove the archive agent end to end; `gemini-2.0-flash` is gone.
- **Orbit fitting (Find_Orb / `adam-fo`) is deferred.** It does not install on native Windows, needs Linux/macOS or WSL2, and needs a separate `build-fo` compile; Find_Orb's licence forbids commercial use without permission. Install with `pip install -e ".[orbit]"` only when that step is brought back into scope.
- **Free-tier Gemini limits (measured 2026-10-21):** `gemini-3.5-flash-lite` allows 15 requests/minute and about 480-500 requests/day (resets at midnight Pacific time); `gemini-3.8-flash` allows only a handful per day and takes about 100 s per call. The client stops cleanly on a daily-quota error and quota failures are never recorded as results.
- NEOCP data are for personal use. Snapshots are written under `data/` (gitignored); do not redistribute them.

## Docker (optional)

The Docker image runs the same tests (`docker compose up --build`); it is not required for development. The orbit step is intentionally not in the image yet (see above).

## Project structure

```
src/asteroid_tracker_agent/
  config.py                 # model IDs, paths, IRSA constants
  data/                     # replay data layer, no LLM
    alerts.py               # ZTF alert archive: list, resumable download, parse to Parquet
    truth.py                # known-object labels checked against JPL Horizons
    window.py               # the 10-night window, splits, truth classes, manifest
    injection.py            # synthetic movers injected into the alert stream
  pipeline/                 # deterministic baseline, no LLM; stages see only blinded data
    blind.py                # hides label columns; assert_blind in every stage
    candidates.py           # which alerts could be movers
    tracklets.py            # within-night linking (narrow / wide presets)
    multinight.py           # two-night linking by straight-line extrapolation
    replay.py               # stream a night in time order, measure latency
    ades.py                 # ADES (MPC) PSV writer + local checker; passes the official IAU validator; submits nothing
  eval/                     # the only code that reads truth labels
    tracklet_metrics.py     # within-night scoring
    multinight_metrics.py   # two-night scoring
  interfaces/               # plain Python wrappers, no LLM
    ztf_interface.py        # ZTF/IRSA queries (MOST, IBE) and downloads
    snapshots.py            # Scout + NEOCP snapshots
    telescope.py            # hardware contract: requests, results, abstract TelescopeInterface
    sim_telescope.py        # simulated telescope with eight injectable fault kinds (all experiments use this)
    alpaca_telescope.py     # ASCOM Alpaca backend: tested on the ASCOM simulators, NOT on real hardware
    omnisim.py              # helpers for tests and demos on the ASCOM Alpaca Simulators
    solving_telescope.py    # wrapper: plate-solves every picture a backend saves
  guardrails/               # deterministic checks between any agent and a telescope
    validators.py           # pure checks: limits, altitude, Moon, Sun, rates, timing, quota
    safe_telescope.py       # the only way to move or expose: validate, dry run, execute once, fail closed
    approval.py             # supervised mode: an operator types yes before anything moves
    watchdog.py             # heartbeat + a separate process that parks the mount when the program cannot
  llm/                      # model layer: Gemini client, budgets, audit log, schema validation, scripted fake
  triage/                   # tracklet vetting: case files, features, baselines, metrics, prompts, agent
  followup/                 # follow-up planners (deterministic and LLM), scenarios, guarded/unguarded runner
  imaging/                  # pictures -> asteroid positions: detection, Gaia plate solution, movers, CSV/ADES (tested on ZTF)
                            #   scene.py draws simulated pictures; solver.py plate-solves one picture;
                            #   blind.py finds far-off pointings with ASTAP
  observing/loop.py         # the closed loop: request -> safety gate -> pictures -> movers -> reports
  observing/night.py        # a night: choose fields, visit twice, measure, link, report, park
  observing/known.py        # which objects are known asteroids (JPL sb_ident or simulation)
  agents/archive_agent.py   # Agno agent that uses the interfaces as tools
  utils/
    fits_viewer.py          # FITS visualisation (.fits and .fits.fz)
    runs.py                 # run records: config, seed, git commit, versions
    astro.py                # altitude, Sun and Moon for the guardrails (checked against astropy)
scripts/                    # command-line entry points
tests/                      # pytest suite (offline by default)
trials_agent/               # throwaway experiments, incl. replay_prototype.py
docs/                       # reports, plans, literature review; PROJECT_BRIEF.md is a one-file summary
runs/                       # experiment outputs (gitignored)
data/                       # downloads and snapshots (gitignored)
```

## Reproducibility convention

Every experiment starts with `asteroid_tracker_agent.utils.runs.new_run(...)`, which writes `runs/<UTC timestamp>_<name>/run.json` with the configuration, random seed, exact LLM model ID, git commit (and whether the tree was dirty), and Python/package versions.

## License

MIT, see [LICENSE](LICENSE). The core dependencies are permissive. The optional `orbit` extra (`adam-fo`, `adam-assist`, REBOUND) and Find_Orb itself are GPL, and Find_Orb additionally forbids commercial use without written permission; check those licences before distributing anything that bundles them.
