#!/usr/bin/env python3
"""
Stage 2 of the triage experiment (E3): have an LLM vet every tracklet in a sample.

Resumable: results are appended to results.jsonl as they arrive, and `--resume <run dir>` continues
a run, skipping finished cases. Cases are taken in a fixed shuffled order, so any prefix of a run is
a random subset of the sample and `--start/--stop` slice it reproducibly. Quota and budget errors
are NOT saved as results (a later run retries them); a daily-quota error stops the run and exits
with code 3. The free tier allows 15 requests/minute per model (so calls are spaced `--min-interval`
seconds) and a daily request cap, which is why long runs go through scripts/run_triage_campaign.py.

Usage:
    python scripts/run_triage_llm.py --sample data/triage/tune_sample.parquet --label dev-zero-shot
    python scripts/run_triage_llm.py --sample data/triage/test_sample.parquet --condition few_shot --few-shot-k 8
    python scripts/run_triage_llm.py --sample ... --resume runs/<existing run dir> --start 0 --stop 120
"""
import argparse
import hashlib
import json
import sys
import threading
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from asteroid_tracker_agent import config
from asteroid_tracker_agent.llm import AuditLog, Budget, InstrumentedLLM
from asteroid_tracker_agent.llm.gemini import GeminiClient
from asteroid_tracker_agent.triage import vetting
from asteroid_tracker_agent.utils.runs import new_run

EXIT_QUOTA = 3
EXIT_INCOMPLETE = 4      # cases still without a finished answer (network or timeout failures)


def read_saved(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main():
    ap = argparse.ArgumentParser(description="Run the LLM vetting agent over a triage sample")
    ap.add_argument("--sample", required=True)
    ap.add_argument("--condition", choices=["zero_shot", "few_shot"], default="zero_shot")
    ap.add_argument("--few-shot-k", type=int, default=8)
    ap.add_argument("--few-shot-from", default="data/triage/tune_sample.parquet",
                    help="labelled examples come from TUNE material only")
    ap.add_argument("--model", default=config.CHEAP_MODEL_ID)
    ap.add_argument("--prompt", default="vetting_v1")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--min-interval", type=float, default=4.2)
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="only N random cases (smoke test)")
    ap.add_argument("--start", type=int, default=0, help="first case (index into the fixed shuffled order)")
    ap.add_argument("--stop", type=int, default=None, help="one past the last case")
    ap.add_argument("--label", default="triage-llm")
    ap.add_argument("--resume", default=None, help="existing run directory to continue")
    args = ap.parse_args()

    sample = pd.read_parquet(args.sample)
    if args.limit:
        sample = sample.sample(n=min(args.limit, len(sample)), random_state=0)
    all_cases = vetting.shuffled_cases([(r.key, json.loads(r.case)) for r in sample.itertuples()], seed=0)
    cases = all_cases[args.start:args.stop]

    few = []
    if args.condition == "few_shot":
        pool = pd.read_parquet(args.few_shot_from)
        assert (pool["split"] == "tune").all(), "few-shot examples must come from tune nights"
        labelled = [(json.loads(r.case), "accept" if r.y == 1 else "reject") for r in pool.itertuples()]
        few = vetting.few_shot_examples(labelled, args.few_shot_k, seed=0)

    if args.resume:
        run_dir = Path(args.resume)
    else:
        probe = vetting.VettingAgent(GeminiClient(args.model), args.prompt, few)
        run_dir = new_run(args.label, {
            "sample": args.sample, "n_cases_in_sample": len(all_cases), "condition": args.condition,
            "few_shot_k": len(few), "model": args.model, "prompt": args.prompt,
            "prompt_sha": hashlib.sha256(probe.template.encode()).hexdigest()[:16],
            "min_interval_s": args.min_interval, "workers": args.workers},
            seed=0, model_id=args.model, runs_dir="runs")
    results_path = run_dir / "results.jsonl"
    done = vetting.finished_keys(read_saved(results_path))
    todo = [c for c in cases if c[0] not in done]
    print(f"run dir {run_dir}; cases {args.start}:{args.stop or len(all_cases)} = {len(cases)}, "
          f"{len(cases) - len(todo)} already done", flush=True)

    client = GeminiClient(args.model, timeout_s=90.0, max_attempts=6, min_interval_s=args.min_interval)
    audit = AuditLog(run_dir / "audit.jsonl", keep_in_memory=False)
    llm = InstrumentedLLM(client, audit, Budget(max_calls=args.max_calls), role="vetting")
    agent = vetting.VettingAgent(llm, args.prompt, few)
    lock, stop = threading.Lock(), threading.Event()
    counter = {"saved": 0, "ok": 0, "bad": 0, "not_saved": 0}

    def save(res):
        with lock:
            if res.error_kind in vetting.NOT_RESULTS:
                counter["not_saved"] += 1
                if res.error_kind == "quota_daily":
                    stop.set()
                return
            with open(results_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(res)) + "\n")
            counter["saved"] += 1
            counter["ok" if res.ok else "bad"] += 1
            if counter["saved"] % 25 == 0:
                print(f"  {counter['saved']}/{len(todo)} saved this session "
                      f"(valid {counter['ok']}, failed {counter['bad']})", flush=True)

    agent.run_batch(todo, workers=args.workers, on_result=save, done=None, stop=stop)
    saved = read_saved(results_path)
    in_slice = {k for k, _ in cases}
    mine = [r for r in saved if r["key"] in in_slice]
    ok = sum(r["ok"] for r in mine)
    print(f"slice finished: {len(mine)}/{len(cases)} cases have results, {ok} valid "
          f"({100 * ok / max(len(mine), 1):.1f}%); this session saved {counter['saved']}")
    print(f"results: {results_path}")
    if stop.is_set():
        print("DAILY QUOTA EXHAUSTED: stopping; resume after the quota resets (midnight Pacific time)", flush=True)
        return EXIT_QUOTA
    missing = vetting.unfinished_keys(saved, in_slice)
    if missing:          # review M6: never report a slice as done while cases in it are unanswered
        print(f"SLICE INCOMPLETE: {len(missing)} cases have no finished answer (network or timeout failures); "
              "run again to retry them", flush=True)
        return EXIT_INCOMPLETE
    return 0


if __name__ == "__main__":
    sys.exit(main())
