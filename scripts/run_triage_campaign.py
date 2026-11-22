#!/usr/bin/env python3
"""
Run the E3 test comparison across several days of free-tier quota, unattended.

The cases are processed in blocks. For each block, every condition (zero-shot, few-shot) is run on
the SAME cases before moving on, so at any moment the finished part is a matched comparison on a
random subset. When the daily quota runs out the driver sleeps until just after midnight Pacific
time (when the quota resets) and carries on. Everything is resumable; stop it any time with Ctrl+C
and start it again with the same arguments.

Usage:
    python scripts/run_triage_campaign.py --sample data/triage/test_sample.parquet --prompt vetting_v2
"""
import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

PACIFIC = ZoneInfo("America/Los_Angeles")
EXIT_QUOTA = 3
EXIT_INCOMPLETE = 4
MAX_INCOMPLETE_RETRIES = 3


def seconds_until_reset(now: datetime | None = None, margin_min: int = 10) -> float:
    """Seconds until `margin_min` minutes after the next midnight Pacific time."""
    now = now or datetime.now(PACIFIC)
    nxt = (now + timedelta(days=1)).replace(hour=0, minute=margin_min, second=0, microsecond=0)
    return max((nxt - now).total_seconds(), 60.0)


def main():
    ap = argparse.ArgumentParser(description="Unattended multi-day E3 test campaign")
    ap.add_argument("--sample", required=True)
    ap.add_argument("--prompt", default="vetting_v2")
    ap.add_argument("--conditions", nargs="+", default=["zero_shot", "few_shot"])
    ap.add_argument("--block", type=int, default=60)
    ap.add_argument("--total", type=int, default=None, help="stop after this many cases (default: whole sample)")
    ap.add_argument("--state", default="runs/triage_campaign.json")
    ap.add_argument("--extra", nargs="*", default=[], help="extra arguments for run_triage_llm.py")
    args = ap.parse_args()

    n = len(pd.read_parquet(args.sample, columns=["key"]))
    total = min(args.total or n, n)
    state_path = Path(args.state)
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    runner = str(Path(__file__).with_name("run_triage_llm.py"))

    def run(cond: str, lo: int, hi: int) -> int:
        cmd = [sys.executable, runner, "--sample", args.sample, "--prompt", args.prompt, "--condition", cond,
               "--start", str(lo), "--stop", str(hi), *args.extra]
        cmd += ["--resume", state[cond]] if cond in state else ["--label", f"test-{cond.replace('_', '-')}"]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        out = proc.stdout + proc.stderr
        if cond not in state:
            m = re.search(r"run dir (\S+?);", out)
            if m:
                state[cond] = m.group(1)
                state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
        tail = [ln for ln in out.splitlines() if ln.startswith(("slice finished", "DAILY"))]
        print(f"[{datetime.now(PACIFIC):%m-%d %H:%M}] {cond} {lo}:{hi} exit={proc.returncode} {' | '.join(tail)}", flush=True)
        return proc.returncode

    lo = 0
    while lo < total:
        hi = min(lo + args.block, total)
        for cond in args.conditions:
            incomplete = 0
            while True:
                code = run(cond, lo, hi)
                if code == EXIT_INCOMPLETE:          # review M6: retry unanswered cases, a bounded number of times
                    incomplete += 1
                    if incomplete <= MAX_INCOMPLETE_RETRIES:
                        print(f"  slice incomplete; retry {incomplete}/{MAX_INCOMPLETE_RETRIES} in 5 minutes", flush=True)
                        time.sleep(300)
                        continue
                    print(f"  WARNING: slice {lo}:{hi} of {cond} still incomplete after {MAX_INCOMPLETE_RETRIES} "
                          "retries; moving on. The matched comparison will leave those cases out.", flush=True)
                    break
                if code == EXIT_QUOTA:
                    wait = seconds_until_reset()
                    print(f"  daily quota exhausted; sleeping {wait / 3600:.1f} h until the reset", flush=True)
                    time.sleep(wait)
                    continue
                if code != 0:
                    print(f"  runner failed (exit {code}); retrying in 10 minutes", flush=True)
                    time.sleep(600)
                    continue
                break
        lo = hi
    print("campaign complete", state, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
