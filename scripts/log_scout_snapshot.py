#!/usr/bin/env python3
"""
Save one timestamped snapshot of JPL Scout and the MPC NEO Confirmation Page.

Run it on a schedule (e.g. every 15 minutes) to build the NEOCP history that the latency
experiments need. Neither service keeps public history.

Usage:
    python scripts/log_scout_snapshot.py
    python scripts/log_scout_snapshot.py --out-dir data/snapshots

Every run appends one line to <out-dir>/snapshot_log.txt (UTC time, result, file names), so a
scheduled run with no visible console (pythonw.exe) still leaves a trace, including failures.

Scheduling on Windows (Task Scheduler, no admin rights needed), from PowerShell:
    $py  = "C:\\path\\to\\.venv\\Scripts\\pythonw.exe"
    $arg = '"C:\\path\\to\\scripts\\log_scout_snapshot.py" --out-dir "C:\\path\\to\\data\\snapshots"'
    $act = New-ScheduledTaskAction -Execute $py -Argument $arg -WorkingDirectory "C:\\path\\to"
    $trg = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
           -RepetitionInterval (New-TimeSpan -Minutes 15) -RepetitionDuration (New-TimeSpan -Days 3650)
    Register-ScheduledTask -TaskName "AsteroidTracker-NEOCP-Snapshot" -Action $act -Trigger $trg
Remove it with: Unregister-ScheduledTask -TaskName "AsteroidTracker-NEOCP-Snapshot" -Confirm:$false
"""
import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from asteroid_tracker_agent import config
from asteroid_tracker_agent.interfaces.snapshots import save_snapshots


def main():
    parser = argparse.ArgumentParser(description="Snapshot JPL Scout and the MPC NEOCP")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: data/snapshots)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else config.SNAPSHOT_DIR
    result = save_snapshots(out_dir=out_dir)
    for name, path in result.items():
        print(f"{name}: {path or 'FAILED'}")

    ok = all(result.values())
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = (f"{stamp} {'OK' if ok else 'FAIL'} "
            f"scout={Path(result['scout']).name if result['scout'] else 'FAILED'} "
            f"neocp={Path(result['neocp']).name if result['neocp'] else 'FAILED'}\n")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "snapshot_log.txt", "a", encoding="utf-8") as f:
        f.write(line)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
