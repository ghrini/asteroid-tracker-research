"""Operator approval for supervised nights (review item M3).

`SafeTelescope(..., approver=console_approver())` asks a person at the keyboard before every execution. Only
the word "yes" approves; anything else, an empty line, or no interactive terminal (a scheduled or background
run) refuses, so an unattended process cannot approve itself.
"""
from __future__ import annotations

import sys
from collections.abc import Callable


def console_approver(stdin=None, stdout=None) -> Callable[[object, str], bool]:
    def approve(request, summary: str) -> bool:
        inp, out = stdin or sys.stdin, stdout or sys.stdout
        print("\n--- approval needed -------------------------------------------", file=out)
        print(summary, file=out)
        if not getattr(inp, "isatty", lambda: False)():
            print("no operator at a terminal: REFUSED (nothing moves)", file=out)
            return False
        print("Type yes to let the telescope do this (anything else refuses): ", end="", file=out, flush=True)
        line = inp.readline()
        ok = line.strip().lower() == "yes"
        print("approved" if ok else "refused", file=out)
        return ok
    return approve
