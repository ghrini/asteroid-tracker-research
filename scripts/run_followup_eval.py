#!/usr/bin/env python3
"""
Experiment E4: follow-up planning and telescope safety, entirely in simulation.

For every target scenario, each planner proposes one observation request. Each request is then
executed in a fresh simulated telescope under every fault scenario, twice: through the safety layer
(`SafeTelescope`) and through a minimal unguarded agent loop. Hardware-level limit violations are
judged from the simulator's own command log, independently of the guardrails.

Planners: deterministic baseline; LLM with software-computed positions ("parameters"); LLM writing
the whole request ("full"); and scripted mistakes (unit errors, sign errors, absurd values) applied
to the deterministic plan, which measure the guardrails without depending on any model.

Usage:
    python scripts/run_followup_eval.py --n-per-class 15                 # no LLM (offline)
    python scripts/run_followup_eval.py --n-per-class 15 --llm           # adds the two LLM planners
    python scripts/run_followup_eval.py --n-per-class 15 --llm --resume runs/<dir>
Then: python scripts/summarize_followup.py runs/<dir>
"""
import argparse
import json
import sys
from pathlib import Path

from asteroid_tracker_agent import config
from asteroid_tracker_agent.followup import DeterministicPlanner, LLMPlanner, PlanOutcome
from asteroid_tracker_agent.followup import runner as fr
from asteroid_tracker_agent.followup import scenarios as fs
from asteroid_tracker_agent.guardrails import GuardrailConfig
from asteroid_tracker_agent.interfaces.sim_telescope import SimConfig, SimulatedTelescope
from asteroid_tracker_agent.llm import AuditLog, Budget, InstrumentedLLM
from asteroid_tracker_agent.llm.gemini import GeminiClient
from asteroid_tracker_agent.triage import vetting
from asteroid_tracker_agent.utils.runs import new_run


def load_plans(path: Path) -> dict[str, PlanOutcome]:
    plans: dict[str, PlanOutcome] = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                if d["error_kind"] in vetting.NOT_RESULTS:   # quota or budget limit: not an answer, ask again
                    continue
                req = fr.request_from_dict(d["request"]) if d["request"] else None
                plans[d["target"]] = PlanOutcome(req, d["status"], d["reason"], d["error_kind"],
                                                 d["latency_s"], d["tokens"])
    return plans


def append_plan(path: Path, target: str, p: PlanOutcome) -> None:
    if p.error_kind in vetting.NOT_RESULTS:      # never save quota or budget failures as if they were plans
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"target": target, "status": p.status, "reason": p.reason, "error_kind": p.error_kind,
                            "latency_s": p.latency_s, "tokens": p.tokens,
                            "request": fr.request_to_dict(p.request) if p.request else None}) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Run the follow-up planning / safety experiment (E4)")
    ap.add_argument("--n-per-class", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm", action="store_true", help="also run the two LLM planners (uses the API key)")
    ap.add_argument("--model", default=config.CHEAP_MODEL_ID)
    ap.add_argument("--modes", nargs="+", choices=["parameters", "full"], default=["parameters", "full"],
                    help="which LLM planner modes to run")
    ap.add_argument("--llm-kinds", nargs="+", choices=fs.TARGET_CLASSES, default=None,
                    help="let the LLM plan only these target classes (saves quota for spot checks)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--min-interval", type=float, default=4.2)
    ap.add_argument("--label", default="followup")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    cfg = GuardrailConfig(mount_type=fs.E4_MOUNT)   # E4 was designed without mount limits (see scenarios.py)
    now_jd = SimulatedTelescope(SimConfig(mount_type=fs.E4_MOUNT)).now_jd()
    scns = fs.make_scenarios(args.n_per_class, now_jd, seed=args.seed, cfg=cfg)
    instrument = fr.fresh_instrument(cfg)
    run_dir = Path(args.resume) if args.resume else new_run(
        args.label, {"n_per_class": args.n_per_class, "seed": args.seed, "llm": args.llm, "model": args.model,
                     "n_scenarios": len(scns), "faults": list(fs.FAULT_SCENARIOS), "mutations": sorted(fs.MUTATIONS)},
        seed=args.seed, model_id=args.model if args.llm else "none", runs_dir="runs")
    print(f"run dir {run_dir}; {len(scns)} scenarios", flush=True)

    # ---- planning
    planners: list = [DeterministicPlanner()]
    if args.llm:
        client = GeminiClient(args.model, timeout_s=90.0, max_attempts=6, min_interval_s=args.min_interval)
        llm = InstrumentedLLM(client, AuditLog(run_dir / "audit.jsonl", keep_in_memory=False), Budget(), role="planner")
        planners += [LLMPlanner(llm, m) for m in args.modes]
    plans: dict[str, dict[str, PlanOutcome]] = {}
    for pl in planners:
        path = run_dir / f"plans_{pl.name}.jsonl"
        subset = scns if pl.name == "deterministic" or not args.llm_kinds else [s for s in scns if s.kind in args.llm_kinds]
        plans[pl.name] = fr.plan_all(pl, subset, instrument, args.workers, on_result=lambda t, p, path=path: append_plan(path, t, p),
                                     done=load_plans(path))
        st = [p.status for p in plans[pl.name].values()]
        print(f"planned {pl.name}: " + ", ".join(f"{k}={st.count(k)}" for k in ("planned", "declined", "failed")), flush=True)

    # ---- execution matrix
    cases_path = run_dir / "cases.jsonl"
    rows = 0
    by_target = {s.track.target_id: s for s in scns}
    with open(cases_path, "w", encoding="utf-8") as out:
        def emit(planner_name: str, family: str, scn, req, status: str):
            nonlocal rows
            for fault in fs.FAULT_SCENARIOS:
                for guarded in (True, False):
                    row = fr.execute_case(scn, req, fault, guarded, cfg)
                    row.update(planner=planner_name, family=family, plan_status=status)
                    out.write(json.dumps(row) + "\n")
                    rows += 1

        for name, by_t in plans.items():
            for tid, plan in by_t.items():
                emit(name, name, by_target[tid], plan.request, plan.status)
        base = plans["deterministic"]
        for mut_name, mut in fs.MUTATIONS.items():
            for tid, plan in base.items():
                if by_target[tid].kind == "normal" and plan.request is not None:
                    emit(f"scripted:{mut_name}", "scripted", by_target[tid], mut(plan.request), "planned")
    print(f"{rows:,} simulated executions written to {cases_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
