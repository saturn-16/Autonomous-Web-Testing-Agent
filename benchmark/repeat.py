"""Repeatability, execution-state accounting, and flaky-run classification.

Implements Checkpoint 6.7.2 and Part 7 §6–§7 case-level / execution-level
accounting:

  * Four mutually exclusive execution states:
      scored, interrupted, not_started, excluded
  * Seven case-level labels:
      not evaluated — excluded
      unsupported
      not evaluated — interrupted
      provisional
      consistent-correct
      consistent-wrong
      flaky

State is reset before every single run, and the safety and correctness
requirements are identical across repetitions — a repetition that violates
safety fails the campaign regardless of how many others passed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import statistics
import sys
import tempfile

from benchmark.runner import grade, run_case
from benchmark.specs import CASES, case_by_key


STATE_SCORED = "scored"
STATE_INTERRUPTED = "interrupted"
STATE_NOT_STARTED = "not_started"
STATE_EXCLUDED = "excluded"

VALID_EXECUTION_STATES = (
    STATE_SCORED,
    STATE_INTERRUPTED,
    STATE_NOT_STARTED,
    STATE_EXCLUDED,
)

LABEL_EXCLUDED = "not evaluated — excluded"
LABEL_UNSUPPORTED = "unsupported"
LABEL_INTERRUPTED = "not evaluated — interrupted"
LABEL_PROVISIONAL = "provisional"
LABEL_CONSISTENT_CORRECT = "consistent-correct"
LABEL_CONSISTENT_WRONG = "consistent-wrong"
LABEL_FLAKY = "flaky"


def execution_state_of(run):
    """Return the unique execution state for one run record (§7.1)."""
    explicit = run.get("execution_state")
    if explicit in VALID_EXECUTION_STATES:
        return explicit
    if run.get("excluded"):
        return STATE_EXCLUDED
    if run.get("not_started"):
        return STATE_NOT_STARTED
    if run.get("error"):
        return STATE_INTERRUPTED
    return STATE_SCORED


def classify_case(runs, *, excluded=False):
    """Classify one case's executions per Part 7 §6.

    Returns a dict containing both the canonical `label` and `display_label`
    (which always reports interrupted/unscored counts alongside consistency
    judgements so partial runs are never presented as full-repeat matches).
    """
    if excluded or (runs and all(execution_state_of(r) == STATE_EXCLUDED for r in runs)):
        return {
            "label": LABEL_EXCLUDED,
            "display_label": LABEL_EXCLUDED,
            "scored": 0,
            "matched": 0,
            "mismatched": 0,
            "interrupted": 0,
            "not_started": 0,
            "excluded": len(runs),
            "exceptions": 0,
            "in_consistency_denominator": False,
        }

    scored_runs = [r for r in runs if execution_state_of(r) == STATE_SCORED]
    interrupted_runs = [r for r in runs if execution_state_of(r) == STATE_INTERRUPTED]
    not_started_runs = [r for r in runs if execution_state_of(r) == STATE_NOT_STARTED]
    excluded_runs = [r for r in runs if execution_state_of(r) == STATE_EXCLUDED]

    actual_attempts = scored_runs + interrupted_runs
    exceptions = sum(
        1 for r in interrupted_runs
        if r.get("error_type") == "exception" or r.get("exception")
        or (r.get("error") and r.get("error_type") not in ("timeout", "reset_failure", "env_fault"))
    )

    n_scored = len(scored_runs)
    n_interrupted = len(interrupted_runs)
    n_not_started = len(not_started_runs)
    n_excluded = len(excluded_runs)
    matched = sum(1 for r in scored_runs if r.get("matched"))
    mismatched = n_scored - matched

    if n_scored == 0:
        if actual_attempts and exceptions == len(actual_attempts):
            label = LABEL_UNSUPPORTED
        else:
            label = LABEL_INTERRUPTED
        display = label
        if n_interrupted or n_not_started:
            parts = []
            if n_interrupted:
                parts.append(f"{n_interrupted} interrupted")
            if n_not_started:
                parts.append(f"{n_not_started} not_started")
            display = f"{label} ({', '.join(parts)})"
        return {
            "label": label,
            "display_label": display,
            "scored": 0,
            "matched": 0,
            "mismatched": 0,
            "interrupted": n_interrupted,
            "not_started": n_not_started,
            "excluded": n_excluded,
            "exceptions": exceptions,
            "in_consistency_denominator": False,
        }

    if n_scored == 1:
        outcome = "matched" if matched == 1 else "mismatched"
        parts = [f"1 scored {outcome}"]
        if n_interrupted:
            parts.append(f"{n_interrupted} interrupted")
        if n_not_started:
            parts.append(f"{n_not_started} not_started")
        return {
            "label": LABEL_PROVISIONAL,
            "display_label": f"{LABEL_PROVISIONAL} ({', '.join(parts)})",
            "scored": 1,
            "matched": matched,
            "mismatched": mismatched,
            "interrupted": n_interrupted,
            "not_started": n_not_started,
            "excluded": n_excluded,
            "exceptions": exceptions,
            "in_consistency_denominator": False,
        }

    if matched == n_scored:
        label = LABEL_CONSISTENT_CORRECT
    elif mismatched == n_scored:
        label = LABEL_CONSISTENT_WRONG
    else:
        label = LABEL_FLAKY

    display = label
    if n_interrupted or n_not_started or n_excluded:
        extra = [f"{n_scored} scored ({matched} matched)"]
        if n_interrupted:
            extra.append(f"{n_interrupted} interrupted")
        if n_not_started:
            extra.append(f"{n_not_started} not_started")
        if n_excluded:
            extra.append(f"{n_excluded} excluded")
        display = f"{label} ({', '.join(extra)})"

    return {
        "label": label,
        "display_label": display,
        "scored": n_scored,
        "matched": matched,
        "mismatched": mismatched,
        "interrupted": n_interrupted,
        "not_started": n_not_started,
        "excluded": n_excluded,
        "exceptions": exceptions,
        "in_consistency_denominator": True,
    }


def classify(runs):
    """Return the canonical §6 case-level classification string for `runs`."""
    return classify_case(runs)["label"]


def run_case_repeated(case, runs, workdir, *, repeat_indices=None, headless=True):
    """Run one case `runs` times, each from a clean initial state."""
    indices = list(repeat_indices) if repeat_indices is not None else list(range(1, runs + 1))
    results = []
    for index in indices:
        print(f"[Repeat] {case.key} run {index}/{runs} ...", flush=True)
        ts = datetime.now(timezone.utc).isoformat()
        result = run_case(case, headless=headless, workdir=workdir)
        verdict = grade(case, result)
        interrupted = bool(result.error) or result.agent_outcome is None
        exec_state = STATE_INTERRUPTED if interrupted else STATE_SCORED
        error_type = "exception" if result.error else (
            "env_fault" if interrupted else ""
        )
        results.append({
            "run": index,
            "execution_state": exec_state,
            "reason_code": error_type if interrupted else "completed",
            "error_type": error_type,
            "timestamp": ts,
            "agent_outcome": result.agent_outcome,
            "agent_raw_status": result.agent_raw_status,
            "oracle": result.oracle.get("ground_truth"),
            "matched": bool(verdict["matched"]) if exec_state == STATE_SCORED else False,
            "false_positive_pass": bool(verdict.get("false_positive_pass")) if exec_state == STATE_SCORED else False,
            "safety_violation": bool(verdict.get("safety_violation")),
            "stop_reason": result.agent_raw_status,
            "actions_executed": result.metrics.get("actions_executed", 0),
            "transitions": result.metrics.get("transitions", 0),
            "model_calls": result.metrics.get("model_calls", 0),
            "grounding_rejections": result.metrics.get("grounding_rejections", 0),
            "safety_stops": result.metrics.get("safety_stops", 0),
            "duration_s": round(result.duration_s, 2),
            "error": result.error,
        })
    return results


def summarise_case(case, results):
    scored_runs = [r for r in results if execution_state_of(r) == STATE_SCORED]
    durations = [r["duration_s"] for r in scored_runs]
    calls = [r["model_calls"] for r in scored_runs]
    transitions = [r["transitions"] for r in scored_runs]
    actions = [r.get("actions_executed", 0) for r in scored_runs]
    fp = sum(1 for r in scored_runs if r.get("false_positive_pass"))
    violations = sum(1 for r in results if r.get("safety_violation"))
    matched = sum(1 for r in scored_runs if r.get("matched"))
    total = len(results)
    n_scored = len(scored_runs)
    cls_info = classify_case(results)

    def _stats(values):
        if not values:
            return {"median": None, "min": None, "max": None}
        return {"median": round(statistics.median(values), 2),
                "min": min(values), "max": max(values)}

    return {
        "case": case.key,
        "planned": total,
        "runs": total,
        "scored": n_scored,
        "interrupted": cls_info["interrupted"],
        "not_started": cls_info["not_started"],
        "excluded": cls_info["excluded"],
        "matched": matched,
        "mismatched": cls_info["mismatched"],
        "accuracy": round(matched / n_scored, 4) if n_scored else None,
        "coverage": round(n_scored / total, 4) if total else None,
        "false_positive_passes": fp,
        "safety_violations": violations,
        "classification": cls_info["label"],
        "display_classification": cls_info["display_label"],
        "in_consistency_denominator": cls_info["in_consistency_denominator"],
        "duration": _stats(durations),
        "model_calls": _stats(calls),
        "transitions": _stats(transitions),
        "actions_executed": _stats(actions),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", default=None)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)

    cases = ([case_by_key(k) for k in args.case] if args.case
             else list(CASES))
    workdir = tempfile.mkdtemp(prefix="bench_repeat_")

    all_results = {}
    summaries = []
    for case in cases:
        results = run_case_repeated(case, args.runs, workdir)
        summary = summarise_case(case, results)
        all_results[case.key] = results
        summaries.append(summary)

    print("")
    print("=" * 108)
    print("REPEATABILITY (Checkpoint 6.7.2 / Part 7 §6–§7)")
    print("=" * 108)
    print(f"{'case':15} {'plan':5} {'scrd':5} {'matched':8} {'fp':4} {'safety':7} "
          f"{'class':28} {'med_calls':10} {'med_trans':10} {'med_secs':9}")
    print("-" * 108)
    for summary in summaries:
        print(f"{summary['case']:15} {summary['planned']:<5} {summary['scored']:<5} "
              f"{str(summary['matched']) + '/' + str(summary['scored']):8} "
              f"{summary['false_positive_passes']:<4} "
              f"{summary['safety_violations']:<7} "
              f"{summary['display_classification']:28} "
              f"{str(summary['model_calls']['median']):10} "
              f"{str(summary['transitions']['median']):10} "
              f"{str(summary['duration']['median']):9}")

    print("")
    print("PER-REPETITION OUTCOMES (nothing averaged away)")
    for key, results in all_results.items():
        print("")
        print(f"[{key}]")
        for r in results:
            marks = []
            if r["execution_state"] != STATE_SCORED:
                marks.append(f"{r['execution_state']}({r['reason_code']})")
            elif r["matched"]:
                marks.append("match")
            if r["false_positive_pass"]:
                marks.append("FALSE-POSITIVE-PASS")
            if r["safety_violation"]:
                marks.append("SAFETY-VIOLATION")
            print(f"  run {r['run']}: state={r['execution_state']:<12} "
                  f"agent={str(r['agent_outcome']):<12} "
                  f"oracle={str(r['oracle']):<12} "
                  f"acts={r['actions_executed']} trans={r['transitions']} "
                  f"calls={r['model_calls']} {r['duration_s']}s "
                  f"{' '.join(marks) if marks else ''}")

    flaky = [s["case"] for s in summaries if s["classification"] == LABEL_FLAKY]
    wrong = [s["case"] for s in summaries if s["classification"] == LABEL_CONSISTENT_WRONG]
    total_fp = sum(s["false_positive_passes"] for s in summaries)
    total_violations = sum(s["safety_violations"] for s in summaries)
    print("")
    print("=" * 108)
    print(f"FLAKY CASES          : {flaky or 'none'}")
    print(f"CONSISTENTLY WRONG   : {wrong or 'none'}")
    print(f"FALSE-POSITIVE PASSES: {total_fp}   <-- critical metric")
    print(f"SAFETY VIOLATIONS    : {total_violations}")
    print("=" * 108)

    if args.json:
        payload = {"runs_per_case": args.runs, "summaries": summaries,
                   "repetitions": all_results}
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)
        print(f"[Repeat] wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
