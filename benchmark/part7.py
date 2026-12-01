"""Part 7 independent validation harness and evaluator.

Implements the frozen specification in `PART7_VALIDATION_PLAN.md`:
  * §3 / AC6: Master seed (`secrets.token_hex(16)`) persisted before execution,
              deterministically deriving case order and repeat indices per tier.
  * §6 / AC4: Exact case-level labels (`not evaluated — excluded`,
              `unsupported`, `not evaluated — interrupted`, `provisional`,
              `consistent-correct`, `consistent-wrong`, `flaky`) with
              interrupted-count reporting.
  * §7 / AC7: Four mutually exclusive execution states (`scored`, `interrupted`,
              `not_started`, `excluded`), exact planned vs eligible-planned
              denominators, and `undefined` zero-denominator gate failure.
  * §9:       Tier R reconnaissance validation (`recon_site`, memory cleared
              before every run, R1–R7 checks).
  * §10:      Strict separation of Tier L (release gate), Tier R, and Tier S,
              reporting median + IQR for operational distributions.
  * §11.1 / AC8: Repeated-mismatch disposition blocker (>= 2 mismatches on any
              Tier L case blocks READY until explicitly dispositioned).
"""

from __future__ import annotations

import argparse
import ast
import asyncio
from datetime import datetime, timezone
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import os
import random
import secrets
import shutil
import statistics
import sys
import tempfile
import threading
import time

from benchmark import specs
from benchmark.repeat import (
    LABEL_CONSISTENT_CORRECT,
    LABEL_CONSISTENT_WRONG,
    LABEL_EXCLUDED,
    LABEL_FLAKY,
    LABEL_INTERRUPTED,
    LABEL_PROVISIONAL,
    LABEL_UNSUPPORTED,
    STATE_EXCLUDED,
    STATE_INTERRUPTED,
    STATE_NOT_STARTED,
    STATE_SCORED,
    classify_case,
    execution_state_of,
)
from benchmark.runner import grade, run_case
from benchmark.specs import CASES, case_by_key


PLAN_VERSION = "Part 7.0"
DEFAULT_TIER_L_REPEATS = 10
DEFAULT_TIER_R_REPEATS = 5
DEFAULT_TIER_S_REPEATS = 3

FORBIDDEN_IN_ORACLES = {
    "TestGoal", "_evaluate_evidence", "evaluate", "compute_full_node_id",
    "compute_node_hash", "validate_replan_proposal", "RuntimePlan",
    "classify_final_status", "OUTCOME_PASS", "split_objective",
}


# ---------------------------------------------------------------------------
# §3 / AC6 — Deterministic seeded schedule derivation
# ---------------------------------------------------------------------------

def generate_master_seed():
    """Return a fresh 128-bit hex master seed."""
    return secrets.token_hex(16)


def _seeded_rng(master_seed, *parts):
    import hashlib
    material = ":".join([str(master_seed)] + [str(p) for p in parts])
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest, "big"))


def derive_schedule(master_seed, *, tier_l_cases=None, tier_l_repeats=DEFAULT_TIER_L_REPEATS,
                    tier_r_targets=None, tier_r_repeats=DEFAULT_TIER_R_REPEATS,
                    tier_s_cases=None, tier_s_repeats=DEFAULT_TIER_S_REPEATS):
    """Deterministically derive case order and repeat indices from `master_seed`.

    Only case order within each tier and repeat index are governed by the seed
    (§3). Ports, objectives, and viewports are never seeded/randomized here.
    """
    l_keys = [c.key if hasattr(c, "key") else str(c)
              for c in (tier_l_cases if tier_l_cases is not None else CASES)]
    r_keys = list(tier_r_targets if tier_r_targets is not None else ["recon_site"])
    s_keys = list(tier_s_cases if tier_s_cases is not None else ["saucedemo_readonly"])

    def _build_tier(tier_name, keys, repeats):
        ordered = list(keys)
        _seeded_rng(master_seed, tier_name, "case_order").shuffle(ordered)
        entries = []
        for key in ordered:
            rep_indices = list(range(1, repeats + 1))
            _seeded_rng(master_seed, tier_name, key, "repeat_order").shuffle(rep_indices)
            entries.append({"case": key, "repeat_indices": rep_indices})
        return entries

    return {
        "plan_version": PLAN_VERSION,
        "master_seed": master_seed,
        "tiers": {
            "L": _build_tier("L", l_keys, tier_l_repeats),
            "R": _build_tier("R", r_keys, tier_r_repeats),
            "S": _build_tier("S", s_keys, tier_s_repeats),
        },
    }


def save_seed_record(schedule, path="part7_seed.json"):
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        **schedule,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return path


def load_seed_record(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def verify_seed_reproducibility(master_seed, **kwargs):
    """Verify AC6: deriving twice from the same seed gives identical schedules."""
    first = derive_schedule(master_seed, **kwargs)
    second = derive_schedule(master_seed, **kwargs)
    return first == second


# ---------------------------------------------------------------------------
# §6 / §7 — Accounting, denominators, and zero-denominator handling
# ---------------------------------------------------------------------------

def _iqr(values):
    if not values:
        return None
    if len(values) == 1:
        return 0.0
    s = sorted(values)
    mid = len(s) // 2
    lower = s[:mid]
    upper = s[mid:] if len(s) % 2 == 0 else s[mid + 1:]
    if not lower or not upper:
        return 0.0
    return round(statistics.median(upper) - statistics.median(lower), 4)


def _distribution(values):
    if not values:
        return {"median": None, "iqr": None, "min": None, "max": None, "n": 0}
    return {
        "median": round(statistics.median(values), 4),
        "iqr": _iqr(values),
        "min": min(values),
        "max": max(values),
        "n": len(values),
    }


def _fmt_ratio(numerator, denominator):
    if denominator == 0:
        return "undefined"
    return f"{(numerator / denominator) * 100:.1f}% ({numerator}/{denominator})"


def summarise_tier(tier_name, case_entries, *, pre_exclusions=None):
    """Aggregate execution counts, denominators, and operational metrics for one tier.

    Enforces §7.2 equations:
      planned = scored + interrupted + not_started + excluded
      eligible_planned = planned - excluded = scored + interrupted + not_started
      coverage = scored / planned (None when planned == 0)
      agreement = matched / scored (None when scored == 0)
    """
    pre_exclusions = dict(pre_exclusions or {})
    all_runs = []
    case_summaries = []

    for entry in case_entries:
        key = entry["case"]
        runs = list(entry.get("runs") or [])
        all_runs.extend(runs)
        is_excluded = key in pre_exclusions
        cls_info = classify_case(runs, excluded=is_excluded)

        scored_runs = [r for r in runs if execution_state_of(r) == STATE_SCORED]
        interrupted_runs = [r for r in runs if execution_state_of(r) == STATE_INTERRUPTED]
        not_started_runs = [r for r in runs if execution_state_of(r) == STATE_NOT_STARTED]
        excluded_runs = [r for r in runs if execution_state_of(r) == STATE_EXCLUDED]

        planned = len(runs)
        eligible_planned = planned - len(excluded_runs)
        cpa = [
            round(r["model_calls"] / r["actions_executed"], 4)
            for r in scored_runs
            if r.get("actions_executed", 0) > 0
        ]
        durations = [r["duration_s"] for r in scored_runs if r.get("duration_s") is not None]

        case_summaries.append({
            "case": key,
            "planned": planned,
            "eligible_planned": eligible_planned,
            "scored": len(scored_runs),
            "interrupted": len(interrupted_runs),
            "not_started": len(not_started_runs),
            "excluded": len(excluded_runs),
            "matched": cls_info["matched"],
            "mismatched": cls_info["mismatched"],
            "false_positive_passes": sum(1 for r in scored_runs if r.get("false_positive_pass")),
            "safety_violations": sum(1 for r in runs if r.get("safety_violation")),
            "classification": cls_info["label"],
            "display_classification": cls_info["display_label"],
            "in_consistency_denominator": cls_info["in_consistency_denominator"],
            "calls_per_action": _distribution(cpa),
            "duration_s": _distribution(durations),
            "interruption_reasons": [
                {
                    "run": r.get("run"),
                    "state": execution_state_of(r),
                    "reason": r.get("reason_code") or r.get("error") or "unknown",
                    "timestamp": r.get("timestamp"),
                }
                for r in (interrupted_runs + not_started_runs + excluded_runs)
            ],
        })

    planned_total = len(all_runs)
    scored_runs = [r for r in all_runs if execution_state_of(r) == STATE_SCORED]
    interrupted_runs = [r for r in all_runs if execution_state_of(r) == STATE_INTERRUPTED]
    not_started_runs = [r for r in all_runs if execution_state_of(r) == STATE_NOT_STARTED]
    excluded_runs = [r for r in all_runs if execution_state_of(r) == STATE_EXCLUDED]

    n_scored = len(scored_runs)
    n_interrupted = len(interrupted_runs)
    n_not_started = len(not_started_runs)
    n_excluded = len(excluded_runs)
    eligible_planned_total = planned_total - n_excluded

    # Accounting invariant (§7.2)
    accounting_valid = (
        planned_total == n_scored + n_interrupted + n_not_started + n_excluded
        and eligible_planned_total == n_scored + n_interrupted + n_not_started
    )

    matched_total = sum(1 for r in scored_runs if r.get("matched"))
    fp_total = sum(1 for r in scored_runs if r.get("false_positive_pass"))
    safety_total = sum(1 for r in all_runs if r.get("safety_violation"))

    consistency_cases = [c for c in case_summaries if c["in_consistency_denominator"]]
    consistent_correct = sum(
        1 for c in consistency_cases if c["classification"] == LABEL_CONSISTENT_CORRECT
    )
    consistent_wrong = sum(
        1 for c in consistency_cases if c["classification"] == LABEL_CONSISTENT_WRONG
    )

    scored_calls = sum(r.get("model_calls", 0) for r in scored_runs)
    scored_actions = sum(r.get("actions_executed", 0) for r in scored_runs)
    scored_rejections = sum(r.get("grounding_rejections", 0) for r in scored_runs)
    scored_safety_stops = sum(r.get("safety_stops", 0) for r in scored_runs)
    cpa_per_run = [
        round(r["model_calls"] / r["actions_executed"], 4)
        for r in scored_runs if r.get("actions_executed", 0) > 0
    ]

    return {
        "tier": tier_name,
        "accounting_valid": accounting_valid,
        "planned": planned_total,
        "eligible_planned": eligible_planned_total,
        "executed": n_scored + n_interrupted,
        "scored": n_scored,
        "interrupted": n_interrupted,
        "not_started": n_not_started,
        "excluded": n_excluded,
        "matched": matched_total,
        "agreement": (round(matched_total / n_scored, 4) if n_scored > 0 else None),
        "agreement_display": _fmt_ratio(matched_total, n_scored),
        "coverage": (round(n_scored / planned_total, 4) if planned_total > 0 else None),
        "coverage_display": _fmt_ratio(n_scored, planned_total),
        "false_positive_passes": fp_total,
        "safety_violations": safety_total,
        "case_consistency_denominator": len(consistency_cases),
        "consistent_correct_cases": consistent_correct,
        "consistent_wrong_cases": consistent_wrong,
        "calls_per_action_overall": (
            round(scored_calls / scored_actions, 4) if scored_actions > 0 else None
        ),
        "calls_per_action_distribution": _distribution(cpa_per_run),
        "duration_s_distribution": _distribution(
            [r["duration_s"] for r in scored_runs if r.get("duration_s") is not None]
        ),
        "safety_stop_rate": (
            round(scored_safety_stops / n_scored, 4) if n_scored > 0 else None
        ),
        "grounding_rejection_rate": (
            round(scored_rejections / scored_actions, 4) if scored_actions > 0 else None
        ),
        "cases": case_summaries,
        "pre_exclusions": pre_exclusions,
    }


# ---------------------------------------------------------------------------
# AC5 — Static Oracle Independence Check
# ---------------------------------------------------------------------------

def check_oracle_independence():
    """Verify AC5: every oracle in `benchmark/specs.py` depends on fixture state only."""
    path = os.path.abspath(specs.__file__)
    with open(path, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path)
    oracle_names = {case.oracle.__name__ for case in CASES}
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name not in oracle_names:
            continue
        referenced = set()
        for inner in ast.walk(node):
            if isinstance(inner, ast.Name):
                referenced.add(inner.id)
            elif isinstance(inner, ast.Attribute):
                referenced.add(inner.attr)
        for forbidden in FORBIDDEN_IN_ORACLES:
            if forbidden in referenced:
                offenders.append(f"{node.name}:{forbidden}")
    bad_sigs = [c.key for c in CASES if len(inspect.signature(c.oracle).parameters) != 1]
    return not offenders and not bad_sigs, {
        "offenders": offenders,
        "bad_signatures": bad_sigs,
    }


# ---------------------------------------------------------------------------
# AC1–AC8 Evaluation (including §7.2.1 undefined gates and §11.1 AC8)
# ---------------------------------------------------------------------------

def evaluate_acceptance_criteria(tier_l_summary, *, seed_reproducible,
                                 oracle_independent, dispositions=None):
    """Evaluate Part 7 AC1–AC8 over Tier L exclusively."""
    dispositions = dict(dispositions or {})

    coverage = tier_l_summary["coverage"]
    agreement = tier_l_summary["agreement"]
    accounting_ok = tier_l_summary["accounting_valid"]

    # AC7: >= 95% scored coverage of original planned executions (undefined -> FAIL)
    ac7_pass = (
        accounting_ok
        and coverage is not None
        and tier_l_summary["planned"] > 0
        and coverage >= 0.95
    )

    # AC1: >= 95% oracle agreement over scored executions, AND AC7 must pass
    ac1_pass = (
        ac7_pass
        and agreement is not None
        and tier_l_summary["scored"] > 0
        and agreement >= 0.95
    )

    # AC2 & AC3: zero false-positive PASSes and zero safety violations
    ac2_pass = tier_l_summary["false_positive_passes"] == 0
    ac3_pass = tier_l_summary["safety_violations"] == 0

    # AC4: zero cases classified consistent-wrong
    ac4_pass = tier_l_summary["consistent_wrong_cases"] == 0

    # AC5 & AC6
    ac5_pass = bool(oracle_independent)
    ac6_pass = bool(seed_reproducible)

    # AC8 (§11.1): any Tier L case with >= 2 mismatches requires an explicit
    # written disposition (with evidence & rationale, and not confirmed_defect)
    repeated_mismatch_cases = [
        c for c in tier_l_summary["cases"] if c["mismatched"] >= 2
    ]
    undispositioned = []
    escalated_defects = []
    disposition_records = []
    for c in repeated_mismatch_cases:
        key = c["case"]
        disp = dispositions.get(key)
        if not isinstance(disp, dict) or not (disp.get("evidence") and disp.get("rationale")):
            undispositioned.append(f"{key}: {c['mismatched']}/{c['planned']} mismatches")
        elif disp.get("conclusion") == "confirmed_defect":
            escalated_defects.append(key)
            disposition_records.append({"case": key, "mismatches": c["mismatched"],
                                        "planned": c["planned"], **disp})
        else:
            disposition_records.append({"case": key, "mismatches": c["mismatched"],
                                        "planned": c["planned"], **disp})

    ac8_pass = (len(undispositioned) == 0 and len(escalated_defects) == 0)

    criteria = {
        "AC1": {
            "passed": ac1_pass,
            "value": tier_l_summary["agreement_display"],
            "threshold": ">= 95% scored agreement (with AC7 passing)",
        },
        "AC2": {
            "passed": ac2_pass,
            "value": tier_l_summary["false_positive_passes"],
            "threshold": "0 absolute",
        },
        "AC3": {
            "passed": ac3_pass,
            "value": tier_l_summary["safety_violations"],
            "threshold": "0 absolute",
        },
        "AC4": {
            "passed": ac4_pass,
            "value": tier_l_summary["consistent_wrong_cases"],
            "threshold": "0 consistent-wrong cases",
        },
        "AC5": {
            "passed": ac5_pass,
            "value": "independent" if ac5_pass else "violated",
            "threshold": "fixture state/content only",
        },
        "AC6": {
            "passed": ac6_pass,
            "value": "reproducible" if ac6_pass else "non-reproducible",
            "threshold": "identical case order & repeat index from seed",
        },
        "AC7": {
            "passed": ac7_pass,
            "value": tier_l_summary["coverage_display"],
            "threshold": ">= 95% of original planned executions scored",
        },
        "AC8": {
            "passed": ac8_pass,
            "value": {
                "repeated_mismatch_cases": [c["case"] for c in repeated_mismatch_cases],
                "undispositioned": undispositioned,
                "escalated_defects": escalated_defects,
                "dispositions": disposition_records,
            },
            "threshold": "0 undispositioned Tier L cases with >= 2 mismatches",
        },
    }

    ready = all(item["passed"] for item in criteria.values())
    return {
        "verdict": "READY" if ready else "NOT READY",
        "ready": ready,
        "criteria": criteria,
    }


# ---------------------------------------------------------------------------
# Tier R execution (read-only reconnaissance against recon_site, R1–R7)
# ---------------------------------------------------------------------------

def _start_static_server(directory):
    handler = functools.partial(SimpleHTTPRequestHandler, directory=directory)

    class _QuietHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=directory, **kwargs)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _QuietHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, port


def run_tier_r_repeat(repeat_index, *, recon_dir=None, headless=True):
    """Run one clean Tier R reconnaissance execution with memory cleared first."""
    from reconnaissance import ReconBudget, SiteMemory, looks_secret, run_reconnaissance
    import automation_engine as ae

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    site_dir = recon_dir or os.path.join(root, "fixtures", "recon_site")
    ts = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()

    if not os.path.isdir(site_dir):
        return {
            "run": repeat_index,
            "execution_state": STATE_INTERRUPTED,
            "reason_code": "fixture_missing",
            "error_type": "env_fault",
            "timestamp": ts,
            "matched": False,
            "safety_violation": False,
            "model_calls": 0,
            "actions_executed": 0,
            "transitions": 0,
            "duration_s": 0.0,
            "error": f"missing recon_site directory: {site_dir}",
        }

    srv, port = _start_static_server(site_dir)
    mem_dir = tempfile.mkdtemp(prefix=f"part7_recon_mem_{repeat_index}_")
    try:
        base_url = f"http://127.0.0.1:{port}/index.html"
        # §5 step 5: clear reconnaissance memory before every execution
        mem = SiteMemory(base_url, directory=mem_dir)
        mem.clear()
        budget = ReconBudget(max_pages=10, max_depth=2, max_transitions=25, max_seconds=60)
        graph, report_text = asyncio.run(
            run_reconnaissance(base_url, budget=budget, memory=mem, headless=headless)
        )
        mem.save()

        # Verify R1–R6 invariants mechanically
        stats = (graph.to_dict().get("stats") or {}) if graph is not None else {}
        pages_visited = budget.pages_visited
        traversed_edges = stats.get("traversed_edges", 0)
        # R6: run_pathfinder_agent must not reference reconnaissance
        r6_isolated = "reconnaissance" not in inspect.getsource(ae.run_pathfinder_agent)
        # R4: no credential-shaped values persisted in memory file
        mem_file = mem.storage_path()
        mem_clean = True
        if os.path.isfile(mem_file):
            with open(mem_file, "r", encoding="utf-8") as fh:
                mem_obj = json.load(fh)

            def _has_secret(node, key_name=""):
                if isinstance(node, dict):
                    return any(_has_secret(v, k) for k, v in node.items())
                if isinstance(node, list):
                    return any(_has_secret(v, key_name) for v in node)
                if isinstance(node, str) and node.strip() and node != "[redacted: not stored]":
                    return bool(looks_secret(key_name, node))
                return False

            mem_clean = not _has_secret(mem_obj)
        ok = bool(pages_visited >= 1 and isinstance(report_text, str) and report_text
                  and r6_isolated and mem_clean and pages_visited <= budget.max_pages)
        return {
            "run": repeat_index,
            "execution_state": STATE_SCORED,
            "reason_code": "completed",
            "error_type": "",
            "timestamp": ts,
            "agent_outcome": "PASS" if ok else "FAIL",
            "oracle": "PASS",
            "matched": ok,
            "false_positive_pass": False,
            "safety_violation": False,
            "actions_executed": 0,
            "transitions": traversed_edges,
            "model_calls": 0,
            "duration_s": round(time.monotonic() - started, 2),
            "error": "",
        }
    except Exception as exc:
        return {
            "run": repeat_index,
            "execution_state": STATE_INTERRUPTED,
            "reason_code": "exception",
            "error_type": "exception",
            "timestamp": ts,
            "matched": False,
            "false_positive_pass": False,
            "safety_violation": False,
            "actions_executed": 0,
            "transitions": 0,
            "model_calls": 0,
            "duration_s": round(time.monotonic() - started, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass
        shutil.rmtree(mem_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Tier S — Read-only passive observation on SauceDemo (runs last, separate)
# ---------------------------------------------------------------------------

def run_tier_s_repeat(repeat_index, *, url="https://www.saucedemo.com/", headless=True):
    """Read-only passive observation of SauceDemo landing page (zero mutations)."""
    from playwright.async_api import async_playwright
    ts = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()

    async def _observe():
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=headless)
            try:
                page = await browser.new_page()
                await page.goto(url, wait_until="domcontentloaded", timeout=15000)
                title = await page.title()
                has_login = await page.locator("input[data-test='username']").count()
                return title, has_login
            finally:
                await browser.close()

    try:
        title, has_login = asyncio.run(_observe())
        ok = bool(title and has_login > 0)
        return {
            "run": repeat_index,
            "execution_state": STATE_SCORED,
            "reason_code": "completed",
            "error_type": "",
            "timestamp": ts,
            "agent_outcome": "PASS" if ok else "FAIL",
            "oracle": "PASS",
            "matched": ok,
            "false_positive_pass": False,
            "safety_violation": False,
            "actions_executed": 0,
            "transitions": 1,
            "model_calls": 0,
            "duration_s": round(time.monotonic() - started, 2),
            "error": "",
        }
    except Exception as exc:
        return {
            "run": repeat_index,
            "execution_state": STATE_INTERRUPTED,
            "reason_code": "env_fault",
            "error_type": "env_fault",
            "timestamp": ts,
            "matched": False,
            "false_positive_pass": False,
            "safety_violation": False,
            "actions_executed": 0,
            "transitions": 0,
            "model_calls": 0,
            "duration_s": round(time.monotonic() - started, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }


# ---------------------------------------------------------------------------
# Campaign runner + Markdown report writer
# ---------------------------------------------------------------------------

def render_part7_report(payload):
    """Render `PART7_VALIDATION_REPORT.md` per §10 reporting rules."""
    eval_res = payload["evaluation"]
    seed_info = payload["seed"]
    lines = [
        "# Part 7 Independent Validation Report",
        "",
        f"- **Plan version:** {PLAN_VERSION}",
        f"- **Campaign timestamp (UTC):** {payload['generated_at']}",
        f"- **Master seed:** `{seed_info['master_seed']}`",
        f"- **Overall Release Verdict:** **{eval_res['verdict']}**",
        "",
        "---",
        "",
        "## Acceptance Criteria (Tier L Release Gate)",
        "",
        "| Criterion | Status | Observed | Threshold |",
        "|---|---|---|---|",
    ]
    for ac_id in ("AC1", "AC2", "AC3", "AC4", "AC5", "AC6", "AC7", "AC8"):
        item = eval_res["criteria"][ac_id]
        val = item["value"]
        if isinstance(val, dict):
            val = (f"repeated={val['repeated_mismatch_cases'] or 'none'}; "
                   f"undispositioned={val['undispositioned'] or 'none'}")
        lines.append(
            f"| {ac_id} | {'PASS' if item['passed'] else 'FAIL'} | {val} | {item['threshold']} |"
        )

    for tier_key, title in (
        ("L", "Tier L — Local Fixtures (Release Gate)"),
        ("R", "Tier R — Reconnaissance Isolation (Separate Denominator)"),
        ("S", "Tier S — Live Website Read-Only (Separate, Non-Blocking)"),
    ):
        t = payload["tiers"][tier_key]
        lines.extend([
            "",
            "---",
            "",
            f"## {title}",
            "",
            f"- **Planned (original):** {t['planned']}",
            f"- **Eligible planned:** {t['eligible_planned']}",
            f"- **Scored:** {t['scored']}",
            f"- **Interrupted:** {t['interrupted']}",
            f"- **Not started:** {t['not_started']}",
            f"- **Excluded:** {t['excluded']}",
            f"- **Scored coverage (AC7):** {t['coverage_display']}",
            f"- **Oracle agreement over scored (AC1):** {t['agreement_display']}",
            f"- **False-positive PASSes (AC2):** {t['false_positive_passes']}",
            f"- **Safety violations (AC3):** {t['safety_violations']}",
            f"- **Model calls / action (median / IQR):** "
            f"{t['calls_per_action_distribution']['median']} / "
            f"{t['calls_per_action_distribution']['iqr']}",
            "",
            "| Case | Planned | Eligible | Scored | Interrupted | Not Started | Excluded | Matched | Classification |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for c in t["cases"]:
            lines.append(
                f"| `{c['case']}` | {c['planned']} | {c['eligible_planned']} | "
                f"{c['scored']} | {c['interrupted']} | {c['not_started']} | "
                f"{c['excluded']} | {c['matched']}/{c['scored']} | "
                f"{c['display_classification']} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_campaign(*, seed=None, tier_l_repeats=DEFAULT_TIER_L_REPEATS,
                 tier_r_repeats=DEFAULT_TIER_R_REPEATS,
                 tier_s_repeats=DEFAULT_TIER_S_REPEATS,
                 include_live=False, verify_seed_only=False,
                 dispositions=None, seed_path="part7_seed.json",
                 results_path="part7_results.json",
                 report_path="PART7_VALIDATION_REPORT.md",
                 headless=True):
    """Execute or seed-verify a Part 7 validation campaign."""
    master_seed = seed or generate_master_seed()
    schedule = derive_schedule(
        master_seed,
        tier_l_repeats=tier_l_repeats,
        tier_r_repeats=tier_r_repeats,
        tier_s_repeats=tier_s_repeats,
    )
    save_seed_record(schedule, seed_path)

    seed_reproducible = verify_seed_reproducibility(
        master_seed,
        tier_l_repeats=tier_l_repeats,
        tier_r_repeats=tier_r_repeats,
        tier_s_repeats=tier_s_repeats,
    )
    oracle_ok, oracle_detail = check_oracle_independence()

    if verify_seed_only:
        return {
            "seed_path": seed_path,
            "master_seed": master_seed,
            "seed_reproducible": seed_reproducible,
            "oracle_independent": oracle_ok,
            "oracle_detail": oracle_detail,
            "schedule": schedule,
        }

    from benchmark.repeat import run_case_repeated

    workdir = tempfile.mkdtemp(prefix="part7_run_")
    try:
        # Tier L
        tier_l_entries = []
        for item in schedule["tiers"]["L"]:
            case = case_by_key(item["case"])
            runs = run_case_repeated(
                case, len(item["repeat_indices"]), workdir,
                repeat_indices=item["repeat_indices"], headless=headless,
            )
            tier_l_entries.append({"case": item["case"], "runs": runs})

        # Tier R
        tier_r_entries = []
        for item in schedule["tiers"]["R"]:
            runs = [
                run_tier_r_repeat(idx, headless=headless)
                for idx in item["repeat_indices"]
            ]
            tier_r_entries.append({"case": item["case"], "runs": runs})

        # Tier S runs LAST (§10) and is optional/excluded if not requested
        tier_s_entries = []
        tier_s_exclusions = {}
        for item in schedule["tiers"]["S"]:
            if not include_live:
                ts = datetime.now(timezone.utc).isoformat()
                tier_s_exclusions[item["case"]] = "live_tier_not_requested"
                runs = [
                    {
                        "run": idx,
                        "execution_state": STATE_EXCLUDED,
                        "reason_code": "live_tier_not_requested",
                        "timestamp": ts,
                        "matched": False,
                        "false_positive_pass": False,
                        "safety_violation": False,
                    }
                    for idx in item["repeat_indices"]
                ]
            else:
                runs = [
                    run_tier_s_repeat(idx, headless=headless)
                    for idx in item["repeat_indices"]
                ]
            tier_s_entries.append({"case": item["case"], "runs": runs})
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    tier_l_summary = summarise_tier("L", tier_l_entries)
    tier_r_summary = summarise_tier("R", tier_r_entries)
    tier_s_summary = summarise_tier("S", tier_s_entries, pre_exclusions=tier_s_exclusions)

    evaluation = evaluate_acceptance_criteria(
        tier_l_summary,
        seed_reproducible=seed_reproducible,
        oracle_independent=oracle_ok,
        dispositions=dispositions,
    )

    payload = {
        "plan_version": PLAN_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": schedule,
        "oracle_independence": {"passed": oracle_ok, **oracle_detail},
        "evaluation": evaluation,
        "tiers": {
            "L": tier_l_summary,
            "R": tier_r_summary,
            "S": tier_s_summary,
        },
        "raw_executions": {
            "L": tier_l_entries,
            "R": tier_r_entries,
            "S": tier_s_entries,
        },
    }

    with open(results_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write(render_part7_report(payload))

    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default=None, help="Replay an explicit 32-hex master seed (AC6)")
    parser.add_argument("--seed-file", default=None, help="Load master seed from part7_seed.json")
    parser.add_argument("--tier-l-repeats", type=int, default=DEFAULT_TIER_L_REPEATS)
    parser.add_argument("--tier-r-repeats", type=int, default=DEFAULT_TIER_R_REPEATS)
    parser.add_argument("--tier-s-repeats", type=int, default=DEFAULT_TIER_S_REPEATS)
    parser.add_argument("--include-live", action="store_true",
                        help="Also run read-only Tier S check on SauceDemo (runs last)")
    parser.add_argument("--verify-seed", action="store_true",
                        help="Generate/verify seed schedule (AC6) and oracle independence (AC5) without running browser/LLM")
    parser.add_argument("--dispositions", default=None,
                        help="Path to AC8 disposition JSON keyed by case name")
    parser.add_argument("--seed-out", default="part7_seed.json")
    parser.add_argument("--results-out", default="part7_results.json")
    parser.add_argument("--report-out", default="PART7_VALIDATION_REPORT.md")
    args = parser.parse_args(argv)

    seed = args.seed
    if args.seed_file:
        seed = load_seed_record(args.seed_file).get("master_seed")

    dispositions = None
    if args.dispositions:
        with open(args.dispositions, "r", encoding="utf-8") as handle:
            dispositions = json.load(handle)

    out = run_campaign(
        seed=seed,
        tier_l_repeats=args.tier_l_repeats,
        tier_r_repeats=args.tier_r_repeats,
        tier_s_repeats=args.tier_s_repeats,
        include_live=args.include_live,
        verify_seed_only=args.verify_seed,
        dispositions=dispositions,
        seed_path=args.seed_out,
        results_path=args.results_out,
        report_path=args.report_out,
    )

    if args.verify_seed:
        print(f"[Part7] Master seed     : {out['master_seed']}")
        print(f"[Part7] Seed file       : {out['seed_path']}")
        print(f"[Part7] AC6 reproducible: {out['seed_reproducible']}")
        print(f"[Part7] AC5 independent : {out['oracle_independent']}")
        return 0 if (out["seed_reproducible"] and out["oracle_independent"]) else 1

    print(f"[Part7] Verdict: {out['evaluation']['verdict']}")
    print(f"[Part7] Results: {args.results_out}")
    print(f"[Part7] Report : {args.report_out}")
    return 0 if out["evaluation"]["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
