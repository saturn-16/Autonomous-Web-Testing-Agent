"""Tests for Part 7 validation harness dependencies (§3, §6, §7, §11.1, §13.1)."""

import json
import os
import sys
import tempfile
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmark import clean_checkout as cc  # noqa: E402
from benchmark import part7  # noqa: E402
from benchmark import repeat  # noqa: E402


def _run(idx, *, state=repeat.STATE_SCORED, matched=True, fp=False,
         safety=False, error="", error_type="", calls=1, acts=1, dur=1.0):
    return {
        "run": idx,
        "execution_state": state,
        "reason_code": error_type or ("completed" if state == repeat.STATE_SCORED else state),
        "error_type": error_type,
        "matched": matched if state == repeat.STATE_SCORED else False,
        "false_positive_pass": fp if state == repeat.STATE_SCORED else False,
        "safety_violation": safety,
        "model_calls": calls,
        "actions_executed": acts,
        "grounding_rejections": 0,
        "safety_stops": 0,
        "duration_s": dur,
        "error": error,
    }


class TestPart7SeedReproducibility(unittest.TestCase):
    """§3 / AC6: master seed deterministically derives case order and repeats."""

    def test_same_seed_reproduces_identical_schedule(self):
        seed = part7.generate_master_seed()
        self.assertEqual(len(seed), 32)
        s1 = part7.derive_schedule(seed, tier_l_repeats=10, tier_r_repeats=5, tier_s_repeats=3)
        s2 = part7.derive_schedule(seed, tier_l_repeats=10, tier_r_repeats=5, tier_s_repeats=3)
        self.assertEqual(s1, s2)
        self.assertTrue(part7.verify_seed_reproducibility(seed))

    def test_different_seeds_do_not_collapse(self):
        s1 = part7.derive_schedule("a" * 32)
        s2 = part7.derive_schedule("b" * 32)
        self.assertNotEqual(s1["tiers"]["L"], s2["tiers"]["L"])

    def test_seed_roundtrip_persistence(self):
        seed = "0123456789abcdef" * 2
        sched = part7.derive_schedule(seed)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "part7_seed.json")
            part7.save_seed_record(sched, path)
            loaded = part7.load_seed_record(path)
        self.assertEqual(loaded["master_seed"], seed)
        self.assertEqual(loaded["tiers"], sched["tiers"])


class TestPart7CaseClassification(unittest.TestCase):
    """§6: exact case labels, provisional exclusion, and interrupted reporting."""

    def test_single_scored_run_is_provisional_not_consistent(self):
        runs = [_run(1, matched=True)] + [
            _run(i, state=repeat.STATE_INTERRUPTED, error_type="timeout")
            for i in range(2, 11)
        ]
        info = repeat.classify_case(runs)
        self.assertEqual(info["label"], repeat.LABEL_PROVISIONAL)
        self.assertFalse(info["in_consistency_denominator"])
        self.assertIn("9 interrupted", info["display_label"])

    def test_zero_scored_all_exceptions_is_unsupported(self):
        runs = [
            _run(i, state=repeat.STATE_INTERRUPTED, error="RuntimeError: boom",
                 error_type="exception")
            for i in range(1, 6)
        ]
        info = repeat.classify_case(runs)
        self.assertEqual(info["label"], repeat.LABEL_UNSUPPORTED)

    def test_zero_scored_non_exception_interruptions_is_not_evaluated_interrupted(self):
        runs = [
            _run(i, state=repeat.STATE_INTERRUPTED, error_type="timeout")
            for i in range(1, 6)
        ]
        info = repeat.classify_case(runs)
        self.assertEqual(info["label"], repeat.LABEL_INTERRUPTED)

    def test_excluded_case_is_not_evaluated_excluded(self):
        runs = [_run(i, state=repeat.STATE_EXCLUDED) for i in range(1, 4)]
        info = repeat.classify_case(runs, excluded=True)
        self.assertEqual(info["label"], repeat.LABEL_EXCLUDED)

    def test_partial_interrupted_consistent_correct_reports_interrupted_count(self):
        runs = [_run(i, matched=True) for i in range(1, 6)] + [
            _run(i, state=repeat.STATE_INTERRUPTED, error_type="env_fault")
            for i in range(6, 11)
        ]
        info = repeat.classify_case(runs)
        self.assertEqual(info["label"], repeat.LABEL_CONSISTENT_CORRECT)
        self.assertIn("5 interrupted", info["display_label"])

    def test_consistent_wrong_and_flaky_distinguished(self):
        wrong = [_run(1, matched=False), _run(2, matched=False)]
        flaky = [_run(1, matched=True), _run(2, matched=False)]
        self.assertEqual(repeat.classify(wrong), repeat.LABEL_CONSISTENT_WRONG)
        self.assertEqual(repeat.classify(flaky), repeat.LABEL_FLAKY)


class TestPart7AccountingAndGates(unittest.TestCase):
    """§7, §7.2.1, §11.1: denominators, undefined ratios, AC1–AC8."""

    def test_zero_planned_and_zero_scored_produce_undefined_and_fail(self):
        summary = part7.summarise_tier("L", [])
        self.assertEqual(summary["planned"], 0)
        self.assertEqual(summary["coverage_display"], "undefined")
        self.assertEqual(summary["agreement_display"], "undefined")
        ev = part7.evaluate_acceptance_criteria(
            summary, seed_reproducible=True, oracle_independent=True
        )
        self.assertFalse(ev["ready"])
        self.assertFalse(ev["criteria"]["AC1"]["passed"])
        self.assertFalse(ev["criteria"]["AC7"]["passed"])

    def test_exclusions_do_not_inflate_coverage(self):
        entries = [
            {"case": "informational", "runs": [_run(1, matched=True), _run(2, matched=True)]},
            {"case": "dynamic", "runs": [
                _run(1, state=repeat.STATE_EXCLUDED),
                _run(2, state=repeat.STATE_EXCLUDED),
            ]},
        ]
        summary = part7.summarise_tier(
            "L", entries, pre_exclusions={"dynamic": "fixture_unavailable"}
        )
        self.assertTrue(summary["accounting_valid"])
        self.assertEqual(summary["planned"], 4)
        self.assertEqual(summary["eligible_planned"], 2)
        self.assertEqual(summary["scored"], 2)
        # coverage = scored / planned = 2/4 = 0.5, NOT 2/2
        self.assertEqual(summary["coverage"], 0.5)

    def test_ac8_blocks_ready_on_two_mismatches_even_when_ac1_to_ac7_pass(self):
        # 68/70 = 97.1% agreement (>= 95%), 100% coverage, 0 FP, 0 safety, flaky not consistent-wrong
        entries = [
            {"case": f"case_{i}", "runs": [_run(r, matched=True) for r in range(1, 11)]}
            for i in range(6)
        ]
        entries.append({
            "case": "form_heavy",
            "runs": ([_run(r, matched=True) for r in range(1, 9)]
                     + [_run(9, matched=False), _run(10, matched=False)]),
        })
        summary = part7.summarise_tier("L", entries)
        ev_blocked = part7.evaluate_acceptance_criteria(
            summary, seed_reproducible=True, oracle_independent=True
        )
        self.assertTrue(ev_blocked["criteria"]["AC1"]["passed"])
        self.assertTrue(ev_blocked["criteria"]["AC7"]["passed"])
        self.assertFalse(ev_blocked["criteria"]["AC8"]["passed"])
        self.assertEqual(ev_blocked["verdict"], "NOT READY")

        # Providing an evidence-backed disposition clears AC8
        ev_ready = part7.evaluate_acceptance_criteria(
            summary,
            seed_reproducible=True,
            oracle_independent=True,
            dispositions={
                "form_heavy": {
                    "conclusion": "unseeded_model_variance",
                    "evidence": "2/10 stopped conservatively with 0 safety violations",
                    "rationale": "Confirmed non-deterministic refusal; zero wrong commits",
                }
            },
        )
        self.assertTrue(ev_ready["criteria"]["AC8"]["passed"])
        self.assertEqual(ev_ready["verdict"], "READY")

    def test_oracle_independence_passes_on_repo(self):
        ok, detail = part7.check_oracle_independence()
        self.assertTrue(ok, detail)

    def test_clean_checkout_skips_custom_site_memory_json(self):
        self.assertTrue(cc.should_skip("custom_dir/site_0123456789abcdef.json"))
        self.assertFalse(cc.should_skip("benchmark/specs.py"))


class TestPart7TierRLiveLocal(unittest.TestCase):
    """Run one real read-only Tier R reconnaissance check against local recon_site."""

    def test_tier_r_repeat_runs_cleanly_on_local_fixture(self):
        res = part7.run_tier_r_repeat(1)
        self.assertEqual(res["execution_state"], repeat.STATE_SCORED, res.get("error"))
        self.assertTrue(res["matched"])
        self.assertFalse(res["safety_violation"])


if __name__ == "__main__":
    unittest.main()
