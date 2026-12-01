"""Agent 04 — Reporter & Persistent Cross-Run Memory.

Records verified run outcomes and failure points back into `SiteMemory`
(`recon_memory/`, git-ignored, secret-refusing) so subsequent runs on the
same site start smarter, and assembles a concise structured summary.
"""

from __future__ import annotations

from datetime import datetime, timezone

from reconnaissance import (
    CONFIDENCE_CONFIRMED,
    CONFIDENCE_LIKELY,
    MEM_FAILURE_POINT,
    MEM_OUTCOME,
)


class ReporterAgent:
    """Persists site learning into SiteMemory and builds the final summary."""

    def persist_learning(self, site_memory, *, goal, audit_result, nav_result):
        """Store non-sensitive outcome & failure facts for future runs."""
        if site_memory is None or not getattr(site_memory, "enabled", False):
            return None

        verdict = audit_result.get("verdict", "UNVERIFIABLE")
        executed_actions = [
            t.get("action")
            for t in (nav_result.get("trajectory") or [])
            if t.get("executed")
        ]
        summary_key = f"goal:{abs(hash(goal)) % 1000000}"
        site_memory.remember(
            summary_key,
            {
                "goal": goal[:180],
                "verdict": verdict,
                "actions": executed_actions[:12],
                "final_url": nav_result.get("final_url", ""),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            kind=MEM_OUTCOME,
            confidence=(CONFIDENCE_CONFIRMED if verdict == "PASS" else CONFIDENCE_LIKELY),
            source_url=nav_result.get("final_url", ""),
        )

        for step in nav_result.get("trajectory") or []:
            if not step.get("executed") and step.get("error"):
                act = str(step.get("action") or "unknown")
                site_memory.remember(
                    f"fail:{act[:40]}",
                    {"action": act, "error": str(step.get("error"))[:180]},
                    kind=MEM_FAILURE_POINT,
                    confidence=CONFIDENCE_LIKELY,
                    source_url=nav_result.get("final_url", ""),
                )

        return site_memory.save()

    def build_summary(self, *, url, plan, nav_result, audit_result, memory_path=None):
        trajectory = nav_result.get("trajectory") or []
        executed = [t for t in trajectory if t.get("executed")]
        return {
            "url": url,
            "goal": plan.get("goal", ""),
            "subgoals": plan.get("subgoals") or [],
            "verdict": audit_result.get("verdict", "UNVERIFIABLE"),
            "confidence": audit_result.get("confidence", 0.0),
            "explanation": audit_result.get("explanation", ""),
            "evidence": audit_result.get("evidence") or [],
            "issues_found": audit_result.get("issues_found") or [],
            "actions_executed": len(executed),
            "total_steps": len(trajectory),
            "reflections": nav_result.get("reflections") or [],
            "final_url": nav_result.get("final_url", url),
            "stopped_reason": nav_result.get("stopped_reason", ""),
            "memory_saved_to": memory_path,
        }
