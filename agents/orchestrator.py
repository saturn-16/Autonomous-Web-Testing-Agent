"""Four-Agent Autonomous QA Orchestrator (Planner -> Navigator -> Auditor -> Reporter)."""

from __future__ import annotations

from agents.auditor import AuditorAgent
from agents.navigator import NavigatorAgent
from agents.planner import PlannerAgent, _normalize_url
from agents.reporter import ReporterAgent


async def run_autonomous_qa(*, url, goal="", max_steps=15, headless=False,
                            safety_mode="interactive", credentials=None,
                            llm_config=None, memory_dir="recon_memory",
                            max_recon_pages=4, on_event=None,
                            on_confirm=None, cancel_check=None,
                            stream_frames=False):
    """Run the full 4-agent pipeline against any target URL."""
    emit = on_event or (lambda evt: None)
    target_url = _normalize_url(url)

    planner = PlannerAgent(llm_config=llm_config, memory_dir=memory_dir)
    navigator = NavigatorAgent(llm_config=llm_config)
    auditor = AuditorAgent(llm_config=llm_config)
    reporter = ReporterAgent()

    # 1. Planner: load memory + cold site exploration + propose goals/subgoals
    emit({"type": "stage", "agent": "planner",
          "message": f"Exploring {target_url} and loading site memory..."})
    site_memory, memory_hints = planner.load_site_memory(target_url)
    snapshot = await planner.explore_site(
        target_url, max_pages=max_recon_pages, max_depth=1,
        headless=True, memory=site_memory,
    )
    plan = planner.propose_plan(
        snapshot, user_goal=goal, memory_hints=memory_hints
    )
    emit({
        "type": "plan_ready",
        "agent": "planner",
        "snapshot": snapshot,
        "memory_records": memory_hints.get("record_count", 0),
        "plan": plan,
    })

    # 2. Navigator: live browser perception, button analysis, smart actions, reflection
    emit({"type": "stage", "agent": "navigator",
          "message": f"Executing goal: {plan['goal']}"})
    nav_result = await navigator.run(
        url=target_url,
        goal=plan["goal"],
        subgoals=plan["subgoals"],
        max_steps=max_steps,
        headless=headless,
        safety_mode=safety_mode,
        credentials=credentials,
        on_event=emit,
        on_confirm=on_confirm,
        memory_hints=memory_hints,
        cancel_check=cancel_check,
        stream_frames=stream_frames,
    )

    # 3. Auditor: independent second-pass verification
    emit({"type": "stage", "agent": "auditor",
          "message": "Independently auditing final page and action trajectory..."})
    audit_result = auditor.audit(
        goal=plan["goal"],
        trajectory=nav_result["trajectory"],
        final_url=nav_result["final_url"],
        final_title=nav_result["final_title"],
        final_text=nav_result["final_text"],
        final_elements=nav_result["final_elements"],
        stopped_reason=nav_result["stopped_reason"],
    )
    emit({"type": "audit_complete", "agent": "auditor", "audit": audit_result})

    # 4. Reporter: persist cross-run learning + produce final summary
    emit({"type": "stage", "agent": "reporter",
          "message": "Saving cross-run site memory and assembling summary..."})
    mem_path = reporter.persist_learning(
        site_memory, goal=plan["goal"], audit_result=audit_result, nav_result=nav_result
    )
    summary = reporter.build_summary(
        url=target_url, plan=plan, nav_result=nav_result,
        audit_result=audit_result, memory_path=mem_path, snapshot=snapshot,
    )
    emit({"type": "run_complete", "agent": "reporter", "summary": summary})
    return summary
