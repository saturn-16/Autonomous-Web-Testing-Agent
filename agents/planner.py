"""Agent 01 — Planner.

Reads the target site once (via read-only reconnaissance) and loads persistent
per-site memory from prior runs. Proposes concrete, testable QA goals when no
goal is supplied by the user, and breaks any goal into observable subgoals.
"""

from __future__ import annotations

import json
import re
from urllib.parse import urlparse

import automation_engine as ae
from reconnaissance import (
    MEM_FAILURE_POINT,
    MEM_OUTCOME,
    MEM_PAGE_SUMMARY,
    ReconBudget,
    SiteMemory,
    run_reconnaissance,
)


def _normalize_url(url):
    url = (url or "").strip()
    if not url:
        return ""
    if "://" not in url and not url.startswith("file:"):
        import os
        if os.path.exists(url):
            return ae._resolve_file_url(url, os.getcwd())
        return "https://" + url
    return url


def _extract_json_object(text):
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return None
    raw = match.group(0)
    for candidate in (raw, ae._repair_json_text(raw)):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


class PlannerAgent:
    """Explores a site cold, recalls prior runs, and proposes goals/subgoals."""

    def __init__(self, *, llm_config=None, memory_dir="recon_memory"):
        self.llm_config = llm_config
        self.memory_dir = memory_dir

    def load_site_memory(self, url):
        mem = SiteMemory(url, directory=self.memory_dir, enabled=True)
        mem.load()
        outcomes = [
            {"key": r.key, "value": r.value, "freshness": state}
            for r, state in mem.recall(kind=MEM_OUTCOME)
        ]
        failures = [
            {"key": r.key, "value": r.value, "freshness": state}
            for r, state in mem.recall(kind=MEM_FAILURE_POINT)
        ]
        summaries = [
            {"key": r.key, "value": r.value, "freshness": state}
            for r, state in mem.recall(kind=MEM_PAGE_SUMMARY)
        ]
        return mem, {
            "outcomes": outcomes,
            "failures": failures,
            "summaries": summaries,
            "record_count": len(mem.records),
        }

    async def explore_site(self, url, *, max_pages=6, max_depth=1,
                           headless=True, memory=None):
        """Read-only reconnaissance pass inventorying pages, buttons, and forms."""
        target = _normalize_url(url)
        budget = ReconBudget(
            max_pages=max_pages,
            max_depth=max_depth,
            max_transitions=max(10, max_pages * 4),
            max_seconds=45,
        )
        graph, _ = await run_reconnaissance(
            target, budget=budget, headless=headless, memory=memory
        )
        gdict = graph.to_dict() if graph is not None else {"nodes": [], "edges": [], "stats": {}}
        nodes = gdict.get("nodes") or []
        controls = []
        forms = []
        pages = []
        for node in nodes:
            pages.append({
                "url": node.get("url", ""),
                "title": node.get("title", ""),
                "role": node.get("inferred_role") or "page",
                "labels": list(node.get("interactive_labels") or []),
            })
            for lbl in node.get("interactive_labels") or []:
                if lbl not in controls:
                    controls.append(lbl)
            for form in node.get("forms") or []:
                forms.append(form)

        return {
            "url": target,
            "origin": f"{urlparse(target).scheme}://{urlparse(target).netloc}",
            "pages": pages,
            "discovered_controls": controls,
            "forms": forms,
            "stats": gdict.get("stats") or {},
        }

    def propose_plan(self, site_snapshot, *, user_goal="", memory_hints=None):
        """Use the LLM to propose goals (when user_goal is empty) + subgoals."""
        pages_txt = "\n".join(
            f"- {p['url']} (title={p['title']!r}, role={p['role']}): "
            f"controls={p['labels'][:20]}"
            for p in (site_snapshot.get("pages") or [])[:6]
        ) or "- (single entry page)"
        forms_txt = json.dumps((site_snapshot.get("forms") or [])[:5], default=str)
        mem_txt = json.dumps(memory_hints or {}, default=str)[:900]

        if (user_goal or "").strip():
            task_instruction = (
                f"USER GOAL: {user_goal.strip()}\n"
                "Break this goal into 2 to 5 concrete, observable subgoals matching ONLY "
                "what the user requested (do not invent extra steps like checking an empty cart "
                "unless the user asked for it)."
            )
        else:
            task_instruction = (
                "The user did NOT write a test script or goal — only a URL.\n"
                "Propose 1 primary end-to-end QA test goal (and up to 2 alternative goals) "
                "that meaningfully exercises this site's visible buttons/forms/navigation, "
                "then break the primary goal into 2 to 5 concrete observable subgoals."
            )

        prompt = (
            "You are Agent 01 (Planner) of an autonomous web testing system.\n"
            f"TARGET URL: {site_snapshot.get('url')}\n\n"
            f"DISCOVERED PAGES & CLICKABLE CONTROLS:\n{pages_txt}\n\n"
            f"DISCOVERED FORMS:\n{forms_txt}\n\n"
            f"PAST RUN MEMORY FOR THIS SITE:\n{mem_txt}\n\n"
            f"{task_instruction}\n\n"
            "Respond with ONLY a raw JSON object:\n"
            '{"primary_goal": "<clear testable goal>", '
            '"alternative_goals": ["<goal 2>", "..."], '
            '"subgoals": ["<step 1>", "<step 2>"], '
            '"rationale": "<one short sentence explaining why these tests matter>"}'
        )

        parsed = None
        fallback_reason = ""
        for _attempt in range(2):
            try:
                raw = ae._invoke_llm_chat(prompt, llm_config=self.llm_config)
                parsed = _extract_json_object(raw)
                if parsed and isinstance(parsed.get("primary_goal"), str):
                    break
            except Exception as exc:
                fallback_reason = f"Planner LLM fallback ({type(exc).__name__}: {exc})"

        if parsed and isinstance(parsed.get("primary_goal"), str):
            primary = (user_goal or "").strip() or parsed["primary_goal"].strip()
            subgoals = [
                str(s).strip() for s in (parsed.get("subgoals") or [])
                if str(s).strip()
            ][:5]
            alternatives = [
                str(g).strip() for g in (parsed.get("alternative_goals") or [])
                if str(g).strip()
            ][:3]
            return {
                "goal": primary,
                "alternative_goals": alternatives,
                "subgoals": subgoals or [primary],
                "rationale": str(parsed.get("rationale") or fallback_reason or "Derived from live site controls."),
            }

        controls = site_snapshot.get("discovered_controls") or []
        default_goal = (user_goal or "").strip() or (
            f"Explore {site_snapshot.get('url')} and verify primary controls "
            f"({', '.join(controls[:3]) or 'navigation'}) respond properly."
        )
        return {
            "goal": default_goal,
            "alternative_goals": [],
            "subgoals": [default_goal],
            "rationale": fallback_reason or "Mechanical fallback plan from observed controls.",
        }
