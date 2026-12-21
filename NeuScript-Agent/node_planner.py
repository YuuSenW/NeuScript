"""
Narrative Planner Node — generates a global structured outline before any writing begins.

The plan ensures cross-section coherence:
  - Discussion references exact statistics from Results
  - Introduction's Related Work and Discussion discuss the same literature themes
  - Methods/Results boundaries are explicit (no interpretation in Results)
  - Hypothesis framing is consistent across sections

The plan is persisted to paper_state.json and injected into every section's writing prompt.
"""

from state import PaperState
import config
from AgentTool import persistence


def make_planner_node(state_file: str):
    """
    Factory that returns a LangGraph node function for narrative planning.

    Node signature: (state: PaperState, engine) -> dict
    """

    def planner_node(state: PaperState, engine):
        # Reuse the plan saved during the first phase.
        existing = state.get("narrative_plan", "")
        if existing.strip():
            print(">>> [Planner] Narrative Plan already exists, skipping generation.")
            return {}

        print("=" * 60)
        print(">>> [Node] Narrative Planner — generating global outline")
        print("=" * 60)

        raw_input = state.get("raw_input", "")
        safe_input = raw_input.replace("{", "{{").replace("}", "}}")

        # Select Results roles for this study design.
        results_type = config.DEFAULT_RESULTS_TYPE
        try:
            import json
            with open(config.USER_INPUT_FILE, "r", encoding="utf-8") as f:
                ui = json.load(f)
            results_type = ui.get("paper_config", {}).get(
                "results_type", config.DEFAULT_RESULTS_TYPE
            )
        except Exception:
            pass
        preset = config.RESULTS_PRESETS.get(
            results_type, config.RESULTS_PRESETS[config.DEFAULT_RESULTS_TYPE]
        )
        active_subs = preset["subsections"]
        role_lines = []
        for i, sub in enumerate(active_subs):
            role_text = config.RESULTS_SUBSECTION_ROLES.get(sub, "")
            if role_text:
                role_lines.append(
                    f"     {chr(97 + i)}) {sub}: {role_text}"
                )
        results_roles_block = "\n".join(role_lines)

        system_prompt = config.NARRATIVE_PLANNER_PROMPT.format(
            results_subsection_roles=results_roles_block,
        )

        user_prompt = f"""RAW EXPERIMENTAL DATA:
{safe_input}

Generate the Narrative Plan for this paper:"""

        chain = engine.build_chain(
            system_prompt=system_prompt,
            user_prompt_template=user_prompt,
        )

        raw_plan = engine.invoke(chain, {})
        plan = engine.clean_plan_output(raw_plan)

        print("--- Narrative Plan ---")
        print(plan)
        print("--- End Plan ---")

        persistence.save_narrative_plan(plan, state_file)
        print(f">>> [Planner] Plan saved to {state_file}")

        return {"narrative_plan": plan}

    planner_node.__name__ = "planner_node"
    return planner_node
