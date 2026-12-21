"""Plan, draft, annotate, and typeset a cognitive neuroscience manuscript."""
import os
import sys
import io
import json
import datetime
from functools import partial

# Force UTF-8 output on Windows (prevents UnicodeEncodeError in GBK terminals)
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from langgraph.graph import StateGraph, END
from langchain_community.embeddings import HuggingFaceEmbeddings

from state import PaperState
from AgentTool.llm_engine import AcademicLLMEngine
from AgentTool.rag_engine import RAGEngine
from AgentTool import persistence
from node_planner import make_planner_node
from node_writer import make_section_writer
from node_citation import citation_node
from node_composer import composer_node
import config

os.environ["OMP_NUM_THREADS"] = "1"


def load_raw_input(filepath: str) -> str:
    if not os.path.exists(filepath):
        print(f">>> [WARNING] User input file not found: {filepath}")
        return ""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw = data.get("raw_input", "")
    if not raw:
        print(">>> Provide a nonempty raw_input string in the study JSON file.")
        return ""
    return raw


def load_paper_config(filepath: str) -> dict:
    if not os.path.exists(filepath):
        return {}
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("paper_config", {})


def apply_results_preset(results_type: str):
    preset = config.RESULTS_PRESETS.get(results_type)
    if preset is None:
        print(f">>> [WARNING] Unknown results_type '{results_type}', "
              f"falling back to '{config.DEFAULT_RESULTS_TYPE}'")
        preset = config.RESULTS_PRESETS[config.DEFAULT_RESULTS_TYPE]

    subsections = preset["subsections"]
    config.SECTIONS_CONFIG["Results"]["subsections"] = subsections

    directives = {}
    for sub in subsections:
        if sub in config.RESULTS_SECTION_DIRECTIVES:
            directives[sub] = config.RESULTS_SECTION_DIRECTIVES[sub]
        else:
            print(f">>> [WARNING] No directive found for Results subsection '{sub}'")
    config.SECTION_DIRECTIVES["Results"] = directives

    print(f">>> Results preset: '{results_type}' -> subsections: {subsections}")


# ── Phase 1: Narrative Planner (standalone, before graph) ─────

def run_planner(raw_input: str, state_file: str):
    """Generate Narrative Plan with a dedicated model load, then release GPU memory."""
    print("=" * 60)
    print(">>> Phase 1: Narrative Planner")
    print(f">>> Loading model with max_new_tokens={config.NARRATIVE_PLANNER_MAX_NEW_TOKENS}")
    print("=" * 60)

    engine = AcademicLLMEngine()
    engine.load_model(max_new_tokens=config.NARRATIVE_PLANNER_MAX_NEW_TOKENS)

    planner_node_fn = make_planner_node(state_file)
    planner_node_fn({"raw_input": raw_input, "narrative_plan": ""}, engine)

    engine.unload_model()
    print(">>> Phase 1 complete.\n")


# ── Phase 2: Graph-based section writing ──────────────────────

def build_graph(pending_sections: list, state_file: str, engine, rag_engine):
    """Build LangGraph workflow: Planner(skip) → Writing → Citation."""
    print("=" * 60)
    print(">>> Phase 2: Section Writing Pipeline")
    print(f">>> Backend: DeepSeek / Qwen3")
    print(f">>> State file: {state_file}")
    print("=" * 60)

    workflow = StateGraph(PaperState)

    # Narrative Planner — skips if plan already exists (from Phase 1)
    workflow.add_node(
        "planner",
        partial(make_planner_node(state_file), engine=engine),
    )

    for sec in pending_sections:
        workflow.add_node(
            f"{sec.lower()}_agent",
            partial(make_section_writer(sec, state_file), engine=engine, rag_engine=rag_engine),
        )

    workflow.add_node(
        "citation_agent",
        partial(citation_node, state_file=state_file, engine=engine),
    )

    workflow.add_node(
        "composer_agent",
        partial(composer_node, author=config.AUTHOR_NAME),
    )

    workflow.set_entry_point("planner")

    if pending_sections:
        workflow.add_edge("planner", f"{pending_sections[0].lower()}_agent")
        for i in range(len(pending_sections) - 1):
            workflow.add_edge(
                f"{pending_sections[i].lower()}_agent",
                f"{pending_sections[i + 1].lower()}_agent",
            )
        workflow.add_edge(f"{pending_sections[-1].lower()}_agent", "citation_agent")
    else:
        workflow.add_edge("planner", "citation_agent")

    workflow.add_edge("citation_agent", "composer_agent")
    workflow.add_edge("composer_agent", END)

    return workflow.compile()


# ── Main entry point ──────────────────────────────────────────

def run():
    start_time = datetime.datetime.now()

    os.makedirs(config.RESULT_DIR, exist_ok=True)

    state_file = config.STATE_FILE

    raw_input = load_raw_input(config.USER_INPUT_FILE)
    if not raw_input:
        return

    # Apply results_type preset
    paper_config = load_paper_config(config.USER_INPUT_FILE)
    results_type = paper_config.get("results_type", config.DEFAULT_RESULTS_TYPE)
    apply_results_preset(results_type)

    # Checkpoint/resume detection
    pending = persistence.get_pending_sections(state_file)
    paper_state = persistence.load_state(state_file)
    existing_plan = persistence.get_narrative_plan(state_file)

    if not existing_plan:
        if config.ABLATION.get("narrative_planning", True):
            # Phase 1: Generate Narrative Plan (dedicated model load)
            run_planner(raw_input, state_file)
        else:
            print(">>> [ABLATION] Narrative Planning disabled, skipping Phase 1.")
            # Keep a valid plan field when planning is disabled.
            persistence.save_narrative_plan(
                "Narrative Planning disabled for ablation study.", state_file
            )
    else:
        print(">>> [Phase 1] Narrative Plan already exists, skipping.")
        print(f">>> Plan preview: {existing_plan[:200]}...")

    if not pending and paper_state.get("citation_done"):
        if paper_state.get("pdf_path", "").strip():
            print(">>> All sections + citation + PDF already complete. Nothing to do.")
            return
        # Resume at composition if citations are complete.
        print(">>> All sections + citation complete. Running composer only ...")
        result = composer_node({"sections": paper_state.get("sections", {})})
        elapsed = datetime.datetime.now() - start_time
        print(f"\n>>> Done. Total time: {elapsed}")
        print(f">>> PDF: {result.get('pdf_path', '')}")
        print(f">>> .tex: {result.get('tex_path', '')}")
        return

    if not pending:
        print(">>> All sections complete. Running citation + composer ...")

    print(f">>> Completed sections: {list(paper_state.get('sections', {}).keys())}")
    print(f">>> Pending sections: {pending if pending else '(none — citation only)'}")

    print(f"\n>>> Phase 2: Loading model with max_new_tokens={config.LLM_PARAMS['max_new_tokens']}")
    engine = AcademicLLMEngine()
    engine.load_model()

    if pending:
        if config.EMBEDDING_PATH == "Your path":
            raise ValueError("Set EMBEDDING_PATH to the embedding model directory.")
        embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_PATH)
        embeddings.client.max_seq_length = config.EMBEDDING_MAX_SEQ_LEN
        rag_engine = RAGEngine(embeddings)
    else:
        rag_engine = None

    app = build_graph(pending, state_file, engine, rag_engine)

    initial_state = {
        "raw_input": raw_input,
        "sections_to_do": {
            name: config.SECTIONS_CONFIG[name]["subsections"]
            for name in (pending if pending else ["Methods"])
        },
        "sections": paper_state.get("sections", {}),
        "global_potential_refs": paper_state.get("references", []),
        "narrative_plan": persistence.get_narrative_plan(state_file),
        "final_manuscript": "",
        "final_references": [],
    }

    print("\n>>> [Pipeline] Starting LangGraph academic writing flow ...")
    final_state = app.invoke(initial_state)

    # Output
    tex_path = final_state.get("tex_path", "")
    pdf_path = final_state.get("pdf_path", "")

    elapsed = datetime.datetime.now() - start_time
    print(f"\n>>> Done. Total time: {elapsed}")
    if pdf_path:
        print(f">>> PDF: {pdf_path}")
    if tex_path:
        print(f">>> .tex: {tex_path}")
    print(f">>> State: {state_file}")


if __name__ == "__main__":
    run()
