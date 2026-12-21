"""Render the saved manuscript as LaTeX and compile it to PDF."""

import os
import config
from AgentTool import persistence
from AgentTool.latex_composer import compose_latex


def composer_node(state: dict, author: str = "Author Name") -> dict:
    """Write the LaTeX source and PDF to the configured output directory."""
    state_file = config.STATE_FILE

    os.makedirs(config.RESULT_DIR, exist_ok=True)

    paper_state = persistence.load_state(state_file)
    sections = paper_state.get("sections", {})

    if not sections:
        print(">>> [Composer] No sections found. Skipping LaTeX/PDF generation.")
        return state

    print("=" * 60)
    print(">>> [Composer] Generating LaTeX & PDF ...")
    print("=" * 60)

    tex_path, pdf_path = compose_latex(
        state_file,
        output_dir=config.RESULT_DIR,
        author=author,
    )

    state["tex_path"] = tex_path
    state["pdf_path"] = pdf_path

    print(f">>> [Composer] Done.\n  .tex: {tex_path}\n  .pdf: {pdf_path}")
    return state
