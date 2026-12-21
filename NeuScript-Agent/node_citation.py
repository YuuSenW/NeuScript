"""Annotate the manuscript and persist only the references cited in the text."""
import re
from state import PaperState
from AgentTool import persistence
from AgentTool.citation_annotator import annotate_section_relaxed, verify_citations


def citation_node(state: PaperState, state_file: str, engine):
    """Load saved sections, annotate eligible passages, and renumber citations in order of first use."""
    print(f"\n{'=' * 60}")
    print(">>> [Node] Global Citation Tagging")
    print(f"{'=' * 60}")

    paper_state = persistence.load_state(state_file)
    sections = paper_state.get("sections", {})

    def _to_text(val, no_headers: bool = False):
        """Convert subsection dictionaries or legacy strings to prose and remove stale citation markers."""
        if isinstance(val, dict):
            if no_headers:
                return "\n\n".join(str(v) for k, v in val.items() if v)
            return "\n\n".join(f"### {k}\n{v}" for k, v in val.items() if v)
        text = val or ""
        # Remove old citation markers before annotating again.
        text = re.sub(r'\??\s?\[\d+(?:\s*,\s*\d+)*\]', '', text)
        return text

    intro_text = _to_text(sections.get("Introduction", ""), no_headers=True)
    methods_text = _to_text(sections.get("Methods", ""))
    results_text = _to_text(sections.get("Results", ""))
    discussion_text = _to_text(sections.get("Discussion", ""))
    abstract_text = _to_text(sections.get("Abstract", ""))
    title_text = _to_text(sections.get("Title", ""))

    all_refs = persistence.get_references(state_file)
    if not all_refs:
        no_ref_draft = (
            (f"### TITLE ###\n\n{title_text}\n\n" if title_text.strip() else "") +
            (f"### ABSTRACT ###\n\n{abstract_text}\n\n" if abstract_text.strip() else "") +
            f"### INTRODUCTION ###\n\n{intro_text}\n\n"
            f"### METHODS ###\n\n{methods_text}\n\n"
            f"### RESULTS ###\n\n{results_text}\n\n"
            f"### DISCUSSION ###\n\n{discussion_text}"
        )
        print("--- No references to tag.")
        persistence.save_final(no_ref_draft, [], state_file)
        persistence.set_flag("citation_done", True, state_file)
        return {"final_manuscript": no_ref_draft, "final_references": [], "citation_done": True}

    # Results report the current study and receive no literature citations.
    sec_order = [
        ("INTRODUCTION", "Introduction", intro_text),
        ("METHODS", "Methods", methods_text),
        ("DISCUSSION", "Discussion", discussion_text),
    ]

    def _parse_subs(text):
        """Split '### Name\\ntext\\n\\n### Name2\\ntext2' into [(name, text), ...]."""
        if not text.strip():
            return []
        blocks = re.split(r'\n(?=###\s)', text.strip())
        result = []
        for block in blocks:
            block = block.strip()
            if not block:
                continue
            if block.startswith("### "):
                lines = block.split("\n", 1)
                name = lines[0][4:].strip()
                content = lines[1].strip() if len(lines) > 1 else ""
                result.append((name, content))
            else:
                result.append(("Body", block))
        return result

    def _reassemble_subs(subs):
        return "\n\n".join(f"### {name}\n{text}" for name, text in subs)

    print(f"--- [Cite] Stage 1: DeepSeek-Flash citation annotation with {len(all_refs)} references "
          f"across Introduction, Methods, Discussion (Results excluded) ...")

    ref_usage = {}  # {ref_id: count}, tracked across sections (max 2 per ref)
    annotated_secs = {}

    for header, sec_name, sec_text in sec_order:
        if not sec_text.strip():
            annotated_secs[sec_name] = sec_text
            continue

        subs = _parse_subs(sec_text)
        annotated_subs = []
        for sub_name, sub_text in subs:
            if not sub_text.strip():
                annotated_subs.append((sub_name, sub_text))
                continue
            print(f"--- [CiteAnnotator-S1] {sec_name}/{sub_name} ({len(sub_text.split())} words)")
            annotated, ref_usage = annotate_section_relaxed(sub_text, all_refs, engine, ref_usage)
            annotated_subs.append((sub_name, annotated))

        annotated_secs[sec_name] = _reassemble_subs(annotated_subs)

    cited_citable = (
        f"### INTRODUCTION ###\n\n{annotated_secs['Introduction']}\n\n"
        f"### METHODS ###\n\n{annotated_secs['Methods']}\n\n"
        f"### DISCUSSION ###\n\n{annotated_secs['Discussion']}"
    )

    # ---- Stage 2: DeepSeek-Pro verifies all citations ----
    print(f"\n--- [Cite] Stage 2: DeepSeek-Pro citation verification ...")
    cited_citable = verify_citations(cited_citable, all_refs)

    # Collect unique IDs in order of appearance, including grouped references.
    found_ids_raw = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", cited_citable)
    used_ids_ordered = []
    for fid_str in found_ids_raw:
        for num in re.split(r'\s*,\s*', fid_str):
            val = int(num)
            if val not in used_ids_ordered and 1 <= val <= len(all_refs):
                used_ids_ordered.append(val)

    id_map = {old: new for new, old in enumerate(used_ids_ordered, 1)}

    def reindex(match):
        """Renumber single and grouped citations, discarding unknown reference IDs."""
        ids_str = match.group(1)
        ids = re.split(r'\s*,\s*', ids_str)
        new_ids = []
        for sid in ids:
            old_id = int(sid)
            if old_id in id_map:
                new_ids.append(str(id_map[old_id]))
        if new_ids:
            return "[" + ",".join(new_ids) + "]"
        else:
            return ""  # No valid IDs remain.

    cited_citable_reindexed = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", reindex, cited_citable)

    sec_header_re = r'\n?### (INTRODUCTION|METHODS|DISCUSSION) ###\s*\n'
    cited_sec_parts = re.split(sec_header_re, cited_citable_reindexed)
    for i in range(1, len(cited_sec_parts), 2):
        sec_name = cited_sec_parts[i].strip().title()  # "INTRODUCTION" → "Introduction"
        sec_cited_text = cited_sec_parts[i + 1].strip()
        if sec_name in sections:
            sections[sec_name] = sec_cited_text
    paper_state["sections"] = sections
    persistence.save_state(paper_state, state_file)

    # Reassemble the annotated sections with the original Results.
    results_header = "### RESULTS ###"
    cited_parts = cited_citable_reindexed.split("### DISCUSSION ###")
    if len(cited_parts) == 2:
        full_draft = (
            f"{cited_parts[0].rstrip()}\n\n"
            f"{results_header}\n\n{results_text}\n\n"
            f"### DISCUSSION ###\n{cited_parts[1].lstrip()}"
        )
    else:
        full_draft = (
            f"{cited_citable_reindexed.rstrip()}\n\n"
            f"{results_header}\n\n{results_text}"
        )

    front_matter = ""
    if title_text.strip():
        front_matter += f"### TITLE ###\n\n{title_text.strip()}\n\n"
    if abstract_text.strip():
        front_matter += f"### ABSTRACT ###\n\n{abstract_text.strip()}\n\n"
    if front_matter:
        full_draft = front_matter + full_draft

    final_prose = full_draft
    final_ref_list = [all_refs[old_id - 1] for old_id in used_ids_ordered]

    # Remove stray citation placeholders.
    n_count = len(re.findall(r'\[[Nn]\]', final_prose))
    if n_count > 0:
        final_prose = re.sub(r'\s?\[[Nn](?:\s*,\s*[Nn])*\]', '', final_prose)
        print(f"--- Stripped {n_count} residual [N] placeholder(s) from final output.")

    if final_ref_list:
        ref_lines = ["\n\n### REFERENCES ###\n"]
        for i, ref in enumerate(final_ref_list):
            ref_lines.append(f"[{i + 1}] {ref.get('title', '')}")
        final_prose += "\n".join(ref_lines)

    # Save only references that appear in the final text.
    persistence.save_final(final_prose, final_ref_list, state_file)
    persistence.set_flag("citation_done", True, state_file)

    print(f"--- Final references: {len(final_ref_list)} unique citations (saved to {state_file})")
    return {
        "final_manuscript": final_prose,
        "final_references": final_ref_list,
        "citation_done": True,
    }
