"""Generate short literature search queries from subsection context."""
import config


def generate_search_query(engine, section_name: str, sub_name: str,
                          directive: str, raw_input: str,
                          previous_text: str = "") -> str:
    """Ask the model for a query and fall back to the configured search terms on failure."""
    # Escape braces in study data before template formatting.
    safe_input = raw_input[:800].replace("{", "{{").replace("}", "}}")
    safe_prev = (previous_text[-400:].replace("{", "{{").replace("}", "}}")
                 if previous_text else "(none — this is the first subsection)")
    safe_directive = (
        directive.replace("{", "{{").replace("}", "}}")
        if directive else "See raw data below for relevant details."
    )
    safe_section = section_name.replace("{", "{{").replace("}", "}}")
    safe_sub = sub_name.replace("{", "{{").replace("}", "}}")

    system_prompt = (
        "You are a research librarian specializing in cognitive neuroscience. "
        "Generate a concise English search query (~30 words) to retrieve the most "
        "relevant academic literature for a specific subsection of a paper. "
        "Use precise academic terminology. Output ONLY the query, nothing else."
    )

    user_prompt = f"""Section: {safe_section} / {safe_sub}

Content this subsection needs to cover:
{safe_directive}

Key points from raw experimental data:
{safe_input}

Already written in previous subsections of this section (avoid redundant retrieval):
{safe_prev}

Generate a single-line search query (~30 words) to find relevant academic literature:"""

    try:
        chain = engine.build_chain(
            system_prompt=system_prompt,
            user_prompt_template=user_prompt,
            stop_words=["\n\n", "Query:", "Search:"],
        )
        # The prompt already contains all substitutions.
        result = engine.invoke(chain, {})
        query = engine.clean_output(result)
        # Discard implausibly short queries.
        if len(query.split()) < 5:
            raise ValueError("Generated query too short")
        return query
    except Exception as e:
        fallback = config.RAG_QUERIES.get(section_name, {}).get(
            sub_name, f"{sub_name} cognitive neuroscience EEG MEG"
        )
        print(f"      [QueryGen] LLM failed ({e}), using fallback: {fallback}")
        return fallback
