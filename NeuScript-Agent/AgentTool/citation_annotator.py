"""
Citation Annotator — LLM-based citation marking.
Replaces embedding similarity matching with semantic reasoning:
"Does this reference genuinely provide evidence for this specific claim?"
"""

import re
from typing import List

import config


def _enforce_max_citations_per_sentence(text: str, max_n: int = 2) -> str:
    """Remove excess citations so no sentence has more than max_n individual ref IDs.
    Handles [N] and [N,M] formats. Keeps first max_n IDs, removes the rest.
    Also normalizes [N][M] → [N,M]."""
    # Normalize adjacent brackets: [N][M] → [N,M], [N][M][O] → [N,M,O]
    text = re.sub(r'\]\s*\[', ',', text)
    sentences = re.split(r'(?<=\.)(?=\s+\S)', text)
    result = []
    for sent in sentences:
        # Count individual IDs (split [N,M] into N, M)
        id_strs = re.findall(r'\[(\d+(?:\s*,\s*\d+)*)\]', sent)
        total_ids = sum(len(re.split(r'\s*,\s*', s)) for s in id_strs)
        if total_ids <= max_n:
            result.append(sent)
            continue
        # Keep only the first max_n individual IDs
        count = 0
        def _replace(m):
            nonlocal count
            ids_str = m.group(1)
            ids = re.split(r'\s*,\s*', ids_str)
            kept = []
            for rid in ids:
                count += 1
                if count <= max_n:
                    kept.append(rid)
            if not kept:
                return ''
            elif len(kept) == 1:
                return f'[{kept[0]}]'
            else:
                return '[' + ','.join(kept) + ']'
        cleaned = re.sub(r'\[(\d+(?:\s*,\s*\d+)*)\]', _replace, sent)
        cleaned = re.sub(r'\s{2,}', ' ', cleaned)
        result.append(cleaned)
    return ''.join(result)


# ── Prompt constants ──────────────────────────────────────────────

_CITATION_SYSTEM_PROMPT = """You are a citation annotator for academic manuscripts.
You do NOT write or modify text — your ONLY job is to insert [N] reference
markers after sentences that make claims genuinely supported by the available
references.

## WHEN TO CITE
Insert [N] ONLY when a sentence makes a SPECIFIC claim for which reference N
provides direct evidential or methodological support. Ask: "Would a reviewer
agree that reference N substantiates this exact claim?"

Good citations:
- "The aperiodic exponent tracks cortical E/I balance [2]" — ref [2] discusses this
- "Steeper exponents reflect stronger inhibitory drive [2]" — ref [2] makes this claim

## WHEN NOT TO CITE
Do NOT cite when:
- The sentence describes the CURRENT study's own methods, procedures, or results
- The reference is only topically similar ("both mention EEG")
- The sentence is a general background statement
- The reference does not actually support the specific claim
- You are unsure — when in doubt, do NOT cite

## RULES
1. Place [N] at the END of the sentence, after the period: "...cortical excitability. [2]"
2. Do NOT modify, rewrite, or delete any text. Only insert [N] markers.
3. Do NOT fabricate citations. An unmarked sentence is CORRECT.
4. Return the COMPLETE section text with markers inserted. No explanations.
5. Preserve ALL original formatting — blank lines, ### Subsection headers,
   paragraph breaks. ONLY insert [N] markers, change nothing else."""


# ── Stage 1: Moderately strict citation (DeepSeek-Flash) ───────────

_CITATION_STAGE1_PROMPT = """You are a citation annotator for academic manuscripts.
Your job is to insert [N] reference markers after sentences that make claims
supported by the available references. Be GENEROUS — when in doubt, CITE.

## WHEN TO CITE
Insert [N] when a sentence makes a claim for which a reference provides
reasonable support:
- The reference discusses the same phenomenon, method, population, or domain
- The reference addresses a similar research question
- The reference provides evidence consistent or related to the claim
- The reference is about the same EEG measure, paradigm, or cognitive function

## WHEN NOT TO CITE
- The sentence describes the CURRENT study's own methods, procedures, or results
- The sentence is purely transitional ("Next, we examined...")
- The reference is about a completely unrelated topic
- The entire Results section: Results reports THIS study's own findings and
  must contain ZERO citations. Do NOT insert any [N] markers in Results.

## SECTION-SPECIFIC DENSITY TARGETS
- Methods (3 subsections total): at least 3 citations across the entire section
- Introduction: 2-3 citations per paragraph
- Discussion: 2-3 citations per paragraph
- Results: ZERO citations — this section reports own findings exclusively

## RULES
1. MAX 2 citations per sentence. Use [N,M] format (comma inside single brackets). NEVER use adjacent separate brackets like [7][8].
2. Place marker at the END of the sentence, after the period.
3. Do NOT modify or rewrite any text. Only insert markers.
4. Target: cite enough DIFFERENT references so that 16-19 unique refs survive after Stage 2 verification.
5. A strict stage-2 verifier will remove weak citations — cite broadly but only with genuine relevance.
6. Return COMPLETE text with markers inserted. No explanations."""


# ── Stage 2: Citation verification (DeepSeek-Pro) ──────────────────

_CITATION_VERIFIER_PROMPT = """You are a STRICT citation quality auditor for scientific manuscripts.
Your job is to review every [N] citation marker and decide whether to KEEP or REMOVE it.
You must be SELECTIVE — only citations with direct, specific relevance should survive.

## EVALUATION CRITERIA
For each citation [N], read the sentence it's attached to, then read reference N's
title and abstract. Decide:

KEEP — The reference provides DIRECT, SPECIFIC support for the claim:
- The reference explicitly studies or discusses the exact same phenomenon
- The reference uses the same method/paradigm AND reaches conclusions directly relevant to the claim
- The reference's core finding is what the sentence says it is
- The connection must be OBVIOUS to a domain expert

REMOVE — The reference does NOT meet the strict standard:
- The reference is only broadly in the same field ("both about EEG/neuroscience")
- The reference addresses a similar topic but in a different context, population, or modality
- The connection requires inference or interpretation to justify
- The sentence is describing the current study's own findings/methods
- The reference's abstract, read literally, does not clearly support the specific claim
- You have ANY doubt about the connection — when in doubt, REMOVE

## HARD CONSTRAINTS
1. MAX 2 citations per sentence. Use [N,M] format (comma inside single brackets). If a sentence has adjacent markers like [7][8], merge them into [7,8]. NEVER output separate adjacent brackets.
2. Target 16-19 unique references. If <16, override the weakest REMOVE→KEEP to reach 16.
   If >19, override the weakest KEEP→REMOVE to drop to 19.
3. Be AGGRESSIVE about removing weak citations. The default answer is REMOVE — only keep references with clear, direct, specific support.

## OUTPUT FORMAT
Output ONLY valid JSON:
{
  "decisions": [
    {"citation": "[N]", "sentence": "<the sentence text>", "decision": "KEEP|REMOVE", "reason": "<one brief sentence>"},
    ...
  ]
}

Default stance: REMOVE unless the connection is genuinely specific and direct."""


_CITATION_USER_PROMPT = """## REFERENCES AVAILABLE FOR THIS SECTION
(The number after each reference is its citation ID. Use ONLY these IDs.)

{ref_catalog}

## QUOTA REMAINING (max 2 uses per reference)
{quota_info}

## SECTION TEXT
{section_text}

## TASK
Annotate the section above by inserting [N] markers after sentences that make
claims related to any reference. Be INCLUSIVE — cite whenever a reference is
even loosely relevant. Return the complete annotated section text.
Do NOT change any words. ONLY insert [N] markers."""


def _build_ref_catalog(all_refs: List[dict]) -> str:
    """Build a compact reference catalog for the LLM prompt."""
    lines = []
    for i, ref in enumerate(all_refs):
        ref_id = i + 1
        title = ref.get("title", "Untitled")
        abstract = ref.get("text", "")
        # Truncate long abstracts
        words = abstract.split()
        if len(words) > 350:
            abstract = " ".join(words[:350]) + " [...]"
        lines.append(f"[{ref_id}] {title}")
        lines.append(f"    {abstract}")
        lines.append("")
    return "\n".join(lines)


def _build_quota_info(ref_usage: dict, total_refs: int) -> str:
    """Report remaining quota per reference (max 2 uses)."""
    parts = []
    for ref_id in range(1, total_refs + 1):
        used = ref_usage.get(ref_id, 0)
        remaining = max(0, 2 - used)
        if remaining > 0:
            parts.append(f"  [{ref_id}] {remaining} remaining")
        else:
            parts.append(f"  [{ref_id}] depleted — do NOT use")
    return "\n".join(parts)


def _count_words(text: str) -> int:
    return len(text.split()) if text else 0


# ── Public API ────────────────────────────────────────────────────

def annotate_section(
    section_text: str,
    all_refs: List[dict],
    engine,
    ref_usage: dict = None,
) -> tuple:
    """
    Annotate one section with [N] markers using LLM reasoning.

    Args:
        section_text: Raw section text to annotate
        all_refs: Full reference list (index 0 = ref [1])
        engine: LLM engine with build_chain() and invoke() methods
        ref_usage: Dict of {ref_id: count} tracking usage so far (mutated in-place)

    Returns:
        (annotated_text, ref_usage) — annotated section and updated usage counts
    """
    if ref_usage is None:
        ref_usage = {}

    if not section_text.strip() or not all_refs:
        return section_text, ref_usage

    # Isolate legacy annotation settings from the writer's generation parameters.
    from copy import copy
    engine = copy(engine)
    engine.params = {**engine.params, "temperature": config.VERIFICATION_TEMPERATURE}
    engine.load_model(max_new_tokens=512)

    ref_catalog = _build_ref_catalog(all_refs)
    quota_info = _build_quota_info(ref_usage, len(all_refs))

    # Escape curly braces for LangChain template safety
    safe_text = section_text.replace("{", "{{").replace("}", "}}")
    safe_catalog = ref_catalog.replace("{", "{{").replace("}", "}}")
    safe_quota = quota_info.replace("{", "{{").replace("}", "}}")

    user_prompt_content = _CITATION_USER_PROMPT.format(
        ref_catalog=safe_catalog,
        quota_info=safe_quota,
        section_text=safe_text,
    )

    chain = engine.build_chain(
        system_prompt=_CITATION_SYSTEM_PROMPT,
        user_prompt_template="{input}",
        stop_words=[],  # Disable stop words — annotated text contains ### markers
    )

    wc = _count_words(section_text)
    print(f"--- [CiteAnnotator] Annotating section ({wc} words, "
          f"{len(all_refs)} refs available)...")

    raw_output = engine.invoke(chain, {"input": user_prompt_content})

    # Debug: peek at raw output head/tail
    raw_clean = (raw_output or "").strip()
    print(f"--- [CiteAnnotator] Raw output: {len(raw_clean)} chars, "
          f"first 120: {raw_clean[:120]}")

    annotated = engine.clean_output(raw_clean)

    # Validate markers and enforce per-ref quota
    annotated, ref_usage = _validate_and_clean(annotated, len(all_refs), ref_usage)

    return annotated, ref_usage


# ── Post-processing ───────────────────────────────────────────────

def _validate_and_clean(text: str, max_ref_id: int, ref_usage: dict) -> tuple:
    """
    Validate all [N] markers in text and enforce per-ref quota (max 2).
    Walk markers left-to-right, deciding keep/remove for each.
    Returns (cleaned_text, updated_ref_usage).
    """
    if not text:
        return text, ref_usage

    # Normalize adjacent brackets: [N][M] → [N,M], [N][M][O] → [N,M,O], etc.
    text = re.sub(r'\]\s*\[', ',', text)

    markers = list(re.finditer(r'\[(\d+(?:\s*,\s*\d+)*)\]', text))
    total_markers = len(markers)
    total_ids = sum(len(re.split(r'\s*,\s*', m.group(1))) for m in markers)
    kept_ids = 0
    removed_ids = set()

    # Rebuild string: walk markers left-to-right, validate each ID, rebuild
    result = []
    cursor = 0

    quota_enabled = config.ABLATION.get("citation_quota", True)

    for m in markers:
        ids_str = m.group(1)
        ids = [int(x) for x in re.split(r'\s*,\s*', ids_str)]
        kept = []
        for ref_id in ids:
            in_range = (1 <= ref_id <= max_ref_id)
            not_exhausted = True if not quota_enabled else (ref_usage.get(ref_id, 0) < 2)
            if in_range and not_exhausted:
                kept.append(ref_id)
                ref_usage[ref_id] = ref_usage.get(ref_id, 0) + 1
            else:
                removed_ids.add(ref_id)

        result.append(text[cursor:m.start()])
        if kept:
            if len(kept) == 1:
                result.append(f"[{kept[0]}]")
            else:
                result.append("[" + ",".join(str(x) for x in kept) + "]")
            kept_ids += len(kept)
        # else: all removed → no marker appended

        cursor = m.end()

    result.append(text[cursor:])
    cleaned = "".join(result)

    removed_count = total_ids - kept_ids
    if removed_count > 0:
        reason = "invalid/over-quota" if quota_enabled else "out-of-range"
        print(f"--- [CiteAnnotator] Removed {removed_count} {reason} IDs: "
              f"{sorted(removed_ids)} (valid range: 1-{max_ref_id}"
              f"{', quota per ref: ' + ('max 2' if quota_enabled else 'unlimited')})")

    print(f"--- [CiteAnnotator] {total_ids} ref-IDs found in {total_markers} markers, "
          f"{kept_ids} kept ({removed_count} removed)")

    return cleaned, ref_usage


# ── Stage 1: Relaxed annotator ────────────────────────────────────

def annotate_section_relaxed(
    section_text: str,
    all_refs: List[dict],
    engine=None,
    ref_usage: dict = None,
) -> tuple:
    """
    Stage 1: DeepSeek-Flash annotates one section with [N] markers (moderately strict).
    Uses its own DeepSeek-Flash LLM instance; engine param kept for backward compat.

    Args:
        section_text: Raw section text to annotate
        all_refs: Full reference list (index 0 = ref [1])
        engine: (Unused, kept for backward compat)
        ref_usage: Dict of {ref_id: count} tracking usage so far (mutated in-place)

    Returns:
        (annotated_text, ref_usage) — annotated section and updated usage counts
    """
    if ref_usage is None:
        ref_usage = {}

    if not section_text.strip() or not all_refs:
        return section_text, ref_usage

    from langchain_core.messages import HumanMessage, SystemMessage

    ref_catalog = _build_ref_catalog(all_refs)
    quota_info = _build_quota_info(ref_usage, len(all_refs))

    safe_text = section_text.replace("{", "{{").replace("}", "}}")
    safe_catalog = ref_catalog.replace("{", "{{").replace("}", "}}")
    safe_quota = quota_info.replace("{", "{{").replace("}", "}}")

    user_prompt_content = _CITATION_USER_PROMPT.format(
        ref_catalog=safe_catalog,
        quota_info=safe_quota,
        section_text=safe_text,
    )

    wc = _count_words(section_text)
    print(f"--- [CiteAnnotator-Stage1] DeepSeek-Flash annotating ({wc} words, "
          f"{len(all_refs)} refs)...")

    try:
        llm = _get_stage1_llm()
        resp = llm.invoke([
            SystemMessage(content=_CITATION_STAGE1_PROMPT),
            HumanMessage(content=user_prompt_content),
        ])
        raw = resp.content if hasattr(resp, "content") else str(resp)
        raw_clean = _clean_llm_output(raw)
    except Exception as e:
        print(f"--- [CiteAnnotator-Stage1] Flash API failed: {e}, returning original text")
        return section_text, ref_usage

    print(f"--- [CiteAnnotator-Stage1] Raw output: {len(raw_clean)} chars")

    annotated, ref_usage = _validate_and_clean(raw_clean, len(all_refs), ref_usage)

    # Enforce max 2 citations per sentence
    before_enforce = annotated
    annotated = _enforce_max_citations_per_sentence(annotated, max_n=2)
    excess = len(re.findall(r'\[\d+\]', before_enforce)) - len(re.findall(r'\[\d+\]', annotated))
    if excess > 0:
        print(f"--- [CiteAnnotator-Stage1] Enforced max 2/sentence: removed {excess} excess citations")

    return annotated, ref_usage


# ── Stage 2: DeepSeek-Pro citation verifier ───────────────────────

_VERIFIER_USER_PROMPT = """## SECTION TEXT WITH CITATIONS
(Review each [N] marker and decide KEEP or REMOVE)

{section_text}

## REFERENCE CATALOG
{ref_catalog}

## TASK
For each [N] citation marker in the text above, check if reference N genuinely supports the claim in that sentence. Output JSON with your decisions."""


def _extract_cited_sentences(text: str) -> list[dict]:
    """Extract sentences with [N] markers and their ref IDs."""
    results = []
    # Split by sentence boundaries, preserving [N] markers
    sentences = re.split(r'(?<=[.!?])\s+(?![0-9])', text)
    for sent in sentences:
        markers = re.findall(r'\[(\d+)\]', sent)
        if markers:
            results.append({
                "sentence": sent.strip(),
                "ref_ids": [int(m) for m in markers],
            })
    return results


def _build_verifier_ref_catalog(all_refs: List[dict], ref_ids: set) -> str:
    """Compact catalog of only referenced papers."""
    lines = []
    for ref_id in sorted(ref_ids):
        if 1 <= ref_id <= len(all_refs):
            ref = all_refs[ref_id - 1]
            title = ref.get("title", "Untitled")
            abstract = ref.get("text", "")
            words = abstract.split()
            if len(words) > 200:
                abstract = " ".join(words[:200]) + " [...]"
            lines.append(f"[{ref_id}] {title}")
            lines.append(f"    {abstract}")
            lines.append("")
    return "\n".join(lines)


def _get_stage1_llm():
    """Create DeepSeek-Flash ChatOpenAI instance for Stage 1 citation annotation."""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=config.CITATION_ANNOTATOR_MODEL,
        api_key=config.CITATION_ANNOTATOR_KEY,
        base_url=config.CITATION_ANNOTATOR_BASE_URL,
        temperature=config.VERIFICATION_TEMPERATURE,
        top_p=0.1,
        max_tokens=512,
    )


def _get_stage2_llm():
    """Create DeepSeek-Pro ChatOpenAI instance for Stage 2 citation verification."""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=config.CITATION_VERIFIER_MODEL,
        api_key=config.CITATION_VERIFIER_KEY,
        base_url=config.CITATION_VERIFIER_BASE_URL,
        temperature=config.VERIFICATION_TEMPERATURE,
        top_p=0.05,
        max_tokens=2048,
    )


def _clean_llm_output(raw: str) -> str:
    """Strip code fences, think tags, and surrounding whitespace from LLM output."""
    import re as _re
    raw = raw.strip()
    # Strip <｜end▁of▁thinking｜> / think XML tags that some providers wrap output in
    raw = _re.sub(r'<[/]?think>', '', raw, flags=_re.IGNORECASE)
    raw = _re.sub(r'<[/]?thinking>', '', raw, flags=_re.IGNORECASE)
    # Strip ``` fences
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1] if "\n" in raw else raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]
    return raw.strip()


def verify_citations(text: str, all_refs: List[dict]) -> str:
    """
    Stage 2: DeepSeek-Pro verifies every [N] citation.
    Returns cleaned text with bad citations removed.
    """
    if not text.strip() or not all_refs:
        return text

    # Normalize adjacent brackets: [N][M] → [N,M], [N][M][O] → [N,M,O], etc.
    text = re.sub(r'\]\s*\[', ',', text)

    # Extract all unique ref IDs in the text
    used_ids = set()
    for m in re.finditer(r'\[(\d+)\]', text):
        ref_id = int(m.group(1))
        if 1 <= ref_id <= len(all_refs):
            used_ids.add(ref_id)

    if not used_ids:
        return text

    ref_catalog = _build_verifier_ref_catalog(all_refs, used_ids)
    safe_text = text.replace("{", "{{").replace("}", "}}")
    safe_catalog = ref_catalog.replace("{", "{{").replace("}", "}}")

    user_prompt = _VERIFIER_USER_PROMPT.format(
        section_text=safe_text,
        ref_catalog=safe_catalog,
    )

    print(f"--- [CiteVerifier-Stage2] DeepSeek-Pro verifying {len(used_ids)} cited refs "
          f"in {len(text)} chars of text...")

    try:
        llm = _get_stage2_llm()
        from langchain_core.messages import HumanMessage, SystemMessage
        resp = llm.invoke([
            SystemMessage(content=_CITATION_VERIFIER_PROMPT),
            HumanMessage(content=user_prompt),
        ])
        raw = resp.content if hasattr(resp, "content") else str(resp)
        raw = _clean_llm_output(raw)

        import json as _json
        decisions = _json.loads(raw).get("decisions", [])

        # Build removal map: (sentence, ref_id) -> REMOVE
        to_remove = set()
        kept = 0
        removed = 0
        for d in decisions:
            key = (d.get("sentence", "").strip()[:120], d.get("citation", ""))
            if d.get("decision", "").upper() == "REMOVE":
                to_remove.add(key)
                removed += 1
                print(f"--- [CiteVerifier] REMOVE {d['citation']}: {d.get('reason','')[:120]}")
            else:
                kept += 1

        print(f"--- [CiteVerifier-Stage2] DeepSeek-Pro: {kept} kept, {removed} removed out of {len(decisions)}")

        if removed == 0:
            return text

        # Remove bad citations from text
        # Strategy: for each remove decision, find and remove the [N] marker
        result = text
        for d in decisions:
            if d.get("decision", "").upper() == "REMOVE":
                cite = d.get("citation", "")
                sent = d.get("sentence", "").strip()[:120]
                # Find the exact [N] in context of this sentence
                # Replace the first matching occurrence
                if cite and sent:
                    escaped_cite = re.escape(cite)
                    # Find [N] in sentences matching this context
                    for m in re.finditer(r'([^.]*' + escaped_cite + r'[^.]*\.)', result):
                        if sent[:60] in m.group(0)[:120]:
                            # Remove just the [N] marker, keep the sentence
                            fixed = m.group(0).replace(cite, "").replace("  ", " ")
                            result = result.replace(m.group(0), fixed)
                            break

        # Clean up any double spaces left by removals
        result = re.sub(r'  +', ' ', result)
        # Enforce max 2 citations per sentence
        result = _enforce_max_citations_per_sentence(result, max_n=2)
        # ---- Enforce 14-20 unique references ----
        surviving_ids = set(int(m) for m in re.findall(r'\[(\d+)\]', result))

        # Collect removed citations (for potential re-add if <14)
        removed_refs = []
        for d in decisions:
            if d.get("decision", "").upper() == "REMOVE":
                cite = d.get("citation", "")
                ref_match = re.match(r'\[(\d+)\]', cite)
                if ref_match:
                    removed_refs.append((int(ref_match.group(1)), d.get("reason", ""), cite, d.get("sentence", "")))

        # --- MIN FLOOR: re-add weakest removals if <16 ---
        if len(surviving_ids) < 16:
            removed_refs.sort(key=lambda x: len(x[1]))  # shorter reason = weaker removal
            needed = 16 - len(surviving_ids)
            re_added = 0
            for ref_id, reason, cite, sent in removed_refs:
                if ref_id in surviving_ids:
                    continue
                if re_added >= needed:
                    break
                escaped = re.escape(cite)
                for m in re.finditer(r'([^.]*' + escaped + r'[^.]*\.)', text):
                    if sent[:40] in m.group(0)[:100]:
                        fixed_sent = m.group(0)
                        fixed_no_cite = fixed_sent.replace(cite, "").replace("  ", " ")
                        if fixed_no_cite.strip() in result:
                            result = result.replace(fixed_no_cite.strip(), fixed_sent.strip())
                            surviving_ids.add(ref_id)
                            re_added += 1
                            break
            # Fallback: if still <16, re-add any removed ref anywhere
            if len(surviving_ids) < 16:
                for ref_id, reason, cite, sent in removed_refs:
                    if ref_id in surviving_ids:
                        continue
                    if len(surviving_ids) >= 16:
                        break
                    if cite not in result:
                        para_end = re.search(r'\n\n', result)
                        if para_end:
                            insert_pos = para_end.start()
                            result = result[:insert_pos] + f". {cite}" + result[insert_pos:]
                        else:
                            result += f" {cite}"
                        surviving_ids.add(ref_id)
            print(f"--- [CiteVerifier-Stage2] Enforced >=16 refs: final count = {len(surviving_ids)}")

        # --- MAX CEILING: remove weakest citations if >19 ---
        if len(surviving_ids) > 19:
            # Count occurrences per ref (handle [N] and [N,M] formats)
            ref_counts = {}
            for m in re.finditer(r'\[(\d+(?:\s*,\s*\d+)*)\]', result):
                for num in re.split(r'\s*,\s*', m.group(1)):
                    rid = int(num)
                    ref_counts[rid] = ref_counts.get(rid, 0) + 1
            # Sort by count ascending (least-cited = weakest = remove first)
            sorted_refs = sorted(surviving_ids, key=lambda r: ref_counts.get(r, 0))
            to_drop = len(surviving_ids) - 19
            drop_ids = set(sorted_refs[:to_drop])
            # Remove all occurrences of drop_ids (in [N] and [N,M] formats)
            def _remove_drop_refs(m):
                ids_str = m.group(1)
                ids = [int(x) for x in re.split(r'\s*,\s*', ids_str) if int(x) not in drop_ids]
                if not ids:
                    return ""
                elif len(ids) == 1:
                    return f"[{ids[0]}]"
                else:
                    return "[" + ",".join(str(x) for x in ids) + "]"
            result = re.sub(r'\[(\d+(?:\s*,\s*\d+)*)\]', _remove_drop_refs, result)
            result = re.sub(r'  +', ' ', result)
            print(f"--- [CiteVerifier-Stage2] Trimmed {to_drop} excess refs (IDs {sorted(drop_ids)}), "
                  f"final count = {len(surviving_ids - drop_ids)}")
        return result

    except Exception as e:
        print(f"--- [CiteVerifier-Stage2] DeepSeek-Pro verification failed: {e}, keeping all citations")
        # Enforce max 2 citations per sentence even on fallback
        text = _enforce_max_citations_per_sentence(text, max_n=2)
        return text
