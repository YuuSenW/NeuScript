"""Build LangGraph writing nodes with section-specific prompts and validation rules."""
import datetime
import re
from state import PaperState
import config
from AgentTool import persistence
from AgentTool.query_generator import generate_search_query

# ---------------------------------------------------------------------------
# Check detected numbers against raw_input.
# ---------------------------------------------------------------------------

# Patterns include test statistics, descriptive measures, units, ranges, and sample counts.
_NUMBER_PATTERNS = [
    (r'(?:[rtFχβbdηz]\s*\(\d+(?:,\d+)?\)\s*[=<>≈]\s*-?\d+\.?\d*)', 'statistic'),
    (r'(?:[rtFχβbdηz]\s*[=<>≈]\s*-?\d+\.?\d*)', 'statistic'),
    (r'(?:p\s*[=<>]\s*\.?\d+\.?\d*)', 'statistic'),
    (r'(?:[MS]D?\s*=\s*-?\d+\.?\d*)', 'descriptive'),
    (r'(?:mean|average)\s*(?:age\s*)?[=:]\s*-?\d+\.?\d*', 'descriptive'),
    (r'\d+\.\d+\s*(?:ms|msec|Hz|kHz|µV|dB|seconds|minutes|hours|%|percent)', 'measurement'),
    (r'\d+\.?\d*\s*[–\-]\s*\d+\.?\d*\s*(?:ms|msec|Hz|kHz|µV|dB|%|years)?', 'range'),
    (r'(?:^|\s)(\.\d{2,})(?:\s|,|$|\.)', 'decimal'),
    (r'(?:[Nn]\s*=\s*)\d+', 'count'),
    (r'\d+\s*(?:female|male|participant|individual|subject)s?\b', 'count'),
    (r'\d+\s*(?:were|was)\s*(?:excluded|included|recruited|retained)', 'count'),
]


def _extract_number_snippets(text: str) -> list[str]:
    """Extract candidate statistics and measurements from prose."""
    text_clean = re.sub(r'\[\d+(?:,\d+)*\]', '', text)
    snippets = []
    for pat, _ in _NUMBER_PATTERNS:
        matches = re.findall(pat, text_clean, re.IGNORECASE)
        snippets.extend(matches)
    seen = set()
    unique = []
    for s in snippets:
        s_clean = s.strip()
        if s_clean not in seen:
            seen.add(s_clean)
            unique.append(s_clean)
    return unique


def _normalize(s: str) -> str:
    """Normalize whitespace and minus signs before matching."""
    return re.sub(r'\s+', '', s).replace('−', '-').replace('–', '-')


def _snippet_in_source(snippet: str, source: str) -> bool:
    """Look for the original expression or its numeric core in the source."""
    norm_snippet = _normalize(snippet)
    norm_source = _normalize(source)
    if norm_snippet in norm_source:
        return True
    core = re.search(r'(\d+\.?\d*)', norm_snippet)
    if core:
        if core.group(1) in norm_source:
            return True
    return False


def validate_against_source(output: str, source: str):
    """Check numerical claims sentence by sentence against the supplied study data.

    Return the cleaned prose, unmatched expressions, the fraction of flagged
    sentences among sentences with numbers, and the individual verdicts.
    """
    sentences = re.split(r'(?<=[.!?])\s+', output)
    fabricated = []
    clean_sents = []
    verdicts = []
    total_with_numbers = 0
    flagged = 0

    for sent in sentences:
        snippets = _extract_number_snippets(sent)
        if not snippets:
            clean_sents.append(sent)
            continue

        total_with_numbers += 1
        bad = [s for s in snippets if not _snippet_in_source(s, source)]

        verdicts.append({'sentence': sent, 'numbers': snippets, 'fabricated': bad})
        if bad:
            flagged += 1
            fabricated.extend(bad)
        else:
            clean_sents.append(sent)

    rate = flagged / total_with_numbers if total_with_numbers > 0 else 0.0
    cleaned = ' '.join(clean_sents).strip() if flagged else output
    return cleaned, fabricated, rate, verdicts


def _build_fabrication_feedback(fabricated_numbers: list[str]) -> str:
    """Describe unmatched numbers for the next drafting attempt."""
    unique = list(dict.fromkeys(fabricated_numbers))  # Deduplicate without changing the order.
    listed = ', '.join(unique[:20])
    return (
        f"### FABRICATION WARNING\n"
        f"The following numbers in your previous draft were NOT found in RAW DATA "
        f"and MUST be removed:\n"
        f"  [{listed}]\n"
        f"Rewrite the subsection using ONLY numbers that appear verbatim in RAW DATA. "
        f"If RAW DATA lacks statistics for this subsection, write ONLY the facts "
        f"that RAW DATA does provide — a short honest paragraph is acceptable.\n"
    )


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
_AUTHOR_CITATION_RE = re.compile(
    r'\s*'
    r'\('
    r'[A-ZÀ-ɏ][a-zÀ-ɏ]+'
    r'(?:\s+(?:et\s+al\.|&\s+[A-Z][a-z]+))?'
    r'(?:\s*,\s*\d{4}[a-z]?)'
    r'(?:\s*;\s*'
        r'[A-ZÀ-ɏ][a-zÀ-ɏ]+'
        r'(?:\s+(?:et\s+al\.|&\s+[A-Z][a-z]+))?'
        r'(?:\s*,\s*\d{4}[a-z]?)'
    r')*'
    r'\)'
)

_SUBSECTION_BOUNDARY_RULES = {
    "Behavioral Performance": {
        "forbidden": ["aperiodic exponent", "alpha power", "FOOOF",
                      "cluster-based permutation", "brain-behavior", "EEG"],
        "label": "behavior",
    },
    "Electrophysiological Responses": {
        "forbidden": ["accuracy", "psychometric slope", "discrimination threshold",
                      "brain-behavior", "behavioral", "r(36)", "r =", "correlation",
                      "predicted", "associated with"],
        "label": "EEG descriptive",
    },
}


_META_TRANSITION_PREFIXES = [
    # "We now turn to the literature on ..." / "We now turn to [a/the] research/evidence/studies on ..."
    re.compile(
        r'^We now turn to (?:the |a |an )?'
        r'(?:literature|research|evidence|studies|work) (?:on |concerning |regarding |addressing )',
        re.IGNORECASE,
    ),
    # "We now turn to [a/the] [adjective] body of evidence/research/literature ..."
    re.compile(
        r'^We now turn to (?:the |a )?(?:\w+ ){0,4}'
        r'body of (?:evidence|research|literature|work) '
        r'(?:that |which |on |linking |examining |investigating |addressing |and |to )+',
        re.IGNORECASE,
    ),
    re.compile(
        r'^We now turn to (?:the |a )?(?:\w+ ){0,4}'
        r'body of (?:evidence|research|literature|work) '
        r'(?:that |which |on |linking |examining |investigating |addressing |and |to )+',
        re.IGNORECASE,
    ),
    # "We now turn to [a/the] review/discussion/survey of ..."
    re.compile(
        r'^We now turn to (?:a |an |the )?'
        r'(?:review|discussion|survey|summary|description|examination) '
        r'(?:of )?(?:the |a )?',
        re.IGNORECASE,
    ),
    # "In the following section, we review ..."
    re.compile(
        r'^In the following (?:section|paragraph),? (?:we|I) '
        r'(?:review|discuss|describe|survey|summarize|turn to|now turn to) '
        r'(?:the |a |an )?',
        re.IGNORECASE,
    ),
    # "This section reviews/discusses ..."
    re.compile(
        r'^This section (?:reviews|discusses|describes|surveys|summarizes|examines) '
        r'(?:the |a |an )?',
        re.IGNORECASE,
    ),
    # "Before describing the present study, we ..."
    re.compile(
        r'^Before (?:describing|discussing|turning to) the present study,? '
        r'(?:we|I) (?:now )?(?:review|discuss|describe|survey|summarize|turn to )?',
        re.IGNORECASE,
    ),
    # "Having reviewed ..., we now turn to ..."
    re.compile(
        r'^Having (?:reviewed|discussed|described|established) \S+(?: \S+){0,15}?, '
        r'(?:we|I) (?:now )?turn (?:now )?to (?:the |a |an )?',
        re.IGNORECASE,
    ),
]


def _strip_meta_transitions(text: str) -> str:
    """Remove stock transitions from the start of an Introduction subsection."""
    for pat in _META_TRANSITION_PREFIXES:
        m = pat.match(text)
        if m:
            stripped = text[m.end():].strip()
            if stripped and stripped[0].islower():
                stripped = stripped[0].upper() + stripped[1:]
            return stripped
    return text


def _strip_author_citations(text: str) -> str:
    """Strip parenthetical author-year references from the Introduction."""
    stripped = _AUTHOR_CITATION_RE.sub('', text)
    stripped = re.sub(r'\s{2,}', ' ', stripped)
    stripped = re.sub(r'\(\s*\)', '', stripped)
    return stripped


def _parse_figure_output(text: str) -> tuple:
    """Parse figure LLM output into (description, caption).

    The LLM output has TWO parts:
    PART 1: FIGURE DESCRIPTION (detailed, no word limit)
    PART 2: CAPTION (short, 50-80 words, 2-3 sentences)

    Actual output format observed:
      ### Figure 1 (Methods)
      [description paragraphs]

      Figure 1. [caption text]
    """
    if not text or not text.strip():
        return ("", "")

    text = text.strip()

    # Strip leading "### Figure N (Section)" header
    text = re.sub(r'^###\s*Figure\s*\d+\s*\([^)]+\)\s*\n+', '', text).strip()

    # Try explicit markers: "\n\nFigure N." — the caption starts with "Figure N."
    fig_dot_match = re.search(r'\n\nFigure\s+\d+\.\s', text)
    if fig_dot_match:
        idx = fig_dot_match.start()
        desc = text[:idx].strip()
        caption = text[idx + 2:].strip()
        # Strip "Figure N." prefix from caption
        caption = re.sub(r'^Figure\s+\d+\.\s*', '', caption).strip()
        return (desc, caption)

    # Try "\n\nCaption:" / "\n\nPART 2" markers (older prompt format)
    for sep in ["\n\nCaption:", "\n\nCaption ", "\n\nCAPTION:",
                 "\n\nPART 2", "\n\nPART 2:"]:
        idx = text.rfind(sep)
        if idx > 0:
            desc = text[:idx].strip()
            caption = text[idx + 2:].strip()
            caption = re.sub(r'^(Caption|CAPTION)\s*[:：]\s*', '', caption).strip()
            caption = re.sub(r'^PART\s*2[-–—\s]*CAPTION\s*[:：]?\s*', '', caption).strip()
            return (desc, caption)

    # Fallback: split by blank lines, last short paragraph is caption
    paragraphs = re.split(r'\n\s*\n', text)
    if len(paragraphs) >= 2:
        last_para = paragraphs[-1].strip()
        if len(last_para.split()) <= 100:
            desc = '\n\n'.join(paragraphs[:-1]).strip()
            caption = re.sub(r'^(Figure\s+\d+\.\s*|Caption|CAPTION)\s*[:：]?\s*', '',
                             last_para).strip()
            return (desc, caption)

    return (text, "")


def _clean_figure_caption(raw: str) -> str:
    """Lightweight clean for figure caption output — preserves ###, Note:, and panel markers."""
    if not raw or not raw.strip():
        return ""
    text = raw.strip()

    # Strip think/thinking XML tags that some providers wrap output in
    text = re.sub(r'<[/]?think>', '', text, flags=re.IGNORECASE)
    text = re.sub(r'<[/]?thinking>', '', text, flags=re.IGNORECASE)

    # Strip ``` fences
    if text.startswith("```"):
        text = text.split("\n", 1)[-1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
    text = text.strip()

    # Strip dialogue markers
    dialogue_starters = ['Human:', 'Assistant:', 'AI:', 'Bot:', 'System:', 'User:']
    for starter in dialogue_starters:
        if text.startswith(starter):
            text = text[len(starter):].strip()
            for s2 in dialogue_starters:
                if text.startswith(s2):
                    text = text[len(s2):].strip()
            break

    # Trim to last complete sentence
    boundaries = [m.end() for m in re.finditer(r'[.!?](?=\s|\n|$)', text)]
    if boundaries:
        last = boundaries[-1]
        if last < len(text) and not text[last:].strip().startswith(('Appendix', 'Panel')):
            text = text[:last]

    return text.strip()


def _strip_we_opening(text: str) -> str:
    """Drop the first sentence if it begins with "We"."""
    if not text or not text.strip():
        return text
    if not re.match(r'^We\s', text.strip()):
        return text
    first_sent_end = re.search(r'[.!?](?:\s|\n|$)', text.strip())
    if first_sent_end:
        remainder = text.strip()[first_sent_end.end():].strip()
        return remainder if remainder else text.strip()
    return text.strip()


_TITLE_MAX_WORDS = 18

# Detect echoed instructions in place of a title.
_TITLE_META_PATTERNS = [
    re.compile(r'^The\s+title\s+(?:should|must|needs?\s+to|will|ought)\s+be', re.IGNORECASE),
    re.compile(r'^A\s+(?:suitable|good|potential|proposed)\s+title', re.IGNORECASE),
    re.compile(r'^Title\s*[:\-—]', re.IGNORECASE),
]


def _check_title_meta(text: str) -> bool:
    """Return True if the Title output is meta-instruction, not an actual title."""
    if not text or not text.strip():
        return True
    for pat in _TITLE_META_PATTERNS:
        if pat.match(text.strip()):
            return True
    return False


def _build_title_meta_feedback() -> str:
    return (
        "### TITLE FORMAT ERROR\n"
        "You wrote meta-commentary ABOUT the title instead of the title ITSELF. "
        "Do NOT write 'The title should be...' or 'A suitable title would be...'. "
        "Output ONLY the manuscript title as a single declarative sentence. "
        "Example of correct output: "
        "'Resting-state EEG aperiodic exponent predicts individual differences "
        "in visual temporal integration'\n"
    )


def _enforce_title(text: str) -> str:
    """Remove echoed headings and trim the first title sentence to at most 18 words."""
    text = re.sub(r'^###\s*Title\s*Text\s*\n*', '', text, flags=re.IGNORECASE).strip()
    if not text:
        return text

    first_line = text.split('\n')[0].strip()

    sentence_end = re.search(r'[.!?](?:\s|$)', first_line)
    if sentence_end:
        first_sentence = first_line[:sentence_end.start()]
    else:
        first_sentence = first_line

    words = first_sentence.split()
    if len(words) > _TITLE_MAX_WORDS:
        truncated = ' '.join(words[:_TITLE_MAX_WORDS])
        # Avoid leaving a trailing function word after truncation.
        while len(truncated.split()) > 1 and truncated.split()[-1].lower() in (
            'to', 'in', 'of', 'on', 'at', 'for', 'by', 'the', 'a', 'an', 'and', 'or', 'with', 'from',
        ):
            truncated = ' '.join(truncated.split()[:-1])
        return truncated

    return first_sentence


# ---------------------------------------------------------------------------
# Check the required opening sentence of the abstract.
# ---------------------------------------------------------------------------
_ABSTRACT_FORBIDDEN_OPENING_RE = re.compile(
    r'^We\s+(?:examined|investigated|tested|asked|studied|sought\s+to\s+determine|'
    r'explored|assessed|evaluated)\s+(?:whether|the|how|if|resting-state|'
    r'electroencephalograph|EEG|aperiodic|alpha)',
    re.IGNORECASE,
)


def _check_abstract_opening(text: str) -> bool:
    """Return True if the Abstract's first sentence violates the FIRST SENTENCE MANDATE
    by opening with 'We examined/investigated/...' instead of establishing context,
    or if the output is empty/missing."""
    if not text or not text.strip():
        return True  # Empty output is always a violation
    return bool(_ABSTRACT_FORBIDDEN_OPENING_RE.match(text.strip()))


def _build_abstract_opening_feedback() -> str:
    return (
        "### ABSTRACT OPENING VIOLATION\n"
        "Your Abstract starts with 'We examined/investigated/...' which VIOLATES "
        "the FIRST SENTENCE MANDATE. The first sentence MUST establish the research "
        "CONTEXT — name the cognitive domain and the unresolved question or gap that "
        "motivates the study. Do NOT open with the study objective or method.\n"
        "Example opening: 'Perceptual variability in visual temporal integration "
        "reflects intrinsic fluctuations in cortical excitability, yet the neural "
        "basis of individual differences in perceptual consistency remains debated.'\n"
        "Then, in sentence 2–3, state the objective: 'We examined whether...'\n"
        "Rewrite the Abstract from scratch with the correct structure: "
        "Context/Gap → Objective → Methods → Results → Conclusion.\n"
    )


# ---------------------------------------------------------------------------
# Detect overlap with earlier subsections.
# ---------------------------------------------------------------------------
def _check_content_duplication(new_text: str, previous_text: str) -> bool:
    """Check if new_text begins with content already present verbatim in previous_text.

    Returns True if the first sentence or first ~100 chars of new_text
    appear verbatim in previous_text — indicating a duplicated subsection.
    """
    if not new_text or not previous_text:
        return False
    new_clean = new_text.strip()
    # Extract first sentence
    first_sent_match = re.match(r'^([^.?!]+[.?!])', new_clean)
    if first_sent_match:
        first_sentence = first_sent_match.group(1).strip()
        if len(first_sentence) > 30 and first_sentence in previous_text:
            return True
    # Fallback: check first 120 chars for near-verbatim duplication
    first_chunk = new_clean[:120]
    if len(first_chunk) > 50 and first_chunk in previous_text:
        return True
    return False


def _build_dedup_feedback(subsection_name: str, prev_subsection_name: str) -> str:
    return (
        f"### CONTENT DUPLICATION ERROR\n"
        f"Your '{subsection_name}' subsection begins with text that is IDENTICAL to "
        f"content already written in '{prev_subsection_name}'. "
        f"These are DIFFERENT subsections with DIFFERENT purposes. "
        f"'{prev_subsection_name}' has already covered this material. "
        f"You MUST start '{subsection_name}' from a DIFFERENT angle with DIFFERENT content. "
        f"Do NOT re-state what was just written. Jump directly into YOUR subsection's "
        f"unique contribution — the reader has just read '{prev_subsection_name}'.\n"
    )


def _check_subsection_boundaries(sub_name: str, text: str) -> list[str]:
    """Return terms associated with other subsections, or an empty list if none match."""
    rule = _SUBSECTION_BOUNDARY_RULES.get(sub_name)
    if rule is None:
        return []
    text_lower = text.lower()
    violations = []
    for kw in rule["forbidden"]:
        if kw.lower() in text_lower:
            # Ignore keywords inside negative instructions.
            negated = bool(re.search(
                r'(?:do\s+not|should\s+not|cannot|never|avoid)\s.*?' + re.escape(kw),
                text_lower
            ))
            if not negated:
                violations.append(kw)
    return violations


def _build_boundary_feedback(sub_name: str, violations: list[str]) -> str:
    """Explain subsection boundary violations to the writer."""
    rule = _SUBSECTION_BOUNDARY_RULES.get(sub_name, {})
    label = rule.get("label", "this subsection")
    listed = ', '.join(violations)
    return (
        f"### SUBSECTION BOUNDARY WARNING\n"
        f"The previous draft of '{sub_name}' contains content that belongs in "
        f"a DIFFERENT subsection:\n"
        f"  [{listed}]\n"
        f"This subsection should ONLY report {label} information. "
        f"Remove all content about the topics listed above — they will be covered "
        f"in their respective subsections later. "
        f"Rewrite the subsection with ONLY {label} content.\n"
    )


# ---------------------------------------------------------------------------
# Check procedure reversals such as reject versus retain.
# ---------------------------------------------------------------------------
# Keep interpretation out of Results.
# ---------------------------------------------------------------------------
_RESULTS_FORBIDDEN_INTERPRETIVE_RE = re.compile(
    r'\b(?:suggest(?:s|ing|ed)?|indicat(?:es|ing|ed)|impl(?:ies|ying|ied)|'
    r'may\s+reflect|might\s+reflect|could\s+reflect|likely\s+due\s+to|'
    r'highlight(?:s|ing|ed)?|demonstrat(?:es|ing|ed)|underscores?|'
    r'implicat(?:es|ing|ed))\b',
    re.IGNORECASE,
)

_RESULTS_FRAMING_PATTERNS = [
    r'These\s+results\s+confirm\s+that',
    r'Together,?\s+these\s+findings\s+support',
    r'This\s+finding\s+supports?\s+(?:a|the)\s+framework',
    r'These\s+findings\s+demonstrate\s+that',
    r'Our\s+results\s+demonstrate\s+that',
    r'These\s+data\s+suggest\s+that',
    r'The\s+spatial\s+localization\s+.*?\s+implicates',
    r'Future\s+work\s+will\s+need\s+to',
    r'Taken\s+together,?\s+these',
]


def _check_results_interpretive_language(text: str) -> list[str]:
    """Return list of sentences in Results text that contain forbidden interpretive language."""
    if not text:
        return []
    sentences = re.split(r'(?<=[.!?])\s+', text)
    violations = []
    for sent in sentences:
        sent_stripped = sent.strip()
        if not sent_stripped:
            continue
        # Check single-word patterns
        if _RESULTS_FORBIDDEN_INTERPRETIVE_RE.search(sent_stripped):
            violations.append(sent_stripped[:120])
            continue
        # Check framing patterns
        for pat in _RESULTS_FRAMING_PATTERNS:
            if re.search(pat, sent_stripped, re.IGNORECASE):
                violations.append(sent_stripped[:120])
                break
    return violations


def _build_interpretive_feedback(violations: list[str]) -> str:
    listed = '\n'.join(f'  - "{v}..."' for v in violations[:5])
    return (
        f"### INTERPRETIVE LANGUAGE VIOLATION\n"
        f"The following sentences in your Results draft contain INTERPRETIVE language "
        f"that belongs in Discussion, not Results:\n"
        f"{listed}\n"
        f"Results is for REPORTING findings — not interpreting them. "
        f"Forbidden: suggests, indicates, implies, may/might/could reflect, likely due to, "
        f"highlights, demonstrates, underscores, implicates, 'These results confirm', "
        f"'Together, these findings support', 'Future work will need to'.\n"
        f"Rewrite the subsection using ONLY factual reporting: state the statistic, "
        f"state the direction, STOP. No causal claims, no mechanistic speculation, "
        f"no forward-looking statements.\n"
    )


# ---------------------------------------------------------------------------
# Detect fragments copied from raw notes.
# ---------------------------------------------------------------------------
_RAW_NOTE_PATTERNS = [
    re.compile(r'^EEG\s+results\s*[—–-]', re.IGNORECASE),
    re.compile(r'^Aperiodic\s+exponents?\s*:', re.IGNORECASE),
    re.compile(r'^Alpha\s+power\s*\(', re.IGNORECASE),
    re.compile(r'^FOOOF\s+model\s+fit\s*:', re.IGNORECASE),
    re.compile(r'^EEG\s+results\s*:', re.IGNORECASE),
]


def _check_raw_notes(text: str) -> bool:
    """Return True if text contains raw note-dump patterns (not prose)."""
    if not text:
        return False
    for line in text.split('\n'):
        line_stripped = line.strip()
        if not line_stripped:
            continue
        for pat in _RAW_NOTE_PATTERNS:
            if pat.match(line_stripped):
                return True
    return False


def _build_raw_notes_feedback() -> str:
    return (
        f"### RAW NOTE DUMP ERROR\n"
        f"Your draft contains raw data annotation lines (e.g., 'EEG results —', "
        f"'Aperiodic exponents:', 'FOOOF model fit:'). These are internal scratchpad "
        f"notes, NOT manuscript prose.\n"
        f"Rewrite the subsection as a SINGLE cohesive academic paragraph with "
        f"complete sentences. Report each statistic in flowing prose — do NOT "
        f"list data points as if you were taking notes. Every line must be a "
        f"grammatically complete English sentence.\n"
    )


def _trim_raw_notes(text: str) -> str:
    """Hard-truncate at the first raw note line (safety net)."""
    if not text:
        return text
    lines = text.split('\n')
    result = []
    for line in lines:
        stripped = line.strip()
        for pat in _RAW_NOTE_PATTERNS:
            if pat.match(stripped):
                trimmed = '\n'.join(result).strip()
                print(f"      [RawNotes] Hard-truncated raw note line: {stripped[:60]}...")
                return trimmed
        result.append(line)
    return text


# ── Figure Reference Annotation ─────────────────────────────────────────

_FIGURE_REF_SYSTEM = """You are a scientific editor. Your ONLY job is to insert EXACTLY ONE
"(As shown in Fig.N)" marker into a section of a manuscript. The marker must be placed
at the SINGLE most appropriate sentence — the one whose content is most directly
illustrated by the figure.

RULES:
1. Insert EXACTLY ONE marker per figure. No more, no less.
2. Place "(As shown in Fig.N)" at the END of the chosen sentence, after the period:
   "...the aperiodic exponent predicted psychometric slope. (As shown in Fig.2)"
3. Do NOT modify, rewrite, or delete ANY text. ONLY insert the one marker.
4. Do NOT insert the marker after a sentence that already describes a different figure.
5. Choose the sentence whose content MOST CLOSELY matches what the figure depicts.
   - If the figure shows trial timeline → choose the Procedure sentence describing timing
   - If the figure shows a scatter plot → choose the sentence reporting that exact statistic
   - If the figure shows topography → choose the sentence describing that spatial pattern
6. Return the COMPLETE section text with the single marker inserted. No explanations.
7. Preserve ALL original formatting — headers, blank lines, paragraph breaks."""

_FIGURE_REF_USER = """## FIGURE CAPTION
{figure_caption}

## SECTION TEXT
{section_text}

## TASK
Read the figure caption above and the section text below. Find the ONE sentence in
the section that best matches what this figure illustrates. Insert "(As shown in Fig.{fig_num})"
at the END of that sentence (after its period). Return the complete section text with
exactly one marker inserted. Change NOTHING else."""


def _flatten_section(section) -> tuple:
    """If section is a dict of subsections, return (flat_string, is_dict, subsection_dict).
    If it's a plain string, return (string, False, {}).
    Handles nested dicts (Figure Captions: {"description":..., "caption":...})."""
    if isinstance(section, dict):
        parts = []
        for sub_name, sub_text in section.items():
            text = ""
            if isinstance(sub_text, dict):
                desc = (sub_text.get("description") or "").strip()
                cap = (sub_text.get("caption") or "").strip()
                if cap:
                    text = f"{desc}\n\n{cap}" if desc else cap
                else:
                    text = desc
            elif sub_text:
                text = sub_text.strip()
            if text:
                parts.append(text)
        return "\n\n".join(parts), True, dict(section)
    return (section or ""), False, {}


def _restore_subsections(original_dict: dict, flat_annotated: str) -> dict:
    """Given the original subsection dict and the flat annotated text, find which subsection
    contains the (As shown in Fig.N) marker and update it. Returns the updated dict."""
    result = dict(original_dict)
    marker_match = re.search(r'\(As shown in Fig\.\s*\d+\)', flat_annotated)
    if not marker_match:
        return result

    marker_pos = marker_match.start()

    # Find which subsection's text region contains the marker insertion point
    # Walk through subsections, tracking position in the original flat text
    pos = 0
    sub_names = list(original_dict.keys())
    for i, sub_name in enumerate(sub_names):
        sub_text = (original_dict[sub_name] or "").strip()
        end_pos = pos + len(sub_text)
        is_last = (i == len(sub_names) - 1)

        # Check if marker was inserted within or right after this subsection
        if (pos <= marker_pos < end_pos) or (is_last and marker_pos >= pos):
            # Extract the annotated version of just this subsection
            annotated_sub = flat_annotated[pos:end_pos + 50]  # +buffer for marker at end
            # Clean up: find where the subsection content ends in the annotated text
            annotated_sub = annotated_sub.strip()
            result[sub_name] = annotated_sub
            break

        pos = end_pos + 2  # skip the "\n\n" separator

    return result


def _annotate_figure_references(json_sections: dict, engine, state_file: str) -> dict:
    """
    After Figure Captions are written, insert (As shown in Fig.N) markers into
    Methods (for Fig.1) and Results (for Fig.2, Fig.3). Exactly one marker per figure.

    Returns updated json_sections dict.
    """
    fig_text, _, _ = _flatten_section(json_sections.get("Figure Captions", ""))
    if not fig_text.strip():
        print("--- [FigRef] No Figure Captions found, skipping annotation.")
        return json_sections

    # Parse figure captions: split by "### Figure N" headers
    figs = {}
    for m in re.finditer(r'###\s*Figure\s*(\d+)\s*\((\w+)\)\s*\n(.*?)(?=\n###\s*Figure|\Z)',
                         fig_text, re.DOTALL):
        fig_num = int(m.group(1))
        fig_section = m.group(2)  # "Methods" or "Results"
        fig_caption = m.group(3).strip()
        figs[fig_num] = (fig_section, fig_caption)

    if not figs:
        print("--- [FigRef] Could not parse figure captions, skipping.")
        return json_sections

    # Map figure number → target section
    fig_targets = {
        1: "Methods",
        2: "Results",
        3: "Results",
    }

    updated = False

    for fig_num, target_section in fig_targets.items():
        if fig_num not in figs:
            continue

        fig_section, fig_caption = figs[fig_num]
        raw_section = json_sections.get(target_section, "")
        flat_text, is_dict, orig_dict = _flatten_section(raw_section)

        if not flat_text.strip():
            print(f"--- [FigRef] {target_section} section empty, skipping Fig.{fig_num}.")
            continue

        # Skip if this section already has an (As shown in Fig.N) marker
        if re.search(r'\(As shown in Fig\.\s*\d+\)', flat_text):
            print(f"--- [FigRef] {target_section} already has figure ref, skipping Fig.{fig_num}.")
            continue

        print(f"--- [FigRef] Inserting (As shown in Fig.{fig_num}) into {target_section}...")

        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                model="deepseek-v4-flash",
                api_key=config.API_KEY,
                base_url=config.API_BASE_URL,
                temperature=config.VERIFICATION_TEMPERATURE,
                top_p=0.05,
                max_tokens=len(flat_text.split()) + 50,
            )

            safe_caption = fig_caption.replace("{", "{{").replace("}", "}}")
            safe_section = flat_text.replace("{", "{{").replace("}", "}}")

            user_prompt = _FIGURE_REF_USER.format(
                figure_caption=safe_caption,
                section_text=safe_section,
                fig_num=fig_num,
            )

            resp = llm.invoke([
                SystemMessage(content=_FIGURE_REF_SYSTEM),
                HumanMessage(content=user_prompt),
            ])
            raw = resp.content if hasattr(resp, "content") else str(resp)

            # Strip code fences
            raw = raw.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1] if "\n" in raw else raw[3:]
                if raw.endswith("```"):
                    raw = raw[:-3]
            annotated = raw.strip()

            # Verify exactly one marker was inserted
            markers = re.findall(r'\(As shown in Fig\.\s*\d+\)', annotated)
            if len(markers) == 1:
                if is_dict:
                    updated_dict = _restore_subsections(orig_dict, annotated)
                    json_sections[target_section] = updated_dict
                else:
                    json_sections[target_section] = annotated

                # Persist updated section immediately
                paper_state = persistence.load_state(state_file)
                paper_state["sections"][target_section] = json_sections[target_section]
                persistence.save_state(paper_state, state_file)
                print(f"--- [FigRef] Fig.{fig_num} marker inserted successfully: {markers[0]}")
                updated = True
            elif len(markers) == 0:
                print(f"--- [FigRef] WARNING: No marker found in LLM output for Fig.{fig_num}, "
                      f"keeping original.")
            else:
                print(f"--- [FigRef] WARNING: {len(markers)} markers found for Fig.{fig_num} "
                      f"(expected 1): {markers}. Keeping original.")

        except Exception as e:
            print(f"--- [FigRef] ERROR inserting Fig.{fig_num} reference: {e}")

    if updated:
        print("--- [FigRef] Figure reference annotation complete.")

    return json_sections


def make_section_writer(section_name: str, state_file: str):
    """Return a graph node that drafts and saves each subsection in order."""
    cfg = config.SECTIONS_CONFIG[section_name]
    subsections = cfg["subsections"]
    system_prompt = config.SYSTEM_PROMPTS[section_name]
    directives = config.SECTION_DIRECTIVES.get(section_name, {})
    context_deps = config.CONTEXT_DEPENDENCIES.get(section_name, [])
    skip_rag = (section_name in ("Results", "Abstract", "Figure Captions", "Title"))
    if not config.ABLATION.get("rag_retrieval", True):
        skip_rag = True

    def writer_node(state: PaperState, engine, rag_engine):
        print(f"\n{'=' * 60}")
        print(f">>> [Node] Writing '{section_name}' section")
        ablation_tags = [k for k, v in config.ABLATION.items() if not v]
        if ablation_tags:
            print(f">>> [ABLATION] Disabled: {', '.join(ablation_tags)}")
        print(f"{'=' * 60}")

        raw_input = state.get("raw_input", "")

        # Load context from the saved manuscript.
        paper_state = persistence.load_state(state_file)
        json_sections = paper_state.get("sections", {})

        context_parts = []
        for dep_name in context_deps:
            dep_text = json_sections.get(dep_name, "")
            if dep_text:
                context_parts.append(f"### {dep_name.upper()} ###\n{dep_text}")
        context_text = "\n\n".join(context_parts) if context_parts else ""

        existing_refs = paper_state.get("references", [])
        seen_titles = {ref["title"] for ref in existing_refs}

        narrative_plan = paper_state.get("narrative_plan", "")
        safe_plan = narrative_plan.replace("{", "{{").replace("}", "}}") if narrative_plan else ""

        # Escape braces for the prompt template.
        safe_input = raw_input.replace("{", "{{").replace("}", "}}")
        safe_context = context_text.replace("{", "{{").replace("}", "}}")

        drafts = []        # Preserve drafting order for logging.
        subsection_dict = {}  # Persist the text by subsection name.
        previous_text = ""  # Track prior text to detect repetition.
        prev_sub_name = None

        for sec in subsections:
            t_start = datetime.datetime.now()
            print(f">>>   [{section_name}/{sec}] Generating ...")

            # Use full records for citation matching and short excerpts for prompts.
            directive = directives.get(sec, "")
            # Multi-pass generation: list directive → one paragraph per pass
            if isinstance(directive, list):
                directive_passes = directive
            elif directive:
                directive_passes = [directive]
            else:
                directive_passes = []
            if not skip_rag:
                # Build a query for the current subsection.
                query = generate_search_query(
                    engine, section_name, sec, directive, raw_input, previous_text
                )
                print(f"      [Query] {query}")
                # Combine vector and lexical candidates before reranking.
                retrieved = rag_engine.search(query, max_text_len=0)
                # Select the most relevant excerpts for the writing prompt.
                prompt_docs = rag_engine.rerank(query, retrieved,
                                                top_n=config.RAG_PROMPT_TOP_K)
                current_snippets = []
                new_refs = []
                for item in prompt_docs:
                    current_snippets.append(item["text"][: config.RAG_MAX_TEXT_LEN])
                for item in retrieved:
                    # Keep all fused candidates available to the citation model.
                    if item["title"] not in seen_titles:
                        new_refs.append(item)
                        seen_titles.add(item["title"])

                if new_refs:
                    persistence.add_references(new_refs, state_file)

                safe_lit = "\n".join(f"Reference Style: {s}" for s in current_snippets)
                safe_lit = safe_lit.replace("{", "{{").replace("}", "}}")
            else:
                safe_lit = ""

            # Lists of directives request multiple drafting passes.
            if not directive_passes:
                directive_passes = [""]

            pass_paragraphs = []
            for pass_idx, pass_dir in enumerate(directive_passes):
                pass_directive_text = (
                    f"### MANDATORY CONTENT FOR {sec}:\n{pass_dir}" if pass_dir else ""
                )

                # Previous context (includes prior passes to prevent repetition)
                if pass_idx > 0:
                    effective_prev = (previous_text or "") + "\n\n" + "\n\n".join(pass_paragraphs)
                else:
                    effective_prev = previous_text

                if effective_prev:
                    pass_prev_block = (
                        f"### ALREADY WRITTEN IN THIS SECTION (DO NOT repeat):\n"
                        f"{effective_prev}\n\n"
                    )
                    pass_no_repeat = (
                        "Do NOT re-state facts or descriptions already covered above. "
                        "Assume the reader has just read them. Avoid redundant transitional summaries."
                    )
                else:
                    pass_prev_block = ""
                    pass_no_repeat = ""

                pass_safe_prev = pass_prev_block.replace("{", "{{").replace("}", "}}")

                if context_parts:
                    user_prompt = f"""### RAW DATA (Extract details carefully):
    {{input}}

    ### ESTABLISHED SECTIONS (For consistency across the manuscript):
    {{context}}

    {pass_safe_prev}"""
                    if not skip_rag:
                        if section_name == "Discussion":
                            user_prompt += """
    ### LITERATURE CONTEXT (Engage with these references substantively — discuss their findings and ideas. Do NOT name specific authors in the prose; the citation engine will handle reference tagging automatically. State explicitly whether the current results agree, contradict, or extend each body of work):
    {{literature}}
    """
                        elif section_name == "Introduction":
                            user_prompt += """
    ### LITERATURE CONTEXT (Related Work: use these references for facts and findings to survey prior research. Background and Present Study: use ONLY for phrasing):
    {{literature}}
    """
                        else:
                            user_prompt += """
    ### LITERATURE CONTEXT (Use ONLY for phrasing, NOT for facts):
    {{literature}}
    """
                    plan_block = f"""
    ### NARRATIVE PLAN (Master outline — ensure this section aligns with the plan below):
    {safe_plan}
    """ if safe_plan else ""

                    user_prompt += f"""
    {plan_block}
    {pass_directive_text}

    ### CRITICAL INSTRUCTION:
    Write the '{sec}' subsection as a single cohesive academic paragraph.
    Default target: 180–200 words. HOWEVER: if the MANDATORY CONTENT above specifies
    a LENGTH constraint in the MANDATORY CONTENT above,
    that constraint OVERRIDES this default — follow it exactly, and STOP writing
    once you have met the constraint. Do NOT pad with filler sentences.
    Use complex sentences and academic transitions. Do NOT just list facts.
    {pass_no_repeat}
    NO META-TALK: Generate only the manuscript text. Do NOT output the subsection title.

    ### TASK:
    Write the '{sec}' subsection.
    Manuscript text:"""

                else:
                    user_prompt = f"""### RAW DATA (Extract details carefully):
    {{input}}

    {pass_safe_prev}
    """
                    plan_block2 = f"""
    ### NARRATIVE PLAN (Master outline — ensure this section aligns with the plan below):
    {safe_plan}
    """ if safe_plan else ""

                    if not skip_rag:
                        if section_name == "Discussion":
                            user_prompt += """### LITERATURE CONTEXT (Engage with these references substantively — discuss their findings and ideas. Do NOT name specific authors in the prose; the citation engine will handle reference tagging automatically. State explicitly whether the current results agree, contradict, or extend each body of work):
    {{literature}}
    """
                        elif section_name == "Introduction":
                            user_prompt += """
    ### LITERATURE CONTEXT (Related Work: use these references for facts and findings to survey prior research. Background and Present Study: use ONLY for phrasing):
    {{literature}}
    """
                        else:
                            user_prompt += """### LITERATURE CONTEXT (Use ONLY for phrasing, NOT for facts):
    {{literature}}
    """
                    user_prompt += f"""
    {plan_block2}
    {pass_directive_text}

    ### CRITICAL INSTRUCTION:
    Write the '{sec}' subsection as a single cohesive academic paragraph.
    Default target: 180–200 words. HOWEVER: if the MANDATORY CONTENT above specifies
    a LENGTH constraint in the MANDATORY CONTENT above,
    that constraint OVERRIDES this default — follow it exactly, and STOP writing
    once you have met the constraint. Do NOT pad with filler sentences.
    Use complex sentences and academic transitions. Do NOT just list facts.
    {pass_no_repeat}
    NO META-TALK: Generate only the manuscript text. Do NOT output the subsection title.

    ### TASK:
    Write the '{sec}' subsection.
    Manuscript text:"""

                # Preserve caption headings and notes by disabling default stop strings.
                _stop_words = [] if section_name == "Figure Captions" else None
                chain = engine.build_chain(
                    system_prompt=system_prompt,
                    user_prompt_template=user_prompt,
                    stop_words=_stop_words,
                )

                invoke_inputs = {"input": safe_input}
                if not skip_rag:
                    invoke_inputs["literature"] = safe_lit
                if context_parts:
                    invoke_inputs["context"] = safe_context

                raw_out = engine.invoke(chain, invoke_inputs)

                # Keep the figure-specific markup.
                if section_name == "Figure Captions":
                    clean_para = _clean_figure_caption(raw_out)
                else:
                    clean_para = engine.clean_output(raw_out)

                pass_paragraphs.append(clean_para)

            # End of pass loop — join paragraphs if multi-pass
            clean_para = "\n\n".join(pass_paragraphs) if len(pass_paragraphs) > 1 else pass_paragraphs[0]

            # All validation stages share one budget for this subsection.
            # A planned multi-paragraph draft is a single initial attempt.
            attempt = 1
            # Enforce the opening style rule.
            if re.match(r'^We\s', clean_para.strip()):
                before_len = len(clean_para)
                clean_para = _strip_we_opening(clean_para)
                stripped_len = before_len - len(clean_para)
                print(f"      [WeOpening] Stripped first sentence starting with 'We' ({stripped_len} chars).")

            # Remove stock transitions and author-year citations.
            if section_name == "Introduction":
                before = len(clean_para)
                clean_para = _strip_meta_transitions(clean_para)
                clean_para = _strip_author_citations(clean_para)
                stripped = before - len(clean_para)
                if stripped > 0:
                    print(f"      [AuthorCite] Stripped ~{stripped} chars of author-year citations.")

            if section_name == "Title":
                before = clean_para
                clean_para = _enforce_title(clean_para)
                word_count = len(clean_para.split())
                trimmed = len(before) - len(clean_para)
                if trimmed > 0:
                    print(f"      [Title] Enforced {_TITLE_MAX_WORDS}-word limit "
                          f"(trimmed {trimmed} chars, result: {word_count} words).")
                else:
                    print(f"      [Title] Within limit ({word_count} words).")

            if section_name == "Title":
                for attempt in range(attempt, config.MAX_SUBSECTION_ATTEMPTS + 1):
                    if not _check_title_meta(clean_para):
                        print(f"      [Title] Output is a valid title. ✓")
                        break
                    else:
                        print(f"      [Title] Meta-instruction echo detected "
                              f"(attempt {attempt}/{config.MAX_SUBSECTION_ATTEMPTS})")
                        if attempt < config.MAX_SUBSECTION_ATTEMPTS:
                            feedback = _build_title_meta_feedback()
                            retry_user_prompt = feedback + "\n" + user_prompt
                            retry_chain = engine.build_chain(
                                system_prompt=system_prompt,
                                user_prompt_template=retry_user_prompt,
                            )
                            retry_raw = engine.invoke(retry_chain, invoke_inputs)
                            clean_para = engine.clean_output(retry_raw)
                            clean_para = _enforce_title(clean_para)
                        else:
                            print(f"      [Title] Max retries — proceeding with warning.")

            # Check the opening sentence of the abstract.
            if section_name == "Abstract":
                for attempt in range(attempt, config.MAX_SUBSECTION_ATTEMPTS + 1):
                    if not _check_abstract_opening(clean_para):
                        print(f"      [Abstract] First sentence establishes context. ✓")
                        break
                    elif not clean_para or not clean_para.strip():
                        print(f"      [Abstract] Empty output "
                              f"(attempt {attempt}/{config.MAX_SUBSECTION_ATTEMPTS})")
                        if attempt < config.MAX_SUBSECTION_ATTEMPTS:
                            feedback = (
                                "### EMPTY OUTPUT ERROR\n"
                                "You produced NO text. You MUST write a complete Abstract "
                                "(200–250 words, single paragraph). Follow the STRUCTURE "
                                "in the system prompt exactly. Start by naming the cognitive "
                                "domain and the specific research gap.\n"
                            )
                            retry_user_prompt = feedback + "\n" + user_prompt
                            retry_chain = engine.build_chain(
                                system_prompt=system_prompt,
                                user_prompt_template=retry_user_prompt,
                            )
                            retry_raw = engine.invoke(retry_chain, invoke_inputs)
                            clean_para = engine.clean_output(retry_raw)
                        else:
                            print(f"      [Abstract] Max retries — proceeding with empty Abstract.")
                    else:
                        print(f"      [Abstract] First sentence violates FIRST SENTENCE MANDATE "
                              f"(attempt {attempt}/{config.MAX_SUBSECTION_ATTEMPTS})")
                        if attempt < config.MAX_SUBSECTION_ATTEMPTS:
                            feedback = _build_abstract_opening_feedback()
                            retry_user_prompt = feedback + "\n" + user_prompt
                            retry_chain = engine.build_chain(
                                system_prompt=system_prompt,
                                user_prompt_template=retry_user_prompt,
                            )
                            retry_raw = engine.invoke(retry_chain, invoke_inputs)
                            clean_para = engine.clean_output(retry_raw)
                        else:
                            print(f"      [Abstract] Max retries reached — proceeding with warning.")

            # Enforce subsection boundaries.
            if section_name == "Results" and config.ABLATION.get("boundary_enforcement", True):
                for attempt in range(attempt, config.MAX_SUBSECTION_ATTEMPTS + 1):
                    violations = _check_subsection_boundaries(sec, clean_para)
                    if not violations:
                        print(f"      [Bounds] Subsections boundaries clean. ✓")
                        break
                    else:
                        print(f"      [Bounds] Cross-contamination: {violations}")
                        if attempt < config.MAX_SUBSECTION_ATTEMPTS:
                            feedback = _build_boundary_feedback(sec, violations)
                            retry_user_prompt = feedback + "\n" + user_prompt
                            retry_chain = engine.build_chain(
                                system_prompt=system_prompt,
                                user_prompt_template=retry_user_prompt,
                            )
                            retry_raw = engine.invoke(retry_chain, invoke_inputs)
                            clean_para = engine.clean_output(retry_raw)
                        else:
                            print(f"      [Bounds] Max retries reached — proceeding with warning.")

            # Flag interpretive language.
            if section_name == "Results" and config.ABLATION.get("interpretive_ban", True):
                for attempt in range(attempt, config.MAX_SUBSECTION_ATTEMPTS + 1):
                    interp_violations = _check_results_interpretive_language(clean_para)
                    if not interp_violations:
                        print(f"      [Interp] No interpretive language detected. ✓")
                        break
                    else:
                        print(f"      [Interp] Interpretive language in {len(interp_violations)} "
                              f"sentence(s) (attempt {attempt}/{config.MAX_SUBSECTION_ATTEMPTS})")
                        if attempt < config.MAX_SUBSECTION_ATTEMPTS:
                            feedback = _build_interpretive_feedback(interp_violations)
                            retry_user_prompt = feedback + "\n" + user_prompt
                            retry_chain = engine.build_chain(
                                system_prompt=system_prompt,
                                user_prompt_template=retry_user_prompt,
                            )
                            retry_raw = engine.invoke(retry_chain, invoke_inputs)
                            clean_para = engine.clean_output(retry_raw)
                        else:
                            print(f"      [Interp] Max retries reached — proceeding with warning.")

            # Detect residual raw notes.
            if section_name == "Results" and config.ABLATION.get("boundary_enforcement", True):
                for attempt in range(attempt, config.MAX_SUBSECTION_ATTEMPTS + 1):
                    if not _check_raw_notes(clean_para):
                        print(f"      [RawNotes] No raw note dumps detected. ✓")
                        break
                    else:
                        print(f"      [RawNotes] Raw note patterns found "
                              f"(attempt {attempt}/{config.MAX_SUBSECTION_ATTEMPTS})")
                        if attempt < config.MAX_SUBSECTION_ATTEMPTS:
                            feedback = _build_raw_notes_feedback()
                            retry_user_prompt = feedback + "\n" + user_prompt
                            retry_chain = engine.build_chain(
                                system_prompt=system_prompt,
                                user_prompt_template=retry_user_prompt,
                            )
                            retry_raw = engine.invoke(retry_chain, invoke_inputs)
                            clean_para = engine.clean_output(retry_raw)
                        else:
                            print(f"      [RawNotes] Max retries reached — proceeding with warning.")

                # Trim any remaining notes after retries.
                clean_para = _trim_raw_notes(clean_para)

            if section_name == "Results" and sec == "Sample Characteristics" and config.ABLATION.get("boundary_enforcement", True):
                for attempt in range(attempt, config.MAX_SUBSECTION_ATTEMPTS + 1):
                    num_sentences = len([s for s in re.split(r'(?<=[.!?])\s+', clean_para)
                                         if s.strip()])
                    if num_sentences <= 8:
                        print(f"      [Length] Sample Characteristics: {num_sentences} sentences. ✓")
                        break
                    else:
                        print(f"      [Length] Sample Characteristics: {num_sentences} sentences "
                              f"(limit: 8) (attempt {attempt}/{config.MAX_SUBSECTION_ATTEMPTS})")
                        if attempt < config.MAX_SUBSECTION_ATTEMPTS:
                            len_feedback = (
                                f"### LENGTH VIOLATION\n"
                                f"Your '{sec}' draft has {num_sentences} sentences. "
                                f"The HARD LIMIT is 8 sentences (~200 words). You MUST stop after "
                                f"reporting: (1) final N, (2) exclusions, (3) age/sex, "
                                f"(4) relevant demographics. No padding about sample quality, "
                                f"statistical power, or generalizability. STOP at 8 sentences.\n"
                            )
                            retry_user_prompt = len_feedback + "\n" + user_prompt
                            retry_chain = engine.build_chain(
                                system_prompt=system_prompt,
                                user_prompt_template=retry_user_prompt,
                            )
                            retry_raw = engine.invoke(retry_chain, invoke_inputs)
                            clean_para = engine.clean_output(retry_raw)
                        else:
                            sents = [s for s in re.split(r'(?<=[.!?])\s+', clean_para) if s.strip()]
                            clean_para = ' '.join(sents[:8]).strip()
                            print(f"      [Length] Max retries — hard-truncated to 8 sentences.")

            # Check for repetition of the previous subsection.
            if previous_text and prev_sub_name:
                for attempt in range(attempt, config.MAX_SUBSECTION_ATTEMPTS + 1):
                    if not _check_content_duplication(clean_para, previous_text):
                        print(f"      [Dedup] No content duplication with '{prev_sub_name}'. ✓")
                        break
                    else:
                        print(f"      [Dedup] Content duplicates '{prev_sub_name}' "
                              f"(attempt {attempt}/{config.MAX_SUBSECTION_ATTEMPTS})")
                        if attempt < config.MAX_SUBSECTION_ATTEMPTS:
                            feedback = _build_dedup_feedback(sec, prev_sub_name)
                            retry_user_prompt = feedback + "\n" + user_prompt
                            retry_chain = engine.build_chain(
                                system_prompt=system_prompt,
                                user_prompt_template=retry_user_prompt,
                            )
                            retry_raw = engine.invoke(retry_chain, invoke_inputs)
                            clean_para = engine.clean_output(retry_raw)
                            # Re-apply Introduction post-processing if needed
                            if section_name == "Introduction":
                                clean_para = _strip_meta_transitions(clean_para)
                                clean_para = _strip_author_citations(clean_para)
                            elif section_name == "Title":
                                clean_para = _enforce_title(clean_para)
                        else:
                            print(f"      [Dedup] Max retries reached — proceeding with warning.")

            # Run this last so a boundary or repetition rewrite cannot bypass verification.
            if section_name in ("Methods", "Results") and config.ABLATION.get("numerical_verification", True):
                while True:
                    cleaned, unmatched, rate, _ = validate_against_source(clean_para, raw_input)
                    if rate <= config.FABRICATION_THRESHOLD or attempt >= config.MAX_SUBSECTION_ATTEMPTS:
                        if unmatched:
                            print(f"      [Validation] Removing unsupported sentences (rate={rate:.2f}).")
                        clean_para = cleaned
                        break

                    attempt += 1
                    print(f"      [Validation] Rate={rate:.2f}, rewriting subsection "
                          f"(attempt {attempt}/{config.MAX_SUBSECTION_ATTEMPTS}).")
                    feedback = _build_fabrication_feedback(unmatched)
                    retry_chain = engine.build_chain(
                        system_prompt=system_prompt,
                        user_prompt_template=feedback + "\n" + user_prompt,
                    )
                    clean_para = engine.clean_output(engine.invoke(retry_chain, invoke_inputs))

            # Figure Captions: parse output into description/caption and store separately
            if section_name == "Figure Captions":
                desc, caption = _parse_figure_output(clean_para)
                subsection_dict[sec] = {"description": desc, "caption": caption}
                flat_fig_text = f"{desc}\n\n{caption}" if caption else desc
                drafts.append(flat_fig_text)
                print(f"Clean Output:\n{flat_fig_text}")
                print(f"Raw Output:\n{raw_out}")
                previous_text += f"### {sec}\n{flat_fig_text}\n\n"
            else:
                drafts.append(clean_para)
                subsection_dict[sec] = clean_para
                print(f"Clean Output:\n{clean_para}")
                print(f"Raw Output:\n{raw_out}")
                previous_text += f"### {sec}\n{clean_para}\n\n"
            prev_sub_name = sec
            print(f"      [{section_name}/{sec}] Done ({datetime.datetime.now() - t_start})")

        # Save a subsection dictionary and pass plain text to the graph.
        section_draft = "\n\n".join(drafts)
        persistence.save_section(section_name, subsection_dict, state_file)
        json_sections[section_name] = section_draft

        # Insert figure callouts into Methods and Results.
        if section_name == "Figure Captions":
            json_sections = _annotate_figure_references(
                json_sections, engine, state_file
            )

        print(f">>> [{section_name}] Section complete ({len(drafts)} subsections) -> saved to {state_file}")
        return {
            "sections": json_sections,
            "global_potential_refs": persistence.get_references(state_file),
        }

    writer_node.__name__ = f"{section_name.lower()}_node"
    return writer_node
