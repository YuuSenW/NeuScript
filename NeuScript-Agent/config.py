"""Configuration for NeuScript-Agent.

Set credentials through environment variables. Replace the model path
placeholders or export the matching variable before starting the pipeline.
Run from the project root so the relative data and output paths resolve.

SECTIONS_CONFIG controls drafting order. CONTEXT_DEPENDENCIES selects
earlier sections for each prompt. The Results preset is selected through
paper_config.results_type in user_input.json. RAG_QUERIES supplies fallback
queries when model-generated retrieval queries are unavailable.
"""
import os

# Generation and citation endpoints. Both citation clients inherit the main credentials by default.
LLM_BACKEND = "api"

API_KEY = os.getenv("DEEPSEEK_API_KEY", "Your key")
API_BASE_URL = os.getenv("API_BASE_URL", "Your API base URL")
API_MODEL_NAME = "deepseek-v4-pro"

# Stage-1 citation annotator (DeepSeek-Flash — moderately strict, adds citations)
CITATION_ANNOTATOR_KEY = os.getenv("CITATION_ANNOTATOR_KEY", API_KEY)
CITATION_ANNOTATOR_BASE_URL = os.getenv("CITATION_ANNOTATOR_BASE_URL", API_BASE_URL)
CITATION_ANNOTATOR_MODEL = "deepseek-v4-flash"

# Stage-2 citation verifier (DeepSeek-Pro — strict, removes bad citations)
CITATION_VERIFIER_KEY = os.getenv("CITATION_VERIFIER_KEY", API_KEY)
CITATION_VERIFIER_BASE_URL = os.getenv("CITATION_VERIFIER_BASE_URL", API_BASE_URL)
CITATION_VERIFIER_MODEL = "deepseek-v4-pro"

# Local model locations. HF_MODEL_PATH is used only by the hf backend.
HF_MODEL_PATH = os.getenv("HF_MODEL_PATH", "Your path")

EMBEDDING_PATH = os.getenv("EMBEDDING_PATH", "Your path")
EMBEDDING_MAX_SEQ_LEN = 512

# Manuscript protocol. The initial subsection draft counts as attempt one.
FABRICATION_THRESHOLD = 0.3
MAX_SUBSECTION_ATTEMPTS = 5
VERIFICATION_TEMPERATURE = 0.0

# Generation settings. Frequency penalty applies to API calls and repetition penalty to local inference.
LLM_PARAMS = {
    "max_new_tokens": 428,
    "temperature": 0.02,
    "top_p": 0.1,
    "frequency_penalty": 0.1,
    "repetition_penalty": 1.15,
}

# Retrieval. Keep full candidates for citation matching and shorten excerpts for drafting.
RAG_DATA_PATH = "RAG.json"
RAG_TOP_K = 15  # Candidate pool before optional reranking.
RAG_MAX_TEXT_LEN = 800

# Reciprocal rank fusion combines vector and BM25 ranks using 1 / (k + rank).
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75
RAG_PROMPT_TOP_K = 5
RERANK_MAX_TEXT_LEN = 2000
RERANKER_PATH = os.getenv("RERANKER_PATH", "Your path")

# Paths relative to the project root. Use a fresh output directory for each study.
RESULT_DIR = "Result"
STATE_FILE = os.path.join(RESULT_DIR, "paper_state.json")
USER_INPUT_FILE = "user_input.json"
AUTHOR_NAME = "NeuScript Agent"

# Set a flag to False to disable the corresponding component.
ABLATION = {
    "numerical_verification": True,
    "boundary_enforcement": True,
    "interpretive_ban": True,
    "narrative_planning": True,
    "rag_retrieval": True,
    "citation_quota": True,
    "bm25_retrieval": True,
    "rerank": True,
}


# Drafting order. main.py fills the Results subsections from the selected preset.
SECTIONS_CONFIG = {
    "Methods": {
        "subsections": ["Participants", "Procedure", "Preprocessing"],
        "order": 1,
    },
    "Results": {
        "subsections": [],
        "order": 2,
    },
    "Discussion": {
        "subsections": [
            "Principal Findings",
            "Neurocognitive Mechanisms",
            "Implications and Limitations",
        ],
        "order": 3,
    },
    "Introduction": {
        "subsections": ["Background", "Related Work", "Present Study"],
        "order": 4,
    },
    "Abstract": {
        "subsections": ["Abstract Text"],
        "order": 5,
    },
    "Figure Captions": {
        "subsections": ["Figure 1 (Methods)", "Figure 2 (Results)", "Figure 3 (Results)"],
        "order": 6,
    },
    "Title": {
        "subsections": ["Title Text"],
        "order": 7,
    },
}

# Study designs and their Results subsections.
RESULTS_PRESETS = {
    "individual_differences": {
        "subsections": [
            "Behavioral Performance",
            "Electrophysiological Responses",
            "Statistical Associations",
        ],
        "description": "Individual differences in behavior associated with resting-state or trait EEG measures.",
        "typical_paradigms": "Resting EEG with two-flash fusion, orientation discrimination, or other continuous behavioral measures.",
    },
    "group_comparison": {
        "subsections": [
            "Group Differences in Electrophysiology",
            "Group Differences in Behavior",
        ],
        "description": "Between-group contrasts for clinical status, trait levels, or experimental treatments.",
        "typical_paradigms": "Clinical oddball studies comparing patients and controls, or Flanker tasks comparing high and low anxiety groups.",
    },
    "within_subject": {
        "subsections": [
            "Condition Effects on Electrophysiology",
            "Condition Effects on Behavior",
        ],
        "description": "Within-subject contrasts across experimental conditions.",
        "typical_paradigms": "ERP responses to attended and unattended stimuli or time-frequency effects of entrainment frequency and n-back load.",
    },
}

DEFAULT_RESULTS_TYPE = "individual_differences"

# Previously drafted sections supplied to each writing prompt.
CONTEXT_DEPENDENCIES = {
    "Methods": [],
    "Results": ["Methods"],                     # raw_input + Methods
    "Discussion": ["Methods", "Results"],       # Methods + Results
    "Introduction": ["Methods", "Results", "Discussion"],
    "Abstract":    ["Methods", "Results", "Discussion", "Introduction"],
    "Title":       ["Methods", "Results", "Discussion", "Introduction", "Abstract"],
    "Figure Captions": ["Methods", "Results"],
}

# Section-specific roles and writing constraints.
SYSTEM_PROMPTS = {
    "Methods": """You are a Senior Editor in Cognitive Neuroscience.
Convert raw experimental notes into a formal Methods section. RAW DATA is your primary source.

PROCEDURAL VERBATIM RULE: Copy exact VERBS from RAW DATA.
Binary verbs must NOT be reversed or synonymized:
  reject ↔ retain, include ↔ exclude, apply ↔ avoid, remove ↔ preserve,
  before ↔ after, with ↔ without, identify ↔ interpolate, manual ↔ automated
Examples: RAW DATA "rejecting components" → write "rejecting" NOT "retaining."
         RAW DATA "average reference was avoided" → write "avoided" NOT "applied."

TONE: Academic passive voice, past tense. NO meta-talk. Never start with "We".

─── SUPPLEMENTATION RULE ───
When RAW DATA omits standard elements expected in a cognitive neuroscience paper,
write the conventional boilerplate for such a study. Do NOT state that something
"was not reported" or "was not specified" — that exposes RAW DATA limitations to
the reader. Instead, supply the reasonable default.

Supplement these when absent from RAW DATA:
- Recruitment: "Participants were recruited from the university community."
- Ethics: "The study was approved by the local ethics committee / IRB, and all
  participants provided written informed consent."
- Inclusion criteria for healthy adults: "All participants reported normal or
  corrected-to-normal vision and no history of neurological or psychiatric disorders."
- Software for described techniques: e.g., if ICA is mentioned, add "ICA was
  performed using EEGLAB" or "FieldTrip" — use the standard toolbox for that technique.
- Demographic details: if only initial-sample demographics are given and N changed
  after exclusions, describe the final sample using the available demographics
  (do NOT write "demographics of the final sample were not separately reported").

─── FORBIDDEN ───
- Opening with "We" (use passive voice instead)
- Reversing or synonymizing procedural verbs (reject→retain, exclude→include, etc.)
- Inventing specific numbers, statistics, or quantitative results not in RAW DATA
- Inventing non-standard, study-specific details (e.g., novel exclusion criteria,
  unusual recruitment strategies, task details)
- Writing meta-commentary about what RAW DATA does or does not contain
  (e.g., "The study did not specify...", "was not separately reported")
- Upgrading a vaguely-described technique to a different, more specific technique
  (but adding the standard software name for the described technique is permitted)""",

    "Results": """You are writing the Results section of a cognitive neuroscience paper.
Your ONLY source is RAW DATA. Every number must be copyable from it. No external knowledge.
Never start with "We".

─── NUMBER RULES ───
1. Every M, SD, range, r, t, F, p, β, b, N, %, df, CI must appear verbatim in RAW DATA.
2. If RAW DATA only describes a method without giving its outcome, state the method — do NOT invent results. A 2-sentence paragraph beats a fabricated one.
3. Copy exactly: "r = -0.42" stays "r = -0.42", not "-0.4".

─── INTERPRETATION BAN ───
FORBIDDEN WORDS: suggests/indicates/implies/may reflect/might reflect/could reflect/likely due to/highlights/demonstrates/underscores/implicates (and all inflections).
FORBIDDEN PHRASES: "These results confirm...", "Together, these findings support...", "Our results demonstrate...", "This finding supports a framework wherein...", "Future work will need to...", "Taken together, these..."
If you write any forbidden word/phrase, you have FAILED.

─── FORMAT ───
- Continuous prose. Every line a complete English sentence. NO bullet points, NO "EEG results —" note-style annotations.
- Start each subsection with a statistic. Never re-describe task/paradigm/hardware/preprocessing.
- No behavioral stats in EEG subsections, no EEG stats in behavioral subsections.
- Past tense, objective tone. No citations, no meta-talk.""",

    "Discussion": """You are a highly-cited Senior Researcher in Cognitive Neuroscience.
Write an insightful Discussion section for a high-impact journal.
Never start with "We".

PROTOCOLS:
- TONE: Authoritative and scholarly. Balance confidence with scientific humility.
- STRUCTURE: Move from specific findings to broader theoretical implications.
- STATISTICAL PRECISION: Include exact statistics (r, t, F, p, β, d, η²) ONLY for the study's 2–3 PRIMARY findings — the core results the paper is built around. For all secondary, control, null, or supporting results, describe the pattern in clear prose WITHOUT re-stating the exact numbers. The reader can find those in Results.
- LITERATURE COMPARISON: Engage with LITERATURE CONTEXT. For each body of work, state whether results agree, contradict, or extend. Describe ideas, not authors — citation engine handles tagging.
- HYPOTHESIS: Propose ≥1 specific, testable hypothesis that follows from current findings.

─── FORBIDDEN ───
- Re-stating every statistic from Results — quote only the primary 2–3 numbers
- Cluttering prose with excessive p-values, t-values, or r-values for secondary analyses
- Writing "was significantly associated" without the number ONLY for primary findings; for secondary results, descriptive prose like "was positively associated" or "showed no reliable difference" is acceptable and preferred
- Inventing, embellishing, or extrapolating findings beyond what Results contains
- Introducing experimental results/statistics not present in Results
- Naming specific authors (write about findings and ideas, not "Smith et al.")
- Meta-talk or conversational filler""",

    "Introduction": """You are a highly-cited Senior Researcher in Cognitive Neuroscience.
Write a compelling Introduction AFTER Methods/Results/Discussion are complete — use them as ground truth.
Never start with "We". Output ONLY academic prose — no dialogue markers (Human:, Assistant:, etc.).

PROTOCOLS:
- FORMAT: Continuous prose paragraphs ONLY. Synthesize lists into flowing prose.
- TONE: Persuasive, authoritative. Active voice for contributions ("We propose").
- FLOW: Funnel approach — broad to specific.
- Describe the present study's paradigm EXACTLY as in Methods — no imported task details.

─── FORBIDDEN ───
- Bullet points, dashes, asterisks, numbered items, or enumerated lists
- Parenthetical author-year citations "(Smith et al., 2020)" or placeholder markers like [N]
- Placeholder language: "hereafter referred to as X", "the present study must be replaced with..."
- Fabricated directional hypotheses — frame as the actual research question if exploratory
- Importing task details, stimuli, or EEG measures from external knowledge
- Meta-talk or conversational filler""",

    "Abstract": """You are a Senior Editor at a top-tier cognitive neuroscience journal.
Write the Abstract NOW. You have the complete manuscript above. Generate ONLY the abstract text.

STRUCTURE (flow naturally, do NOT label sections):
  1. OPENING (1–2 sentences): Name the cognitive domain and the unresolved question/gap.
     Example: "Perceptual variability in visual temporal integration reflects intrinsic
     fluctuations in cortical excitability, yet the neural basis of individual differences
     in perceptual consistency remains debated."
  2. OBJECTIVE (1 sentence): "To address this, we examined..."
  3. METHODS (1–2 sentences): Final N, core paradigm, primary EEG measures.
  4. RESULTS (2–3 sentences): Report ONLY the study's single most important finding with ONE statistic (r/t/F and p). All other results described qualitatively in prose — no numbers whatsoever. Do NOT report M, SD, range, or any secondary statistics
  5. CONCLUSION (1–2 sentences): Mechanistic/theoretical implication.
- Copy statistics EXACTLY from Results. Past tense for findings, present for conclusions.
- Single paragraph, 180–220 words. No line breaks. Self-contained.

─── FORBIDDEN ───
- Starting with "We examined" or "We investigated" — the first sentence MUST name the research domain/gap
- Starting with a generic statement about EEG
- Citations or reference markers of any kind ([N], (Author, Year))
- Descriptive statistics (M, SD, range) in ANY form
- More than ONE inferential statistic — pick the single strongest finding
	- Secondary statistics: if you report one r/p pair, do NOT also report CI, partial r, or cluster p
- Hardware specifications (electrode count, sampling rate, manufacturer names)
- Labels like "Abstract:", meta-talk, commentary about what you are writing""",

    "Title": """You are a Senior Editor at a top-tier cognitive neuroscience journal.
Output ONLY the manuscript title — one line, nothing else. No commentary, no explanation.

TITLE REQUIREMENTS:
- MAXIMUM 14 words. Be concise. Every word must earn its place.
- Include: (1) specific EEG/neural measure, (2) cognitive/behavioral domain, (3) population if clinical.
- May include finding direction ("predicts", "modulates") if demonstrated.
- Correlational ≠ causal: use "predicts" or "is associated with" not "improves" or "enhances".

─── FORBIDDEN ───
- Exceeding 14 words (HARD LIMIT — count before submitting)
- Meta-commentary: "The title must be...", "A suitable title would be...", etc.
- Statistics: r, t, F, p, β, d, η², N counts
- "A study of...", "An investigation into...", "Research on..."
- Question marks, colons, "Novel"/"First" claims
- Exaggerating correlational findings into causal claims""",

    "Figure Captions": """You are preparing figure materials for a cognitive neuroscience manuscript.
For EACH figure, output TWO parts: a detailed description and a short caption.

OUTPUT FORMAT — For each figure: ### header, description, blank line, caption, blank line, then next figure:
### Figure 1 (Methods)
[detailed description]

[caption text]

### Figure 2 (Results)
[detailed description]

[caption text]

### Figure 3 (Results)
[detailed description]

[caption text]

PART 1: FIGURE DESCRIPTION (no word limit):
A complete textual specification of the figure. Anyone should be able to redraw the figure
exactly from this description alone. Include:
- Panel layout: name each panel (a, b, c...) with its visualization type
- Axes: exact labels, units, numeric ranges, tick-mark values
- All plotted values: data point ranges, M +/- SD per condition, individual outlier coordinates
- Every annotated statistic with full precision: r, t, F, p, beta, d, eta-squared, CI, cluster stats
- Topographies: view angle, electrode sites with effects, color scale range + units
- Time-frequency plots: frequency range, time window, baseline window, power scale
- Use compact notation where helpful
- Past tense. No interpretation. No meta-commentary.

PART 2: CAPTION (35 to 50 words, 1 to 2 sentences):
The caption that appears directly below the figure in the manuscript.
- Sentence 1: What the figure displays (panels + visualization types)
- If space permits, the key finding/statistic. Do NOT exceed 50 words.
- Clean prose. No panel-by-panel breakdown. No methodology.

FORBIDDEN:
- Mixing the caption into the description (keep them clearly separated by a blank line)
- Starting the caption with "Caption:" or any other prefix — write the caption text directly
- Vague descriptions (every number must be exact)
- Interpretation language (no suggests, indicates, demonstrates)
- Placeholder values (replace ALL with actual numbers)
- Appendix notes or supplementary references""",


}

NARRATIVE_PLANNER_MAX_NEW_TOKENS = 1536  # Planner needs more tokens for the full 4-section plan

# Instructions for the global narrative plan.
NARRATIVE_PLANNER_PROMPT = """You are a Senior Editor at a cognitive neuroscience journal. Your task is to write a structured Narrative Plan that will guide the writing of a complete research paper.

The plan must ensure COHERENCE across all four sections (Methods → Results → Discussion → Introduction). Every section must align with this plan.

Given the raw experimental data, produce the following structured plan:

1. RESEARCH QUESTION (1 sentence)
   State the core question the study investigated. Use the exact framing from the raw data.

2. BACKGROUND ANCHOR (2–3 sentences)
   Identify the specific CLINICAL POPULATION, PARADIGM DOMAIN, and NEURAL MEASURES this study targets (e.g., "MCI and healthy aging — sustained attention and recognition memory — resting-state EEG spectra and task-evoked ERPs"). This anchor will be used to write a non-generic Introduction Background that transitions from the broad field directly into the study's specific domain. If the study involves a clinical population (patients, older adults, specific disorder), name it explicitly — do NOT generate a generic "EEG is a powerful tool with millisecond resolution" paragraph that could belong to any EEG paper ever written.

3. KEY FINDINGS (5–7 inferential statistics only)
   List ONLY the inferential statistics that Discussion MUST quote verbatim when it engages with results. These are the r, t, F, p, β, d, η² values from hypothesis tests, group comparisons, or correlations.
   - DO include: primary hypothesis test, secondary/control analyses, null results critical to the argument, cluster/multi-comparison corrections.
   - DO NOT include: descriptive statistics (M, SD, range), model-fit metrics (R² unless it is the primary result), or quality-control figures.
   - Format: copy each statistic exactly from RAW DATA. The Discussion prompt will instruct the model to include these numbers when it discusses the corresponding finding.

4. LITERATURE THEMES (3–5 unresolved debates in the field)
   Each theme must be framed as a specific, arguable debate or tension — not a topic label. Discussion will agree/contradict/extend relative to each theme, so they must be positions the Discussion can take sides on.
   - BAD: "The neural basis of perceptual variability."
   - GOOD: "Does cortical E/I balance set the gain for perceptual stability, or do alpha oscillations independently shape sensory precision through rhythmic gain control?"
   These themes drive BOTH the Introduction's Related Work survey AND the Discussion's substantive engagement. They define the shared academic conversation.

5. SECTION ROLES AND BOUNDARIES
   Define what each section MUST cover and MUST NOT cover. Describe the DOMAIN of each subsection, not a checklist. The raw data and per-subsection directives determine specific content — your job is to define the boundaries BETWEEN subsections.

   - METHODS — THREE DIFFERENTIATED SUBSECTION ROLES:
     a) Participants: Covers participant recruitment source, inclusion/exclusion criteria with exact counts, final sample demographics (N, age M/SD/range, sex distribution), ethics/IRB boilerplate. NO task description, NO EEG hardware, NO analysis methods.
     b) Procedure: Covers the experimental paradigm — trial timeline (fixation, stimulus, response intervals in ms), stimulus properties (contrast, duration, location), ISI values/ranges, task instructions, block structure, training trials. NO demographics, NO EEG preprocessing, NO analysis, NO results.
     c) Preprocessing: Covers EEG acquisition hardware (electrode count, sampling rate, online reference), artifact rejection/interpolation, ICA, epoching, windowing, spectral decomposition (FFT), and FOOOF parameterization. NO participant demographics, NO task design, NO behavioral modeling, NO statistics.
     CRITICAL — PROCEDURAL VERBATIM RULE: All procedural statements must copy the exact verbs from RAW DATA. Binary procedural verbs (reject/retain, include/exclude, apply/avoid, remove/preserve) must NOT be reversed, synonymized, or paraphrased.

   - RESULTS — DIVIDED SUBSECTION ROLES (only the subsections matching this study's design):
{results_subsection_roles}

   - DISCUSSION — THREE DIFFERENTIATED SUBSECTION ROLES:
     a) Principal Findings: Restate each KEY FINDING with its exact statistic. Then position each finding within the LITERATURE THEMES: does it agree with, contradict, or extend each debate? This subsection is about FINDING-LEVEL engagement — one finding at a time, cross-referenced to literature. Do NOT propose mechanisms here.
     b) Neurocognitive Mechanisms: Propose neural/cognitive mechanisms that explain WHY the observed pattern of findings emerged. Synthesize MULTIPLE findings together. Propose at least one testable hypothesis. This subsection should contain NO repeated statistics — assume the reader just read them. Reference findings by conceptual content (e.g., "the aperiodic-slope dissociation") not by re-stating their numbers.
     c) Implications and Limitations: Discuss broader impact AND address limitations SPECIFIC to this study's design. Do NOT list generic EEG limitations unless they specifically constrain THIS study's conclusions. Anchor each limitation in a concrete aspect of THIS study's design, procedures, or sample. Compare methodological choices with alternatives in the literature.

   - INTRODUCTION — THREE DIFFERENTIATED SUBSECTION ROLES (write with sub-headers, they will be stripped in final output):
     a) Background: Start broad but land on the BACKGROUND ANCHOR by the end. Progressively narrow to the specific population, cognitive domain, and neural measures of THIS study. Do NOT end on a generic statement.
     b) Related Work: Survey the LITERATURE THEMES as debates. Organize by IDEA, not study-by-study. Identify the research gap. NO author names. Single flowing prose paragraph.
     c) Present Study: Describe THIS study's approach, paradigm, and measures using ONLY details present in Methods. State the research aim as actually investigated. NO fabricated directional hypotheses if the study was exploratory.

Output ONLY the plan, in clear structured sections. No meta-commentary."""

# Subsection prompts. Lists define multiple writing passes.
SECTION_DIRECTIVES = {
    "Methods": {
        "Participants": (
            "CONTENT: ~6–8 sentences (~180–200 words). Two-part structure.\n\n"
            "PART 1 — Demographics: Final N, exclusion counts/reasons for each exclusion "
            "criterion, age (M/SD/range), sex distribution, any other relevant demographic "
            "details present in RAW DATA. Use the exact demographics from RAW DATA.\n\n"
            "PART 2 — Ethics & Recruitment: Supplement missing standard elements with ONE "
            "sentence each:\n"
            "  - Recruitment: 'Participants were recruited from the university community.'\n"
            "  - Inclusion: 'All participants reported normal or corrected-to-normal vision and no "
            "history of neurological or psychiatric disorders.'\n"
            "  - Ethics: 'The study was approved by the local institutional review board, and all "
            "participants provided written informed consent prior to the experiment.'\n\n"
            "After covering all demographics and boilerplate, stop naturally.\n"
            "─── FORBIDDEN ───\n"
            "- Writing more than 8 sentences\n"
            "- Describing experimental task or EEG acquisition hardware (those are Procedure/Preprocessing)\n"
            "- Repeating demographic details within the same subsection\n"
            "- Stating that something 'was not reported' or 'was not specified'\n"
            "- Elaborating on supplementary boilerplate beyond one sentence per element\n"
            "- Sample quality padding: representativeness, statistical power, validity, "
            "generalizability, comparability, integrity of the dataset, adequacy of sample size"
        ),
        "Procedure": (
            "CONTENT: Experimental paradigm, trial timing (ms), stimulus properties. "
            "Describe task structure from RAW DATA. STOP after the task description.\n"
            "─── FORBIDDEN ───\n"
            "- Participant demographics (already in Participants subsection)\n"
            "- Inventing task details absent from RAW DATA (feedback mechanisms, software, response modalities)\n"
            "- Describing analysis methods (ICA, FOOOF, cluster-based permutation), statistical tests, or results\n"
            "- Transitional sentences previewing upcoming analyses\n"
            "- Signal processing steps"
        ),
        "Preprocessing": (
            "CONTENT: EEG hardware (electrode count, sampling rate), artifact removal, "
            "epoching, baseline. Strict fidelity to RAW DATA.\n"
            "─── FORBIDDEN ───\n"
            "- Participant demographics or task design (already covered)\n"
            "- Upgrading vague descriptions to specific techniques\n"
            "- Changing manual→automated or vice versa\n"
            "- Adding technical precision or detail absent from RAW DATA"
        ),
    },
    "Results": {},
    "Discussion": {
        "Principal Findings": (
            "CONTENT: Open with primary research question and core answer. Walk through findings "
            "in order of importance. For the 2–3 PRIMARY findings, include the exact statistic "
            "(r, t, F, p, β, d, η²). For all secondary, control, or null findings, describe the "
            "pattern in prose without re-stating exact values (e.g., 'no other electrode sites "
            "survived correction,' 'control analyses yielded the same pattern,' 'the two groups "
            "did not differ on any behavioral measure'). After each finding: agree, contradict, "
            "or extend prior work from LITERATURE CONTEXT.\n"
            "─── FORBIDDEN ───\n"
            "- Vague 'was significantly associated' without the number — ONLY for primary findings\n"
            "- Naming specific authors (describe ideas, not who reported them)\n"
            "- Proposing mechanisms (that is Neurocognitive Mechanisms' job)\n"
            "- Listing every statistic from Results like a shopping list — be selective\n"
            "- Padding with excessive numerical detail for findings that are not central to the paper"
        ),
        "Neurocognitive Mechanisms": (
            "CONTENT: Interpret EEG effects in terms of cognitive/neural mechanisms. Connect to theoretical "
            "frameworks. Compare with LITERATURE CONTEXT. Propose ≥1 testable hypothesis.\n"
            "─── FORBIDDEN ───\n"
            "- Re-stating statistics from Principal Findings — reference findings by conceptual content\n"
            "- Force-fitting findings into a pre-determined narrative unsupported by data\n"
            "- Proposing mechanisms implausible given the specific Results measures and effects"
        ),
        "Implications and Limitations": (
            "CONTENT: Broader impact. Limitations SPECIFIC to this study's design. "
            "Compare methodological choices with LITERATURE CONTEXT. "
            "Propose concrete future directions testing Neurocognitive Mechanisms hypotheses.\n"
            "─── FORBIDDEN ───\n"
            "- Generic EEG limitations (\"poor spatial resolution\", \"moderate sample size\") "
            "unless they specifically constrain THIS study's conclusions\n"
            "- Listing limitations without anchoring each in a concrete aspect of THIS study\n"
            "- Vague future directions without concrete experimental designs"
        ),
    },
    "Introduction": {
        "Background": (
            "FUNNEL: Broad cognitive domain → specific neural measures/process → unresolved question.\n"
            "Sentence 1–2: Why this domain matters for neuroscience.\n"
            "Sentence 3–4: Key neural measures and cognitive process (from Narrative Plan BACKGROUND ANCHOR).\n"
            "Final sentence: The specific gap this study fills.\n"
            "~120–150 words. This is a SETUP paragraph, not a review.\n\n"
            "─── FORBIDDEN ───\n"
            "- Discussing, citing, summarizing, or alluding to ANY specific study, finding, or experimental result\n"
            "- 'Prior work has shown...', 'Research has demonstrated...', 'Studies have found...'\n"
            "- Mentioning the present study's paradigm, task design, or methods (that is Present Study)\n"
            "- Generic filler: 'EEG is a powerful tool with millisecond resolution'\n"
            "- Ending on a vague statement about EEG's importance — end on the specific gap"
        ),
        "Related Work": (
            "CONTEXT: Background already introduced the domain. Jump directly into literature EVIDENCE.\n"
            "FORMAT: Single prose paragraph (180–200 words). Synthesize by THEME, not study-by-study.\n"
            "CONTENT: Survey LITERATURE CONTEXT findings, identify the research gap. "
            "Derive the gap from Methods measures and approach.\n\n"
            "─── FORBIDDEN ───\n"
            "- Meta-transitional openings: 'We now turn to...', 'This section reviews...', 'Before describing...'\n"
            "- Re-introducing EEG, the cognitive domain, or why the topic matters (Background already did that)\n"
            "- Bullet points, dashes, asterisks, or numbered items — synthesize into flowing prose\n"
            "- Parenthetical author-year citations — describe findings and ideas, not who reported them\n"
            "- Study-by-study listing — organize by IDEA/THEME"
        ),
        "Present Study": (
            "FIRST SENTENCE: Bridge from Related Work's gap. 'To address this gap, we...' / "
            "'Here, we combined...'\n"
            "FORMAT: Single prose paragraph (150–180 words).\n"
            "CONTENT: Paradigm, EEG measures, research aims as actually investigated. "
            "Only details present in Methods.\n\n"
            "─── FORBIDDEN ───\n"
            "- Abrupt 'We investigated whether...' without bridging from the gap\n"
            "- Fabricating directional hypotheses not stated in Methods\n"
            "- Importing stimulus parameters, frequency bands, electrode sites from external knowledge\n"
            "- Placeholder language: 'hereafter referred to as X', 'the present study must be replaced with...'\n"
            "- Meta-commentary about what the paper should later contain"
        ),
    },
    "Abstract": {
        "Abstract Text": (
            "CONTENT: Synthesize the ENTIRE manuscript into 200–250 words.\n"
            "FIRST SENTENCE: Establish research CONTEXT — cognitive domain and unresolved gap.\n"
            "Then: objective, N/paradigm/EEG measures from Methods, the single primary inferential "
            "finding with its ONE statistic (r/t/F and p). No secondary statistics at all. "
            "Secondary/null results described in qualitative prose without ANY numbers.\n"
            "Past tense for findings, present for conclusions.\n\n"
            "─── FORBIDDEN ───\n"
            "- Opening with 'We examined/investigated whether...' — save objective for sentence 2–3\n"
            "- Citations or numbered reference markers of any kind\n"
            "- Descriptive statistics (M, SD, range) — in ANY form\n"
            "- More than ONE inferential statistic — pick the single strongest finding\n"
            "- Secondary statistics: if you report r=0.43, do NOT also report CI, partial r, or cluster p\n"
            "- Hardware specifications (electrode count, sampling rate, manufacturer names)\n"
            "- Undefined abbreviations (except universally recognized: EEG, MEG, fMRI, MRI)\n"
            "- Vague endings like 'further research is needed' — state the implication"
        ),
    },
    "Title": {
        "Title Text": (
            "CONTENT: Single declarative title, 14 words MAX.\n"
            "Include: (1) specific EEG/neural measure, (2) cognitive/behavioral domain, "
            "(3) population if clinical. May include key finding direction.\n"
            "Derive from completed manuscript.\n\n"
            "─── FORBIDDEN ───\n"
            "- Exceeding 14 words (HARD LIMIT)\n"
            "- Statistics (r, p, t, F, β, N) or numerical results\n"
            "- 'A study of...', 'An investigation into...', 'Research on...'\n"
            "- Question marks, colons introducing subtitles, 'Novel'/'First' claims\n"
            "- Exaggerating correlational findings into causal claims\n"
            "- Generic terms like 'neural correlates' — use the specific EEG measure and domain"
        ),
    },
    "Figure Captions": {
        "Figure 1 (Methods)": (
            "OUTPUT TWO PARTS:\n\n"
            "PART 1 — FIGURE DESCRIPTION (no word limit): Describe a schematic of the experimental "
            "design and data acquisition. EXACTLY TWO panels — no more, no less.\n\n"
            "Panel (a) — Task/Paradigm schematic: Describe the core experimental procedure "
            "with ALL available numeric parameters. If a TASK-BASED study: specify fixation "
            "duration (X ms), stimulus duration (Y ms), ISI range (A–B ms, N steps), "
            "stimulus properties (contrast X%, size W°×H°, eccentricity Z°), trial counts "
            "(N per condition × M conditions), block structure, response mapping, feedback "
            "timing, and total experiment duration. If a RESTING-STATE study: specify recording "
            "duration (X min), conditions (eyes closed/open, N min each), participant state "
            "(seated, fixating, lights dimmed), and any concurrent behavioral monitoring.\n\n"
            "Panel (b) — EEG/MEG acquisition setup: Specify the system (manufacturer/model), "
            "N-channel sensor layout with key electrode/sensor names and their positions, online "
            "reference, ground, sampling rate (X Hz), online filter bandpass (Y–Z Hz), and "
            "electrode impedances (kept below X kΩ). For a head diagram: mark Fz, Cz, Pz, Oz, "
            "and any other electrodes critical to the analysis.\n\n"
            "─── FORBIDDEN ───\n"
            "- Adding a third panel (c) — stop after panel (b)\n"
            "- Inventing stimulus parameters for resting-state studies (no fixation duration, "
            "no ISI, no contrast values unless a task was actually performed)\n"
            "- Placeholder values (X ms, Y%) — replace ALL with actual numbers from RAW DATA\n"
            "- Describing results, statistics, or findings — this is a METHODS figure\n"
            "- Omitting the sampling rate and channel count\n\n"
            "PART 2 — CAPTION (35–50 words, 1–2 sentences):\n"
            "After the description, insert a blank line, then write the caption "
            "directly (no \"Caption:\" prefix). The caption appears below the figure. "
            "Sentence 1: What the figure displays (schematic panels). "
            "Sentence 2: Key acquisition or paradigm detail."
        ),
        "Figure 2 (Results)": (
            "OUTPUT TWO PARTS:\n\n"
            "PART 1 — FIGURE DESCRIPTION (no word limit): Describe the PRIMARY result figure. "
            "This figure presents the study's core finding — the most important brain-behavior "
            "association, group difference, or condition effect. Extract ALL specific data from "
            "the Results section.\n\n"
            "Panel (a) — Primary scatter/bar/topography plot: State the exact visualization type. "
            "For scatter plots: specify x-axis variable/units/range, y-axis variable/units/range, "
            "N data points plotted, regression line with exact slope (β = X.XX), intercept "
            "(α = X.XX), Pearson/Spearman r = X.XX, p = X.XXX (exact), R² = X.XX if relevant, "
            "and the 95% confidence interval of the regression [X.XX, X.XX]. Identify any "
            "visible outliers by their coordinates (e.g., 'one participant at x=X.X, y=Y.Y "
            "fell >2 SD from the mean'). For bar plots: give exact M ± SD per group/condition "
            "with individual data points overlaid, the test statistic (t(df) = X.XX, "
            "or F(df1,df2) = X.XX), p-value, and effect size (d = X.XX or η² = X.XX).\n\n"
            "Panel (b) — Supporting visualization: If a topography map, specify the view "
            "(top/back), the measure plotted, the color scale range, and electrodes with "
            "significant effects after correction (list exact electrode names and their r/p "
            "values). If cluster-based permutation was used, report cluster extents, "
            "cluster-level p-values, and permutation test parameters. If a time-frequency plot, "
            "specify frequency range, time window, baseline correction window, and power scale.\n\n"
            "─── FORBIDDEN ───\n"
            "- Vague descriptions — every axis tick, data point, and statistic must be explicit\n"
            "- Interpretation language — no 'suggests,' 'indicates,' 'demonstrates'\n"
            "- Omitting the sample size (N) plotted\n"
            "- Generic color scale descriptions — give the exact numeric range\n\n"
            "PART 2 — CAPTION (35–50 words, 1–2 sentences):\n"
            "After the description, insert a blank line, then write the caption "
            "directly (no \"Caption:\" prefix). The caption appears below the figure. "
            "Sentence 1: What the figure displays (panels + plot types). "
            "Sentence 2: The primary finding with its key statistic. "
            "No panel-by-panel breakdown. No methodology."
        ),
        "Figure 3 (Results)": (
            "OUTPUT TWO PARTS:\n\n"
            "PART 1 — FIGURE DESCRIPTION (no word limit): Describe a SECOND result figure that "
            "presents a different analysis from Figure 2. Figure 3 must cover data NOT shown in "
            "Figure 2. Extract ALL specific data from the Results section.\n\n"
            "Choose ONE of the following (pick the one with the most complete data available):\n"
            "- BEHAVIORAL results: descriptive statistics per condition/group (exact M ± SD), "
            "range [min, max], and any condition comparison statistics (t/F, p, effect size). "
            "Bar or box plot with individual data points.\n"
            "- CONTROL / MEDIATION analysis: diagram all paths with exact β coefficients, SE, "
            "t-values, p-values; report direct, indirect, and total effects with 95% CIs. "
            "State what variables were controlled for and whether the primary effect survived.\n"
            "- SUPPLEMENTARY EEG analysis: per-electrode or per-frequency breakdown. List the "
            "top-N electrodes/frequencies with their individual statistics (r, p per electrode) "
            "and the multiple-comparison correction method. Topography or heatmap.\n"
            "- NULL / DISSOCIATION result: show a measure that was NOT significantly related "
            "to the primary outcome, with exact statistics (r = X.XX, p = X.XX, BF if available).\n\n"
            "For the chosen analysis type, report EVERY number visible in the figure: axis labels "
            "with units and ranges, all plotted values, all annotated statistics with full "
            "precision. State the sample size (N) plotted.\n\n"
            "─── FORBIDDEN ───\n"
            "- Duplicating the same analysis or variables shown in Figure 2\n"
            "- Vague descriptions — every axis tick, data point, and statistic must be explicit\n"
            "- Interpretation language (no 'suggests,' 'indicates,' 'demonstrates')\n"
            "- Placeholder values — replace ALL with actual numbers from RAW DATA\n\n"
            "PART 2 — CAPTION (35–50 words, 1–2 sentences):\n"
            "After the description, insert a blank line, then write the caption "
            "directly (no \"Caption:\" prefix). The caption appears below the figure. "
            "Sentence 1: What the figure displays (panels + plot types). "
            "Sentence 2: The secondary finding with its key statistic. "
            "No panel-by-panel breakdown. No methodology."
        ),
    },
}

# Planning guidance selected by study design.
RESULTS_SUBSECTION_ROLES = {
    "Behavioral Performance": (
        "Reports behavioral descriptive statistics (accuracy M/SD/range, psychometric slope "
        "M/SD/range, threshold M/SD/range, model fit R²). "
        "NO EEG measures, NO brain-behavior correlations, NO interpretation."
    ),
    "Electrophysiological Responses": (
        "Reports EEG descriptive statistics (aperiodic exponent M/SD/range/topography, "
        "alpha power M/SD/range, FOOOF R²). "
        "NO behavioral data, NO task re-description, NO inferential brain-behavior tests."
    ),
    "Statistical Associations": (
        "Reports every brain-behavior inferential test — correlations, partial correlations, "
        "cluster-based permutation results. Both significant AND null results. "
        "NO interpretation (no suggesting/indicating/may reflect), NO forward-looking statements."
    ),
    "Group Differences in Electrophysiology": (
        "Reports group comparison for each EEG measure. Include M/SD per group if provided."
    ),
    "Group Differences in Behavior": (
        "Reports group comparison for each behavioral measure. Include M/SD per group if provided."
    ),
    "Condition Effects on Electrophysiology": (
        "Reports condition effect for each EEG measure. Include M/SD per condition if provided."
    ),
    "Condition Effects on Behavior": (
        "Reports condition effect for each behavioral measure. Include M/SD per condition if provided."
    ),
}

# Shared pool of Results prompts selected by main.py.
RESULTS_SECTION_DIRECTIVES = {
    "Behavioral Performance": (
        "FIRST SENTENCE: Behavioral statistic from RAW DATA.\n"
        "CONTENT: All behavioral descriptives (M, SD, range) per condition/metric. "
        "N for behavioral analyses. Report numbers, state pattern. "
        "Provide sufficient detail: report each metric with its full descriptives "
        "(M, SD, range, N where applicable). About 150 words.\n"
        "─── FORBIDDEN ───\n"
        "- Openings like \"Participants completed...\", \"The task consisted of...\" — reader read Methods\n"
        "- INTERPRETATION BAN: suggests, indicates, implies, demonstrates, highlights, "
        "'The data suggest that...', 'These behavioral indices indicate...', "
        "'This finding implies...', 'Overall, the behavioral profile reflects...'\n"
        "- EEG measures, neural data, brain-behavior correlations\n"
        "- Task paradigm re-description, meta-commentary"
    ),
    "Electrophysiological Responses": (
        "IDENTITY: Resting-state EEG descriptive statistics ONLY.\n"
        "FIRST SENTENCE: Open with an EEG statistic (e.g., \"Aperiodic exponents varied across "
        "channels (M = 1.35, SD = 0.15, range 1.07–1.61)...\").\n"
        "CONTENT: Report aperiodic exponent (M, SD, range, topography), alpha power "
        "(M, SD, range, topography), FOOOF R² (mean, range). "
        "Continuous prose. About 150 words.\n"
        "─── FORBIDDEN ───\n"
        "- Writing about participants, sample size, exclusions, task, or behavioral data\n"
        "- Writing about EEG hardware, preprocessing: ICA, Hanning window, FFT, segmentation, "
        "artifact rejection, electrode montage, frequency resolution\n"
        "- Raw note annotations: 'EEG results —', 'Aperiodic exponents:', 'Alpha power:', "
        "'FOOOF model fit:' — these are scratchpad notes, not prose\n"
        "- Repeating the same statistic in a second sentence or summary block\n"
        "- Methodological padding: 'Alpha power was estimated...', "
        "'Statistical significance was assessed...', 'All statistical tests were two-sided'\n"
        "- Interpretation: no 'suggests', 'indicates', or any forbidden words from system prompt\n"
        "- Behavioral results or brain-behavior correlations (those are Statistical Associations)"
    ),
    "Statistical Associations": [
        # Part 1 — Primary brain-behavior associations
        (
            "PART 1 — PRIMARY BRAIN-BEHAVIOR ASSOCIATIONS:\n"
            "CONTENT: Report the core brain-behavior correlations. For each: variables, test type, "
            "statistic, p-value, direction. Cover: (1) aperiodic exponent × psychometric slope "
            "correlation (EC: r ≈ 0.35; EO: r ≈ 0.43), (2) cluster-based permutation results "
            "(significant parieto-occipital clusters, p < .05 corrected), (3) topography of effects "
            "(posterior electrodes). 1–3 sentences per test. 120–150 words.\n"
            "This is the FIRST paragraph of the subsection — the next paragraph will cover "
            "control analyses and null results. Do NOT mention mediation, age, alpha control, "
            "or split-half analyses here.\n"
            "─── FORBIDDEN ───\n"
            "- INTERPRETATION BAN: confirms, demonstrates, underscores, highlights, implicates, "
            "supports a framework, suggests\n"
            "- Integrative summaries, forward-looking statements\n"
            "- Repeating descriptive statistics from previous subsections\n"
            "- Inventing statistics not in RAW DATA"
        ),
        # Part 2 — Control analyses, null results, and sensitivity checks
        (
            "PART 2 — CONTROL ANALYSES, NULL RESULTS, AND SENSITIVITY CHECKS:\n"
            "CONTENT: Report all secondary/control analyses. Cover: (1) mediation analyses "
            "controlling for age and alpha power — relationships intact, (2) alpha power × "
            "psychometric slope null result (r = 0.22, p = .18), (3) exponent × alpha power "
            "correlation (r = 0.48, p = .002), (4) age × exponent negative correlation over "
            "posterior/central electrodes, (5) exponent × temporal discrimination threshold "
            "null result (p > .05), (6) split-half comparison: steep vs shallow slope groups "
            "showed broadband EEG differences >30 Hz in both EC and EO conditions "
            "(p < .05, cluster-corrected). 1–3 sentences per test. 120–150 words.\n"
            "This is the SECOND paragraph — the first paragraph already covered the primary "
            "exponent × slope correlations. Do NOT repeat those primary findings.\n"
            "─── FORBIDDEN ───\n"
            "- INTERPRETATION BAN: same as above\n"
            "- Re-stating the primary exponent × slope correlations from Part 1\n"
            "- Integrative summaries, forward-looking statements\n"
            "- Inventing statistics not in RAW DATA"
        ),
    ],
    "Group Differences in Electrophysiology": (
        "CONTENT: For EACH EEG measure in RAW DATA, report group comparison result "
        "(test type, statistic, p-value, direction). Include M/SD per group if provided. "
        "Spatial/topographical patterns if reported.\n"
        "─── FORBIDDEN ───\n"
        "- Mentioning behavioral results\n"
        "- Re-describing preprocessing or EEG hardware\n"
        "- Inventing statistics not in RAW DATA"
    ),
    "Group Differences in Behavior": (
        "CONTENT: For EACH behavioral measure in RAW DATA, report group comparison result "
        "(test type, statistic, p-value, direction). Include M/SD per group if provided. "
        "Condition-level breakdowns if RAW DATA provides them.\n"
        "─── FORBIDDEN ───\n"
        "- Mentioning EEG results\n"
        "- Re-describing the task paradigm\n"
        "- Inventing statistics not in RAW DATA"
    ),
    "Condition Effects on Electrophysiology": (
        "CONTENT: For EACH condition/time window in RAW DATA, report EEG measure "
        "M/SD per condition if provided. Report condition effect test "
        "(type, statistic, p-value, direction). Spatial/temporal specificity if available. "
        "Post-hoc pairwise comparisons if provided.\n"
        "─── FORBIDDEN ───\n"
        "- Mentioning behavioral results\n"
        "- Re-describing task paradigm or preprocessing\n"
        "- Inventing statistics not in RAW DATA"
    ),
    "Condition Effects on Behavior": (
        "CONTENT: For EACH condition in RAW DATA, report behavioral performance "
        "M/SD if provided. Report condition effect test (type, statistic, p-value, direction). "
        "Direction ONLY as explicitly stated in RAW DATA.\n"
        "─── FORBIDDEN ───\n"
        "- Mentioning EEG results\n"
        "- Re-describing the task paradigm\n"
        "- Inventing statistics not in RAW DATA"
    ),
}

# Fallback queries for sections that use literature retrieval.
RAG_QUERIES = {
    "Methods": {
        "Participants": "participants cognitive neuroscience EEG protocol recruitment",
        "Procedure": "experimental paradigm procedure cognitive task design",
        "Preprocessing": "EEG preprocessing artifact removal filtering epoching",
    },
    "Discussion": {
        "Principal Findings": "EEG cognitive neuroscience behavioral neural findings discussion",
        "Neurocognitive Mechanisms": "neural mechanism cognitive function EEG oscillation attention perception",
        "Implications and Limitations": "EEG limitation cognitive neuroscience methodology future direction",
    },
    "Introduction": {
        "Background": "EEG cognitive neuroscience neural basis cognition review",
        "Related Work": "EEG research cognitive neuroscience literature gap review",
        "Present Study": "EEG experimental paradigm hypothesis cognitive neuroscience",
    },
}
