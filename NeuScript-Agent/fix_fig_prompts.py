"""Migrate figure prompts in a legacy configuration supplied on the command line."""
import argparse
from pathlib import Path


def migrate(path):
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()

    # ── 1. Replace SYSTEM PROMPT ──
    old_sys_start = content.find('\n    "Figure Captions": """')
    old_sys_end = content.find('""",', old_sys_start + 27)
    next_line = old_sys_end + 4
    if old_sys_start == -1 or old_sys_end == -1:
        print("ERROR: Could not find system prompt boundaries")
        exit(1)

    old_sys = content[old_sys_start:next_line]

    new_sys = '''
        "Figure Captions": """You are preparing figure materials for a cognitive neuroscience manuscript.
    For EACH figure, output TWO parts: a detailed description and a short caption.

    OUTPUT FORMAT — Three subsections, each containing two parts separated by a blank line:
    ### Figure 1 (Methods)
    [detailed description — as long as needed]

    ### Figure 2 (Results)
    [detailed description — as long as needed]

    ### Figure 3 (Results)
    [detailed description — as long as needed]

    PART 1 — FIGURE DESCRIPTION (no word limit):
    A complete textual specification of the figure. Anyone should be able to redraw the figure
    exactly from this description alone. Include:
    - Panel layout: name each panel (a, b, c...) with its visualization type
    - Axes: exact labels, units, numeric ranges, tick-mark values
    - All plotted values: data point ranges, M +/- SD per condition, individual outlier coordinates
    - Every annotated statistic with full precision: r, t, F, p, beta, d, eta-squared, CI, cluster stats
    - Topographies: view angle, electrode sites with effects, color scale range + units
    - Time-frequency plots: frequency range, time window, baseline window, power scale
    - Use compact notation where helpful: "x-axis: exponent (1.0-1.8), y-axis: slope (0.0-0.5)"
    - Past tense. No interpretation. No meta-commentary.

    PART 2 — CAPTION (50-80 words, 2-3 sentences):
    The caption that appears directly below the figure in the manuscript.
    - Sentence 1: What the figure displays (panels + visualization types)
    - Sentence 2: The primary finding or key statistic
    - Clean prose. No panel-by-panel breakdown. No methodology.

    --- FORBIDDEN ---
    - Mixing the caption into the description - keep them clearly separated by a blank line
    - Vague descriptions - every number must be exact
    - Interpretation language (no "suggests," "indicates," "demonstrates")
    - Placeholder values (X ms, Y%) - replace ALL with actual numbers
    - Appendix notes or supplementary references""",

    '''

    content = content.replace(old_sys, new_sys)
    print("1. System prompt replaced")

    # ── 2. Replace PART 1 label ──
    content = content.replace("PART 1 — DETAILED CAPTION", "PART 1 — FIGURE DESCRIPTION")
    count = content.count("PART 1 — FIGURE DESCRIPTION")
    print(f"2. PART 1 labels replaced: {count}")

    # ── 3. Replace all "PART 2 — APPENDIX NOTE" blocks with "PART 2 — CAPTION" ──
    # Figure 1
    old_f1p2_start = content.find('PART 2 — APPENDIX NOTE (40–60 words)')
    if old_f1p2_start > 0:
        # Find the end of this string (the closing ')  after the next few lines)
        f1p2_end = content.find('\n        ),\n    },\n    "Figure 2"', old_f1p2_start)
        if f1p2_end == -1:
            f1p2_end = content.find('\n        ),\n    },\n    "Title"', old_f1p2_start)
        if f1p2_end > 0:
            old_f1p2 = content[old_f1p2_start - 12:f1p2_end]  # include leading whitespace
            new_f1p2 = (
                'PART 2 — CAPTION (50-80 words, 2-3 sentences):\\n"\n'
                '            "A blank line after the description, then a short caption for below the figure.\\n"\n'
                '            "Sentence 1: What the figure displays. Sentence 2: Key acquisition/task detail."'
            )
            content = content.replace(old_f1p2, new_f1p2)
            print("3. Figure 1 PART 2 replaced")
        else:
            print("3. Figure 1 PART 2 end not found")
    else:
        print("3. Figure 1 PART 2 not found (checking if already replaced)")

    # Figure 2
    old_f2p2_start = content.find('PART 2 — APPENDIX NOTE (40–60 words)')
    if old_f2p2_start > 0:
        f2p2_end = content.find('\n        ),\n    },\n    "Figure 3"', old_f2p2_start)
        if f2p2_end > 0:
            old_f2p2 = content[old_f2p2_start - 12:f2p2_end]
            new_f2p2 = (
                'PART 2 — CAPTION (50-80 words, 2-3 sentences):\\n"\n'
                '            "A blank line after the description, then a short caption for below the figure.\\n"\n'
                '            "Sentence 1: What the figure displays (panels + plot types).\\n"\n'
                '            "Sentence 2: The primary finding with its key statistic."'
            )
            content = content.replace(old_f2p2, new_f2p2)
            print("4. Figure 2 PART 2 replaced")
        else:
            print("4. Figure 2 PART 2 end not found")
    else:
        print("4. Figure 2 PART 2 not found")

    # Figure 3
    old_f3p2_start = content.find('PART 2 — APPENDIX NOTE (40–60 words)')
    if old_f3p2_start > 0:
        f3p2_end = content.find('\n        ),\n    },\n}', old_f3p2_start)
        if f3p2_end > 0:
            old_f3p2 = content[old_f3p2_start - 12:f3p2_end]
            new_f3p2 = (
                'PART 2 — CAPTION (50-80 words, 2-3 sentences):\\n"\n'
                '            "A blank line after the description, then a short caption for below the figure.\\n"\n'
                '            "Sentence 1: What the figure displays (panels + plot types).\\n"\n'
                '            "Sentence 2: The secondary finding with its key statistic."'
            )
            content = content.replace(old_f3p2, new_f3p2)
            print("5. Figure 3 PART 2 replaced")
        else:
            print("5. Figure 3 PART 2 end not found")
    else:
        print("5. Figure 3 PART 2 not found")

    # ── Also replace any remaining "APPENDIX NOTE" references in the directive strings ──
    content = content.replace("APPENDIX NOTE", "CAPTION")
    content = content.replace("Appendix Note:", "Caption:")
    print("6. Remaining APPENDIX NOTE references replaced")

    compile(content, str(path), "exec")
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print("\nDone.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Path to a legacy configuration to update in place")
    migrate(parser.parse_args().path)
