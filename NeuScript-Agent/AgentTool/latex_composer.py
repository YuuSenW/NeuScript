"""
LaTeX Composer - read paper_state.json, generate .tex and compile PDF.
Pure structural assembly, no LLM dependency.

Usage:
    python latex_composer.py [paper_state.json path] [output dir] [author name]
"""

import json
import re
import sys
import os

# ── LaTeX Preamble ───────────────────────────────────────────────

LATEX_PREAMBLE = r"""\documentclass[12pt,a4paper]{article}

% ── Layout ──
\usepackage[margin=2.5cm]{geometry}
\usepackage{setspace}
\onehalfspacing
\usepackage{indentfirst}

% ── Fonts & encoding ──
\usepackage[T1]{fontenc}
\usepackage{textcomp}
\usepackage{lmodern}
\usepackage[utf8]{inputenc}

% ── Citations & links ──
\usepackage[numbers,sort&compress]{natbib}
\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}
\usepackage{doi}

% ── Figures & tables ──
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{caption}

% ── Math & symbols ──
\usepackage{amsmath,amssymb}
\usepackage{siunitx}

% ── Headers ──
\usepackage{fancyhdr}
\makeatletter
\pagestyle{fancy}
\fancyhf{}
\fancyhead[R]{\small\itshape\@runningtitle}
\fancyfoot[C]{\thepage}
\renewcommand{\headrulewidth}{0.4pt}

% ── Title metadata ──
\newcommand{\@runningtitle}{}
\newcommand{\runningtitle}[1]{\renewcommand{\@runningtitle}{#1}}
\makeatother

% ── Abstract environment ──
\renewenvironment{abstract}{%
  \small
  \begin{center}%
    \bfseries Abstract
  \end{center}%
  \list{}{%
    \setlength{\leftmargin}{1.5cm}%
    \setlength{\rightmargin}{1.5cm}%
  }%
  \item\relax
}{\endlist}

% ── Bibliography style ──
\bibliographystyle{plainnat}
"""

LATEX_BEGIN_DOCUMENT = r"""
\begin{document}

\title{<<<TITLE>>>}
\author{<<<AUTHOR>>>}
\runningtitle{<<<RUNNING_TITLE>>>}
\date{}

\maketitle
\thispagestyle{fancy}
"""

# ── Subsection name to LaTeX label mapping ───────────────────────

SUBSECTION_LATEX_LABEL = {
    # Introduction - numbered subsections
    "Background":    r"\subsection{Background}",
    "Related Work":  r"\subsection{Related Work}",
    "Present Study": r"\subsection{Present Study}",
    # Methods - numbered
    "Participants":  r"\subsection{Participants}",
    "Procedure":     r"\subsection{Procedure}",
    "Preprocessing": r"\subsection{EEG Data Acquisition and Preprocessing}",
    # Results - numbered
    "Sample Characteristics":          r"\subsection{Sample Characteristics}",
    "Behavioral Performance":           r"\subsection{Behavioral Performance}",
    "Electrophysiological Responses":   r"\subsection{Electrophysiological Responses}",
    "Statistical Associations":        r"\subsection{Statistical Associations}",
    "Condition Effects on Electrophysiology": r"\subsection{Condition Effects on Electrophysiology}",
    "Condition Effects on Behavior":    r"\subsection{Condition Effects on Behavior}",
    "Group Differences in Electrophysiology": r"\subsection{Group Differences in Electrophysiology}",
    "Group Differences in Behavior":    r"\subsection{Group Differences in Behavior}",
    # Discussion - numbered
    "Principal Findings":          r"\subsection{Principal Findings}",
    "Neurocognitive Mechanisms":   r"\subsection{Neurocognitive Mechanisms}",
    "Implications and Limitations": r"\subsection{Implications and Limitations}",
    # Figure Captions — labeled as figure captions, not subsections
    "Figure 1 (Methods)":  r"\caption{Figure 1 (Methods): ",
    "Figure 2 (Methods)":  r"\caption{Figure 2 (Methods): ",
    "Figure 3 (Results)":  r"\caption{Figure 3 (Results): ",
}

# Section order and default subsection order
SECTION_ORDER = [
    ("Introduction", ["Background", "Related Work", "Present Study"]),
    ("Methods",      ["Participants", "Procedure", "Preprocessing"]),
    ("Results",      None),
    ("Discussion",   ["Principal Findings", "Neurocognitive Mechanisms",
                      "Implications and Limitations"]),
]

# ── Unicode normalization map ────────────────────────────────────
# Keys are Unicode chars found in model output that pdflatex can't handle.
# Defined via chr() so the Python source stays pure ASCII.

_UNICODE_REPLACEMENTS = [
    (chr(0x202F), ' '),        # narrow no-break space
    (chr(0x2009), ' '),        # thin space
    (chr(0x2212), '-'),        # minus sign
    (chr(0x2013), '--'),       # en dash
    (chr(0x2014), '---'),      # em dash
    (chr(0x2018), "'"),        # left single quote
    (chr(0x2019), "'"),        # right single quote
    (chr(0x201C), "``"),       # left double quote
    (chr(0x201D), "''"),       # right double quote
    (chr(0x03BC), r'\textmu{}'),            # mu
    (chr(0x00B2), r'\textsuperscript{2}'),  # superscript 2
    (chr(0x0394), r'$\Delta$'),             # Greek Delta (U+0394)
    (chr(0x03B1), r'$\alpha$'),             # Greek alpha
    (chr(0x03B2), r'$\beta$'),              # Greek beta
    (chr(0x03B8), r'$\theta$'),             # Greek theta
    (chr(0x03B7), r'$\eta$'),               # Greek eta
    (chr(0x03C3), r'$\sigma$'),             # Greek sigma
    (chr(0x2264), r'$\leq$'),               # ≤
    (chr(0x2265), r'$\geq$'),               # ≥
    (chr(0x2260), r'$\neq$'),               # ≠
    (chr(0x00B1), r'$\pm$'),                # ±
    (chr(0x00D7), r'$\times$'),             # ×
    (chr(0x00F7), r'$\div$'),               # ÷
    (chr(0x03C7), r'$\chi$'),               # chi
    (chr(0x03C0), r'$\pi$'),                # pi
    (chr(0x2248), r'$\approx$'),            # ≈
]


# ── Text processing ──────────────────────────────────────────────

def _parse_subsections(raw_text):
    """Parse '### SubName\n\ntext\n\n### SubName2\n\ntext2' into {SubName: text}."""
    if not raw_text:
        return {}
    blocks = re.split(r'\n(?=###\s)', raw_text.strip())
    result = {}
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if block.startswith("### "):
            lines = block.split("\n", 1)
            sub_name = lines[0][4:].strip()
            text = lines[1].strip() if len(lines) > 1 else ""
            result[sub_name] = text
        else:
            result["Body"] = block.strip()
    return result


def _extract_text(raw):
    """Extract plain text from a section value (handles both dict and string)."""
    if not raw:
        return ""
    if isinstance(raw, dict):
        text = next(iter(raw.values()), "")
        return text.strip() if text else ""
    raw = raw.strip()
    if raw.startswith("### "):
        raw = raw.split("\n", 1)[-1].strip()
    return raw


def convert_citations(text):
    """Convert [N] citation markers to LaTeX \\cite{N}."""
    return re.sub(r'\[(\d+(?:\s*,\s*\d+)*)\]', r'\\cite{\1}', text)


def escape_latex(text):
    """Escape LaTeX special chars and normalize Unicode for pdflatex.
    Order matters: escape ASCII specials first, then replace Unicode —
    otherwise Unicode replacements that produce LaTeX commands (e.g.
    \\textmu{}) would have their braces escaped by the subsequent
    special-char pass."""
    # LaTeX special chars (all ASCII)
    for char, repl in [
        ('%', r'\%'), ('&', r'\&'), ('#', r'\#'),
        ('_', r'\_'), ('$', r'\$'), ('{', r'\{'),
        ('}', r'\}'), ('~', r'\textasciitilde{}'),
        ('^', r'\textasciicircum{}'),
    ]:
        text = text.replace(char, repl)
    # Unicode normalization — runs AFTER so that \\textmu{} etc. survive
    for char, repl in _UNICODE_REPLACEMENTS:
        text = text.replace(char, repl)
    return text


# ── Main assembly ────────────────────────────────────────────────

def compose_latex(paper_state_path, output_dir=None, author="NeuScript-Agent",
                  bibfile="references"):
    """Read paper_state.json, generate .tex, compile PDF."""
    with open(paper_state_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    sections = data.get("sections", data)
    references = data.get("references", [])

    if output_dir is None:
        output_dir = os.path.dirname(paper_state_path) or "."
    os.makedirs(output_dir, exist_ok=True)

    # ── Title (extract early for filename) ──
    title_raw = sections.get("Title", "")
    title_text = _extract_text(title_raw)

    # Sanitize title for use as filename
    safe_title = re.sub(r'[<>:"/\\|?*]', '', title_text)       # strip illegal chars
    safe_title = re.sub(r'\s+', '_', safe_title.strip())       # spaces → underscores
    safe_title = re.sub(r'[,_;:!?]+$', '', safe_title)         # strip trailing punct
    if len(safe_title) > 80:
        # truncate at last complete word (underscore boundary)
        safe_title = safe_title[:80].rsplit('_', 1)[0]
    base_name = safe_title if safe_title else "paper"

    tex_path = os.path.join(output_dir, base_name + ".tex")

    abstract_raw = sections.get("Abstract", "")
    abstract_text = _extract_text(abstract_raw)

    # Running title (truncate <= 55 chars)
    running_title = title_text
    if len(running_title) > 55:
        running_title = running_title[:55].rsplit(" ", 1)[0]

    # ── Build body ──
    body = []

    # Abstract
    if abstract_text:
        body.append("\\begin{abstract}")
        body.append(convert_citations(escape_latex(abstract_text)))
        body.append("\\end{abstract}\n")

    # Four major sections (Figure Captions handled separately after References)
    for section_name, default_subs in SECTION_ORDER:
        if section_name == "Figure Captions":
            continue  # rendered after References
        raw = sections.get(section_name, "")
        if not raw:
            continue

        # Compatible with dict (new) and string (old with ### markers)
        if isinstance(raw, dict):
            subs = raw
        else:
            subs = _parse_subsections(raw)
        if not subs:
            continue

        body.append(f"\\section{{{section_name}}}")

        # Determine subsection order
        if default_subs is not None:
            sub_order = [s for s in default_subs if s in subs]
        else:
            sub_order = list(subs.keys())

        # Fallback: when expected subkeys don't match (e.g., Introduction stored
        # as {"Body": "..."} after citation node stripped headers), write all
        # available content as continuous prose without subsection headings.
        if not sub_order and subs:
            all_text = "\n\n".join(v.strip() for v in subs.values() if v and v.strip())
            if all_text:
                body.append(convert_citations(escape_latex(all_text)))
                body.append("")
            continue

        for i, sub_name in enumerate(sub_order):
            text = subs[sub_name].strip()
            if not text:
                continue

            label = SUBSECTION_LATEX_LABEL.get(
                sub_name, f"\\subsection{{{sub_name}}}"
            )
            body.append(label)
            body.append(convert_citations(escape_latex(text)))
            body.append("")

    # ── References ──
    if references:
        body.append("\\begin{thebibliography}{99}")
        for i, ref in enumerate(references):
            bib = _format_bibitem(i, ref)
            body.append(bib)
            body.append("")
        body.append("\\end{thebibliography}")

    # ── Appendix: Figure Captions ──
    fig_raw = sections.get("Figure Captions", "")
    if fig_raw:
        if isinstance(fig_raw, dict):
            fig_subs = fig_raw
        else:
            fig_subs = _parse_subsections(fig_raw)
        if fig_subs:
            body.append("\\section*{Appendix: Figure Captions}")
            fig_order = ["Figure 1 (Methods)", "Figure 2 (Results)", "Figure 3 (Results)"]
            for fig_name in fig_order:
                fig_data = fig_subs.get(fig_name, "")
                if not fig_data:
                    continue
                short_name = fig_name.replace(" (Methods)", "").replace(" (Results)", "")

                # Handle nested dict (new format: {"description":..., "caption":...})
                if isinstance(fig_data, dict):
                    desc = (fig_data.get("description") or "").strip()
                    caption = (fig_data.get("caption") or "").strip()
                    if caption:
                        body.append(f"\\subsection*{{{short_name}}}")
                        body.append(escape_latex(caption))
                        body.append("")
                    if desc:
                        body.append("\\begin{quote}\\small\\itshape")
                        body.append("\\textbf{Figure Specification:} " + escape_latex(desc))
                        body.append("\\end{quote}")
                        body.append("")
                else:
                    text = str(fig_data).strip()
                    body.append(f"\\subsection*{{{short_name}}}")
                    body.append(escape_latex(text))
                    body.append("")

    # ── Assemble document ──
    latex = LATEX_PREAMBLE
    latex += LATEX_BEGIN_DOCUMENT.replace("<<<TITLE>>>", escape_latex(title_text))
    latex = latex.replace("<<<AUTHOR>>>", escape_latex(author))
    latex = latex.replace("<<<RUNNING_TITLE>>>", escape_latex(running_title))

    latex += "\n".join(body)
    latex += "\n\\end{document}\n"

    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write(latex)

    # Stats
    written_sections = []
    for s, _ in SECTION_ORDER:
        raw = sections.get(s, "")
        if isinstance(raw, dict):
            if any(v.strip() for v in raw.values() if v):
                written_sections.append(s)
        elif raw and raw.strip():
            written_sections.append(s)
    print(f"--- [LaTeX] .tex written to: {tex_path}")
    print(f"    Sections: {written_sections}")
    print(f"    References: {len(references)}")

    # ── Compile PDF ──
    pdf_path = compile_pdf(tex_path, output_dir)

    return tex_path, pdf_path


def _format_bibitem(index, ref):
    """Format one reference as \\bibitem entry."""
    title = ref.get("title", "")
    doi_match = re.search(r'https://doi\.org/(\S+)', title)
    doi = doi_match.group(1) if doi_match else None
    clean = re.sub(r'\s*https?://\S+', '', title).strip()
    clean = escape_latex(clean)
    bib = f"\\bibitem{{{index+1}}} {clean}"
    if doi:
        bib += f"\n\\doi{{{doi}}}"
    return bib


# ── PDF compilation ──────────────────────────────────────────────

def compile_pdf(tex_path, output_dir):
    """Compile .tex to .pdf (run pdflatex twice to resolve citations)."""
    import subprocess
    tex_dir = os.path.dirname(os.path.abspath(tex_path))
    tex_name = os.path.basename(tex_path)
    pdf_name = os.path.splitext(tex_name)[0] + ".pdf"
    pdf_path = os.path.join(tex_dir, pdf_name)

    print(f"--- [PDF] Compiling {tex_name} ...")
    for run in [1, 2]:
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-output-directory",
             os.path.abspath(tex_dir), tex_name],
            cwd=tex_dir,
            capture_output=True,
            timeout=60,
        )
        rc = result.returncode
        stdout = (result.stdout or b"").decode("utf-8", errors="replace")
        if rc != 0:
            err_lines = [l for l in stdout.split("\n") if l.startswith("!")]
            print(f"--- [PDF] Run {run}: exit={rc}, {len(err_lines)} errors")
            if err_lines and run == 2:
                for l in err_lines[:5]:
                    print(f"    {l}")
        else:
            print(f"--- [PDF] Run {run}: OK")

    # Clean up auxiliary files
    for ext in [".aux", ".log", ".out", ".toc"]:
        aux = os.path.join(tex_dir, os.path.splitext(tex_name)[0] + ext)
        if os.path.exists(aux):
            os.remove(aux)

    if os.path.exists(pdf_path):
        print(f"--- [PDF] Written to: {pdf_path}")
        return pdf_path
    else:
        print(f"--- [PDF] WARNING: PDF not generated. Check {tex_path} for LaTeX errors.")
        return ""


# ── CLI ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    input_path = sys.argv[1] if len(sys.argv) > 1 else "paper_state.json"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    author = sys.argv[3] if len(sys.argv) > 3 else "NeuScript Agent"

    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found.")
        sys.exit(1)

    compose_latex(input_path, output_dir, author=author)
