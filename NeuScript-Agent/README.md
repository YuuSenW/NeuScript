# NeuScript-Agent

NeuScript-Agent turns a study description and statistical results into an English manuscript draft for cognitive neuroscience. It uses LangGraph to plan the paper, draft sections, check numerical claims, add citations, and render LaTeX and PDF files. The included presets cover EEG and behavioral studies.

**Start here:** edit [config.py](config.py) or set the environment variables below, then prepare [user_input.json](user_input.json). Run commands from the directory containing [main.py](main.py).

## Quick start

### 1. Create an environment

Use Python 3.11 and a TeX installation that provides `pdflatex`. The following commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
pdflatex --version
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` and use `export NAME="value"` to set variables.

### 2. Configure models and credentials

The default writer uses an OpenAI-compatible endpoint. Retrieval uses a local embedding model even when the writer runs through an API. Model weights are separate from the repository.

```powershell
$env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "API key" -AsSecureString)).Password
$env:API_BASE_URL = "Your API base URL"
$env:EMBEDDING_PATH = "Your path"
```

Replace the example URL and path before running. These variables apply to the current shell. The program reads the environment at import time and does not automatically load a `.env` file.

| Setting | What to supply |
| --- | --- |
| `DEEPSEEK_API_KEY` | API key for the writer and, by default, both citation clients. |
| `API_BASE_URL` | Provider base URL for the OpenAI-compatible client. |
| `EMBEDDING_PATH` | Directory containing a compatible sentence embedding model, such as gte-base-en-v1.5. |
| `RERANKER_PATH` | Optional local cross-encoder directory. If unavailable, the system keeps the fused ranking. |
| `HF_MODEL_PATH` | Local writing model directory when `LLM_BACKEND = "hf"`. |
| `CITATION_ANNOTATOR_KEY`, `CITATION_ANNOTATOR_BASE_URL` | Optional credentials and endpoint for citation insertion. |
| `CITATION_VERIFIER_KEY`, `CITATION_VERIFIER_BASE_URL` | Optional credentials and endpoint for citation verification. |

Set `API_MODEL_NAME`, `CITATION_ANNOTATOR_MODEL`, and `CITATION_VERIFIER_MODEL` in [config.py](config.py) to model IDs your provider supports. Set `AUTHOR_NAME` for the manuscript byline. Keep real credentials out of source files and backups.

**Which configuration is active?** When you run `python main.py`, the modules in [AgentTool](AgentTool/) that use `import config` share the root [config.py](config.py). You can confirm the active file with `python -c "import config; print(config.__file__)"`.

For local writing, switch `LLM_BACKEND` to `"hf"`, set `HF_MODEL_PATH`, and install compatible PyTorch, Transformers, and Accelerate packages. Citation annotation and verification still use API clients. Review the study text and provider settings before using confidential data.

### 3. Prepare one study

The included [user_input.json](user_input.json) illustrates the expected structure. Keep `raw_input` as a nonempty string. Include the study design, participant counts, procedures, preprocessing, and exact results with units, uncertainty, and group or condition labels.

```json
{
  "raw_input": "Replace this text with the study methods and observed results.",
  "paper_config": {
    "results_type": "group_comparison"
  }
}
```

| `results_type` | Choose this for |
| --- | --- |
| `individual_differences` | Associations between EEG measures and continuous behavioral outcomes. This is the default. |
| `group_comparison` | Between-group differences in electrophysiology and behavior. |
| `within_subject` | Repeated measurements across conditions in the same participants. |

### 4. Generate and resume

```powershell
python main.py
```

The first run builds local retrieval indexes from [RAG.json](RAG.json). Subsequent runs reuse them. The pipeline saves its progress in `Result/` and prints the output paths.

| Output | Contents |
| --- | --- |
| `Result/paper_state.json` | Narrative plan, saved sections, references, and processing status. |
| `Result/*.tex` | Editable manuscript source, named from the generated title when possible. |
| `Result/*.pdf` | Typeset draft if compilation succeeds. |
| `PaperReference/` | Local Chroma and BM25 indexes shared across runs. |

Run the same command to resume an interrupted draft. **Before changing studies or comparing settings**, move the previous `Result/` directory to a new location or set a fresh `RESULT_DIR` in `config.py`. Existing sections can be reused even when the input changes.

To typeset an existing state without repeating generation:

```powershell
python AgentTool/latex_composer.py Result/paper_state.json Result "Author Name"
```

## How the pipeline works

1. [Planning](node_planner.py) creates a shared outline of study questions, findings, and literature themes.
2. [Writing](node_writer.py) drafts Methods, Results, Discussion, Introduction, Abstract, Figure Captions, and Title in that order. The figure stage generates descriptions and captions. It does not draw figures.
3. [Retrieval](AgentTool/rag_engine.py) supplies literature to Methods, Discussion, and Introduction. A [query generator](AgentTool/query_generator.py) falls back to predefined terms when necessary. Reciprocal rank fusion combines Chroma similarity and BM25 keyword rankings. By default, the agent keeps up to 15 candidates per query for citations and selects up to five for the writing prompt.
4. [Citation processing](node_citation.py) uses separate [annotation and verification clients](AgentTool/citation_annotator.py). It skips Results, removes invalid reference IDs, and renumbers citations in order of first appearance.
5. [Composition](node_composer.py) reads the saved manuscript and invokes [the LaTeX renderer](AgentTool/latex_composer.py).

## Verification and limitations

The active [configuration](config.py) uses these settings from the manuscript.

| Stage | Setting | Value |
| --- | --- | --- |
| Planning and writing | Temperature / top-p | 0.02 / 0.1 |
| Literature retrieval | Candidates per query before reranking | 15 |
| Citation annotation and verification | Temperature | 0.0 |
| Numerical verification | Unsupported sentence fraction | 0.3 |
| Subsection drafting | Maximum attempts including the initial draft | 5 |

For Methods and Results, the writer divides the number of sentences containing unsupported numbers by the number of sentences containing detected numbers. At or below 0.3, it removes flagged sentences. Above 0.3, it requests a rewrite with feedback if attempts remain. Each subsection has one shared budget for all revision checks. After the fifth attempt, the writer removes any remaining flagged sentences. A planned draft with several paragraphs counts as one attempt.

The manuscript reports separate evaluation settings for the two external judges (temperature 0.0 and top-p 0.05). This repository implements the writing agent. It does not run the benchmark judges.

A number can match the input while referring to the wrong condition. Removing a sentence can also remove a relevant result.

Before sharing a draft, check group labels, omitted outcomes, ethics statements, participant details, interpretations, and cited sources against the original records. Review the figure descriptions against the actual figures. An automated check cannot establish that every claim is correct or that reporting is complete.

## Retrieval maintenance and ablations

Each entry in `RAG.json` contains a `title` and `text`. To preview a PubMed search without changing the corpus, run:

```powershell
python AgentTool/expand_rag.py --dry-run
```

After changing the corpus or embedding model, archive the existing `PaperReference/` directory before the next run so both indexes are rebuilt. Only load BM25 pickle files created in a trusted environment.

The `ABLATION` dictionary in [config.py](config.py) controls numerical verification, subsection boundaries, interpretive language checks, planning, literature retrieval, citation quotas, BM25, and reranking. All are enabled by default. Keep a separate output directory for each configuration. Disabling literature retrieval in the writer still leaves embedding initialization in the main entry point.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing API key or invalid endpoint | Set the variables in the shell that launches Python. Check any separate citation overrides. |
| The embedding model fails to load | Verify the model directory and its files. A local path is required for the documented setup. |
| The manuscript contains old results | Check `RESULT_DIR` and the saved state before starting another study. |
| The PDF is missing | Confirm that `pdflatex` is on PATH. Inspect the generated source and compiler messages, then rerun the composer. |
| A module cannot import `config` | Run from the project root with the virtual environment active. |
