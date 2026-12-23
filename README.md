# NeuScript

**Scientific Writing Hallucination: A Taxonomy, a Benchmark, and a Framework**

Yuxuan Wang, Sha Yang, Yvsha Liu, Jiecheng Ren, and Xiaochu Zhang  
University of Science and Technology of China · Hefei, China

[Benchmark](#benchmark) · [Quick start](#quick-start) · [Agent documentation](NeuScript-Agent/README.md) · [Results](#results) · [Citation](#citation)

Can a generated manuscript reproduce a statistical estimate accurately and still mislead readers? Consider a finding observed only in a subgroup. A draft that repeats the estimate but extends the conclusion to the full population changes the scientific claim without changing the number.

NeuScript studies how well generated manuscripts preserve the evidence behind their claims. This repository contains the **four-domain benchmark** and the **cognitive neuroscience implementation** of our Verifiable Claim Grounding (VCG) writing agent.

## What the framework measures

| Dimension | Question for the reviewer | How VCG addresses it |
| --- | --- | --- |
| A · Numerical fidelity | Can each reported value be traced to the study data? | Match detected numerical expressions against the input and revise or remove unsupported statements. |
| B · Boundary adherence | Does the manuscript distinguish observations from interpretations? | Check the placement and wording of claims as each section is drafted. |
| C · Citation fidelity | Does the cited work exist and support the claim? | Retrieve candidate papers, insert references, and assess claim support against cited abstracts. |
| D · Coherence and completeness | Do the methods, findings, and conclusions describe the same study consistently? | Use a shared narrative plan and supply relevant earlier sections when drafting. |

The paper reports the four scores separately and uses their unweighted mean as a descriptive overall score. An error in one dimension can be difficult to see in the average.

## Benchmark

The [benchmark](Benchmark/) contains 60 study inputs drawn from published papers. Each domain contributes 15 inputs. The identifiers below refer to source studies, not generated manuscripts.

| Domain | Study IDs | Study inputs | Source article records |
| --- | --- | --- | --- |
| Neuroscience | p001–p015 | [Raw Input](Benchmark/Neuroscience/Raw%20Input/) | Not included separately |
| Clinical medicine | p016–p030 | [Raw Input](Benchmark/Clinical%20Medicine/Raw%20Input/) | [Raw Thesis](Benchmark/Clinical%20Medicine/Raw%20Thesis/) |
| Materials science | p031–p045 | [Raw Input](Benchmark/Materials%20Science/Raw%20Input/) | [Raw Thesis](Benchmark/Materials%20Science/Raw%20Thesis/) |
| Chemistry | p046–p060 | [Raw Input](Benchmark/Chemistry/Raw%20Input/) | [Raw Thesis](Benchmark/Chemistry/Raw%20Thesis/) |

The agent reads `raw_input` for study details and `paper_config.results_type` for the Results layout. Other fields vary by domain. Keep source article text separate from the writing prompt when evaluating generation from study data. Clinical source records use numeric filenames, so `p016.json` corresponds to `16.json`.

**Known data issue.** The clinical input [p030.json](Benchmark/Clinical%20Medicine/Raw%20Input/p030.json) currently fails strict JSON parsing on line 5. Account for this before processing the full collection.

### Inspect a study without installing the agent

Run this example from the repository root with Python 3.11. It reads one record locally and makes no API calls.

```python
import json
from pathlib import Path

path = Path("Benchmark/Neuroscience/Raw Input/p001.json")
study = json.loads(path.read_text(encoding="utf-8-sig"))
print(study["_paper_id"], study["paper_config"]["results_type"])
print(study["raw_input"][:500])
```

## Quick start

The included agent supports individual differences, between-group comparisons, and within-subject designs for EEG and behavioral studies. The other three domains require adapted prompts, section rules, and reference collections. The repository does not include the external judging pipeline or all four system configurations used in the paper.

### 1. Install the agent

```bash
git clone https://github.com/YuuSenW/NeuScript.git
cd NeuScript/NeuScript-Agent
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run:

```bash
python -m pip install -r requirements.txt
pdflatex --version
```

### 2. Configure the study and models

Follow the [model setup instructions](NeuScript-Agent/README.md#2-configure-models-and-credentials) to set `DEEPSEEK_API_KEY`, `API_BASE_URL`, and `EMBEDDING_PATH`. Model weights are separate from this repository. Review the provider settings before sending study data to an external API.

Use the [included example](NeuScript-Agent/user_input.json) or set `USER_INPUT_FILE` in [config.py](NeuScript-Agent/config.py) to `"../Benchmark/Neuroscience/Raw Input/p001.json"`. Choose a fresh `RESULT_DIR` for each new study so previously saved sections are not reused.

### 3. Generate a draft

From the `NeuScript-Agent` directory, run:

```bash
python main.py
```

The agent plans the manuscript, drafts the sections, annotates citations, and renders the draft. By default, `Result/` contains the saved state, LaTeX source, and PDF when compilation succeeds. Rerun the same command to resume an interrupted study. See the [agent guide](NeuScript-Agent/README.md) for retrieval settings, ablations, and troubleshooting.

## Results

The paper compares four systems on 60 source studies, yielding 240 generated manuscripts. The table reproduces the mean overall scores from Table 2, averaged across GPT-5.5 and DeepSeek-V4-Flash. Higher scores indicate greater fidelity under the rubric.

| Domain | VCG | Nature-skill | DeepSeek-V4-Pro | Gemini3.1-Pro |
| --- | ---: | ---: | ---: | ---: |
| Neuroscience | **0.945** | 0.856 | 0.754 | 0.757 |
| Clinical medicine | **0.923** | 0.826 | 0.725 | 0.741 |
| Materials science | **0.917** | 0.810 | 0.716 | 0.674 |
| Chemistry | **0.894** | 0.778 | 0.669 | 0.666 |

VCG had the highest mean overall score in each domain. The ranking varied by dimension. In clinical medicine, Nature-skill scored 0.813 on coherence and completeness, compared with 0.807 for VCG.

The numerical and citation checks overlap with the criteria used during drafting. A ceiling score on retained statements does not establish that every relevant result was reported. In a blind review of one neuroscience draft, all five expert comments concerned reporting completeness.

## Citation

If you use the benchmark or agent, please cite the accompanying manuscript.

```bibtex
@misc{wang_neuscript,
  title  = {Scientific Writing Hallucination: A Taxonomy, a Benchmark, and a Framework},
  author = {Wang, Yuxuan and Yang, Sha and Liu, Yvsha and Ren, Jiecheng and Zhang, Xiaochu},
  note   = {Manuscript},
  url    = {https://github.com/YuuSenW/NeuScript}
}
```

When using individual studies, please also credit the original publications. For repository issues, include the study ID and the relevant error message, omitting credentials and confidential study data.
