from typing import TypedDict, List, Dict


class PaperState(TypedDict):
    raw_input: str

    sections_to_do: Dict[str, List[str]]

    sections: Dict[str, str]

    global_potential_refs: List[dict]

    narrative_plan: str

    final_manuscript: str
    final_references: List[dict]
