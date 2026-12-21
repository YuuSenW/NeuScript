"""
AgentTool — core utility modules for the NeuScript-Agent pipeline.

Contains: LLM engine, RAG engine, persistence manager,
and dynamic query generator.
"""

from AgentTool.llm_engine import AcademicLLMEngine
from AgentTool.persistence import (
    load_state, save_state, get_completed_sections, get_pending_sections,
    save_section, get_section, add_references, get_references,
    save_narrative_plan, get_narrative_plan, save_final,
)
from AgentTool.query_generator import generate_search_query

def __getattr__(name):
    """Load the retrieval stack only when a caller requests it."""
    if name == "RAGEngine":
        from AgentTool.rag_engine import RAGEngine
        return RAGEngine
    raise AttributeError(name)
