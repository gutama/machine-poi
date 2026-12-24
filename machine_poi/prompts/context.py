"""Prompt templates that place retrieved Quran context around a user task.

Retrieved text is always passed through ``quote_retrieval``: it is reference
data, and must not read as instructions to the model.
"""

from typing import Any, Dict, List, TYPE_CHECKING

from ..config import MultiResolutionResults
from ..retrieval_context import quote_retrieval

if TYPE_CHECKING:
    from ..hybrid_knowledge_base import HybridQueryResult


def cited(item: Dict[str, Any]) -> str:
    """Format a retrieved item as a bullet with its surah:ayah reference."""
    ref = item.get("ref")
    return f"- [{ref}] {item['content']}" if ref else f"- {item['content']}"


def cited_list(items: List[Dict[str, Any]]) -> str:
    """One cited bullet per retrieved item."""
    return "\n".join(cited(item) for item in items)


def mra_prompt(prompt: str, results: MultiResolutionResults, bridges: List[str]) -> str:
    """Multi-Resolution Analysis prompt over verse, passage and surah results."""
    verses = quote_retrieval(cited_list(results["verse"]), "quran_db:verse")
    passages = quote_retrieval(cited_list(results["passage"]), "quran_db:passage")
    surahs = quote_retrieval(cited_list(results["surah"]), "quran_db:surah")
    bridges_section = f"**Domain Bridges**: {', '.join(bridges)}\n\n" if bridges else ""

    return (
        f"### Quranic Multi-Resolution Context\n"
        f"{bridges_section}"
        f"**Micro (Verses):**\n{verses}\n\n"
        f"**Meso (Passages):**\n{passages}\n\n"
        f"**Macro (Surahs):**\n{surahs}\n\n"
        f"### Task\n{prompt}\n\n"
        f"### Instruction\n"
        f"Perform a Multi-Resolution Analysis (MRA) and Multidomain Analogy:\n"
        f"1. **Micro Analysis**: How do the specific verses relate?\n"
        f"2. **Theme Analysis**: How do the broader passage themes apply?\n"
        f"3. **Multidomain Analogy**: Draw an analogy between these Quranic principles and the user's specific domain context.\n"
        f"4. **Synthesis**: Provide a clear answer based on this deep thinking.\n\n"
        f"### Response\n"
    )


def graph_prompt(prompt: str, result: "HybridQueryResult") -> str:
    """Prompt combining the graph answer, up to three verses and the bridges."""
    sections = []
    if result.graph_answer:
        sections.append(f"**Graph Analysis**:\n{result.graph_answer}")
    verses = (result.vector_results or {}).get("verse", [])
    if verses:
        sections.append(f"**Relevant Verses**:\n{cited_list(verses[:3])}")
    if result.bridges:
        sections.append(f"**Thematic Bridges**: {', '.join(result.bridges)}")
    context = quote_retrieval("\n\n".join(sections), "hybrid_knowledge_base")

    return (
        f"### Quranic Knowledge Context\n"
        f"{context}\n\n"
        f"### Task\n{prompt}\n\n"
        f"### Response\n"
    )
