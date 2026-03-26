"""Task-specific instruction prompts (Section 4.4).

The paper compares prefix-based and instruction-based prompting,
finding instruction-based superior (69.3 vs 68.5 on ruMTEB).
"""

from __future__ import annotations

# Instruction templates for different embedding tasks
TASK_INSTRUCTIONS: dict[str, str] = {
    "retrieval_query": (
        "Given a search query, retrieve relevant passages that answer the query."
    ),
    "retrieval_passage": (
        "Represent this passage for retrieval."
    ),
    "classification": (
        "Classify the following text into the appropriate category."
    ),
    "clustering": (
        "Represent this text for clustering similar documents together."
    ),
    "sts": (
        "Represent this sentence for measuring semantic textual similarity."
    ),
    "reranking": (
        "Represent this text for re-ranking search results by relevance."
    ),
    "pair_classification": (
        "Represent this text for determining the relationship between text pairs."
    ),
    "general": (
        "Represent the following text."
    ),
}

# Russian language equivalents
TASK_INSTRUCTIONS_RU: dict[str, str] = {
    "retrieval_query": (
        "По данному поисковому запросу найдите релевантные отрывки текста."
    ),
    "retrieval_passage": (
        "Представьте данный отрывок текста для поиска."
    ),
    "classification": (
        "Классифицируйте следующий текст по соответствующей категории."
    ),
    "clustering": (
        "Представьте данный текст для группировки похожих документов."
    ),
    "sts": (
        "Представьте данное предложение для оценки семантического сходства."
    ),
    "general": (
        "Представьте следующий текст."
    ),
}


def format_instruction_prompt(text: str, task: str = "general", lang: str = "en") -> str:
    """Format text with task-specific instruction prefix.

    Args:
        text: Input text to embed
        task: Task type key
        lang: Language ("en" or "ru")

    Returns:
        Instruction-formatted prompt
    """
    instructions = TASK_INSTRUCTIONS_RU if lang == "ru" else TASK_INSTRUCTIONS
    instruction = instructions.get(task, instructions["general"])
    return f"Instruct: {instruction}\nQuery: {text}"


def format_prefix_prompt(text: str, task: str = "general") -> str:
    """Format text with simple prefix (baseline approach).

    Args:
        text: Input text
        task: Task type

    Returns:
        Prefix-formatted prompt
    """
    prefix_map = {
        "retrieval_query": "query: ",
        "retrieval_passage": "passage: ",
        "classification": "classify: ",
        "clustering": "cluster: ",
        "sts": "similarity: ",
        "general": "",
    }
    return prefix_map.get(task, "") + text
