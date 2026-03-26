"""Tests for prompt templates."""

from gigaembeddings.prompts import (
    TASK_INSTRUCTIONS,
    format_instruction_prompt,
    format_prefix_prompt,
)


class TestInstructionPrompt:
    def test_format(self):
        result = format_instruction_prompt("Hello world", "retrieval_query")
        assert "Instruct:" in result
        assert "Query: Hello world" in result

    def test_general_fallback(self):
        result = format_instruction_prompt("test", "unknown_task")
        assert "Represent" in result

    def test_russian(self):
        result = format_instruction_prompt("Привет", "retrieval_query", lang="ru")
        assert "запрос" in result.lower() or "Instruct:" in result

    def test_all_tasks_defined(self):
        for task in ["retrieval_query", "retrieval_passage", "classification",
                     "clustering", "sts", "reranking", "general"]:
            assert task in TASK_INSTRUCTIONS


class TestPrefixPrompt:
    def test_retrieval(self):
        result = format_prefix_prompt("test query", "retrieval_query")
        assert result.startswith("query: ")

    def test_general(self):
        result = format_prefix_prompt("test")
        assert result == "test"
